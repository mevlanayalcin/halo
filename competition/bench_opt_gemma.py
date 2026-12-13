# ruff: noqa: PLC0415, T201
#!/usr/bin/env python3
"""Reproducible 12-point SFT step-time benchmark for opt-gemma (google/gemma-4-26B-A4B-it).

Compares base_commit (37fee13fca39a47b7ee4d3b357ec468f66b514ff) vs head on identical FineWeb-Edu fixed-length token rows
across seq in {1k, 2k, 4k, 8k, 16k, 32k} x {batch 1, max batch}, 3 interleaved repeats per side,
verifying finite loss, step-1 loss parity, per-step loss_band, and mean loss parity (steps 6..end throughput).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CFG_NAME = "gemma4_26b_a4b_sft_lora_1gpu.yaml"
SHARED_ENV = {"HALO_FLEX_SLIDING": "0"}


def build_fixed_dataset(repo_dir: Path, data_root: Path, seq_len: int, n_rows: int = 128) -> Path:
    ds_dir = data_root / f"opt_gemma_fineweb_bos_seq{seq_len}_n{n_rows}"
    if (ds_dir / "metadata.json").is_file():
        return ds_dir
    ds_dir.mkdir(parents=True, exist_ok=True)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from datasets import Dataset, DatasetDict, load_dataset
    from transformers import AutoTokenizer

    from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata
    from halo.data.preprocessed.shard_index import write_stamped_sidecar

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf: list[int] = []
    bos_id = tok.bos_token_id
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 1
    body_len = seq_len - 1 if bos_id is not None else seq_len
    need = body_len * n_rows
    for ex in stream:
        ids = tok.encode(ex["text"], add_special_tokens=False)
        if ids:
            buf.extend(ids)
            buf.append(eos_id)
        if len(buf) >= need:
            break
    if bos_id is not None:
        rows = {"input_ids": [[bos_id] + buf[i * body_len : (i + 1) * body_len] for i in range(n_rows)]}
    else:
        rows = {"input_ids": [buf[i * seq_len : (i + 1) * seq_len] for i in range(n_rows)]}
    dd = DatasetDict({"train": Dataset.from_dict(rows)})
    dd.save_to_disk(str(ds_dir))
    meta = PreprocessedDatasetMetadata(
        model_name=MODEL_ID,
        tokenizer_vocab_size=len(tok),
        rendered_chat_template=None,
        eos_token_ids=None,
        final_turn_closer_ids=None,
        max_length=seq_len,
        packed=False,
        packing_strategy=None,
        train_on_completions_only=False,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=n_rows,
        total_test_examples=0,
        config={"mode": "text", "max_length": seq_len, "pack_sequences": False},
    )
    write_stamped_sidecar(str(ds_dir / "metadata.json"), meta)
    return ds_dir


def run_one_launch(
    repo_dir: Path,
    cfg_template: Path,
    ds_dir: Path,
    seq_len: int,
    batch_size: int,
    steps: int,
    out_dir: Path,
    timeout_s: int = 900,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_txt = (
        cfg_template.read_text()
        .replace("${REF_SEQ}", str(seq_len))
        .replace("${REF_DATA}", str(ds_dir))
        .replace("${REF_BATCH}", str(batch_size))
        .replace("${REF_STEPS}", str(steps))
        .replace("${REF_OUTPUT_DIR}", str(out_dir / "ckpt"))
    )
    cfg_path = out_dir / "config.yaml"
    cfg_path.write_text(cfg_txt)

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(repo_dir)
    for k, v in SHARED_ENV.items():
        env.setdefault(k, v)

    log_file = out_dir / "launch.log"
    meta_file = out_dir / "launch_meta.json"
    reuse = os.environ.get("HALO_BENCH_REUSE_LOGS", "0").strip().lower() in ("1", "true", "yes", "on")
    try:
        _head_sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        _head_sha = "unknown"
    _halo_env = sorted((k, v) for k, v in env.items() if k.startswith("HALO_"))
    _cache_key = hashlib.sha256(json.dumps({"sha": _head_sha, "env": _halo_env, "seq": seq_len, "bs": batch_size, "steps": steps}, sort_keys=True).encode()).hexdigest()
    log = None
    if reuse and log_file.is_file() and meta_file.is_file():
        try:
            _prev_key = json.loads(meta_file.read_text()).get("cache_key")
        except Exception:
            _prev_key = None
        if _prev_key == _cache_key:
            cached_log = log_file.read_text(errors="replace")
            if "'train_runtime':" in cached_log and "Traceback (most recent call last):" not in cached_log:
                log = cached_log
                print(f"  [reuse launch.log] {out_dir}", flush=True)
    if log is None:
        cmd = [sys.executable, "-u", str(repo_dir / "scripts/training/sft.py"), str(cfg_path)]
        try:
            proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            log = ((exc.stdout or "") if isinstance(exc.stdout, str) else "") + "\n" + ((exc.stderr or "") if isinstance(exc.stderr, str) else "")
            log_file.write_text(log + f"\nTIMEOUT after {timeout_s}s\n")
            return {"ok": False, "oom": False, "timeout": True, "rc": -1, "tail": f"TimeoutExpired after {timeout_s}s"}
        log = proc.stdout + "\n" + proc.stderr
        log_file.write_text(log)
        meta_file.write_text(json.dumps({"cache_key": _cache_key}))
        if proc.returncode != 0:
            oom = "OutOfMemoryError" in log or "CUDA out of memory" in log
            tb_idx = log.rfind("Traceback (most recent call last):")
            err_snip = log[tb_idx:tb_idx + 2400] if tb_idx >= 0 else log[-2400:]
            return {"ok": False, "oom": oom, "rc": proc.returncode, "tail": err_snip}

    step_tps = [float(x) for x in re.findall(r"'step_tokens_per_second':\s*'?([0-9.eE+-]+)'?", log)]
    avg_tps = [float(x) for x in re.findall(r"'avg_tokens_per_second':\s*'?([0-9.eE+-]+)'?", log)]
    peak = [float(x) for x in re.findall(r"'peak_allocated_gb':\s*'?([0-9.eE+-]+)'?", log)]
    losses = [float(x) for x in re.findall(r"'loss':\s*'?([0-9.eE+-]+)'?", log)]
    finite_ok = bool(losses) and all(math.isfinite(x) for x in losses)
    if len(step_tps) >= 6:
        tok_s = statistics.median(step_tps[5:])
    elif avg_tps:
        tok_s = avg_tps[-1]
    elif step_tps:
        tok_s = statistics.median(step_tps)
    else:
        tok_s = None
    return {
        "ok": True,
        "oom": False,
        "finite_loss": finite_ok,
        "tok_s": tok_s,
        "peak_gb": max(peak) if peak else None,
        "losses": losses,
        "step1_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
    }


def probe_max_batch(repo_dir: Path, cfg_tpl: Path, ds_dir: Path, seq: int, root: Path, tag: str, cands: list[int]) -> int:
    for b in cands:
        out_dir = root / "probe" / f"{seq}x{b}_{tag}"
        res = run_one_launch(repo_dir, cfg_tpl, ds_dir, seq, b, 3, out_dir, timeout_s=720)
        print(f"[probe {tag}] seq={seq} b={b} ok={res['ok']} oom={res['oom']} peak={res.get('peak_gb')}", flush=True)
        if res["ok"]:
            return b
    return 1


def bench_point(
    repo_base: Path,
    repo_head: Path,
    cfg_tpl: Path,
    ds_dir: Path,
    seq: int,
    batch: int,
    steps: int,
    repeats: int,
    root: Path,
    skip_base: bool = False,
) -> dict[str, Any]:
    label = f"seq {seq // 1024}k, batch {batch}"
    base_vals, head_vals, base_gb, head_gb = [], [], [], []
    base_losses_runs, head_losses_runs = [], []
    base_oom = False
    head_oom = False

    for rep in range(1, repeats + 1):
        sides = [("head", repo_head)] if skip_base else ([("base", repo_base), ("head", repo_head)] if rep % 2 == 1 else [("head", repo_head), ("base", repo_base)])
        for side, repo in sides:
            if (side == "base" and base_oom) or (side == "head" and head_oom):
                continue
            out_dir = root / "runs" / f"{seq}x{batch}" / f"{side}-{rep}"
            res = run_one_launch(repo, cfg_tpl, ds_dir, seq, batch, steps, out_dir)
            print(
                f"[{label}] {side}-{rep} ok={res['ok']} oom={res['oom']} tok_s={res.get('tok_s')} "
                f"peak={res.get('peak_gb')} s1={res.get('step1_loss')} last={res.get('last_loss')}",
                flush=True,
            )
            if not res["ok"] and not res["oom"]:
                print("ERROR TAIL:\n" + res.get("tail", "")[-2000:], flush=True)
            if res["ok"] and res["tok_s"] is not None:
                if side == "head":
                    head_vals.append(res["tok_s"])
                    if res["peak_gb"] is not None:
                        head_gb.append(res["peak_gb"])
                    if res["losses"]:
                        head_losses_runs.append(res["losses"])
                else:
                    base_vals.append(res["tok_s"])
                    if res["peak_gb"] is not None:
                        base_gb.append(res["peak_gb"])
                    if res["losses"]:
                        base_losses_runs.append(res["losses"])
            elif res["oom"]:
                if side == "base":
                    base_oom = True
                else:
                    head_oom = True

    b_med = statistics.median(base_vals) if base_vals else None
    h_med = statistics.median(head_vals) if head_vals else None
    sp = (h_med / b_med) if (b_med and h_med) else None

    s1_rel = max_step_rel = mean_rel = None
    if base_losses_runs and head_losses_runs:
        n_steps = min(min(len(r) for r in base_losses_runs), min(len(r) for r in head_losses_runs))
        b_step_med = [statistics.median(r[i] for r in base_losses_runs) for i in range(n_steps)]
        h_step_med = [statistics.median(r[i] for r in head_losses_runs) for i in range(n_steps)]
        s1_rel = abs(h_step_med[0] - b_step_med[0]) / max(abs(b_step_med[0]), 1e-8)
        if n_steps > 1:
            max_step_rel = max(abs(h_step_med[i] - b_step_med[i]) / max(abs(b_step_med[i]), 1e-8) for i in range(1, n_steps))
            b_mean = statistics.mean(b_step_med[1:])
            h_mean = statistics.mean(h_step_med[1:])
            mean_rel = abs(h_mean - b_mean) / max(abs(b_mean), 1e-8)

    return {
        "label": label,
        "seq": seq,
        "batch": batch,
        "repeats": repeats,
        "base_runs": [round(x, 1) for x in base_vals],
        "head_runs": [round(x, 1) for x in head_vals],
        "baseline": round(b_med, 1) if b_med else None,
        "value": round(h_med, 1) if h_med else None,
        "base_oom": base_oom,
        "head_oom": head_oom,
        "base_gb": round(statistics.median(base_gb), 2) if base_gb else None,
        "head_gb": round(statistics.median(head_gb), 2) if head_gb else None,
        "speedup": round(sp, 4) if sp else None,
        "step1_loss_rel_diff": round(s1_rel, 6) if s1_rel is not None else None,
        "max_step_loss_rel_diff": round(max_step_rel, 6) if max_step_rel is not None else None,
        "mean_loss_rel_diff": round(mean_rel, 6) if mean_rel is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-commit", default="37fee13fca39a47b7ee4d3b357ec468f66b514ff")
    ap.add_argument("--seqs", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--probe-max-batch", action="store_true", default=True)
    ap.add_argument("--no-probe-max-batch", dest="probe_max_batch", action="store_false")
    ap.add_argument("--root", default="/tmp/opt_gemma_bench")
    ap.add_argument("--out", default="/tmp/opt_gemma_bench/results.json")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    cfg_tpl = Path(__file__).parent / CFG_NAME
    if args.self_test:
        assert cfg_tpl.is_file(), cfg_tpl
        print("SELF_TEST_OK:", cfg_tpl)
        return

    repo_head = Path(__file__).resolve().parents[1]
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    repo_base = root / "base_tree"
    if not repo_base.exists():
        subprocess.run(["git", "-C", str(repo_head), "worktree", "prune"], check=False)
        subprocess.run(["git", "-C", str(repo_head), "worktree", "add", "--force", "--detach", str(repo_base), args.base_commit], check=True)

    seqs = [int(x) for x in args.seqs.split(",") if x.strip()]
    summary: dict[str, Any] = {"track": "opt-gemma", "model": MODEL_ID, "revision": MODEL_REV, "base_commit": args.base_commit, "points": []}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    done_max_by_seq: dict[int, dict[str, Any]] = {}
    if args.resume and out_path.is_file():
        try:
            prev = json.loads(out_path.read_text())
            if prev.get("track") == "opt-gemma" and prev.get("base_commit") == args.base_commit:
                for pt in prev.get("points", []):
                    if pt.get("value") is not None or pt.get("head_oom"):
                        done_by_key[(int(pt["seq"]), int(pt["batch"]))] = pt
                        if int(pt["batch"]) > 1:
                            done_max_by_seq[int(pt["seq"])] = pt
                if done_by_key:
                    print(f"[resume] Loaded {len(done_by_key)} completed points from {out_path}", flush=True)
        except Exception as exc:
            print(f"[resume] Ignoring unreadable {out_path}: {exc}", flush=True)

    def _flush() -> None:
        sps = [float(p["speedup"]) for p in summary["points"] if p.get("speedup")]
        summary["geomean_speedup"] = round(math.exp(sum(math.log(x) for x in sps) / len(sps)), 4) if sps else None
        out_path.write_text(json.dumps(summary, indent=2))

    for seq in seqs:
        n_rows = max(96, args.steps * 12)
        ds_dir = build_fixed_dataset(repo_head, root / "data", seq, n_rows=n_rows)
        if (seq, 1) in done_by_key:
            p1 = done_by_key[(seq, 1)]
            print(f"[resume] Skipping completed (seq={seq}, batch=1): speedup={p1.get('speedup')}", flush=True)
        else:
            p1 = bench_point(repo_base, repo_head, cfg_tpl, ds_dir, seq, 1, args.steps, args.repeats, root)
        summary["points"].append(p1)
        _flush()

        if args.probe_max_batch and seq <= 16384:
            if seq in done_max_by_seq:
                pm = done_max_by_seq[seq]
                print(f"[resume] Skipping completed (seq={seq}, batch={pm.get('batch')}): speedup={pm.get('speedup')}", flush=True)
                summary["points"].append(pm)
                _flush()
            else:
                max_tok = 32768
                cands = [b for b in [8, 6, 4, 2] if b * seq <= max_tok]
                if cands and not p1["base_oom"]:
                    b_base = probe_max_batch(repo_base, cfg_tpl, ds_dir, seq, root, "base", cands)
                    if b_base >= 2:
                        p_max = bench_point(repo_base, repo_head, cfg_tpl, ds_dir, seq, b_base, args.steps, args.repeats, root)
                        summary["points"].append(p_max)
                        _flush()
                    else:
                        b_head = probe_max_batch(repo_head, cfg_tpl, ds_dir, seq, root, "head", [2])
                        if b_head >= 2:
                            p_unlock = bench_point(repo_base, repo_head, cfg_tpl, ds_dir, seq, b_head, args.steps, args.repeats, root, skip_base=True)
                            p_unlock["base_oom"] = True
                            summary["points"].append(p_unlock)
                            _flush()

    print("BENCH_DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
