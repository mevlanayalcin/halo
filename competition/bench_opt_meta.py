# ruff: noqa: PLC0415, T201
#!/usr/bin/env python3
"""Reproducible 12-point SFT step-time benchmark for opt-meta (meta-models/Muse-Glimmer-30B).

Compares base commit (with use_liger_kernel=false fallback where upstream Liger crashes on MuseGlimmer
VLM wrapper) vs opt-meta head (with full MuseGlimmer Liger text-only fix + chunked FLCE + 5 Triton kernels)
on identical FineWeb-Edu fixed-length token rows across seq in {1k,2k,4k,8k,16k,32k} x {batch 1, max batch},
3 interleaved repeats per side, checking finite loss and step-1 / final loss parity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_SEQS = [1024, 2048, 4096, 8192, 16384, 32768]


def build_fixed_dataset(repo_dir: Path, data_root: Path, seq_len: int, n_rows: int = 128) -> Path:
    ds_dir = data_root / f"muse_fineweb_seq{seq_len}_n{n_rows}"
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
    need = seq_len * n_rows
    for ex in stream:
        ids = tok.encode(ex["text"], add_special_tokens=False)
        if ids:
            buf.extend(ids)
            buf.append(tok.eos_token_id or 2)
        if len(buf) >= need:
            break
    rows = {
        "input_ids": [buf[i * seq_len : (i + 1) * seq_len] for i in range(n_rows)],
    }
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
    extra_args: list[str],
    timeout_s: int = 900,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_txt = cfg_template.read_text()
    cfg_txt = (
        cfg_txt.replace("${REF_SEQ}", str(seq_len))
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
    try:
        import flash_attn  # noqa: F401
        attn_args = []
    except Exception:
        attn_args = ["--attn_implementation=sdpa"]
    cmd = [sys.executable, "-u", str(repo_dir / "scripts/training/sft.py"), str(cfg_path), *attn_args, *extra_args]
    proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=timeout_s)
    log = proc.stdout + "\n" + proc.stderr
    (out_dir / "launch.log").write_text(log)
    if proc.returncode != 0:
        oom = "OutOfMemoryError" in log or "CUDA out of memory" in log
        return {"ok": False, "oom": oom, "rc": proc.returncode, "tail": log[-500:]}

    tps = re.findall(r"'avg_tokens_per_second':\s*'?([0-9.eE+-]+)'?", log)
    peak = re.findall(r"'peak_allocated_gb':\s*'?([0-9.eE+-]+)'?", log)
    losses = re.findall(r"'loss':\s*'?([0-9.eE+-]+)'?", log)
    return {
        "ok": True,
        "oom": False,
        "tok_s": float(tps[-1]) if tps else None,
        "peak_gb": float(peak[-1]) if peak else None,
        "step1_loss": float(losses[0]) if losses else None,
        "last_loss": float(losses[-1]) if losses else None,
    }


def probe_max_batch(
    repo_dir: Path,
    cfg_tpl: Path,
    ds_dir: Path,
    seq_len: int,
    root: Path,
    side: str,
    extra: list[str],
    candidates: list[int],
) -> int:
    for b in candidates:
        res = run_one_launch(repo_dir, cfg_tpl, ds_dir, seq_len, b, 2, root / f"probe_{seq_len}_{side}_b{b}", extra, timeout_s=420)
        print(f"[probe seq={seq_len} {side} b={b}] ok={res['ok']} oom={res['oom']} peak_gb={res.get('peak_gb')}", flush=True)
        if res["ok"]:
            return b
    return 0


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
    label = f"seq {seq//1024}k, batch {batch}"
    base_vals, head_vals = [], []
    base_gb, head_gb = [], []
    base_s1, head_s1 = [], []
    base_last, head_last = [], []
    base_oom = False
    head_oom = False

    for r in range(repeats):
        order = [("head", repo_head, [])]
        if not skip_base:
            order.append(("base", repo_base, ["--use_liger_kernel=false"]))
        if r % 2 == 1:
            order.reverse()
        for side, rdir, extra in order:
            if side == "base" and base_oom:
                continue
            res = run_one_launch(rdir, cfg_tpl, ds_dir, seq, batch, steps, root / f"{seq}x{batch}" / f"{side}-{r+1}", extra)
            print(
                f"[{label} {side}-{r+1}] ok={res['ok']} oom={res['oom']} tok_s={res.get('tok_s')} "
                f"peak_gb={res.get('peak_gb')} s1={res.get('step1_loss')} last={res.get('last_loss')}",
                flush=True,
            )
            if res["ok"] and res["tok_s"] is not None:
                if side == "head":
                    head_vals.append(res["tok_s"])
                    head_gb.append(res["peak_gb"] or 0.0)
                    if res["step1_loss"] is not None:
                        head_s1.append(res["step1_loss"])
                    if res["last_loss"] is not None:
                        head_last.append(res["last_loss"])
                else:
                    base_vals.append(res["tok_s"])
                    base_gb.append(res["peak_gb"] or 0.0)
                    if res["step1_loss"] is not None:
                        base_s1.append(res["step1_loss"])
                    if res["last_loss"] is not None:
                        base_last.append(res["last_loss"])
            elif res["oom"]:
                if side == "base":
                    base_oom = True
                else:
                    head_oom = True

    b_med = statistics.median(base_vals) if base_vals else None
    h_med = statistics.median(head_vals) if head_vals else None
    sp = (h_med / b_med) if (b_med and h_med) else None
    s1_rel = (
        abs(statistics.median(head_s1) - statistics.median(base_s1)) / max(abs(statistics.median(base_s1)), 1e-8)
        if (head_s1 and base_s1)
        else None
    )
    last_rel = (
        abs(statistics.median(head_last) - statistics.median(base_last)) / max(abs(statistics.median(base_last)), 1e-8)
        if (head_last and base_last)
        else None
    )
    return {
        "label": label,
        "seq": seq,
        "batch": batch,
        "baseline": round(b_med, 1) if b_med else None,
        "value": round(h_med, 1) if h_med else None,
        "base_oom": base_oom,
        "head_oom": head_oom,
        "base_gb": round(statistics.median(base_gb), 2) if base_gb else None,
        "head_gb": round(statistics.median(head_gb), 2) if head_gb else None,
        "speedup": round(sp, 4) if sp else None,
        "step1_loss_rel_diff": round(s1_rel, 6) if s1_rel is not None else None,
        "last_loss_rel_diff": round(last_rel, 6) if last_rel is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-commit", default="37fee13fca39a47b7ee4d3b357ec468f66b514ff")
    ap.add_argument("--seqs", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--probe-max-batch", action="store_true", default=True)
    ap.add_argument("--no-probe-max-batch", dest="probe_max_batch", action="store_false")
    ap.add_argument("--root", default="/tmp/opt_meta_bench")
    ap.add_argument("--out", default="/tmp/opt_meta_bench/results.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        cfg = Path(__file__).parent / "muse_glimmer_30b_sft_lora.yaml"
        assert cfg.is_file(), cfg
        print("BENCH_OPT_META_SELF_TEST_OK:", cfg)
        return

    repo_head = Path(__file__).resolve().parents[1]
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    cfg_tpl = Path(__file__).parent / "muse_glimmer_30b_sft_lora.yaml"

    repo_base = root / "base_tree"
    if not repo_base.exists():
        subprocess.run(["git", "-C", str(repo_head), "worktree", "prune"], check=False)
        subprocess.run(["git", "-C", str(repo_head), "worktree", "add", "--force", "--detach", str(repo_base), args.base_commit], check=True)

    seqs = [int(x) for x in args.seqs.split(",") if x.strip()]
    summary: dict[str, Any] = {"model": MODEL_ID, "base_commit": args.base_commit, "points": []}
    speedups: list[float] = []

    for seq in seqs:
        n_rows = max(64, args.steps * 10)
        ds_dir = build_fixed_dataset(repo_head, root / "data", seq, n_rows=n_rows)
        # Always measure batch=1
        p1 = bench_point(repo_base, repo_head, cfg_tpl, ds_dir, seq, 1, args.steps, args.repeats, root)
        summary["points"].append(p1)
        if p1["speedup"]:
            speedups.append(p1["speedup"])

        if args.probe_max_batch and seq <= 16384:
            max_tok = 32768
            cands = [b for b in [8, 6, 4, 2] if b * seq <= max_tok]
            if cands and not p1["base_oom"]:
                b_base = probe_max_batch(repo_base, cfg_tpl, ds_dir, seq, root, "base", ["--use_liger_kernel=false"], cands)
                if b_base >= 2:
                    p_max = bench_point(repo_base, repo_head, cfg_tpl, ds_dir, seq, b_base, args.steps, args.repeats, root)
                    summary["points"].append(p_max)
                    if p_max["speedup"]:
                        speedups.append(p_max["speedup"])
                else:
                    # Check if head unlocks b>=2 where base OOMs
                    b_head = probe_max_batch(repo_head, cfg_tpl, ds_dir, seq, root, "head", [], [2])
                    if b_head >= 2:
                        p_unlock = bench_point(repo_base, repo_head, cfg_tpl, ds_dir, seq, b_head, args.steps, args.repeats, root, skip_base=True)
                        p_unlock["base_oom"] = True
                        summary["points"].append(p_unlock)

        summary["geomean_speedup"] = round(math.exp(sum(math.log(x) for x in speedups) / len(speedups)), 4) if speedups else None
        Path(args.out).write_text(json.dumps(summary, indent=2))

    print("OPT_META_BENCH_DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
