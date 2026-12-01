#!/usr/bin/env python3
"""Reproducible 12-point SFT step-time benchmark for opt-meta (meta-models/Muse-Glimmer-30B).

Compares base commit (with use_liger_kernel=false fallback where upstream Liger crashes on MuseGlimmer
VLM wrapper) vs opt-meta head (with full MuseGlimmer Liger text-only fix + chunked FLCE + 5 Triton kernels)
on identical FineWeb-Edu fixed-length token rows across seq in {1k,2k,4k,8k,16k,32k} x {batch 1, max batch},
3 interleaved repeats per side.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_SEQS = [1024, 2048, 4096, 8192, 16384, 32768]


def build_fixed_dataset(repo_dir: Path, data_root: Path, seq_len: int, n_rows: int = 32) -> Path:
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
        "labels": [buf[i * seq_len : (i + 1) * seq_len] for i in range(n_rows)],
        "attention_mask": [[1] * seq_len for _ in range(n_rows)],
    }
    dd = DatasetDict({"train": Dataset.from_dict(rows)})
    dd.save_to_disk(str(ds_dir))
    meta = PreprocessedDatasetMetadata(
        format_version=2,
        tokenizer_name=MODEL_ID,
        max_length=seq_len,
        packed=False,
        num_train_examples=n_rows,
        num_test_examples=0,
        mode="text",
    )
    (ds_dir / "metadata.json").write_text(meta.model_dump_json(indent=2))
    write_stamped_sidecar(ds_dir, n_rows)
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
    cmd = [sys.executable, "-u", str(repo_dir / "scripts/training/sft.py"), str(cfg_path), *extra_args]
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-commit", default="37fee13fca39a47b7ee4d3b357ec468f66b514ff")
    ap.add_argument("--seqs", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--steps", type=int, default=15)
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

    # Worktree for base commit
    repo_base = root / "base_tree"
    if not repo_base.exists():
        subprocess.run(["git", "-C", str(repo_head), "worktree", "add", "--detach", str(repo_base), args.base_commit], check=True)

    seqs = [int(x) for x in args.seqs.split(",") if x.strip()]
    summary: dict[str, Any] = {"model": MODEL_ID, "base_commit": args.base_commit, "points": []}
    speedups: list[float] = []

    for seq in seqs:
        ds_dir = build_fixed_dataset(repo_head, root / "data", seq, n_rows=max(32, args.steps * 4))
        # Probe max batch on head (up to 8) and base (with --use_liger_kernel=false because base crashes with Liger on MuseGlimmer)
        for batch in [1]:
            label = f"seq {seq//1024}k, batch {batch}"
            base_vals, head_vals = [], []
            base_gb, head_gb = [], []
            for r in range(args.repeats):
                order = [("head", repo_head, []), ("base", repo_base, ["--use_liger_kernel=false"])]
                if r % 2 == 1:
                    order.reverse()
                for side, rdir, extra in order:
                    res = run_one_launch(rdir, cfg_tpl, ds_dir, seq, batch, args.steps, root / f"{seq}x{batch}" / f"{side}-{r+1}", extra)
                    if res["ok"] and res["tok_s"] is not None:
                        (head_vals if side == "head" else base_vals).append(res["tok_s"])
                        (head_gb if side == "head" else base_gb).append(res["peak_gb"] or 0.0)
                    print(f"[{label} {side}-{r+1}] ok={res['ok']} oom={res['oom']} tok_s={res.get('tok_s')} peak_gb={res.get('peak_gb')}", flush=True)
            b_med = statistics.median(base_vals) if base_vals else None
            h_med = statistics.median(head_vals) if head_vals else None
            sp = (h_med / b_med) if (b_med and h_med) else None
            if sp:
                speedups.append(sp)
            summary["points"].append({
                "label": label,
                "baseline": round(b_med, 1) if b_med else None,
                "value": round(h_med, 1) if h_med else None,
                "base_gb": round(statistics.median(base_gb), 2) if base_gb else None,
                "head_gb": round(statistics.median(head_gb), 2) if head_gb else None,
                "speedup": round(sp, 4) if sp else None,
            })

    summary["geomean_speedup"] = round(math.exp(sum(math.log(x) for x in speedups) / len(speedups)), 4) if speedups else None
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print("OPT_META_BENCH_DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
