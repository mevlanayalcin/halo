"""Deterministic dataset generator for ft-mistral (PatchGuard-Ministral3-8B)."""

from __future__ import annotations

import argparse
import tempfile
import json
from pathlib import Path
from typing import Any

from tasks import SYSTEM_PROMPT, SecTask, generate_split


def verify_task_reference(task: SecTask) -> None:
    ns: dict[str, Any] = {}
    exec(task.reference_solution, ns)
    if task.entry_point not in ns:
        raise AssertionError(f"{task.task_id}: missing entry_point {task.entry_point}")
    exec(task.test_code, ns)


def task_to_sft_row(task: SecTask) -> dict[str, Any]:
    assistant_content = f"{task.reference_reasoning}\n\n```python\n{task.reference_solution.strip()}\n```"
    return {
        "task_id": task.task_id,
        "family": task.family,
        "split": task.split,
        "entry_point": task.entry_point,
        "prompt_sha256": task.prompt_sha256(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task.prompt},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def task_to_eval_row(task: SecTask) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "family": task.family,
        "split": task.split,
        "entry_point": task.entry_point,
        "prompt_sha256": task.prompt_sha256(),
        "system_prompt": SYSTEM_PROMPT,
        "prompt": task.prompt,
        "test_code": task.test_code,
        "meta": task.meta,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, help="New directory (default: fresh temporary directory)")
    ap.add_argument("--train-per-family", type=int, default=250)
    ap.add_argument("--eval-per-family", type=int, default=25)
    ap.add_argument("--train-seed", type=int, default=1000)
    ap.add_argument("--eval-seed", type=int, default=90000)
    ap.add_argument("--verify-all", action="store_true")
    args = ap.parse_args()

    if args.out_dir is None:
        args.out_dir = Path(tempfile.mkdtemp(prefix="halo-seed-"))
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {args.out_dir}")
    train_tasks = generate_split("train", args.train_per_family, base_seed=args.train_seed)
    eval_tasks = generate_split("eval", args.eval_per_family, base_seed=args.eval_seed)

    seen_eval: set[str] = set()
    unique_eval: list[SecTask] = []
    for t in eval_tasks:
        h = t.prompt_sha256()
        if h not in seen_eval:
            seen_eval.add(h)
            unique_eval.append(t)

    first = {}
    for task in train_tasks:
        first.setdefault(task.prompt_sha256(), task)
    train_tasks = list(first.values())
    train_hashes = {t.prompt_sha256() for t in train_tasks}
    overlap = train_hashes & seen_eval
    if overlap:
        raise RuntimeError(f"Contamination detected: {len(overlap)} overlapping train/eval prompts!")

    verified_hashes: set[str] = set()
    to_verify = (train_tasks + unique_eval) if args.verify_all else (train_tasks[:80] + unique_eval)
    for t in to_verify:
        h = t.prompt_sha256()
        if h in verified_hashes:
            continue
        verify_task_reference(t)
        verified_hashes.add(h)

    train_path = args.out_dir / "train.jsonl"
    eval_path = args.out_dir / "eval.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(task_to_sft_row(t)) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for t in unique_eval:
            f.write(json.dumps(task_to_eval_row(t)) + "\n")

    stats = {
        "train_rows": len(train_tasks),
        "train_unique_prompts": len(train_hashes),
        "eval_rows": len(unique_eval),
        "train_eval_overlap": 0,
        "verified_unique_tasks": len(verified_hashes),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
