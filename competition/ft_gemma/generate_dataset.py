"""Generate and 100% live-SQLite3-verify train & held-out eval datasets for SQLProof-Gemma4-E4B."""

from __future__ import annotations

import argparse
import tempfile
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import FAMILIES, SQLTask, execute_sqlite_query, prompt_sha256, rows_match


SYSTEM_PROMPT = (
    "You are an expert analytical SQL engineer specializing in SQLite3. "
    "Write exact, edge-case-safe SQLite3 queries handling NULLs, empty groups, ties, "
    "half-open intervals, window frames, and floating-point division without truncation. "
    "Return only the final SQL query inside a single ```sql``` code block."
)


def verify_task(task: SQLTask) -> list[dict]:
    """Execute reference_sql on all 3 adversarial fixtures and capture golden outputs."""
    fixture_outputs = []
    for f_idx, inserts in enumerate(task.fixtures):
        ok, cols, rows, err = execute_sqlite_query(task.schema_ddl, inserts, task.reference_sql)
        if not ok:
            raise RuntimeError(f"Task {task.task_id} fixture {f_idx} failed: {err}")
        schema_ok, _, reason = rows_match(cols, rows, task.expected_columns, rows)
        if not schema_ok:
            raise RuntimeError(f"Task {task.task_id} fixture {f_idx} schema mismatch: {reason}")
        if not rows:
            raise RuntimeError(f"Task {task.task_id} fixture {f_idx} returned empty result")
        fixture_outputs.append({
            "inserts": inserts,
            "expected_columns": cols,
            "expected_rows": [list(r) for r in rows],
        })
    return fixture_outputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, help="New directory (default: fresh temporary directory)")
    ap.add_argument("--train-per-family", type=int, default=300)
    ap.add_argument("--eval-per-family", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.out_dir is None:
        args.out_dir = Path(tempfile.mkdtemp(prefix="halo-seed-"))
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {args.out_dir}")
    rng_train = random.Random(args.seed)
    rng_eval = random.Random(args.seed + 99991)

    train_rows = []
    train_hashes: set[str] = set()
    train_fam_counts: Counter[str] = Counter()

    for fam_fn in FAMILIES:
        for i in range(args.train_per_family):
            task = fam_fn(rng_train, "train", i)
            verify_task(task)
            h = prompt_sha256(task.prompt)
            train_hashes.add(h)
            train_fam_counts[task.family] += 1
            train_rows.append({
                "task_id": task.task_id,
                "family": task.family,
                "prompt_sha256": h,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": task.prompt},
                    {"role": "assistant", "content": f"```sql\n{task.reference_sql}\n```"},
                ],
            })

    rng_train.shuffle(train_rows)
    first = {}
    for row in train_rows:
        first.setdefault(row["prompt_sha256"], row)
    train_rows = list(first.values())
    train_fam_counts = Counter(row["family"] for row in train_rows)

    eval_rows = []
    eval_hashes: set[str] = set()
    eval_fam_counts: Counter[str] = Counter()
    seen_eval_prompts: set[str] = set()

    for fam_fn in FAMILIES:
        idx = 0
        collected = 0
        while collected < args.eval_per_family and idx < args.eval_per_family * 20:
            task = fam_fn(rng_eval, "eval", idx)
            idx += 1
            h = prompt_sha256(task.prompt)
            if h in train_hashes or h in seen_eval_prompts:
                continue
            fixture_outputs = verify_task(task)
            seen_eval_prompts.add(h)
            eval_hashes.add(h)
            eval_fam_counts[task.family] += 1
            collected += 1
            eval_rows.append({
                "task_id": task.task_id,
                "family": task.family,
                "prompt_sha256": h,
                "schema_ddl": task.schema_ddl,
                "prompt": task.prompt,
                "system_prompt": SYSTEM_PROMPT,
                "reference_sql": task.reference_sql,
                "expected_columns": task.expected_columns,
                "fixtures": fixture_outputs,
            })

    overlap = train_hashes & eval_hashes
    assert len(overlap) == 0, f"Train/eval overlap detected: {len(overlap)}"

    train_path = args.out_dir / "train.jsonl"
    eval_path = args.out_dir / "eval.jsonl"
    with train_path.open("w") as f:
        for row in train_rows:
            f.write(json.dumps(row) + "\n")
    with eval_path.open("w") as f:
        for row in eval_rows:
            f.write(json.dumps(row) + "\n")

    stats = {
        "train_rows": len(train_rows),
        "train_unique_prompts": len(train_hashes),
        "eval_rows": len(eval_rows),
        "eval_unique_prompts": len(eval_hashes),
        "train_eval_sha256_overlap": len(overlap),
        "train_families": dict(train_fam_counts),
        "eval_families": dict(eval_fam_counts),
        "fixtures_per_eval_item": 3,
        "all_verified": True,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
