"""Generate and 100% live-sandbox-verify train & eval datasets for SystemsForge-Nemotron3-Nano-4B."""

from __future__ import annotations

import argparse
import tempfile
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import FAMILIES, SystemsTask, prompt_sha256

SYSTEM_PROMPT = (
    "You are an expert distributed-systems and algorithms engineer. "
    "Write clean, exact, edge-case-safe pure Python implementations that strictly satisfy every boundary condition, "
    "tie-breaking rule, and failure mode. Return only the Python implementation inside a single ```python``` code block."
)


def verify_code(code: str, test_code: str, timeout_s: float = 8.0) -> tuple[bool, str]:
    script = f"{code}\n\n{test_code}\nprint('PASS')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        tmp = Path(f.name)
    try:
        proc = subprocess.run([sys.executable, str(tmp)], capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode == 0 and "PASS" in proc.stdout:
            return True, ""
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:200] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, f"Timeout({timeout_s}s)"
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, help="New directory (default: fresh temporary directory)")
    ap.add_argument("--train-per-family", type=int, default=250)
    ap.add_argument("--eval-per-family", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.out_dir is None:
        args.out_dir = Path(tempfile.mkdtemp(prefix="halo-seed-"))
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {args.out_dir}")
    rng_train = random.Random(args.seed)
    rng_eval = random.Random(args.seed + 77773)

    verified_cache: set[str] = set()
    train_rows = []
    train_hashes: set[str] = set()
    train_fams: Counter[str] = Counter()

    for fam_fn in FAMILIES:
        for i in range(args.train_per_family):
            t: SystemsTask = fam_fn(rng_train, "train", i)
            h = prompt_sha256(t.prompt)
            if h not in verified_cache:
                ok, err = verify_code(t.reference_code, t.test_code)
                if not ok:
                    raise RuntimeError(f"Train task {t.task_id} failed self-test: {err}")
                verified_cache.add(h)
            train_hashes.add(h)
            train_fams[t.family] += 1
            train_rows.append({
                "task_id": t.task_id,
                "family": t.family,
                "entry_point": t.entry_point,
                "prompt_sha256": h,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": t.prompt},
                    {"role": "assistant", "content": f"```python\n{t.reference_code}\n```"},
                ],
            })

    rng_train.shuffle(train_rows)

    eval_rows = []
    eval_hashes: set[str] = set()
    eval_fams: Counter[str] = Counter()
    for fam_fn in FAMILIES:
        idx = 0
        got = 0
        while got < args.eval_per_family and idx < args.eval_per_family * 25:
            t = fam_fn(rng_eval, "eval", idx)
            idx += 1
            h = prompt_sha256(t.prompt)
            if h in train_hashes or h in eval_hashes:
                continue
            ok, err = verify_code(t.reference_code, t.test_code)
            if not ok:
                raise RuntimeError(f"Eval task {t.task_id} failed self-test: {err}")
            eval_hashes.add(h)
            eval_fams[t.family] += 1
            got += 1
            eval_rows.append({
                "task_id": t.task_id,
                "family": t.family,
                "entry_point": t.entry_point,
                "prompt_sha256": h,
                "system_prompt": SYSTEM_PROMPT,
                "prompt": t.prompt,
                "reference_code": t.reference_code,
                "test_code": t.test_code,
            })

    overlap = train_hashes & eval_hashes
    assert len(overlap) == 0, f"Overlap: {len(overlap)}"

    with (args.out_dir / "train.jsonl").open("w") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with (args.out_dir / "eval.jsonl").open("w") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")

    stats = {
        "train_rows": len(train_rows),
        "train_unique_prompts": len(train_hashes),
        "eval_rows": len(eval_rows),
        "eval_unique_prompts": len(eval_hashes),
        "train_eval_sha256_overlap": len(overlap),
        "train_families": dict(train_fams),
        "eval_families": dict(eval_fams),
        "all_verified": True,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
