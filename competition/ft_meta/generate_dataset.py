"""Generate & 100% live-verify CompilerForge-MuseGlimmer-30B train/eval datasets."""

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
from tasks import FAMILIES, prompt_sha256

SYSTEM_PROMPT = (
    "You are an expert formal-methods and algorithms engineer. "
    "Write exact, edge-case-safe pure Python implementations of iterative solvers, graph algorithms, "
    "and fixed-point engines. Return only the Python code inside a single ```python``` code block."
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
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return False, lines[-1][:200] if lines else f"rc={proc.returncode}"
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
    rng_tr = random.Random(args.seed)
    rng_ev = random.Random(args.seed + 88883)

    verified_cache: set[str] = set()
    train_rows, eval_rows = [], []
    tr_h, ev_h = set(), set()
    tr_f, ev_f = Counter(), Counter()

    for fam in FAMILIES:
        for i in range(args.train_per_family):
            t = fam(rng_tr, "train", i)
            h = prompt_sha256(t.prompt)
            if h not in verified_cache:
                ok, err = verify_code(t.reference_code, t.test_code)
                if not ok:
                    raise RuntimeError(f"Train {t.task_id} failed: {err}")
                verified_cache.add(h)
            tr_h.add(h)
            tr_f[t.family] += 1
            train_rows.append({
                "task_id": t.task_id, "family": t.family, "entry_point": t.entry_point, "prompt_sha256": h,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": t.prompt},
                    {"role": "assistant", "content": f"```python\n{t.reference_code}\n```"},
                ],
            })
    rng_tr.shuffle(train_rows)

    for fam in FAMILIES:
        idx = got = 0
        while got < args.eval_per_family and idx < args.eval_per_family * 25:
            t = fam(rng_ev, "eval", idx); idx += 1
            h = prompt_sha256(t.prompt)
            if h in tr_h or h in ev_h:
                continue
            ok, err = verify_code(t.reference_code, t.test_code)
            if not ok:
                raise RuntimeError(f"Eval {t.task_id} failed: {err}")
            ev_h.add(h); ev_f[t.family] += 1; got += 1
            eval_rows.append({
                "task_id": t.task_id, "family": t.family, "entry_point": t.entry_point, "prompt_sha256": h,
                "system_prompt": SYSTEM_PROMPT, "prompt": t.prompt, "reference_code": t.reference_code, "test_code": t.test_code,
            })

    assert len(tr_h & ev_h) == 0
    with (args.out_dir / "train.jsonl").open("w") as f:
        for r in train_rows: f.write(json.dumps(r) + "\n")
    with (args.out_dir / "eval.jsonl").open("w") as f:
        for r in eval_rows: f.write(json.dumps(r) + "\n")
    stats = {
        "train_rows": len(train_rows), "train_unique_prompts": len(tr_h),
        "eval_rows": len(eval_rows), "eval_unique_prompts": len(ev_h),
        "train_eval_sha256_overlap": 0,
        "train_families": dict(tr_f), "eval_families": dict(ev_f), "all_verified": True,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
