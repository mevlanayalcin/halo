#!/usr/bin/env python3
"""Generate Stage-2 Halo Offline GRPO (DAPO) rollouts for KernelForge-Qwen3-4B."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from evaluate import extract_python_code, run_sandbox_test
from tasks import SYSTEM_PROMPT


def load_tasks(path: Path, limit: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def build_offline_grpo_rows(
    tasks: list[dict[str, Any]],
    grouped_completions: list[list[str]],
    *,
    keep_all: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    total_rollouts = 0
    total_passed = 0
    for task, comps in zip(tasks, grouped_completions, strict=True):
        rewards = []
        for c in comps:
            code = extract_python_code(c)
            if not code:
                r, passed = 0.0, False
            else:
                syntax_ok, passed, _err = run_sandbox_test(code, task["entry_point"], task["test_code"])
                r = 1.0 if passed else (0.15 if syntax_ok else 0.0)
            rewards.append(r)
            total_rollouts += 1
            total_passed += int(passed)
        if keep_all or len(set(rewards)) > 1:
            out_rows.append(
                {
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": task["prompt"]},
                    ],
                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                    "rewards": rewards,
                }
            )
    stats = {
        "tasks": len(tasks),
        "total_rollouts": total_rollouts,
        "rollout_pass_rate": round(100.0 * total_passed / max(1, total_rollouts), 2),
        "kept_groups": len(out_rows),
    }
    return out_rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tasks-data", default="competition/ft_hf/data/train_tasks.jsonl")
    ap.add_argument("--out", default="competition/ft_hf/data/rlvr_rollouts.jsonl")
    ap.add_argument("--num-generations", type=int, default=6)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        import tasks as task_mod
        gen_fn = getattr(task_mod, "build_all_tasks", None) or getattr(task_mod, "generate_tasks", None)
        sample = gen_fn(seed=42)[:4] if gen_fn else []
        rows = [
            {
                "task_id": t.task_id if hasattr(t, "task_id") else t["task_id"],
                "family": t.family if hasattr(t, "family") else t["family"],
                "prompt": t.prompt if hasattr(t, "prompt") else t["prompt"],
                "entry_point": t.entry_point if hasattr(t, "entry_point") else t["entry_point"],
                "test_code": t.test_code if hasattr(t, "test_code") else t["test_code"],
                "ref": t.reference_code if hasattr(t, "reference_code") else t.get("reference_code", ""),
            }
            for t in sample
        ]
        if not rows:
            # fallback: verify schema on eval rows with synthetic failing vs syntax-valid code
            eval_rows = load_tasks(Path("competition/ft_hf/data/eval.jsonl"), limit=4, seed=42)
            grouped = [["```python\ndef noop(): pass\n```", "```python\ndef broken(:\n```"] for _ in eval_rows]
            out_rows, stats = build_offline_grpo_rows(eval_rows, grouped)
            assert stats["kept_groups"] == 4, stats
            print("FT_HF_RLVR_SELF_TEST_OK:", stats)
            return
        grouped = [[f"```python\n{r['ref']}\n```", "```python\ndef broken(:\n```"] for r in rows]
        out_rows, stats = build_offline_grpo_rows(rows, grouped)
        assert stats["kept_groups"] == len(rows) and stats["rollout_pass_rate"] == 50.0, stats
        print("FT_HF_RLVR_SELF_TEST_OK:", stats)
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()

    tasks = load_tasks(Path(args.tasks_data), limit=args.limit, seed=args.seed)
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in tasks
    ]
    grouped: list[list[str]] = [[] for _ in tasks]
    for g in range(args.num_generations):
        torch.manual_seed(args.seed + g * 997)
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
            for j, seq in enumerate(out):
                grouped[i + j].append(tok.decode(seq[in_len:], skip_special_tokens=True))
    out_rows, stats = build_offline_grpo_rows(tasks, grouped)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print("RLVR_ROLLOUTS_WRITTEN:", out_p, stats)


if __name__ == "__main__":
    main()
