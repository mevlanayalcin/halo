#!/usr/bin/env python3
"""Generate Stage-2 Halo Offline GRPO (DAPO) rollouts for SystemsForge-Nemotron3-Nano-4B.

Samples K candidate implementations per training task from the Stage-1 Halo SFT checkpoint,
verifies each candidate deterministically (local subprocess or Halo Modal/Baseten sandbox),
and emits non-zero-variance groups in Halo OfflineGRPOTrainer JSONL format.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from evaluate import extract_code, run_sandbox

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert distributed-systems engineer. Return a complete, self-contained "
    "Python 3 implementation inside a single ```python code block matching the exact "
    "function/class signature and all edge-case invariants."
)


def load_tasks(path: Path, limit: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def score_completion(task: dict[str, Any], text: str) -> tuple[float, bool, bool]:
    code = extract_code(text)
    if not code:
        return 0.0, False, False
    syntax_ok, passed, _err = run_sandbox(code, task["test_code"])
    if passed:
        return 1.0, True, True
    return (0.15 if syntax_ok else 0.0), False, syntax_ok


def build_offline_grpo_rows(
    tasks: list[dict[str, Any]],
    grouped_completions: list[list[str]],
    *,
    keep_all: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    total_rollouts = 0
    total_passed = 0
    kept_groups = 0
    for task, comps in zip(tasks, grouped_completions, strict=True):
        rewards = []
        for c in comps:
            r, passed, _syn = score_completion(task, c)
            rewards.append(r)
            total_rollouts += 1
            total_passed += int(passed)
        if keep_all or len(set(rewards)) > 1:
            kept_groups += 1
            prompt = [
                {"role": "system", "content": task.get("system_prompt") or DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": task["prompt"]},
            ]
            out_rows.append(
                {
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "prompt": prompt,
                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                    "rewards": rewards,
                }
            )
    stats = {
        "tasks": len(tasks),
        "total_rollouts": total_rollouts,
        "rollout_pass_rate": round(100.0 * total_passed / max(1, total_rollouts), 2),
        "kept_groups": kept_groups,
    }
    return out_rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tasks-data", default="competition/ft_nemotron/data/train_tasks.jsonl")
    ap.add_argument("--out", default="competition/ft_nemotron/data/rlvr_rollouts.jsonl")
    ap.add_argument("--num-generations", type=int, default=6)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        eval_rows = load_tasks(Path("competition/ft_nemotron/data/eval.jsonl"), limit=4, seed=42)
        grouped = [[f"```python\n{r['reference_code']}\n```", "```python\ndef broken(:\n```"] for r in eval_rows]
        out_rows, stats = build_offline_grpo_rows(eval_rows, grouped)
        assert stats["kept_groups"] == 4 and stats["rollout_pass_rate"] == 50.0, stats
        print("FT_NEMOTRON_RLVR_SELF_TEST_OK:", stats)
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()

    tasks = load_tasks(Path(args.tasks_data), limit=args.limit, seed=args.seed)
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": t.get("system_prompt") or DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": t["prompt"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in tasks
    ]

    grouped: list[list[str]] = [[] for _ in tasks]
    for g in range(args.num_generations):
        torch.manual_seed(args.seed + g * 997)
        for i in range(0, len(prompts), args.batch_size):
            batch_p = prompts[i : i + args.batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True).to(model.device)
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
        print(f"[rollout gen {g+1}/{args.num_generations}] done", flush=True)

    out_rows, stats = build_offline_grpo_rows(tasks, grouped)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print("RLVR_ROLLOUTS_WRITTEN:", out_p, stats)


if __name__ == "__main__":
    main()
