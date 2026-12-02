#!/usr/bin/env python3
"""Generate Stage-2 Halo Offline GRPO (DAPO) rollouts for PatchGuard-Ministral3-8B."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import extract_python_code, run_sandbox_test
from tasks import SYSTEM_PROMPT, generate_split


def load_eval_hashes(eval_path: Path) -> set[str]:
    if not eval_path.exists():
        return set()
    return {json.loads(l)["prompt_sha256"] for l in eval_path.read_text().splitlines() if l.strip()}


def build_disjoint_rlvr_tasks(eval_path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    eval_hashes = load_eval_hashes(eval_path)
    per_fam = max(4, (limit + 7) // 8 + 4)
    raw = generate_split("train", per_fam, base_seed=seed)
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for t in raw:
        h = t.prompt_sha256()
        if h in eval_hashes or h in seen:
            continue
        seen.add(h)
        tasks.append(
            {
                "task_id": f"rlvr_{t.task_id}",
                "family": t.family,
                "entry_point": t.entry_point,
                "prompt_sha256": h,
                "prompt": t.prompt,
                "reference_solution": t.reference_solution,
                "test_code": t.test_code,
            }
        )
    assert not (seen & eval_hashes), "Contamination detected between RLVR tasks and eval.jsonl!"
    random.Random(seed).shuffle(tasks)
    return tasks[:limit]


def load_tasks(path: Path | None, eval_path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    if path is not None and path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if limit < len(rows):
            rows = random.Random(seed).sample(rows, limit)
        return rows
    return build_disjoint_rlvr_tasks(eval_path, limit=limit, seed=seed)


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
    ap.add_argument("--model", default="dummy")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tasks-data", default=None)
    ap.add_argument("--eval-data", default="competition/ft_mistral/data/eval.jsonl")
    ap.add_argument("--out", default="competition/ft_mistral/data/rlvr_rollouts.jsonl")
    ap.add_argument("--num-generations", type=int, default=6)
    ap.add_argument("--limit", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=55555)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    eval_p = Path(args.eval_data)
    if args.self_test:
        tasks = build_disjoint_rlvr_tasks(eval_p, limit=6, seed=args.seed)
        grouped = [[f"```python\n{r['reference_solution']}\n```", "```python\ndef broken(:\n```"] for r in tasks]
        out_rows, stats = build_offline_grpo_rows(tasks, grouped)
        assert stats["kept_groups"] == len(tasks) and stats["rollout_pass_rate"] == 50.0, stats
        print("FT_MISTRAL_RLVR_SELF_TEST_OK:", stats)
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()

    tasks = load_tasks(Path(args.tasks_data) if args.tasks_data else None, eval_p, limit=args.limit, seed=args.seed)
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
