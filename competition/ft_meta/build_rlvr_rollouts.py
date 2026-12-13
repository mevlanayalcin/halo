#!/usr/bin/env python3
"""Generate Stage-2 Halo Offline GRPO (DAPO) rollouts for CompilerForge-MuseGlimmer-30B.

Samples K candidate implementations per training task from the Stage-1 Halo SFT checkpoint,
verifies each candidate deterministically in a sandbox, guarantees 0% SHA-256 overlap with
held-out eval.jsonl, and emits non-zero-variance groups in Halo OfflineGRPOTrainer JSONL format.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import extract_code, run_sandbox
from generate_dataset import SYSTEM_PROMPT
from tasks import FAMILIES, prompt_sha256



def resolve_adapter_dir(path: str | Path) -> Path:
    """Resolve a PEFT adapter dir whether saved at root or inside Halo's latest checkpoint-<step> subdir."""
    p = Path(path)
    if (p / "adapter_config.json").is_file():
        return p
    ckpts = sorted(
        (d for d in p.glob("checkpoint-*") if d.is_dir() and (d / "adapter_config.json").is_file()),
        key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
    )
    if ckpts:
        return ckpts[-1]
    return p

def load_eval_hashes(eval_path: Path) -> set[str]:
    if not eval_path.exists():
        return set()
    hashes: set[str] = set()
    for line in eval_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        hashes.add(r.get("prompt_sha256") or prompt_sha256(r["prompt"]))
    return hashes


def build_disjoint_rlvr_tasks(eval_path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    eval_hashes = load_eval_hashes(eval_path)
    rng = random.Random(seed)
    per_fam = max(1, (limit + len(FAMILIES) - 1) // len(FAMILIES))
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fam in FAMILIES:
        idx = got = 0
        while got < per_fam and idx < per_fam * 20:
            t = fam(rng, "train", idx)
            idx += 1
            h = prompt_sha256(t.prompt)
            if h in eval_hashes or h in seen:
                continue
            seen.add(h)
            got += 1
            tasks.append(
                {
                    "task_id": f"rlvr_{t.task_id}",
                    "family": t.family,
                    "entry_point": t.entry_point,
                    "prompt_sha256": h,
                    "system_prompt": SYSTEM_PROMPT,
                    "prompt": t.prompt,
                    "reference_code": t.reference_code,
                    "test_code": t.test_code,
                }
            )
    assert not (seen & eval_hashes), "Contamination detected between RLVR tasks and eval.jsonl!"
    rng.shuffle(tasks)
    return tasks[:limit]


def load_tasks(path: Path | None, eval_path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    if path is not None and path.exists():
        eval_hashes = load_eval_hashes(eval_path)
        eval_families: set[str] = set()
        if eval_path.exists():
            for line in eval_path.read_text().splitlines():
                if line.strip():
                    fam = json.loads(line).get("family")
                    if fam:
                        eval_families.add(fam)
        rows = []
        seen: set[str] = set()
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("test_code") or not r.get("prompt"):
                continue
            h = r.get("prompt_sha256") or prompt_sha256(r["prompt"])
            if h in eval_hashes or h in seen or r.get("family") in eval_families:
                continue
            seen.add(h)
            rows.append(r)
        assert not (seen & eval_hashes), "Contamination detected between RLVR tasks and eval.jsonl!"
        if limit < len(rows):
            rows = random.Random(seed).sample(rows, limit)
        return rows
    return build_disjoint_rlvr_tasks(eval_path, limit=limit, seed=seed)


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
                {"role": "system", "content": task.get("system_prompt") or SYSTEM_PROMPT},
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
    ap.add_argument("--model", default="dummy")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--save-merged", default=None, help="Optional directory to save the merged Stage-1 model + tokenizer for Stage-2 offline_grpo.py")
    ap.add_argument("--tasks-data", default=None)
    ap.add_argument("--eval-data", default="competition/ft_meta/data/eval.jsonl")
    ap.add_argument("--out", default="competition/ft_meta/data/rlvr_rollouts.jsonl")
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
        tasks = build_disjoint_rlvr_tasks(eval_p, limit=8, seed=args.seed)
        grouped = [[f"```python\n{r['reference_code']}\n```", "```python\ndef broken(:\n```"] for r in tasks]
        out_rows, stats = build_offline_grpo_rows(tasks, grouped)
        assert stats["kept_groups"] == len(tasks) and stats["rollout_pass_rate"] == 50.0, stats
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "checkpoint-177"
            ck.mkdir()
            (ck / "adapter_config.json").write_text("{}")
            assert resolve_adapter_dir(td) == ck
        tr_p = eval_p.parent / "train.jsonl"
        if tr_p.exists():
            t200 = load_tasks(tr_p, eval_p, limit=200, seed=args.seed)
            assert len(t200) == 200 and len({r["prompt"] for r in t200}) == 200, len(t200)
            stats["train_pool_200_verified"] = len(t200)
        print("FT_META_RLVR_SELF_TEST_OK:", stats)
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
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    if args.adapter:
        adapter_path = resolve_adapter_dir(args.adapter)
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model = model.merge_and_unload()
    if args.save_merged:
        merged_dir = Path(args.save_merged)
        merged_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(merged_dir))
        tok.save_pretrained(str(merged_dir))
        print(f"MERGED_STAGE1_SAVED: {merged_dir}", flush=True)
    model.eval()

    tasks = load_tasks(Path(args.tasks_data) if args.tasks_data else None, eval_p, limit=args.limit, seed=args.seed)
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": t.get("system_prompt") or SYSTEM_PROMPT},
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
