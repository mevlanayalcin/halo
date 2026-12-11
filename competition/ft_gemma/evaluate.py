"""Deterministic 3-seed SQLite3 execution evaluator for SQLProof-Gemma4-E4B.

Evaluates a base or post-trained Gemma 4 model on held-out unseen SQL schemas across
3 adversarial hidden fixture databases per task. Zero external APIs, zero LLM judges.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import execute_sqlite_query, rows_match

_SQL_BLOCK_RE = re.compile(r"```(?:sql|sqlite|sqlite3)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    # Strip Gemma 4 thought channels if present before extracting SQL block
    if "<channel|>" in text:
        text = text.split("<channel|>")[-1]
    blocks = _SQL_BLOCK_RE.findall(text)
    if blocks:
        sql = blocks[-1].strip()
    else:
        sql = text.strip()
    # Keep first statement if multiple trailing notes leaked
    return sql


def score_sql_on_task(sql: str, row: dict[str, Any]) -> dict[str, Any]:
    """Execute candidate SQL on all 3 hidden adversarial fixtures.

    Returns pass (all 3 exact), syntax_ok, schema_ok, fixtures_passed (0..3), reward (0..1).
    """
    if not sql:
        return {"passed": False, "syntax_ok": False, "schema_ok": False, "fixtures_passed": 0, "reward": 0.0, "error": "empty"}

    schema_ddl = row["schema_ddl"]
    fixtures = row["fixtures"]
    syntax_hits = 0
    schema_hits = 0
    exact_hits = 0
    first_err = ""

    for fx in fixtures:
        ok, cols, got_rows, err = execute_sqlite_query(schema_ddl, fx["inserts"], sql)
        if not ok:
            if not first_err:
                first_err = err
            continue
        syntax_hits += 1
        ref_cols = fx["expected_columns"]
        ref_rows = [tuple(r) for r in fx["expected_rows"]]
        s_ok, r_ok, reason = rows_match(cols, got_rows, ref_cols, ref_rows)
        if s_ok:
            schema_hits += 1
        if r_ok:
            exact_hits += 1
        elif not first_err:
            first_err = reason

    n_fx = len(fixtures)
    all_passed = exact_hits == n_fx and n_fx > 0
    # Dense RLVR reward in [0, 1]
    reward = (
        0.15 * (syntax_hits / max(1, n_fx))
        + 0.15 * (schema_hits / max(1, n_fx))
        + 0.70 * (exact_hits / max(1, n_fx))
    )
    return {
        "passed": all_passed,
        "syntax_ok": syntax_hits == n_fx,
        "schema_ok": schema_hits == n_fx,
        "fixtures_passed": exact_hits,
        "reward": round(reward, 4),
        "error": "" if all_passed else first_err,
    }



def _resolve_peft_adapter(adapter_path: str) -> str:
    p = Path(adapter_path)
    if (p / "adapter_config.json").is_file():
        return str(p)
    cands = sorted(p.glob("checkpoint-*/adapter_config.json"), key=lambda x: int(x.parent.name.split("-")[-1]) if x.parent.name.split("-")[-1].isdigit() else 0)
    if cands:
        return str(cands[-1].parent)
    return adapter_path


def load_model_and_tokenizer(model_id: str, adapter_path: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, _resolve_peft_adapter(adapter_path))
        model = model.merge_and_unload()
    model.eval()
    return model, tok


def render_prompts(tok, rows: list[dict[str, Any]]) -> list[str]:
    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": r["system_prompt"]},
            {"role": "user", "content": r["prompt"]},
        ]
        try:
            text = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        prompts.append(text)
    return prompts


def generate_completions(
    model,
    tok,
    rows: list[dict[str, Any]],
    *,
    seed: int,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[str]:
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompts = render_prompts(tok, rows)
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=top_p if temperature > 0.0 else None,
                pad_token_id=tok.pad_token_id,
            )
        for seq in gen:
            outputs.append(tok.decode(seq[prompt_len:], skip_special_tokens=True))
    return outputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--eval-data", type=Path, default=Path(__file__).resolve().parent / "data" / "eval.jsonl")
    ap.add_argument("--seeds", default="42,1337,2026")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.eval_data.read_text().splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, args.adapter)
    load_s = time.perf_counter() - t0

    per_seed = []
    for seed in seeds:
        ts = time.perf_counter()
        completions = generate_completions(
            model,
            tok,
            rows,
            seed=seed,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        fam_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
        passed = syntax_ok = schema_ok = 0
        rewards = []
        samples = []
        for row, comp in zip(rows, completions):
            sql = extract_sql(comp)
            sc = score_sql_on_task(sql, row)
            fam = row["family"]
            fam_stats[fam]["total"] += 1
            if sc["passed"]:
                passed += 1
                fam_stats[fam]["passed"] += 1
            if sc["syntax_ok"]:
                syntax_ok += 1
            if sc["schema_ok"]:
                schema_ok += 1
            rewards.append(sc["reward"])
            if len(samples) < 12 and not sc["passed"]:
                samples.append({"task_id": row["task_id"], "family": fam, "error": sc["error"], "sql_head": sql[:220]})

        n = len(rows)
        rec = {
            "seed": seed,
            "pass_rate": round(100.0 * passed / n, 2),
            "passed": passed,
            "total": n,
            "syntax_rate": round(100.0 * syntax_ok / n, 2),
            "schema_rate": round(100.0 * schema_ok / n, 2),
            "mean_reward": round(statistics.mean(rewards), 4),
            "elapsed_s": round(time.perf_counter() - ts, 1),
            "per_family": {
                k: round(100.0 * v["passed"] / max(1, v["total"]), 2) for k, v in sorted(fam_stats.items())
            },
            "sample_failures": samples,
        }
        per_seed.append(rec)
        print(
            f"[seed={seed}] pass={rec['pass_rate']:.2f}% ({passed}/{n}) | "
            f"syntax={rec['syntax_rate']:.2f}% | schema={rec['schema_rate']:.2f}% | "
            f"reward={rec['mean_reward']:.4f} | {rec['elapsed_s']}s",
            flush=True,
        )

    rates = [r["pass_rate"] for r in per_seed]
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "eval_items": len(rows),
        "seeds": seeds,
        "mean_pass_rate": round(statistics.mean(rates), 2),
        "std_pass_rate": round(statistics.pstdev(rates), 2) if len(rates) > 1 else 0.0,
        "mean_reward": round(statistics.mean([r["mean_reward"] for r in per_seed]), 4),
        "load_s": round(load_s, 1),
        "per_seed": per_seed,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"SUMMARY: mean_pass={summary['mean_pass_rate']:.2f}% +- {summary['std_pass_rate']:.2f}% -> {args.out}")


if __name__ == "__main__":
    main()
