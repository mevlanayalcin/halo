"""Deterministic 3-seed PyTorch execution evaluator for ft-mistral (PatchGuard-Ministral3-8B)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def run_sandbox_test(code: str, entry_point: str, test_code: str, timeout_s: float = 10.0) -> tuple[bool, bool, str]:
    if not code:
        return False, False, "empty_code"
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError as e:
        return False, False, f"SyntaxError: {e.msg} (line {e.lineno})"

    script = (
        "import os\n"
        "os.environ['OMP_NUM_THREADS'] = '1'\n"
        "os.environ['MKL_NUM_THREADS'] = '1'\n"
        f"{code}\n\n"
        f"assert '{entry_point}' in globals(), 'Missing entry_point {entry_point}'\n"
        f"{test_code}\n"
        "print('__KERNELFORGE_PASS__')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and "__KERNELFORGE_PASS__" in proc.stdout:
            return True, True, ""
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return True, False, (err[-1][:200] if err else f"exit={proc.returncode}")
    except subprocess.TimeoutExpired:
        return True, False, f"Timeout({timeout_s}s)"
    finally:
        tmp_path.unlink(missing_ok=True)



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
    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": r["system_prompt"]},
            {"role": "user", "content": r["prompt"]},
        ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    outputs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        enc = tok(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kw = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if temperature > 0.0:
            gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kw.update(do_sample=False)
        with torch.inference_mode():
            gen = model.generate(**enc, **gen_kw)
        for j in range(gen.shape[0]):
            text = tok.decode(gen[j, in_len:], skip_special_tokens=True)
            outputs.append(text)
    return outputs


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--eval-data", type=Path, required=True)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.eval_data.read_text().splitlines() if line.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, args.adapter)

    seed_reports = []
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
        codes = [extract_python_code(c) for c in completions]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(run_sandbox_test, code, r["entry_point"], r["test_code"], args.timeout)
                for code, r in zip(codes, rows)
            ]
            verdicts = [f.result() for f in futs]

        fam_pass: dict[str, list[int]] = defaultdict(list)
        n_comp = 0
        n_pass = 0
        details = []
        for r, (comp_ok, pass_ok, err) in zip(rows, verdicts):
            n_comp += int(comp_ok)
            n_pass += int(pass_ok)
            fam_pass[r["family"]].append(int(pass_ok))
            details.append({"task_id": r["task_id"], "family": r["family"], "compiled": comp_ok, "passed": pass_ok, "error": err})

        pass_rate = 100.0 * n_pass / len(rows)
        comp_rate = 100.0 * n_comp / len(rows)
        fam_scores = {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(fam_pass.items())}
        seed_rep = {
            "seed": seed,
            "n_tasks": len(rows),
            "compiled": n_comp,
            "passed": n_pass,
            "compile_rate_pct": round(comp_rate, 2),
            "pass_rate_pct": round(pass_rate, 2),
            "by_family_pct": fam_scores,
            "elapsed_s": round(time.perf_counter() - ts, 1),
            "failures_sample": [d for d in details if not d["passed"]][:10],
        }
        seed_reports.append(seed_rep)
        print(f"[seed={seed}] pass={n_pass}/{len(rows)} ({pass_rate:.2f}%) compile={comp_rate:.2f}% ({seed_rep['elapsed_s']}s) by_family={fam_scores}", flush=True)

    rates = [s["pass_rate_pct"] for s in seed_reports]
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "eval_data": str(args.eval_data),
        "n_tasks": len(rows),
        "seeds": seeds,
        "mean_pass_rate_pct": round(statistics.mean(rates), 2),
        "std_pass_rate_pct": round(statistics.stdev(rates), 2) if len(rates) > 1 else 0.0,
        "per_seed": seed_reports,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"=== FINAL 3-SEED PASS RATE: {summary['mean_pass_rate_pct']:.2f}% +/- {summary['std_pass_rate_pct']:.2f}% ===", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
