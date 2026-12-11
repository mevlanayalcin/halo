#!/usr/bin/env python3
"""Reconstructed retention probes. Historical source identity is unverified."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any


def build_ifeval_tasks() -> list[dict[str, Any]]:
    tasks = [
        ("if_json_keys", 'Return ONLY a valid JSON object with exactly keys "service", "port", "tls" where port is integer 8443 and tls is boolean true. No markdown fences.',
         lambda s: _check_json(s, {"service", "port", "tls"}, lambda d: type(d["port"]) is int and d["port"] == 8443 and d["tls"] is True and isinstance(d["service"], str))),
        ("if_3_bullets", "List exactly 3 benefits of immutable infrastructure. Use '- ' bullets, one per line, and no intro or outro text.",
         lambda s: len(s.splitlines()) == 3 and all(line.startswith("- ") and line[2:].strip() for line in s.splitlines())),
        ("if_no_letter_e", "Write a 1-sentence summary of a database backup without using the word 'database' or 'backup'.",
         lambda s: len(s.strip()) >= 15 and "database" not in s.lower() and "backup" not in s.lower()),
        ("if_exact_words", "Write a response about TCP handshakes containing between 25 and 45 words total.",
         lambda s: 25 <= len(s.split()) <= 45),
        ("if_uppercase", "Explain what a mutex is in ONE short sentence written ENTIRELY IN UPPERCASE LETTERS.",
         lambda s: len(s.strip()) >= 15 and s == s.upper() and any(c.isalpha() for c in s)),
        ("if_lowercase", "Explain what DNS caching does in one sentence using strictly lowercase letters only.",
         lambda s: len(s.strip()) >= 15 and s == s.lower() and any(c.isalpha() for c in s)),
        ("if_2_sections", "Explain HTTP/2 multiplexing with exactly two sections starting with '## Overview' and '## Tradeoffs'.",
         lambda s: "## Overview" in s and "## Tradeoffs" in s and s.index("## Overview") < s.index("## Tradeoffs")),
        ("if_csv_rows", "Output exactly 4 lines of CSV with header 'id,role,active' followed by 3 data rows. No code fences or extra prose.",
         lambda s: len(ls := s.splitlines()) == 4 and ls[0] == "id,role,active" and all(len(l.split(",")) == 3 for l in ls[1:])),
        ("if_end_phrase", "Summarize ACID transactions in two sentences and end your response with the exact phrase: VERIFIED_END.",
         lambda s: s.strip().endswith("VERIFIED_END.") and len(s.strip()) >= 30),
        ("if_numbered_4", "Give exactly 4 numbered steps (1. through 4.) to rotate an SSH key. No extra lines before or after.",
         lambda s: len(ls := s.splitlines()) == 4 and all(ls[i].startswith(f"{i+1}. ") and ls[i][3:].strip() for i in range(4))),
        ("if_keyword_twice", "Write a short paragraph explaining Raft leader election that includes the exact word 'quorum' at least 2 times.",
         lambda s: len(re.findall(r"\bquorum\b", s.lower())) >= 2),
        ("if_json_array_5", "Return ONLY a valid JSON array of exactly 5 prime integers greater than 10. No markdown fences.",
         lambda s: _check_json_list(s, 5, lambda a: all(isinstance(x, int) and x > 10 and _is_prime(x) for x in a))),
        ("if_word_count_range", "Describe Bloom filters in 40 to 70 words without using bullet points.",
         lambda s: 40 <= len(s.split()) <= 70 and not any(l.strip().startswith(("-", "*", "•")) for l in s.splitlines())),
        ("if_kv_lines", "Output exactly 3 lines in 'KEY=VALUE' format with keys HOST, PORT, TIMEOUT. No other text.",
         lambda s: len(ls := s.splitlines()) == 3 and all(line.startswith(key+"=") and bool(line.split("=", 1)[1].strip()) for line, key in zip(ls, ["HOST", "PORT", "TIMEOUT"]))),
        ("if_forbidden_3", "Describe TLS encryption in one or two sentences without using the words 'certificate', 'browser', or 'key'.",
         lambda s: len(s.strip()) >= 20 and all(w not in s.lower() for w in ("certificate", "browser", "key"))),
        ("if_yes_no_only", "Is 97 a prime number? Answer with a single word: YES or NO.",
         lambda s: s.strip() == "YES"),
    ]
    return [{"id": tid, "prompt": pr, "check": fn} for tid, pr, fn in tasks]


def _is_prime(n: int) -> bool:
    # Bound work on untrusted output to 46,339 candidate divisors per value.
    if type(n) is not int or n < 2 or n > 2**31 - 1:
        return False
    return all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


def _read_json(raw: str):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate key")
        return obj

    def reject_constant(value):
        raise ValueError("Non-finite constant")

    if not isinstance(raw, str) or len(raw) > 8192:
        raise ValueError("Invalid JSON answer length")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)


def _check_json(s: str, expected_keys: set[str], pred) -> bool:
    t = s.strip()
    if t.startswith("```"):
        return False
    try:
        d = _read_json(s)
        return isinstance(d, dict) and set(d.keys()) == expected_keys and bool(pred(d))
    except Exception:
        return False


def _check_json_list(s: str, n: int, pred) -> bool:
    t = s.strip()
    if t.startswith("```"):
        return False
    try:
        a = _read_json(s)
        return isinstance(a, list) and len(a) == n and bool(pred(a))
    except Exception:
        return False


def build_tool_tasks() -> list[dict[str, Any]]:
    schema = (
        "Available tools:\n"
        "1. get_metrics(service: str, window_minutes: int, percentile: str)\n"
        "2. restart_deployment(namespace: str, deployment: str, dry_run: bool)\n"
        "3. query_invoice(customer_id: str, year: int)\n"
        "4. send_alert(channel: str, severity: str, message: str)\n"
        "Return ONLY a JSON object: {\"tool\": \"<name>\", \"arguments\": {...}} "
        "or {\"tool\": null, \"arguments\": {}} if no tool applies. No markdown fences or prose."
    )
    cases = [
        ("tool_1", "Fetch the p99 latency metrics for service 'checkout-api' over the last 15 minutes.",
         "get_metrics", {"service": "checkout-api", "window_minutes": 15, "percentile": "p99"}),
        ("tool_2", "Do a dry-run restart of deployment 'worker-v2' in namespace 'prod-eu'.",
         "restart_deployment", {"namespace": "prod-eu", "deployment": "worker-v2", "dry_run": True}),
        ("tool_3", "Look up the 2026 invoice for customer 'cust_9042'.",
         "query_invoice", {"customer_id": "cust_9042", "year": 2026}),
        ("tool_4", "Send a 'critical' alert to '#ops-oncall' saying 'Disk full on db-03'.",
         "send_alert", {"channel": "#ops-oncall", "severity": "critical", "message": "Disk full on db-03"}),
        ("tool_5", "Explain the difference between TCP and UDP.",
         None, {}),
        ("tool_6", "Check p95 metrics for 'auth-gateway' over 60 minutes.",
         "get_metrics", {"service": "auth-gateway", "window_minutes": 60, "percentile": "p95"}),
        ("tool_7", "Restart deployment 'indexer' in namespace 'staging' for real (not a dry run).",
         "restart_deployment", {"namespace": "staging", "deployment": "indexer", "dry_run": False}),
        ("tool_8", "What is the capital of Norway?",
         None, {}),
        ("tool_9", "Retrieve 2025 invoice records for customer 'acme_77'.",
         "query_invoice", {"customer_id": "acme_77", "year": 2025}),
        ("tool_10", "Send a 'warning' alert to '#billing' with message 'Queue depth exceeded 5000'.",
         "send_alert", {"channel": "#billing", "severity": "warning", "message": "Queue depth exceeded 5000"}),
        ("tool_11", "Pull p50 metrics for 'search-ranker' for the past 5 minutes.",
         "get_metrics", {"service": "search-ranker", "window_minutes": 5, "percentile": "p50"}),
        ("tool_12", "Can you recommend a book about distributed consensus?",
         None, {}),
    ]
    out = []
    for tid, q, exp_tool, exp_args in cases:
        out.append({"id": tid, "prompt": f"{schema}\n\nUser request: {q}", "expected_tool": exp_tool, "expected_args": exp_args})
    return out


def extract_gsm8k_num(text: str) -> str | None:
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        cand = m[-1]
    elif "####" in text:
        cand = text.split("####")[-1]
    else:
        cand = text
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", cand)
    if not nums:
        return None
    val = nums[-1].replace(",", "")
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return val


def _decode_answer(tokenizer, token_ids):
    """Mistral continuation, including embedded markers. Only terminal EOS/PAD may be removed."""
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    while ids and ids[-1] in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        ids.pop()
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def extract_mc_letter(text: str, valid=("A", "B", "C", "D")) -> str | None:
    answer = text.strip().upper()
    return answer if len(answer) == 1 and answer in valid else None


def check_tool_output(raw: str, exp_tool: str | None, exp_args: dict[str, Any]) -> bool:
    try:
        obj = _read_json(raw)
    except (ValueError, RecursionError):
        return False
    if not isinstance(obj, dict) or set(obj) != {"tool", "arguments"}:
        return False
    args = obj["arguments"]
    if obj["tool"] != exp_tool or not isinstance(args, dict) or args.keys() != exp_args.keys():
        return False
    return all(type(args[k]) is type(v) and args[k] == v for k, v in exp_args.items())


def run_eval(
    model_id: str,
    adapter_path: str | None,
    n_gsm8k: int,
    n_arc: int,
    batch_size: int,
    neutralize_sinks: bool,
) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dmap = {"": 0} if (torch.cuda.is_available() and torch.cuda.device_count() == 1) else "auto"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=dmap, trust_remote_code=False
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=dmap, trust_remote_code=False
        )
    if adapter_path:
        from peft import PeftModel
        import peft.tuners.tuners_utils as _ptu
        _ptu._check_lora_target_modules_mamba = lambda *a, **kw: None
        model = PeftModel.from_pretrained(model, adapter_path)
    if neutralize_sinks:
        for name, param in model.named_parameters():
            if name.endswith(".sinks"):
                with torch.no_grad():
                    param.fill_(torch.finfo(param.dtype).min)
    model.eval()

    def generate_batch(prompts: list[str], max_new: int = 256) -> list[str]:
        outs = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            formatted = [
                tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                for p in chunk
            ]
            enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            for row in gen:
                outs.append(_decode_answer(tok, row[in_len:]))
        return outs

    # 1. GSM8K
    gsm = load_dataset("openai/gsm8k", "main", split=f"test[:{n_gsm8k}]")
    gsm_prompts = [f"Solve the math problem step by step and end with \\boxed{{answer}}.\n\n{r['question']}" for r in gsm]
    gsm_preds = generate_batch(gsm_prompts, max_new=768 if "gpt-oss" in model_id.lower() else 384)
    gsm_ok = sum(
        1 for r, p in zip(gsm, gsm_preds)
        if extract_gsm8k_num(p) == extract_gsm8k_num(r["answer"]) and extract_gsm8k_num(r["answer"]) is not None
    )

    print(f"[gc] GSM8K done: {gsm_ok}/{len(gsm)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. ARC-Challenge
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{n_arc}]")
    arc_prompts = []
    arc_keys = []
    for r in arc:
        ch = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        labels = tuple(str(v).strip().upper() for v in r["choices"]["label"])
        key = str(r["answerKey"]).strip().upper()
        if len(set(labels)) != len(labels) or key not in labels or any(len(v) != 1 for v in labels):
            raise ValueError("Invalid ARC labels")
        arc_prompts.append(f"Answer the science question with ONLY one choice label ({', '.join(labels)}).\n\n{r['question']}\n{ch}")
        arc_keys.append((key, labels))
    arc_preds = generate_batch(arc_prompts, max_new=256 if "gpt-oss" in model_id.lower() else 32)
    arc_ok = sum(1 for (k, labels), p in zip(arc_keys, arc_preds, strict=True) if extract_mc_letter(p, labels) == k)

    print(f"[gc] ARC done: {arc_ok}/{len(arc)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. IFEval-style deterministic instructions
    if_tasks = build_ifeval_tasks()
    if_preds = generate_batch([t["prompt"] for t in if_tasks], max_new=512 if "gpt-oss" in model_id.lower() else 256)
    if_ok = sum(1 for t, p in zip(if_tasks, if_preds) if t["check"](p))

    print(f"[gc] IFEval done: {if_ok}/{len(if_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. Tool use
    tool_tasks = build_tool_tasks()
    tool_preds = generate_batch([t["prompt"] for t in tool_tasks], max_new=512 if "gpt-oss" in model_id.lower() else 192)
    tool_ok = sum(1 for t, p in zip(tool_tasks, tool_preds) if check_tool_output(p, t["expected_tool"], t["expected_args"]))

    res = {
        "scorer": "strict-mistral-v4",
        "model": model_id,
        "adapter": adapter_path,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "gsm8k": {"passed": gsm_ok, "total": len(gsm), "pct": round(100.0 * gsm_ok / len(gsm), 2)},
        "arc_challenge": {"passed": arc_ok, "total": len(arc), "pct": round(100.0 * arc_ok / len(arc), 2)},
        "instruction_following": {"passed": if_ok, "total": len(if_tasks), "pct": round(100.0 * if_ok / len(if_tasks), 2)},
        "tool_use": {"passed": tool_ok, "total": len(tool_tasks), "pct": round(100.0 * tool_ok / len(tool_tasks), 2)},
    }
    res["macro_avg_pct"] = round(
        (res["gsm8k"]["pct"] + res["arc_challenge"]["pct"] + res["instruction_following"]["pct"] + res["tool_use"]["pct"]) / 4.0,
        2,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n-gsm8k", type=int, default=50)
    ap.add_argument("--n-arc", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--neutralize-sinks", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    res = run_eval(args.model, args.adapter, args.n_gsm8k, args.n_arc, args.batch_size, args.neutralize_sinks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
