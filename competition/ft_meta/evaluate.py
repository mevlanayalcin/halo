"""Deterministic 3-seed sandbox execution evaluator for CompilerForge-MuseGlimmer-30B."""

from __future__ import annotations

import argparse
import hashlib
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

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = _CODE_RE.findall(text)
    return blocks[-1].strip() if blocks else text.strip()


def run_sandbox(code: str, test_code: str, timeout_s: float = 8.0) -> tuple[bool, bool, str]:
    if not code:
        return False, False, "empty"
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError as exc:
        return False, False, f"SyntaxError: {exc.msg}"
    script = f"{code}\n\n{test_code}\nprint('__SYS_PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        tmp = Path(f.name)
    try:
        proc = subprocess.run([sys.executable, str(tmp)], capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode == 0 and "__SYS_PASS__" in proc.stdout:
            return True, True, ""
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return True, False, lines[-1][:200] if lines else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return True, False, f"Timeout({timeout_s}s)"
    finally:
        tmp.unlink(missing_ok=True)



_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _validate_adapter_args(
    adapter_path: str | None,
    revision: str | None,
    verify_sha256: str | None,
) -> None:
    if (revision is not None or verify_sha256 is not None) and (not adapter_path or not adapter_path.strip()):
        raise ValueError("--adapter-revision and --verify-adapter-sha256 require --adapter")
    if revision is not None and not _COMMIT_SHA_RE.fullmatch(revision):
        raise ValueError(f"--adapter-revision must be an explicit 40-char hex commit SHA, got {revision!r}")
    if verify_sha256 is not None and not _SHA256_RE.fullmatch(verify_sha256):
        raise ValueError(f"--verify-adapter-sha256 must be a 64-char hex SHA-256 digest, got {verify_sha256!r}")


def _verify_adapter_safetensors_sha256(adapter_dir: Path, expected_sha256: str) -> str:
    sf = adapter_dir / "adapter_model.safetensors"
    if not sf.is_file():
        raise FileNotFoundError(f"Expected {sf} to verify SHA-256")
    h = hashlib.sha256()
    with sf.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual.lower() != expected_sha256.lower():
        raise ValueError(f"Adapter SHA-256 mismatch for {sf}: expected {expected_sha256}, got {actual}")
    return actual


def _resolve_peft_adapter(
    adapter_path: str,
    *,
    revision: str | None = None,
    verify_sha256: str | None = None,
) -> str:
    if not adapter_path or not adapter_path.strip():
        raise ValueError("adapter_path must be non-empty")
    _validate_adapter_args(adapter_path, revision, verify_sha256)

    p = Path(adapter_path)
    p_exp = p.expanduser()
    is_local = p.exists() or p_exp.exists() or adapter_path.startswith(("/", "./", "../", "~"))
    local_base = p if p.exists() else p_exp
    local_resolved: Path | None = None
    if (local_base / "adapter_config.json").is_file():
        local_resolved = local_base
    elif local_base.is_dir():
        cands = sorted(
            local_base.glob("checkpoint-*/adapter_config.json"),
            key=lambda x: int(x.parent.name.split("-")[-1]) if x.parent.name.split("-")[-1].isdigit() else 0,
        )
        if cands:
            local_resolved = cands[-1].parent

    if revision is not None:
        if is_local or local_resolved is not None:
            raise ValueError(
                f"--adapter-revision ({revision}) conflicts with local path {adapter_path!r}; "
                "local checkpoints cannot override an explicit Hub revision"
            )
        from huggingface_hub import snapshot_download
        resolved = Path(snapshot_download(repo_id=adapter_path, revision=revision))
    elif verify_sha256 is not None:
        if local_resolved is not None:
            resolved = local_resolved
        elif is_local:
            raise FileNotFoundError(
                f"Local adapter path {adapter_path!r} does not contain adapter_config.json or checkpoint-*/adapter_config.json"
            )
        else:
            raise ValueError(
                f"--verify-adapter-sha256 on remote HuggingFace repo {adapter_path!r} requires an explicit --adapter-revision commit SHA"
            )
    else:
        return str(local_resolved) if local_resolved is not None else adapter_path

    if verify_sha256 is not None:
        _verify_adapter_safetensors_sha256(resolved, verify_sha256)
    return str(resolved)


def load_model_and_tokenizer(model_id: str, adapter_path: str | None, *, adapter_revision: str | None = None, verify_adapter_sha256: str | None = None):
    _validate_adapter_args(adapter_path, adapter_revision, verify_adapter_sha256)
    resolved_adapter = (
        _resolve_peft_adapter(adapter_path, revision=adapter_revision, verify_sha256=verify_adapter_sha256)
        if adapter_path
        else None
    )
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False,
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False,
        )
    if resolved_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, resolved_adapter)
        model = model.merge_and_unload()
    model.eval()
    return model, tok


def generate_completions(
    model, tok, rows: list[dict[str, Any]], *, seed: int, batch_size: int, max_new_tokens: int, temperature: float, top_p: float
) -> list[str]:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompts = []
    for r in rows:
        msgs = [{"role": "system", "content": r["system_prompt"]}, {"role": "user", "content": r["prompt"]}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    outs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        plen = enc["input_ids"].shape[1]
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
            outs.append(tok.decode(seq[plen:], skip_special_tokens=True))
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter-revision", default=None, help="Explicit immutable 40-char HuggingFace Hub commit SHA (requires --adapter; rejects local paths)")
    ap.add_argument("--verify-adapter-sha256", default=None, help="Expected 64-char SHA-256 hex digest of adapter_model.safetensors (requires --adapter; remote Hub repos also require --adapter-revision)")
    ap.add_argument("--eval-data", type=Path, default=Path(__file__).resolve().parent / "data" / "eval.jsonl")
    ap.add_argument("--seeds", default="42,1337,2026")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    try:
        _validate_adapter_args(args.adapter, args.adapter_revision, args.verify_adapter_sha256)
    except ValueError as exc:
        ap.error(str(exc))

    rows = [json.loads(l) for l in args.eval_data.read_text().splitlines() if l.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, args.adapter, adapter_revision=args.adapter_revision, verify_adapter_sha256=args.verify_adapter_sha256)
    load_s = time.perf_counter() - t0

    per_seed = []
    for seed in seeds:
        ts = time.perf_counter()
        comps = generate_completions(
            model, tok, rows, seed=seed, batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
        )
        passed = syntax_ok = 0
        fam_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
        failures = []
        for r, c in zip(rows, comps):
            code = extract_code(c)
            s_ok, p_ok, err = run_sandbox(code, r["test_code"])
            fam = r["family"]
            fam_stats[fam]["total"] += 1
            if s_ok:
                syntax_ok += 1
            if p_ok:
                passed += 1
                fam_stats[fam]["passed"] += 1
            elif len(failures) < 10:
                failures.append({"task_id": r["task_id"], "family": fam, "error": err})
        n = len(rows)
        rec = {
            "seed": seed,
            "pass_rate": round(100.0 * passed / n, 2),
            "passed": passed,
            "total": n,
            "syntax_rate": round(100.0 * syntax_ok / n, 2),
            "elapsed_s": round(time.perf_counter() - ts, 1),
            "per_family": {k: round(100.0 * v["passed"] / max(1, v["total"]), 2) for k, v in sorted(fam_stats.items())},
            "sample_failures": failures,
        }
        per_seed.append(rec)
        print(f"[seed={seed}] pass={rec['pass_rate']:.2f}% ({passed}/{n}) | syntax={rec['syntax_rate']:.2f}% | {rec['elapsed_s']}s", flush=True)

    rates = [r["pass_rate"] for r in per_seed]
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "verify_adapter_sha256": args.verify_adapter_sha256,
        "max_new_tokens": args.max_new_tokens,
        "eval_items": len(rows),
        "seeds": seeds,
        "mean_pass_rate": round(statistics.mean(rates), 2),
        "std_pass_rate": round(statistics.pstdev(rates), 2) if len(rates) > 1 else 0.0,
        "load_s": round(load_s, 1),
        "per_seed": per_seed,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"SUMMARY: mean_pass={summary['mean_pass_rate']:.2f}% +- {summary['std_pass_rate']:.2f}% -> {args.out}")


if __name__ == "__main__":
    main()
