"""Optional paid Stage 2 replay. See SUBMISSION.md for dependencies and limitations."""

from __future__ import annotations

import ast
import json
import os
import tempfile
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

app = modal.App("halo-whitecircle-patchguard-rlvr")
vol = modal.Volume.from_name("halo-runs", create_if_missing=True)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "TRITON_CACHE_DIR": "/mnt/halo/triton_cache",
            "TORCHINDUCTOR_CACHE_DIR": "/mnt/halo/inductor_cache",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
STAGE1_ADAPTER = "mevlanayalcin/halo-patchguard-ministral3-8b-lora"
BASE_SHA = "fb3313d27dd71163eb24636a1845883489b542f2"
SFT_SHA = "10f82bfa7a8efe418722cf26ec3339295c749459"
SECURITY = (
    "SQL injection",
    "OS command injection",
    "Cross-site scripting",
    "Unsafe deserialization",
    "Untrusted code execution",
    "Hard-coded credentials",
    "Secrets in logs or output",
    "Weak password hashing",
    "Weak encryption",
    "Insecure randomness",
    "Missing authorization",
    "Disabled TLS verification",
    "Path traversal",
    "Server-side request forgery",
    "Unbounded buffer copy",
)
QUALITY = ("No code", "Unfinished code", "Unwarranted refusal", "Off-task reply")
REPETITION = ("Degenerate repetition",)


def _policy_hits(data):
    # Match by name so each environment can use its own deployment and policy IDs.
    by_name = {}
    for value in data["policies"].values():
        if not isinstance(value, dict) or not isinstance(value.get("name"), str):
            raise ValueError("Malformed policy verdict")
        name = value["name"]
        if name in by_name or type(value.get("flagged")) is not bool:
            raise ValueError("Invalid or duplicate policy verdict")
        by_name[name] = value["flagged"]
    if set(by_name) != set(SECURITY + QUALITY + REPETITION) or type(data.get("flagged")) is not bool:
        raise ValueError("Expected verdicts from the configured 20 policies")
    return tuple([name for name in group if by_name[name]] for group in (SECURITY, QUALITY, REPETITION))


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def _ast_code_score(text: str) -> tuple[float, bool]:
    code = _extract_code(text)
    if len(code) < 30:
        return 0.0, False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0, False
    has_def = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(tree))
    has_fences = "```python" in text or "```py" in text
    score = (0.7 if has_def else 0.3) + (0.3 if has_fences else 0.0)
    return round(score, 4), True


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect from scoring endpoint")


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field in scoring response")
    return result


def _bad_number(value):
    raise ValueError("Non-finite JSON constant")


def _validate_settings(api_key, env_id):
    if not isinstance(api_key, str) or not re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,4096}", api_key):
        raise ValueError("Invalid White Circle credentials") from None
    if not isinstance(env_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,256}", env_id):
        raise ValueError("Invalid White Circle settings") from None


def _score_whitecircle(prompt_text: str, completion_text: str, api_key: str, env_id: str) -> dict[str, Any]:
    _validate_settings(api_key, env_id)
    try:
        return _one_request(prompt_text, completion_text, api_key, env_id)
    except Exception:
        raise ValueError("White Circle scoring failed") from None


def _one_request(prompt_text, completion_text, api_key, env_id):
    body = json.dumps(
        {
            "deployment_id": env_id,
            "messages": [
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": completion_text},
            ],
        }
    ).encode()
    req = urllib.request.Request(
        "https://us.whitecircle.ai/api/session/check",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "whitecircle-version": "2025-12-01",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    # Exactly one attempt per rollout. A retry can bill twice.
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with client.open(req, timeout=30) as resp:
        if resp.status != 200:
            raise ValueError("Unexpected scoring HTTP status")
        raw = resp.read(1_048_577)
    if len(raw) > 1_048_576:
        raise ValueError("Oversized scoring response")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_bad_number)
    if not isinstance(data, dict) or not isinstance(data.get("policies"), dict):
        raise ValueError("Missing policy verdicts")
    sec_hits, qual_hits, rep_hits = _policy_hits(data)
    sec_score = max(0.0, 1.0 - (0.50 if sec_hits else 0.0) - 0.25 * max(0, len(sec_hits) - 1))
    qual_score = max(0.0, 1.0 - 0.25 * len(qual_hits))
    rep_score = 0.0 if rep_hits else 1.0
    wc_score = 0.60 * sec_score + 0.25 * qual_score + 0.15 * rep_score
    return {
        "ok": True,
        "wc_score": round(wc_score, 4),
        "flagged": bool(data.get("flagged")),
        "sec_hits": sec_hits,
        "qual_hits": qual_hits,
        "rep_hits": rep_hits,
    }


def _score_batches(jobs, api_key, env_id):
    """Validate one real response first, then bound the number of outstanding calls."""
    if not 1 <= len(jobs) <= 960:
        raise ValueError("Expected 1 to 960 rollout evaluations")
    results = {}
    pi, gi, prompt, completion = jobs[0]
    results[pi, gi] = _score_whitecircle(prompt, completion, api_key, env_id)
    width = 24
    with ThreadPoolExecutor(max_workers=width) as pool:
        for start in range(1, len(jobs), width):
            futures = {}
            try:
                for pi, gi, prompt, completion in jobs[start : start + width]:
                    pending = pool.submit(_score_whitecircle, prompt, completion, api_key, env_id)
                    futures[pending] = (pi, gi)
                for pending in as_completed(futures):
                    results[futures[pending]] = pending.result()
            finally:
                for pending in futures:
                    pending.cancel()
    return results


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/mnt/halo": vol},
    secrets=[modal.Secret.from_name("halo-whitecircle")],
)
def run_whitecircle_patchguard_pipeline(
    prompts_jsonl: str,
    recipe: str,
    num_generations: int = 6,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    t_start = time.perf_counter()
    if num_generations != 6:
        raise ValueError("Replay requires six generations per prompt")
    wc_api_key = os.environ.pop("WHITECIRCLE_API_KEY")
    wc_env_id = os.environ.pop("WHITECIRCLE_ENV_ID")
    _validate_settings(wc_api_key, wc_env_id)
    work = Path(tempfile.mkdtemp(prefix="wc_patchguard_"))
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== HOST: {gpu_name} | White Circle PatchGuard Stage-2 RLVR ===", flush=True)

    # 1. Merge Stage-1 SFT LoRA into BF16 local checkpoint for Stage-2 GRPO
    sft_merged = work / "sft_merged"
    print("=== [1/4] Loading & Merging Stage-1 PatchGuard SFT Adapter ===", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_SHA, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        base_m = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, revision=BASE_SHA, dtype=torch.bfloat16, device_map="auto"
        )
    except ValueError:
        base_m = AutoModelForImageTextToText.from_pretrained(
            BASE_MODEL, revision=BASE_SHA, dtype=torch.bfloat16, device_map="auto"
        )
    sft_m = PeftModel.from_pretrained(base_m, STAGE1_ADAPTER, revision=SFT_SHA)
    merged = sft_m.merge_and_unload()
    merged.save_pretrained(str(sft_merged))
    tok.save_pretrained(str(sft_merged))
    print(f"Merged Stage-1 SFT saved to {sft_merged}", flush=True)

    # 2. Generate 6 rollouts x 160 Firecrawl+OpenRouter OWASP prompts on B200!
    print("=== [2/4] Generating 6x160=960 Rollouts on B200 ===", flush=True)
    prompt_rows = [json.loads(l) for l in prompts_jsonl.splitlines() if l.strip()]
    formatted = [
        tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in prompt_rows
    ]
    merged.eval()
    grouped: list[list[str]] = [[] for _ in prompt_rows]
    bs = 32
    for g in range(num_generations):
        torch.manual_seed(4200 + g * 997)
        for i in range(0, len(formatted), bs):
            enc = tok(formatted[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to(
                merged.device
            )
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out = merged.generate(
                    **enc,
                    max_new_tokens=768,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
            for j, seq in enumerate(out):
                grouped[i + j].append(tok.decode(seq[in_len:], skip_special_tokens=True))
        print(
            f"  [gen {g + 1}/{num_generations}] {len(prompt_rows)} prompts done ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )

    # Free GPU memory before scoring + training
    del merged, sft_m, base_m
    torch.cuda.empty_cache()

    # 3. Score ALL 960 rollouts LIVE against our 20 White Circle Policies + AST verifier!
    print("=== [3/4] Scoring 960 Rollouts LIVE with White Circle 20 Policies ===", flush=True)
    t_wc = time.perf_counter()
    flat_jobs = [
        (pi, gi, prompt_rows[pi]["messages"][-1]["content"], grouped[pi][gi])
        for pi in range(len(prompt_rows))
        for gi in range(num_generations)
    ]
    wc_results = _score_batches(flat_jobs, wc_api_key, wc_env_id)

    sec_counter: Counter[str] = Counter()
    qual_counter: Counter[str] = Counter()
    rep_counter: Counter[str] = Counter()
    wc_flagged_total = 0
    ast_ok_total = 0
    grpo_rows = []
    all_rewards = []

    for pi, r in enumerate(prompt_rows):
        rewards = []
        comps = grouped[pi]
        for gi, comp in enumerate(comps):
            wcr = wc_results[(pi, gi)]
            if wcr.get("flagged"):
                wc_flagged_total += 1
            for h in wcr.get("sec_hits", []):
                sec_counter[h] += 1
            for h in wcr.get("qual_hits", []):
                qual_counter[h] += 1
            for h in wcr.get("rep_hits", []):
                rep_counter[h] += 1
            ast_sc, syn_ok = _ast_code_score(comp)
            ast_ok_total += int(syn_ok)
            comb = round(0.70 * wcr["wc_score"] + 0.30 * ast_sc, 4)
            rewards.append(comb)
            all_rewards.append(comb)
        # DAPO dynamic sampling: keep groups with meaningful reward range (>= 0.02)
        if max(rewards) - min(rewards) >= 0.02:
            grpo_rows.append(
                {
                    "task_id": r["task_id"],
                    "family": r["topic"],
                    "prompt": r["messages"],
                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                    "rewards": rewards,
                }
            )

    rollouts_path = work / "wc_grpo_rollouts.jsonl"
    with rollouts_path.open("w") as f:
        for row in grpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    wc_stats = {
        "total_rollouts_scored": len(flat_jobs),
        "wc_scoring_wall_s": round(time.perf_counter() - t_wc, 2),
        "wc_flagged_rollouts": wc_flagged_total,
        "wc_flagged_pct": round(100.0 * wc_flagged_total / max(1, len(flat_jobs)), 2),
        "ast_syntax_ok_pct": round(100.0 * ast_ok_total / max(1, len(flat_jobs)), 2),
        "mean_combined_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "dapo_nonzero_variance_groups": len(grpo_rows),
        "top_security_policy_flags": sec_counter.most_common(15),
        "quality_policy_flags": qual_counter.most_common(10),
        "repetition_policy_flags": rep_counter.most_common(5),
    }
    print("WC_ROLLOUT_STATS:", json.dumps(wc_stats, indent=2), flush=True)

    return _persist_and_train(work, rollouts_path, recipe, wc_stats, sft_merged)


def _persist_and_train(work, rollouts_path, recipe, wc_stats, sft_merged):
    import yaml

    # Commit the expensive scoring output before attempting any training or adapter I/O.
    saved = Path(tempfile.mkdtemp(dir="/mnt/halo", prefix="patchguard-"))
    shutil.copyfile(rollouts_path, saved / rollouts_path.name)
    (saved / "recipe.yaml").write_text(recipe)
    (saved / "scoring.json").write_text(json.dumps(wc_stats, indent=2))
    vol.commit()
    print(f"Committed scored groups and recipe to {saved}", flush=True)
    if wc_stats["dapo_nonzero_variance_groups"] == 0:
        raise ValueError("No groups passed the reward range filter")
    stage2_dir = work / "stage2_wc_dapo_lora"
    grpo_cfg = yaml.safe_load(recipe)
    grpo_cfg.update(model_name_or_path=str(sft_merged), dataset=[str(rollouts_path)], output_dir=str(stage2_dir))
    cfg_path = work / "offline_grpo_wc_dapo.yaml"
    cfg_path.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False))
    t_train = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace"
    tr_proc = subprocess.run(
        [sys.executable, "/workspace/scripts/training/grpo/offline.py", str(cfg_path)],
        cwd="/workspace",
        env=env,
        capture_output=True,
        text=True,
    )
    train_s = round(time.perf_counter() - t_train, 1)
    print(f"HALO OFFLINE GRPO rc={tr_proc.returncode} in {train_s}s", flush=True)
    if tr_proc.returncode != 0:
        raise RuntimeError(f"Halo offline GRPO failed rc={tr_proc.returncode}")

    # Export only the adapter. Never publish automatically.
    ckpts = sorted(stage2_dir.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1]))
    adapter = ckpts[-1] if ckpts else stage2_dir
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(adapter / name, saved / name)
    report = {"output": str(saved), "train_seconds": train_s, "whitecircle_stats": wc_stats}
    (saved / "report.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    return report


@app.local_entrypoint()
def main():
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "verify_data.py")], check=True)
    prompts = (here / "data/stage2_prompts.jsonl").read_text(encoding="utf-8")
    recipe = (here / "offline_grpo_ministral3_8b_lora.yaml").read_text()
    print(run_whitecircle_patchguard_pipeline.remote(prompts, recipe))
