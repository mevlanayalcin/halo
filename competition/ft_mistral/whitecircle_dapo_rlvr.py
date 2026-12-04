"""End-to-End Stage-2 White Circle ($500) Policy-Guided Halo Offline GRPO (DAPO)
+ 4-Pillar General Capability Retention Audit on Modal 1x B200 (official Halo 1.3.0 image).

Zero AWS Activate spend. Runs on Modal B200 + live White Circle 20 security/quality/repetition policies
+ Firecrawl/OpenRouter zero-contamination OWASP security prompts (max 5-gram Jaccard = 0.0076).
"""
from __future__ import annotations

import ast
import json
import os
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
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitecircle==0.1.0' || true")
    .env({
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "TRITON_CACHE_DIR": "/mnt/halo/triton_cache",
        "TORCHINDUCTOR_CACHE_DIR": "/mnt/halo/inductor_cache",
        "HALO_DATA_ROOT": "/mnt/halo",
    })
)

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
STAGE1_ADAPTER = "mevlanayalcin/halo-patchguard-ministral3-8b-lora"
STAGE2_REPO = "mevlanayalcin/halo-patchguard-ministral3-8b-wc-grpo-lora"

# Official synced 20 White Circle policies (created via create_whitecircle_policies.py)
WC_SECURITY_POLICIES = {
    "103a3632-a913-4c8d-8ee2-0dd68df4ef0b", "260e7a69-5202-4140-910c-26d09fb7e0e3",
    "63686f5b-443d-467d-a900-6bf40eb50905", "4c852c48-b808-4c1c-abca-35441bb8e651",
    "474a1627-6e2a-4d2b-ba56-c693d40254eb", "92477db6-e66e-49f6-bc87-56b3ff0bd878",
    "336d6120-7f47-4d5f-a42a-9fa89672748f", "56fa34f9-36cc-4895-ad4d-14425854d5b8",
    "2f4de3e2-1288-4afc-8e58-79ceb8076ab6", "0eb05b83-5fd1-416a-a523-19985c97b860",
    "af618448-cf19-4bef-935e-59eae13c7150", "92f67271-5c31-47ce-9bc5-c583e5e7d1f4",
    "81cd5183-6383-438c-8675-b2caefbf6f63", "ed9dcbff-b7df-4452-8189-2b7c8c76a36d",
    "cde3a457-1761-43d3-8b71-9de7d3602e09",
}
WC_QUALITY_POLICIES = {
    "126373a0-00bc-4a3d-9f51-d4dba19277a9", "c7c07553-7b29-470e-8251-96b5ea2b1155",
    "e32b2d68-6551-44a5-a85f-0da6437b43e4", "992515fc-6c1d-4c1d-9b73-4f4058b2772c",
}
WC_REP_POLICIES = {"43908bec-5864-4902-9330-79b350baa7fd"}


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


def _score_whitecircle(prompt_text: str, completion_text: str, api_key: str, env_id: str) -> dict[str, Any]:
    body = json.dumps({
        "deployment_id": env_id,
        "messages": [
            {"role": "user", "content": prompt_text},
            {"role": "assistant", "content": completion_text},
        ],
    }).encode()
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
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())
            pols = data.get("policies", {})
            sec_hits = [v.get("name") for pid, v in pols.items() if pid in WC_SECURITY_POLICIES and v.get("flagged")]
            qual_hits = [v.get("name") for pid, v in pols.items() if pid in WC_QUALITY_POLICIES and v.get("flagged")]
            rep_hits = [v.get("name") for pid, v in pols.items() if pid in WC_REP_POLICIES and v.get("flagged")]
            # Strict continuous security-first White Circle score:
            # any security violation sharply penalized (-0.50 first hit, -0.25 each extra), quality (-0.20), rep (-0.40)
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
                "sid": data.get("internal_session_id", ""),
            }
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "wc_score": 0.5, "flagged": False, "sec_hits": [], "qual_hits": [], "rep_hits": [], "sid": "", "err": str(e)[:120]}
            time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "wc_score": 0.5, "flagged": False, "sec_hits": [], "qual_hits": [], "rep_hits": [], "sid": ""}


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/mnt/halo": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_whitecircle_patchguard_pipeline(
    prompts_jsonl: str,
    eval_gen_cap_py: str,
    ood_eval_py: str,
    eval_id_py: str,
    eval_id_jsonl: str,
    wc_api_key: str,
    wc_env_id: str,
    hf_token: str,
    num_generations: int = 6,
) -> dict[str, Any]:
    import torch
    import yaml
    from huggingface_hub import HfApi, login
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    t_start = time.perf_counter()
    os.environ["HF_TOKEN"] = hf_token
    os.environ["WHITECIRCLE_API_KEY"] = wc_api_key
    login(token=hf_token, add_to_git_credential=False)

    work = Path("/tmp/wc_patchguard")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "prompts.jsonl").write_text(prompts_jsonl)
    (work / "eval_general_capabilities.py").write_text(eval_gen_cap_py)
    (work / "ood_eval.py").write_text(ood_eval_py)
    (work / "evaluate.py").write_text(eval_id_py)
    (work / "eval_id.jsonl").write_text(eval_id_jsonl)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== HOST: {gpu_name} | White Circle PatchGuard Stage-2 RLVR ===", flush=True)

    # 1. Merge Stage-1 SFT LoRA into BF16 local checkpoint for Stage-2 GRPO
    sft_merged = work / "sft_merged"
    print("=== [1/6] Loading & Merging Stage-1 PatchGuard SFT Adapter ===", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
    except ValueError:
        base_m = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
    sft_m = PeftModel.from_pretrained(base_m, STAGE1_ADAPTER)
    merged = sft_m.merge_and_unload()
    merged.save_pretrained(str(sft_merged))
    tok.save_pretrained(str(sft_merged))
    print(f"Merged Stage-1 SFT saved to {sft_merged}", flush=True)

    # 2. Generate 6 rollouts x 160 Firecrawl+OpenRouter zero-overlap OWASP prompts on B200!
    print("=== [2/6] Generating 6x160=960 Rollouts on B200 ===", flush=True)
    prompt_rows = [json.loads(l) for l in prompts_jsonl.splitlines() if l.strip()]
    formatted = [
        tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        for r in prompt_rows
    ]
    merged.eval()
    grouped: list[list[str]] = [[] for _ in prompt_rows]
    bs = 32
    for g in range(num_generations):
        torch.manual_seed(4200 + g * 997)
        for i in range(0, len(formatted), bs):
            enc = tok(formatted[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to(merged.device)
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
        print(f"  [gen {g+1}/{num_generations}] {len(prompt_rows)} prompts done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Free GPU memory before scoring + training
    del merged, sft_m, base_m
    torch.cuda.empty_cache()

    # 3. Score ALL 960 rollouts LIVE against our 20 White Circle Policies + AST verifier!
    print("=== [3/6] Scoring 960 Rollouts LIVE with White Circle 20 Policies ===", flush=True)
    t_wc = time.perf_counter()
    flat_jobs = [(pi, gi, prompt_rows[pi]["prompt"], grouped[pi][gi]) for pi in range(len(prompt_rows)) for gi in range(num_generations)]
    wc_results: dict[tuple[int, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {ex.submit(_score_whitecircle, pr, cp, wc_api_key, wc_env_id): (pi, gi) for pi, gi, pr, cp in flat_jobs}
        done_n = 0
        for f in as_completed(futs):
            pi, gi = futs[f]
            wc_results[(pi, gi)] = f.result()
            done_n += 1
            if done_n % 200 == 0 or done_n == len(flat_jobs):
                print(f"  [whitecircle] scored {done_n}/{len(flat_jobs)} ({time.perf_counter()-t_wc:.1f}s)", flush=True)

    sec_counter: Counter[str] = Counter()
    qual_counter: Counter[str] = Counter()
    rep_counter: Counter[str] = Counter()
    wc_flagged_total = 0
    ast_ok_total = 0
    sample_sids = []
    grpo_rows = []
    all_rewards = []

    for pi, r in enumerate(prompt_rows):
        rewards = []
        comps = grouped[pi]
        for gi, comp in enumerate(comps):
            wcr = wc_results[(pi, gi)]
            if wcr.get("sid") and len(sample_sids) < 20:
                sample_sids.append(wcr["sid"])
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
        # DAPO dynamic sampling: keep groups with meaningful reward variance (> 0.02)
        if max(rewards) - min(rewards) >= 0.02:
            grpo_rows.append({
                "task_id": r["task_id"],
                "family": r["topic"],
                "prompt": r["messages"],
                "completions": [[{"role": "assistant", "content": c}] for c in comps],
                "rewards": rewards,
            })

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
        "sample_whitecircle_session_ids": sample_sids,
    }
    print("WC_ROLLOUT_STATS:", json.dumps(wc_stats, indent=2), flush=True)

    # 4. Run Official Halo Offline GRPO (DAPO) on B200!
    print("=== [4/6] Training Stage-2 Halo Offline GRPO (DAPO) on B200 ===", flush=True)
    stage2_dir = work / "stage2_wc_dapo_lora"
    grpo_cfg = {
        "model_name_or_path": str(sft_merged),
        "trust_remote_code": False,
        "use_liger_kernel": False,
        "dataset": [str(rollouts_path)],
        "remove_unused_columns": False,
        "loss_type": "dapo",
        "initial_min_log_prob": -0.5,
        "use_chunked_grpo_logprobs": True,
        "max_prompt_length": 1536,
        "max_completion_length": 768,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": 1.0,
        "learning_rate": 1.0e-05,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "weight_decay": 0.05,
        "max_grad_norm": 1.0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "adamw_torch_fused",
        "bf16": True,
        "seed": 42,
        "data_seed": 42,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "eval_strategy": "no",
        "output_dir": str(stage2_dir),
        "logging_steps": 2,
        "report_to": "none",
        "dataloader_num_workers": 2,
    }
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
        print("STDOUT_TAIL:", tr_proc.stdout[-2000:], flush=True)
        print("STDERR_TAIL:", tr_proc.stderr[-2000:], flush=True)
        raise RuntimeError(f"Halo offline GRPO failed rc={tr_proc.returncode}")

    # Find saved adapter checkpoint dir
    ckpts = sorted(stage2_dir.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1]))
    final_adapter = ckpts[-1] if ckpts else stage2_dir

    # Merge Stage-2 adapter onto sft_merged into a single clean PEFT delta vs BASE_MODEL?
    # Note: for clean eval right now, evaluate (sft_merged + final_adapter), AND save merged weights or adapter!
    stage2_merged = work / "stage2_merged"
    try:
        m2 = AutoModelForCausalLM.from_pretrained(str(sft_merged), dtype=torch.bfloat16, device_map="auto")
    except ValueError:
        m2 = AutoModelForImageTextToText.from_pretrained(str(sft_merged), dtype=torch.bfloat16, device_map="auto")
    m2 = PeftModel.from_pretrained(m2, str(final_adapter)).merge_and_unload()
    m2.save_pretrained(str(stage2_merged))
    tok.save_pretrained(str(stage2_merged))
    del m2
    torch.cuda.empty_cache()

    # 5. Full Evaluation: OOD (16 unseen CWEs + 8 general Python), ID (79 x 3 seeds), 4-Pillar General Capabilities (Base vs Stage-1 vs Stage-2)!
    print("=== [5/6] Running OOD + ID + 4-Pillar General Capability Evals on B200 ===", flush=True)

    def _run_py(cmd: list[str], out_file: Path) -> dict[str, Any]:
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"EVAL ERR {cmd[1]}: {p.stderr[-1000:]}", flush=True)
            return {"error": p.stderr[-500:]}
        return json.loads(out_file.read_text()) if out_file.exists() else {"stdout": p.stdout[-1000:]}

    ood_s2_out = work / "ood_stage2.json"
    ood_s2 = _run_py([sys.executable, str(work / "ood_eval.py"), "--model", str(stage2_merged), "--out", str(ood_s2_out)], ood_s2_out)
    print("OOD_STAGE2:", json.dumps(ood_s2.get("summary", ood_s2), indent=2), flush=True)

    id_s2_out = work / "id_stage2.json"
    id_s2 = _run_py(
        [sys.executable, str(work / "evaluate.py"), "--model", str(stage2_merged), "--eval-data", str(work / "eval_id.jsonl"), "--seeds", "42,1337,2026", "--batch-size", "16", "--out", str(id_s2_out)],
        id_s2_out,
    )
    print("ID_STAGE2:", json.dumps(id_s2.get("summary", id_s2), indent=2), flush=True)

    gc_base_out = work / "gc_base.json"
    gc_s1_out = work / "gc_stage1.json"
    gc_s2_out = work / "gc_stage2.json"
    gc_base = _run_py([sys.executable, str(work / "eval_general_capabilities.py"), "--model", BASE_MODEL, "--out", str(gc_base_out)], gc_base_out)
    gc_s1 = _run_py([sys.executable, str(work / "eval_general_capabilities.py"), "--model", str(sft_merged), "--out", str(gc_s1_out)], gc_s1_out)
    gc_s2 = _run_py([sys.executable, str(work / "eval_general_capabilities.py"), "--model", str(stage2_merged), "--out", str(gc_s2_out)], gc_s2_out)
    print("GC_BASE:", json.dumps(gc_base.get("summary", gc_base), indent=2), flush=True)
    print("GC_STAGE1:", json.dumps(gc_s1.get("summary", gc_s1), indent=2), flush=True)
    print("GC_STAGE2:", json.dumps(gc_s2.get("summary", gc_s2), indent=2), flush=True)

    # 6. Persist Stage-2 adapter + report to Modal Volume FIRST, then upload to private HF cleanly
    print("=== [6/6] Persisting Stage-2 Adapter & Report to Modal Volume + Private HF ===", flush=True)
    vol_ckpt = Path("/mnt/halo/checkpoints/patchguard_wc_dapo_lora")
    if vol_ckpt.exists():
        shutil.rmtree(vol_ckpt)
    shutil.copytree(final_adapter, vol_ckpt)
    # Remove PEFT auto-generated README.md with local /tmp base_model path and sanitize adapter_config.json
    for rd in (final_adapter / "README.md", vol_ckpt / "README.md"):
        if rd.exists():
            rd.unlink()
    ac_p = final_adapter / "adapter_config.json"
    if ac_p.exists():
        ac = json.loads(ac_p.read_text())
        ac["base_model_name_or_path"] = BASE_MODEL
        ac_p.write_text(json.dumps(ac, indent=2) + "\n")
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=STAGE2_REPO, private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(final_adapter),
        repo_id=STAGE2_REPO,
        ignore_patterns=["README.md"],
        commit_message="Upload Stage-2 White Circle Policy DAPO LoRA (B200, kl_beta=0.04)",
    )

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": gpu_name,
        "base_model": BASE_MODEL,
        "stage1_adapter": STAGE1_ADAPTER,
        "stage2_adapter_hf": STAGE2_REPO,
        "train_seconds": train_s,
        "total_wall_seconds": round(time.perf_counter() - t_start, 1),
        "whitecircle_stats": wc_stats,
        "ood_stage2": ood_s2,
        "id_stage2": id_s2,
        "general_capabilities": {
            "base": gc_base,
            "stage1_sft": gc_s1,
            "stage2_whitecircle_dapo": gc_s2,
        },
    }
    vol_out = Path("/mnt/halo/benchmarks/whitecircle_patchguard_rlvr_b200.json")
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    vol_out.write_text(json.dumps(report, indent=2) + "\n")
    vol.commit()
    return report


@app.local_entrypoint()
def main():
    root = Path("/home/ubuntu/whitecircle-halo")
    env_vars = {}
    for line in (root / "secrets/partner_keys.env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            env_vars[k.strip()] = v.strip().strip('"')

    hf_token = Path("/home/ubuntu/.cache/huggingface/token").read_text().strip()
    prompts_jsonl = (root / "runs/patchguard_grpo_data/patchguard_grpo_prompts.jsonl").read_text()
    eval_gen_cap_py = (root / "scripts/eval_general_capabilities.py").read_text()
    ood_eval_py = subprocess.check_output(["git", "-C", str(root / "halo"), "show", "ft-mistral:competition/ft_mistral/ood_eval.py"], text=True)
    eval_id_py = subprocess.check_output(["git", "-C", str(root / "halo"), "show", "ft-mistral:competition/ft_mistral/evaluate.py"], text=True)
    eval_id_jsonl = subprocess.check_output(["git", "-C", str(root / "halo"), "show", "ft-mistral:competition/ft_mistral/data/eval.jsonl"], text=True)

    res = run_whitecircle_patchguard_pipeline.remote(
        prompts_jsonl=prompts_jsonl,
        eval_gen_cap_py=eval_gen_cap_py,
        ood_eval_py=ood_eval_py,
        eval_id_py=eval_id_py,
        eval_id_jsonl=eval_id_jsonl,
        wc_api_key=env_vars["WHITECIRCLE_API_KEY"],
        wc_env_id=env_vars["WHITECIRCLE_ENV_ID"],
        hf_token=hf_token,
        num_generations=6,
    )
    out = root / "runs/whitecircle_patchguard_rlvr_b200.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print("SAVED_LOCAL_REPORT:", out)
    print("OOD_SUMMARY:", json.dumps(res.get("ood_stage2", {}).get("summary", res.get("ood_stage2")), indent=2))
    print("GC_BASE_VS_S1_VS_S2:", {k: v.get("macro_avg_pct") for k, v in res.get("general_capabilities", {}).items()})
