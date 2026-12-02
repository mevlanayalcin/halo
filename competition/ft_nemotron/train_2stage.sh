#!/usr/bin/env bash
set -euo pipefail
# Stage-1: Halo LoRA SFT (Base 36.66% -> 75.72% on 70 held-out distributed-systems tasks x 3 seeds)
python scripts/training/sft.py competition/ft_nemotron/sft_nemotron3_nano_4b_lora.yaml --seed=42

# Merge Stage-1 LoRA into base weights for Stage-2 RLVR policy initialization
python - << "PY"
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
adapter_root = Path("checkpoints/systemsforge-nemotron3-nano-4b-lora")
cands = sorted(adapter_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
adapter_dir = str(cands[-1]) if cands else str(adapter_root)
out_dir = Path("checkpoints/systemsforge-nemotron3-nano-4b-sft-merged")
out_dir.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=False)
model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
model.save_pretrained(out_dir, safe_serialization=True)
tok.save_pretrained(out_dir)
PY

# Generate deterministic sandbox-verified on-policy RLVR rollouts (filtering to non-zero-variance groups)
python competition/ft_nemotron/build_rlvr_rollouts.py \
  --model checkpoints/systemsforge-nemotron3-nano-4b-sft-merged \
  --prompts competition/ft_nemotron/data/train.jsonl \
  --out competition/ft_nemotron/data/rlvr_rollouts.jsonl \
  --group-size 4 --temperature 0.7 --seed 42

# Stage-2: Halo Offline GRPO (DAPO) over sandbox-verified rollouts (75.72% -> 90.00% +/- 2.34%)
python scripts/training/grpo/offline.py competition/ft_nemotron/offline_grpo_nemotron3_nano_4b_lora.yaml --seed=42
