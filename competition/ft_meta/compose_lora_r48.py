#!/usr/bin/env python3
"""Exact algebraic block-diagonal composition of Stage-1 SFT LoRA (rank r1) and Stage-2 Offline GRPO DAPO LoRA
(rank r2 trained on top of merged Stage-1 weights) into a single lossless rank (r1 + r2) PEFT adapter.

Since W_final = W_base + s1 * (B1 @ A1) + s2 * (B2 @ A2), concatenating:
  A_cat = [A1; A2]            shape (r1 + r2, in_features)
  B_cat = [B1 * s1, B2 * s2]  shape (out_features, r1 + r2)
with r_new = r1 + r2 and lora_alpha = r_new (scaling = 1.0) reproduces W_final bit-equivalently (to bf16/fp32
rounding) without modifying or re-uploading the 30B base model weights.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def compose_adapters(stage1_dir: Path, stage2_dir: Path, out_dir: Path) -> None:
    cfg1 = json.loads((stage1_dir / "adapter_config.json").read_text())
    cfg2 = json.loads((stage2_dir / "adapter_config.json").read_text())
    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2

    sd1 = load_file(str(stage1_dir / "adapter_model.safetensors"))
    sd2 = load_file(str(stage2_dir / "adapter_model.safetensors"))

    out_sd: dict[str, torch.Tensor] = {}
    all_keys = sorted(set(sd1.keys()) | set(sd2.keys()))
    for k in all_keys:
        if ".lora_A." in k:
            t1 = sd1[k].float()
            t2 = sd2[k].float()
            out_sd[k] = torch.cat([t1, t2], dim=0).to(sd1[k].dtype).contiguous()
        elif ".lora_B." in k:
            t1 = sd1[k].float() * s1
            t2 = sd2[k].float() * s2
            out_sd[k] = torch.cat([t1, t2], dim=1).to(sd1[k].dtype).contiguous()
        else:
            out_sd[k] = sd2.get(k, sd1[k])

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_dir / "adapter_model.safetensors"))

    out_cfg = dict(cfg1)
    out_cfg["r"] = r1 + r2
    out_cfg["lora_alpha"] = r1 + r2
    out_cfg["lora_dropout"] = 0.0
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")

    for tok_file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json", "special_tokens_map.json"):
        src = stage2_dir / tok_file
        if not src.exists():
            src = stage1_dir / tok_file
        if src.exists():
            shutil.copy2(src, out_dir / tok_file)
    print(f"Composed exact rank {r1}+{r2}={r1+r2} LoRA ({len(out_sd)} tensors) -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage1", required=True, type=Path, help="Stage-1 SFT LoRA adapter directory")
    p.add_argument("--stage2", required=True, type=Path, help="Stage-2 Offline GRPO DAPO LoRA adapter directory")
    p.add_argument("--out", required=True, type=Path, help="Output directory for composed rank-(r1+r2) adapter")
    args = p.parse_args()
    compose_adapters(args.stage1, args.stage2, args.out)


if __name__ == "__main__":
    main()
