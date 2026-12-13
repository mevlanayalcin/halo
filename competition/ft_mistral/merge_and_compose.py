#!/usr/bin/env python3
"""Merge a Stage-1 PEFT LoRA adapter into its base model, or algebraically compose two LoRA adapters
(W + s1 * B1 @ A1 + s2 * B2 @ A2) via block concatenation into a single PEFT LoRA adapter.

Note on numerical precision: block concatenation is algebraically exact in real arithmetic;
when Stage-2 is trained on a BF16 merged Stage-1 checkpoint, BF16 rounding occurs at the Stage-1 merge step.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


REVISIONS = {
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "fb3313d27dd71163eb24636a1845883489b542f2",
    "mevlanayalcin/halo-patchguard-ministral3-8b-lora": "10f82bfa7a8efe418722cf26ec3339295c749459",
    "mevlanayalcin/halo-patchguard-ministral3-8b-wc-grpo-lora": "3ff63b8d344a1d29195f64b8fcaf75fdb12efb33"
}


def do_merge(base_model: str, adapter_dir: str, out_dir: Path, attn_impl: str | None) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    if base_model in REVISIONS:
        kwargs["revision"] = REVISIONS[base_model]
    try:
        model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(base_model, **kwargs)
    model = PeftModel.from_pretrained(model, adapter_dir, revision=REVISIONS.get(adapter_dir))
    model = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(base_model, revision=REVISIONS.get(base_model))
    tok.save_pretrained(str(out_dir))
    print(f"MERGED {base_model} + {adapter_dir} -> {out_dir}")


def do_compose(adapter1_dir: Path, adapter2_dir: Path, out_dir: Path) -> None:
    import torch
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((adapter1_dir / "adapter_config.json").read_text())
    cfg2 = json.loads((adapter2_dir / "adapter_config.json").read_text())
    s1 = float(cfg1["lora_alpha"]) / float(cfg1["r"])
    s2 = float(cfg2["lora_alpha"]) / float(cfg2["r"])
    r1, r2 = int(cfg1["r"]), int(cfg2["r"])
    r_out = r1 + r2
    s_out = 2.0

    w1 = load_file(str(adapter1_dir / "adapter_model.safetensors"))
    w2 = load_file(str(adapter2_dir / "adapter_model.safetensors"))
    all_keys = sorted(set(w1.keys()) | set(w2.keys()))
    composed = {}
    for k in all_keys:
        if k in w1 and k in w2:
            t1, t2 = w1[k].to(torch.float32), w2[k].to(torch.float32)
            if ".lora_A." in k:
                composed[k] = torch.cat([t1, t2], dim=0).to(torch.bfloat16).contiguous()
            elif ".lora_B." in k:
                composed[k] = torch.cat([t1 * (s1 / s_out), t2 * (s2 / s_out)], dim=1).to(torch.bfloat16).contiguous()
            else:
                composed[k] = w2[k]
        elif k in w1:
            t1 = w1[k].to(torch.float32)
            if ".lora_A." in k:
                z = torch.zeros((r2, t1.shape[1]), dtype=torch.float32)
                composed[k] = torch.cat([t1, z], dim=0).to(torch.bfloat16).contiguous()
            elif ".lora_B." in k:
                z = torch.zeros((t1.shape[0], r2), dtype=torch.float32)
                composed[k] = torch.cat([t1 * (s1 / s_out), z], dim=1).to(torch.bfloat16).contiguous()
            else:
                composed[k] = w1[k]
        else:
            t2 = w2[k].to(torch.float32)
            if ".lora_A." in k:
                z = torch.zeros((r1, t2.shape[1]), dtype=torch.float32)
                composed[k] = torch.cat([z, t2], dim=0).to(torch.bfloat16).contiguous()
            elif ".lora_B." in k:
                z = torch.zeros((t2.shape[0], r1), dtype=torch.float32)
                composed[k] = torch.cat([z, t2 * (s2 / s_out)], dim=1).to(torch.bfloat16).contiguous()
            else:
                composed[k] = w2[k]

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(composed, str(out_dir / "adapter_model.safetensors"))
    cfg_out = dict(cfg1)
    cfg_out["r"] = r_out
    cfg_out["lora_alpha"] = int(round(s_out * r_out))
    tm1 = cfg1.get("target_modules", [])
    tm2 = cfg2.get("target_modules", [])
    if isinstance(tm1, str) and isinstance(tm2, str):
        cfg_out["target_modules"] = tm1 if tm1 == tm2 else f"({tm1})|({tm2})"
    elif isinstance(tm1, str) or isinstance(tm2, str):
        cfg_out["target_modules"] = tm1 if isinstance(tm1, str) else tm2
    else:
        cfg_out["target_modules"] = sorted(set(tm1) | set(tm2))
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
    for tok_file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        src = adapter1_dir / tok_file
        if src.exists():
            shutil.copy2(src, out_dir / tok_file)
    print(f"COMPOSED r={r1}+{r2} -> r={r_out} (alpha={cfg_out['lora_alpha']}) -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["merge", "compose"], required=True)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter1", type=Path, default=None)
    ap.add_argument("--adapter2", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--attn-implementation", default=None)
    args = ap.parse_args()
    if args.mode == "merge":
        if not args.base_model or not args.adapter:
            ap.error("--mode merge requires --base-model and --adapter")
        do_merge(args.base_model, args.adapter, args.out, args.attn_implementation)
    else:
        if not args.adapter1 or not args.adapter2:
            ap.error("--mode compose requires --adapter1 and --adapter2")
        do_compose(args.adapter1, args.adapter2, args.out)


if __name__ == "__main__":
    main()
