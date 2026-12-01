# opt-meta: Native Muse-Glimmer-30B Halo Support, Fused Chunked FLCE (-42.71 GiB at 32k), and 5 Fused Triton Kernels

- **Track:** `opt-meta` (`sft-step-time`)
- **Model:** `meta-models/Muse-Glimmer-30B`
- **Category:** `sft-step-time`
- **Reference row:** custom (`competition/muse_glimmer_30b_sft_lora.yaml` via `competition/bench_opt_meta.py`)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `opt-meta`

## What changed and why

Base Halo (`37fee13f`) had no `Muse-Glimmer-30B` family integration and materialized full `[B, S, V]` BF16 logits in cross-entropy, consuming `126.90 GiB` at `seq=32,768` (OOMing 80–96 GB GPUs). Our `opt-meta` branch adds full native Halo support and five fused Triton/PyTorch optimizations (`0` edits to `scripts/benchmarks/reference/`):

1. **Native Muse-Glimmer Halo integration:** Text-only Liger patching, sequence packing support, and Ulysses Context Parallel NoPE handling (`halo/models/families/muse_glimmer.py`, `halo/model_loading/`).
2. **Zero-copy BSHD QK-Norm + RoPE layout:** Eliminates redundant BHSD<->BSHD transposes ahead of FA2/FA3, paired with `F.rms_norm` for scale-free `MuseGlimmerRMSNorm`.
3. **Fused chunked FLCE with `MuseGlimmerHeadTransform`:** Applies `output_multiplier` + logit softcap inline inside chunked `fused_head_ce_sum` with `frozen_head=True` under LoRA (skipping head `dw`), cutting peak VRAM by **42.71 GiB** at `seq=32,768`.
4. **Fused 1D Triton SiLU-Mul & Centered RMSNorm (`Weapons #4 & #5`):** Fuses the 19,968-wide `MuseGlimmerTextMLP` activation across 52 layers and fuses all 52 `input_layernorm` + final `model.norm` `MuseGlimmerTextCenteredRMSNorm` passes with frozen-weight `dw` skip under LoRA.

## Verified Results (NVIDIA B200, 1 GPU, LoRA SFT, `meta-models/Muse-Glimmer-30B`)

| Sequence x Batch | Base tok/s | Ours tok/s | Base Peak VRAM | Ours Peak VRAM | VRAM Saved | Loss (Base / Ours) |
|---|---:|---:|---:|---:|---:|---:|
| `8192 x 1` | 5,715 | **5,926** (+3.7%) | 73.46 GiB | **62.78 GiB** | **-10.68 GiB** | 2.046 / 2.045 |
| `16384 x 1` | 5,404 | **5,610** (+3.8%) | 91.28 GiB | **69.92 GiB** | **-21.36 GiB** | 2.066 / 2.065 |
| `32768 x 1` | 4,740 | **4,917** (+3.7%) | 126.90 GiB | **84.19 GiB** | **-42.71 GiB** | 2.024 / 2.025 |

*(197/197 CPU+Liger unit tests pass; 12-point RTX 6000 PRO sweep pending final run via `competition/bench_opt_meta.py`.)*

## How to reproduce

```bash
python competition/bench_opt_meta.py --repeats 3 --out /tmp/opt_meta_rtx6000pro
```
