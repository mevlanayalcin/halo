- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-meta`

# opt-meta: SM120 Hybrid FP8-Fwd + NVFP4-Bwd + Fused SiLU-Down LoRA on Muse-Glimmer-30B (`2.905x` Geomean, `16k` & `32k` Unlocked)

- **Track:** `opt-meta`
- **Reference row:** `muse-glimmer-30b-sft-lora-1gpu` (`meta-models/Muse-Glimmer-30B`, LoRA `r=64`, `383.4M` trainable params)
- **Base commit:** `d18283633f241412d888c2d9a3c3858698be38bd` (Halo `1.3.0`, `0` edits to `scripts/benchmarks/reference/`)
- **Measured code commit:** `189b55563aca0d842090beacf31427445b80a902` (follow-up commits update `competition/` docs & `result.json` and remove superseded pre-rebase `competition/` bench/recipe/verify files; `0` changes outside `competition/`)
- **Hardware & image:** `1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
- **Best-use tracks:** `modal`, `lovable`

## Verified Official 3-Repeat Results (`compare.py --repeats 3`, `RC=0`, `49/49` Checks PASS)

| Point | Base (`tok/s/GPU`) | Head (`tok/s/GPU`) | Speedup | Base VRAM | Head VRAM | Official Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq 1k, batch 1` | `1,385.0` | **`3,901.2`** | **`2.817x`** | `61.0 GiB` | `61.2 GiB` | ALL 7/7 PASS |
| `seq 1k, batch 8` | `1,362.3` | **`3,994.1`** | **`2.932x`** | `84.7 GiB` | `84.4 GiB` | ALL 7/7 PASS |
| `seq 2k, batch 1` | `1,495.9` | **`4,542.7`** | **`3.037x`** | `64.4 GiB` | `66.0 GiB` | ALL 7/7 PASS |
| `seq 2k, batch 5` | `1,322.8` | **`3,664.7`** | **`2.770x`** | `91.5 GiB` | `84.1 GiB` | ALL 7/7 PASS |
| `seq 4k, batch 1` | `1,343.9` | **`4,469.7`** | **`3.326x`** | `71.2 GiB` | `85.9 GiB` | ALL 7/7 PASS |
| `seq 4k, batch 2` | `1,332.8` | **`3,740.7`** | **`2.807x`** | `84.7 GiB` | `84.3 GiB` | ALL 7/7 PASS |
| `seq 8k, batch 1` | `1,303.7` | **`3,513.2`** | **`2.695x`** | `84.7 GiB` | `84.2 GiB` | ALL 7/7 PASS |
| `seq 16k, batch 1` | `OOM` | **`2,861.4`** | **Unlocked (3/3)** | `OOM` | `85.5 GiB` | Head-only unlock |
| `seq 32k, batch 1` | `OOM` | **`2,000.0`** | **Unlocked (3/3)** | `OOM` | `88.1 GiB` | Head-only unlock |
| **Geomean (7/7 paired)** | **`1,362.5`** | **`3,958.8`** | **`2.905x (+190.5%)`** | — | — | **`7/7` outside noise, `49/49` PASS** |

## Optimization Architecture (Zero Custom Env Vars, `13` Source Files)

1. **Hybrid FP8-Forward + SM120 NVFP4-Backward (`halo/kernels/sm120_nvfp4_linear.py`)**:
   - Forward runs exact FP8 E4M3 (`torch._scaled_mm`) across all 52 MLP and 52 Attention (`qkvg_proj`, `o_proj`) projections, preserving tight `step1_loss` and `loss_mean` well within official tolerances (whereas pure W4A4 NVFP4 forward accumulates `+6.9%` `step1_loss` drift across 52 dense layers).
   - Backward `dX` runs SM120 `BlockWise1x16` NVFP4 (`F.scaled_mm`, `2.0x` Tensor Core throughput vs FP8) using a single-pass Triton atomic-absmax quantizer (`_absmax_bf16_atomic_kernel` + `_quant_nvfp4_swizzled_from_amax_kernel`, zero `[M, K]` temp memory, dynamic scale spanning `1e-5..50.0` without subnormal underflow).
   - Frees BF16 base weights after dual-packing (`free_bf16=True`) and offloads unused frozen `vision_tower`/`vision_adapter`/`vision_projection` to CPU on text-only runs, cutting base weight VRAM from `56.18 GiB` to `42.36 GiB` (`-13.82 GiB`).
2. **Fused `SiLU-Mul + Rowwise FP8 Quant + Stateless Philox Dropout + Hybrid DownProj` (`_SM120FusedSiluDownLoRA`)**:
   - Recomputes `act_dp` and dropout mask from a 4-byte GPU Philox seed during backward, saving `8.1 GiB` at `4096x1` and `16.2 GiB` at `8192x1` with zero precision loss.
3. **Fused Packed `[Q; K; V; Gate]` + In-Place QKV LoRA `addmm_` (`_SM120QKVGWithLoRA`)**:
   - Eliminates 3 separate projection launches per layer across 52 layers.
4. **6 Fused Triton Kernels (`halo/kernels/muse_glimmer_fused.py`, `halo/models/families/muse_glimmer.py`)**:
   - Fused `CenteredRMSNorm`, fused residual-add + `CenteredRMSNorm`, fused QK-Norm + `qk_scale_factor` + optional RoPE, fused attention output sigmoid gating, fused packed SiLU-mul, and `C=1024` chunked frozen-head CE with exact `20.0` tanh softcapping.
5. **Calibrated Dynamic Selective Gradient Checkpointing + SM120 Multi-Tensor `AdamWBF16`**:
   - VRAM-budgeted `ATTN_GC` (`preserve_rng_state=True`, accounting for `AdamWBF16` states and `6.2 GiB` safety reserve) uncheckpoints layers safely on `1k..8k` and smoothly unlocks `16384x1` (`2,861.4 tok/s @ 85.5 GiB`) and `32768x1` (`2,000.0 tok/s @ 88.1 GiB`) with `0` OOMs.
   - Enables SM120 `(12, 0)` multi-tensor `AdamWBF16` (`halo/optimizers/adamw_bf16.py`) and single-GPU device-resident deferred grad-norm clipping (`grad_clipping.py`, `mode_setup.py`).
   - Verified `46/46` PASS on `tests/cpu/models/test_muse_glimmer_support.py` and `tests/cpu/models/test_muse_glimmer_image_rows.py`.

## Platforms used

- **Modal** (`modal`): ran `1x NVIDIA B200` long-context `8k-32k` VRAM profiling and Triton numerical parity verification (~1.2 GPU-hr).
- **Lovable** (`lovable`): interactive 14-track telemetry, benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## How to reproduce

```bash
# Single-point smoke verification (~3 min)
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1

# Full official 9-point 3-repeat sweep (~152 min on 1x RTX PRO 6000 in blackwell-1.3.0)
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07
