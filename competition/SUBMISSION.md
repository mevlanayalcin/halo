# Native `Muse-Glimmer-30B` Integration & Blackwell Optimization (`opt-meta` v8)

- **Track:** `opt-meta` (`sft-step-time`)
- **Model:** `meta-models/Muse-Glimmer-30B`
- **Category:** `sft-step-time`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `opt-meta`

## Summary

Adds first-class Halo 1.3.0 training support and SM120/Blackwell optimization for `meta-models/Muse-Glimmer-30B` (`0` edits to `scripts/benchmarks/reference/`), reaching **`1.7623x (+76.23%)`** geometric mean throughput across all 7 paired 3-repeat points (`1,587.1 -> 2,797.1 tok/s/GPU`, peak **`1.9780x` / `3,062.0 tok/s`** at `seq 4k, batch 1`, `30/30` head runs passing) while unlocking all 3 base-OOM long-context points through **`32k` (`1,802.0 tok/s`, `91.86 GiB`)** — a **4x context length unlock** on `1x NVIDIA RTX 6000 PRO 96 GB`.

## What Changed and Why

1. **Text-Only Liger FLCE + Lazy Argmax + Cached Head Eligibility (`halo/model_loading/liger/cross_entropy.py`, `halo/models/families/muse_glimmer.py`):** Fixes the upstream Liger crash on `MuseGlimmerForConditionalGeneration`, eliminates `[N, 202048]` dense logits materialization (`-42.71 GiB` at `32k` on B200), skips unused vocab-argmax when `return_token_accuracy=False`, and caches fused-head eligibility across steps.
2. **52-Layer Packed Frozen `[W_gate; W_up]` + `_FrozenPackedMLPReplayFn` + Transient `32k` Workspace Planner (`halo/models/families/muse_glimmer.py`, `halo/kernels/muse_glimmer_fused.py`):** Fixes `LigerSwiGLUMLP` hijack that had bypassed our packed MLP path, unlocking in-place zero-extra-VRAM `[W_gate; W_up]` GEMM + `fused_packed_silu_mul` across all 52 layers, eliminating 52 backward `cat`s and 51 `gate` clones, and reserving the exact `32k` transient replay workspace (`gu_ws = max(0, N * 2 * (4 * I) - 2.0 GiB)`, adding `0` overhead on `1k-8k` while eliminating `32k` OOM).
3. **Vectorized Token-Outer QK-Norm+RoPE & 6 Fused Triton Kernels (`halo/kernels/muse_glimmer_fused.py`):** Vectorized `constexpr` stride-1 token-outer `_qk_norm_rope_fwd/bwd_vec_kernel` cuts `cos`/`sin` loads by `34x` (`cos=1.0000000` parity), paired with `fused_packed_silu_mul`, `fused_centered_rmsnorm_res_add_centered_rmsnorm`, `fused_centered_rmsnorm_res_add`, `fused_attn_gate_mul_sigmoid`, and frozen-norm `grid=(N,)` SM saturation.
4. **SM120 Multi-Tensor `AdamWBF16` + Single-GPU Deferred Clip Scale (`halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/mode_setup.py`):** Enables 256-tensor batched launches on SM120 (`416 -> 2` kernel launches) and defers the clip coefficient directly into `_adam_bf16_sr_kernel`, eliminating the separate `_foreach_mul_` pass bit-for-bit.
5. **In-Place Packed QKVG, Zero-FP32-Copy `BF16SavedLoRA`, & 4-Band Dynamic Selective GC (`halo/models/families/muse_glimmer.py`):** Offloads frozen vision towers to CPU on text-only steps and partitions all 52 layers across dynamic memory bands (`FULL_GC`, `ATTN_GC+GU_REPLAY`, `ATTN_GC+MLP_LIVE`, `NO_GC`) with zero hardcoded GPU sizes and zero per-step CUDA syncs.

## Verified 3-Repeat Interleaved Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Point | Base (`tok/s/GPU`) | **v8 Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Step-1 Loss Rel Diff | Last Loss Rel Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 1644.0 | **2698.0** | **1.6411x** | 59.07 | 65.22 | 4.21e-04 | 1.21e-03 |
| seq 1k, batch 8 | 1583.0 | **2815.0** | **1.7783x** | 82.75 | 89.71 | 0.00e+00 | 1.94e-03 |
| seq 2k, batch 1 | 1725.0 | **3004.0** | **1.7414x** | 62.45 | 74.72 | 4.16e-04 | 1.00e-03 |
| seq 2k, batch 4 | 1569.0 | **2767.0** | **1.7635x** | 82.75 | 89.71 | 0.00e+00 | 4.94e-04 |
| seq 4k, batch 1 | 1548.0 | **3062.0** | **1.9780x** | 69.22 | 91.20 | 4.75e-04 | 5.08e-04 |
| seq 4k, batch 2 | 1545.0 | **2693.0** | **1.7430x** | 82.75 | 89.71 | 0.00e+00 | 2.00e-03 |
| seq 8k, batch 1 | 1506.0 | **2573.0** | **1.7085x** | 82.75 | 89.71 | 0.00e+00 | 2.01e-03 |
| seq 8k, batch 2 | OOM | **2308.0** | **Unlocked** | OOM | **90.83** | -- | -- |
| seq 16k, batch 1 | OOM | **2158.0** | **Unlocked** | OOM | **90.84** | -- | -- |
| seq 32k, batch 1 | OOM | **1802.0** | **Unlocked** | OOM | **91.86** | -- | -- |
| **7-Point Geometric Mean (`1k-8k`)** | **1587.1** | **2797.1** | **`1.7623x (+76.23%)`** | -- | -- | `0.00e+00` (4/7) | max `2.01e-03` |

### Version Progression (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Version | 7-Point Geomean | Peak (`4k b1` / `2k b1`) | Unlocked Base-OOM Points |
|---|---:|---:|---|
| v1 (FLCE + Triton norms) | `1.297x` | `1.34x` | `8k b2`, `16k b1` |
| v2 (Packed MLP/QKV + v2 selective GC) | `1.5221x` | `1.6108x` (`2k b1`) | `8k b2`, `16k b1`, `32k b1` (`1748`) |
| v3 (Linear reserve + lazy argmax) | `1.5900x` | `1.7006x` (`4k b1`) | `8k b2`, `16k b1` |
| v4 (Exact-Physics Selective GC + Rank-Space LoRA) | `1.6271x` | `1.8217x` (`4k b1`) | `8k b2` (`2170`), `16k b1` (`2043`), `32k b1` (`1764`) |
| v5 (QKVG Unpin + Rank-Space `o_proj`) | `1.6552x` | `1.8740x` (`4k b1`) | `8k b2` (`2216`), `16k b1` (`2086`), `32k b1` (`1800`) |
| v6b (`BF16SavedLoRA` + Frozen Norm `grid=(N,)` + 4-Band GC) | `1.7079x` | `1.9393x` (`4k b1`, `3,002`) | `8k b2` (`2242.5`), `16k b1` (`2102.0`), `32k b1` (`1790.0`) |
| **v8 (52L Packed MLP Replay + SM120 AdamWBF16 + Deferred Clip + Vec QK-RoPE + `32k gu_ws`)** | **`1.7623x`** | **`1.9780x` (`4k b1`, `3,062`)** | **`8k b2` (`2308.0`), `16k b1` (`2158.0`), `32k b1` (`1802.0`)** |

## Platforms used

- **Modal** (`modal`): B200 `8k-32k` VRAM & step-time verification (`-42.71 GiB` at `32k`) and Triton numerical parity testing.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.12xlarge` single-GPU pinned)**: Full 10-point 3-repeat interleaved benchmark sweeps (`v2 -> v3 -> v4 -> v5 -> v6b -> v8`, `1.7623x` geomean, `1.9780x` peak / `3,062 tok/s`, all 10/10 points zero-OOM including `32k b1` at `91.86 GiB`).

## Reproduction

```bash
python competition/bench_opt_meta.py --seqs 4096,8192 --repeats 3
```
