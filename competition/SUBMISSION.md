# opt-meta v6b: Native Muse-Glimmer-30B Halo 1.3.0 Support, BF16SavedLoRA, 4-Band ATTN_GC+MLP_LIVE Selective GC & Packed Triton Kernels (`1.7079x` Geomean, Peak `1.9393x` / `3,002 tok/s`, `32k` 4x Context Unlock)

- **Track:** `opt-meta` (`sft-step-time`)
- **Model:** `meta-models/Muse-Glimmer-30B`
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.12xlarge` single-GPU pinned)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## What Changed and Why

1. **Text-only Liger FLCE + Lazy Argmax + Cached Head Eligibility (`halo/model_loading/liger/cross_entropy.py`, `halo/models/families/muse_glimmer.py`):** Fixes upstream Liger crash on the `MuseGlimmerForConditionalGeneration` VLM wrapper, eliminates `[N, 202048]` dense logits materialization (`-42.71 GiB` at `32k` on B200), skips unused vocab-argmax computation when `return_token_accuracy=False`, and caches fused-head eligibility across steps.
2. **6 Fused Triton Kernels + Frozen-Norm `grid=(N,)` Saturation (`halo/kernels/muse_glimmer_fused.py`):** Zero-copy packed `fused_packed_silu_mul` (forward+backward directly on contiguous `[M, 2*I]`), `fused_muse_qk_norm_rope`, `fused_centered_rmsnorm_res_add_centered_rmsnorm`, `fused_centered_rmsnorm_res_add`, `fused_attn_gate_mul_sigmoid`, and `fused_centered_rmsnorm`. When norm weights are frozen (`compute_dw=False` under LoRA), backward launches `grid=(N,)` directly instead of persistent SM-capped reduction loops.
3. **In-Place Packed Weights, QKVG Storage Unpin, & Zero-FP32-Copy `BF16SavedLoRA` (`halo/models/families/muse_glimmer.py`):** Packs frozen `[W_gate; W_up]` MLP weights and `[W_q; W_k; W_v; W_gate]` attention weights in-place (`state_dict()` bit-identical), clones `gate` out of the packed `[M, 2*Dq + 2*Dkv]` QKVG storage so autograd frees the parent QKV tensor immediately, fuses all 3 LoRA `A` projections into one GEMM, pre-scales rank-space activations (`ha * s` on `[M, r]`), and eliminates redundant FP32 activation copies in LoRA backward (`BF16SavedLoRA`).
4. **4-Band `ATTN_GC + MLP_LIVE` Dynamic Selective Gradient Checkpointing (`safety=3.6 GiB`, `attngc_scale=1.06`):** Offloads frozen vision towers to CPU on text-only steps and partitions decoder layers across dynamic bands (`FULL_GC`, `ATTN_GC + MLP_LIVE`, `NO_GC`). Keeping frozen-weight MLP activations live preserves `82.5%` of layer GEMM FLOPs at a fraction of full-layer VRAM cost (`1.35*H + 2.0*I` bf16), fitting across `1k-32k` with zero hardcoded GPU sizes and zero per-step CUDA syncs.

## Verified 3-Repeat Interleaved Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Point | Base (`tok/s/GPU`) | **v6b Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Step-1 Loss Rel Diff | Last Loss Rel Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 1627.0 | **2518.0** | **1.5476x** | 59.07 | 65.18 | 4.21e-04 | 1.81e-03 |
| seq 1k, batch 8 | 1586.0 | **2737.0** | **1.7257x** | 82.75 | 88.61 | 0.00e+00 | 0.00e+00 |
| seq 2k, batch 1 | 1724.0 | **2936.0** | **1.7030x** | 62.45 | 74.65 | 4.16e-04 | 0.00e+00 |
| seq 2k, batch 4 | 1571.0 | **2685.0** | **1.7091x** | 82.75 | 88.61 | 0.00e+00 | 0.00e+00 |
| seq 4k, batch 1 | 1548.0 | **3002.0** | **1.9393x** | 69.22 | 91.99 | 0.00e+00 | 5.08e-04 |
| seq 4k, batch 2 | 1546.0 | **2616.0** | **1.6921x** | 82.75 | 88.61 | 0.00e+00 | 5.01e-04 |
| seq 8k, batch 1 | 1507.0 | **2504.0** | **1.6616x** | 82.75 | 88.51 | 0.00e+00 | 5.04e-04 |
| seq 8k, batch 2 | OOM | **2242.5** | **Unlocked** | OOM | **88.98** | -- | -- |
| seq 16k, batch 1 | OOM | **2102.0** | **Unlocked** | OOM | **88.78** | -- | -- |
| seq 32k, batch 1 | OOM | **1790.0** | **Unlocked** | OOM | **90.28** | -- | -- |
| **7-Point Geometric Mean (`1k-8k`)** | **1585.7** | **2708.2** | **`1.7079x (+70.79%)`** | -- | -- | `0.00e+00` (5/7) | `0.00e+00` (3/7) |

### Version Progression (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Version | 7-Point Geomean | Peak (`4k b1` / `2k b1`) | Unlocked Base-OOM Points |
|---|---:|---:|---|
| v1 (FLCE + Triton norms) | `1.297x` | `1.34x` | `8k b2`, `16k b1` |
| v2 (Packed MLP/QKV + v2 selective GC) | `1.5221x` | `1.6108x` (`2k b1`) | `8k b2`, `16k b1`, `32k b1` (`1748 tok/s`) |
| v3 (Linear reserve + lazy argmax) | `1.5900x` | `1.7006x` (`4k b1`) | `8k b2`, `16k b1` |
| v4 (Exact-Physics Selective GC + Rank-Space LoRA) | `1.6271x` | `1.8217x` (`4k b1`) | `8k b2` (`2170`), `16k b1` (`2043`), `32k b1` (`1764`, `90.53 GiB`) |
| v5 (QKVG Unpin `gate.clone()` + Rank-Space `o_proj`) | `1.6552x` | `1.8740x` (`4k b1`) | `8k b2` (`2216`, `89.14 GiB`), `16k b1` (`2086`, `88.95 GiB`), `32k b1` (`1800`, `89.97 GiB`) |
| **v6b (`BF16SavedLoRA` + Frozen Norm `grid=(N,)` + 4-Band `ATTN_GC+MLP_LIVE`)** | **`1.7079x`** | **`1.9393x` (`4k b1`, `3,002 tok/s`)** | **`8k b2` (`2242.5`, `88.98 GiB`), `16k b1` (`2102.0`, `88.78 GiB`), `32k b1` (`1790.0`, `90.28 GiB`)** |

## Platforms used

- **Modal** (`modal`): B200 `8k-32k` VRAM & step-time verification (`-42.71 GiB` at `32k`) and Triton numerical parity testing.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.12xlarge` single-GPU pinned)**: Full 10-point 3-repeat interleaved benchmark sweeps (`v2 -> v3 -> v4 -> v5 -> v6b`, `1.7079x` geomean, `1.9393x` peak / `3,002 tok/s`, `32k b1` unlocked at `90.28 GiB`).

## Reproduction

```bash
python competition/bench_opt_meta.py --seqs 4096,8192 --repeats 3
```
