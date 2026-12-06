# opt-meta v5: Native Muse-Glimmer-30B Halo 1.3.0 Support, Packed Triton Kernels, QKVG Unpin & Exact-Physics Selective GC (`1.6552x` Geomean, Peak `1.8740x`, `32k` 4x Context Unlock at `89.97 GiB`)

- **Track:** `opt-meta` (`sft-step-time`)
- **Model:** `meta-models/Muse-Glimmer-30B`
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.12xlarge` single-GPU pinned)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## What Changed and Why

1. **Text-only Liger FLCE + Lazy Argmax + Cached Head Eligibility (`halo/model_loading/liger/cross_entropy.py`, `halo/models/families/muse_glimmer.py`):** Fixes upstream Liger crash on the `MuseGlimmerForConditionalGeneration` VLM wrapper, eliminates `[N, 202048]` dense logits materialization (`-42.71 GiB` at `32k` on B200), skips unused vocab-argmax computation when `return_token_accuracy=False`, and caches fused-head eligibility across steps.
2. **6 Fused Triton Kernels (`halo/kernels/muse_glimmer_fused.py`):** Zero-copy packed `fused_packed_silu_mul` (forward+backward directly on contiguous `[M, 2*I]`), `fused_muse_qk_norm_rope`, `fused_centered_rmsnorm_res_add_centered_rmsnorm`, `fused_centered_rmsnorm_res_add`, `fused_attn_gate_mul_sigmoid`, and `fused_centered_rmsnorm`.
3. **In-Place Zero-Extra-VRAM Packed Weights, QKVG Storage Unpin (`gate.clone()`), & Rank-Space LoRA Scaling (`qkv` + `o_proj`):** Packs frozen `[W_gate; W_up]` MLP weights and `[W_q; W_k; W_v; W_gate]` attention weights in-place (`state_dict()` bit-identical), clones `gate` out of the packed `[M, 2*Dq + 2*Dkv]` QKVG storage so autograd frees the parent QKV tensor immediately (`-0.55*Dq` saved per uncheckpointed layer = `-0.46` to `-1.13 GiB` empirically), fuses all 3 LoRA `A` projections into one GEMM, and pre-scales rank-space activations (`ha * s` on `[M, r]` instead of `[M, D]`) across both QKV and `o_proj`.
4. **Exact-Physics Dynamic Selective Gradient Checkpointing Calibrated for QKVG Unpin (`safety=3.4 GiB`, `<= 0.09 GiB` error across `1k–32k`):** Offloads frozen vision towers to CPU on text-only steps and dynamically uncheckpoints the exact tail `K` layers fitting inside spare VRAM using `per_full_bytes = 1.02 * n_tokens * 2 * (4H + 3.45*Dq + 2*Dkv + 2.5*I)` (zero hardcoded GPU sizes, zero per-step CUDA syncs; works across H100/RTX 6000 PRO/H200/B200/B300).

## Verified 3-Repeat Interleaved Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Point | Base (`tok/s/GPU`) | **v5 Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Step-1 Loss Rel Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 1665.0 | **2562.0** | **1.5387x** | 59.07 | 65.18 | 4.21e-04 |
| seq 1k, batch 8 | 1593.0 | **2608.0** | **1.6372x** | 82.75 | 89.88 | 0.00e+00 |
| seq 2k, batch 1 | 1737.0 | **2968.0** | **1.7087x** | 62.45 | 74.65 | 4.16e-04 |
| seq 2k, batch 4 | 1577.0 | **2571.0** | **1.6303x** | 82.75 | 89.88 | 0.00e+00 |
| seq 4k, batch 1 | 1556.0 | **2916.0** | **1.8740x** | 69.22 | 89.54 | 0.00e+00 |
| seq 4k, batch 2 | 1553.0 | **2511.0** | **1.6169x** | 82.75 | 89.88 | 0.00e+00 |
| seq 8k, batch 1 | 1513.0 | **2422.0** | **1.6008x** | 82.75 | 89.78 | 0.00e+00 |
| seq 8k, batch 2 | OOM | **2216.0** | **Unlocked** | OOM | **89.14** | — |
| seq 16k, batch 1 | OOM | **2086.0** | **Unlocked** | OOM | **88.95** | — |
| seq 32k, batch 1 | OOM | **1800.0** | **Unlocked** | OOM | **89.97** | — |
| **7-Point Geometric Mean (`1k–8k`)** | **1597.6** | **2644.4** | **`1.6552x (+65.52%)`** | — | — | `0.00e+00` (5/7) |

### Version Progression (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Version | 7-Point Geomean | Peak (`4k b1` / `2k b1`) | Unlocked Base-OOM Points |
|---|---:|---:|---|
| v1 (FLCE + Triton norms) | `1.297x` | `1.34x` | `8k b2`, `16k b1` |
| v2 (Packed MLP/QKV + v2 selective GC) | `1.5221x` | `1.6108x` (`2k b1`) | `8k b2`, `16k b1`, `32k b1` (`1748 tok/s`) |
| v3 (Linear reserve + lazy argmax) | `1.5900x` | `1.7006x` (`4k b1`) | `8k b2`, `16k b1` |
| v4 (Exact-Physics Selective GC + Rank-Space LoRA) | `1.6271x` | `1.8217x` (`4k b1`) | `8k b2` (`2170`), `16k b1` (`2043`), `32k b1` (`1764`, `90.53 GiB`) |
| **v5 (QKVG Unpin `gate.clone()` + Rank-Space `o_proj` + Recalibrated GC)** | **`1.6552x`** | **`1.8740x` (`4k b1`)** | **`8k b2` (`2216`, `89.14 GiB`), `16k b1` (`2086`, `88.95 GiB`), `32k b1` (`1800`, `89.97 GiB`)** |

## Platforms used

- **Modal** (`modal`): B200 `8k–32k` VRAM & step-time verification (`-42.71 GiB` at `32k`) and Triton numerical parity testing.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.12xlarge` single-GPU pinned)**: Full 10-point 3-repeat interleaved benchmark sweeps (`v2 -> v3 -> v4 -> v5`, `1.6552x` geomean, `1.8740x` peak, `32k b1` unlocked at `89.97 GiB`).

## Reproduction

```bash
python competition/bench_opt_meta.py --seqs 4096,8192 --repeats 3
```
