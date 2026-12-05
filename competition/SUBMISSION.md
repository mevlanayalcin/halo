# opt-meta v4: Native Muse-Glimmer-30B Halo 1.3.0 Support, Packed Triton Kernels, Exact-Physics Selective GC (`1.6271x` Geomean, Peak `1.8217x`, `32k` 4x Context Unlock)

- **Track:** `opt-meta` (`sft-step-time`)
- **Model:** `meta-models/Muse-Glimmer-30B`
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.8xlarge`)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## What Changed and Why

1. **Text-only Liger FLCE + Lazy Argmax (`halo/model_loading/liger/cross_entropy.py`, `halo/models/families/muse_glimmer.py`):** Fixes upstream Liger crash on the `MuseGlimmerForConditionalGeneration` VLM wrapper, eliminates `[N, 202048]` dense logits materialization (`-42.71 GiB` at `32k` on B200), and skips unused vocab-argmax computation when `return_token_accuracy=False`.
2. **6 Fused Triton Kernels (`halo/kernels/muse_glimmer_fused.py`):** Zero-copy packed `fused_packed_silu_mul` (forward+backward directly on contiguous `[M, 2*I]`), `fused_muse_qk_norm_rope`, `fused_centered_rmsnorm_res_add_centered_rmsnorm`, `fused_centered_rmsnorm_res_add`, `fused_attn_gate_mul_sigmoid`, and `fused_centered_rmsnorm`.
3. **In-Place Zero-Extra-VRAM Packed Weights & Rank-Space LoRA Scaling:** Packs frozen `[W_gate; W_up]` MLP weights and `[W_q; W_k; W_v; W_gate]` attention weights in-place (`state_dict()` bit-identical), fuses all 3 LoRA `A` projections into one GEMM, and pre-scales rank-space activations (`ha * s` on `[M, r]` instead of `[M, D]`, eliminating 312 full-width broadcast kernels/step).
4. **Exact-Physics Dynamic Selective Gradient Checkpointing (`R^2 = 0.99999`, `<= 0.05 GiB` error across `1k–32k`):** Offloads frozen vision towers to CPU on text-only steps and dynamically uncheckpoints the exact tail `K` layers fitting inside `total_bytes - base_alloc - n_tokens*2*(L+6)*H - 4.0 GiB` with `per_full_bytes = 1.02 * n_tokens * 2 * (4H + 4Dq + 2Dkv + 2.5I)` (zero hardcoded GPU sizes, zero per-step CUDA syncs; works across H100/RTX 6000 PRO/H200/B200/B300).

## Verified 3-Repeat Interleaved Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Point | Base (`tok/s/GPU`) | **v4 Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Step-1 Loss Rel Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 1633.0 | **2485.0** | **1.5217x** | 59.07 | 65.64 | 4.21e-04 |
| seq 1k, batch 8 | 1571.0 | **2528.0** | **1.6092x** | 82.75 | 89.94 | 0.00e+00 |
| seq 2k, batch 1 | 1712.0 | **2890.0** | **1.6881x** | 62.45 | 75.56 | 4.16e-04 |
| seq 2k, batch 4 | 1555.0 | **2493.0** | **1.6032x** | 82.75 | 89.94 | 0.00e+00 |
| seq 4k, batch 1 | 1537.0 | **2800.0** | **1.8217x** | 69.22 | 89.74 | 0.00e+00 |
| seq 4k, batch 2 | 1532.0 | **2435.0** | **1.5894x** | 82.75 | 89.95 | 0.00e+00 |
| seq 8k, batch 1 | 1493.0 | **2349.0** | **1.5733x** | 82.75 | 89.85 | 0.00e+00 |
| seq 8k, batch 2 | OOM | **2170.0** | **Unlocked** | OOM | 90.27 | — |
| seq 16k, batch 1 | OOM | **2043.0** | **Unlocked** | OOM | 90.07 | — |
| seq 32k, batch 1 | OOM | **1764.0** | **Unlocked** | OOM | 90.53 | — |
| **7-Point Geometric Mean (`1k–8k`)** | **1574.7** | **2562.2** | **`1.6271x (+62.71%)`** | — | — | `0.00e+00` (5/7) |

### Version Progression (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Version | 7-Point Geomean | Peak (`4k b1` / `2k b1`) | Unlocked Base-OOM Points |
|---|---:|---:|---|
| v1 (FLCE + Triton norms) | `1.297x` | `1.34x` | `8k b2`, `16k b1` |
| v2 (Packed MLP/QKV + v2 selective GC) | `1.5221x` | `1.6108x` (`2k b1`) | `8k b2`, `16k b1`, `32k b1` (`1748 tok/s`) |
| v3 (Linear reserve + lazy argmax) | `1.5900x` | `1.7006x` (`4k b1`) | `8k b2`, `16k b1` (`32k b1` OOM by 1 layer) |
| **v4 (Exact-Physics Selective GC + Rank-Space LoRA)** | **`1.6271x`** | **`1.8217x` (`4k b1`)** | **`8k b2` (`2170`), `16k b1` (`2043`), `32k b1` (`1764`, `90.53 GiB`)** |

## Platforms used

- **Modal** (`modal`): B200 `8k–32k` VRAM & step-time verification (`-42.71 GiB` at `32k`) and Triton numerical parity testing.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.8xlarge`)**: Full 10-point 3-repeat interleaved benchmark sweeps (`v2 -> v3 -> v4`, `1.6271x` geomean, `1.8217x` peak, `32k b1` unlocked).

## Reproduction

```bash
python competition/bench_opt_meta.py --seqs 4096,8192 --repeats 3
```
