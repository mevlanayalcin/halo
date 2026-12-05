# opt-meta: Native Muse-Glimmer-30B Halo Integration, Packed Triton Kernels & Dynamic Selective GC

- **Track:** `opt-meta`
- **Model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Hardware:** `1x RTX 6000 PRO` (AWS SageMaker `ml.g7e.8xlarge`, plus `1x B200` Modal VRAM audit)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## What changed and why

Upstream Halo (`37fee13f`) lacked native Muse-Glimmer-30B model-family support and crashed when `use_liger_kernel=true` ran against the VLM wrapper (`MuseGlimmerForConditionalGeneration`). This branch adds five compounding optimizations while preserving exact numerical parity (`step1_loss_rel_diff <= 4.21e-04`, `0.00e+00` on 5/7 points) and exact checkpoint `state_dict` compatibility:

1. **Text-only Liger integration & chunked FLCE (`halo/models/families/muse_glimmer.py`, `halo/models/head_transform.py`)**: patches the language decoder directly and avoids materializing full `[B, S, V]` BF16 logits, cutting peak VRAM by **-42.71 GiB at 32k** on B200 (`126.90 -> 84.19 GiB`) and unlocking `8k b2`, `16k b1`, and `32k b1` on a single 96 GB RTX 6000 PRO where base OOMs.
2. **6 fused Triton kernels (`halo/kernels/muse_glimmer_fused.py`)**: zero-copy packed `fused_packed_silu_mul` (forward + backward operating directly on contiguous `[M, 2*I]` without splitting/concatenating), fused QK-Norm+RoPE, fused CenteredRMSNorm+Residual, fused Attention Gate×Sigmoid, fused CenteredRMSNorm, and fused SiLU×Mul.
3. **In-place zero-extra-VRAM packed frozen projections (`halo/models/families/muse_glimmer.py`)**: concatenates frozen `[W_gate; W_up]` MLP weights and `[W_q; W_k; W_v; W_gate]` attention weights into single contiguous GEMMs with differentiable fused LoRA `A_qkv` projection while keeping `state_dict()` exact via views.
4. **Frozen vision-tower CPU offload + VRAM-budgeted dynamic selective gradient checkpointing**: moves unused frozen vision weights off GPU during text-only SFT and caches per-`n_tokens` uncheckpointed tail layer count `K` once (zero per-step CUDA syncs), trading unused VRAM headroom on `1k–8k` for massive backward compute savings (`1.297x -> 1.522x` geomean) while automatically dropping `K -> 0` at `16k–32k` to fit `32k` in `90.53 GiB`.
5. **Packing, segment markers, and Ulysses CP registration (`halo/models/segment_markers.py`, `halo/distributed/context_parallel/families.py`)**.

## Verified Results (`1x RTX 6000 PRO`, 3 Interleaved Repeats)

- **Paired geometric mean (7 points, `1k–8k`):** `1581.0 -> 2406.4 tok/s/GPU` (**`1.5221x`**, peak **`1.6108x`** at `seq 2k, batch 1`; up from `1.297x` v1 before packed GEMMs & selective GC)
- **OOM unlocks:** `seq 8k, batch 2` (`2114.0 tok/s`), `seq 16k, batch 1` (`1989.0 tok/s`), and `seq 32k, batch 1` (`1748.0 tok/s`, **4x max context length**) on 1x 96 GB GPU.

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Loss Rel Diff |
|---|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | 1654.0 | **2506.0** | **1.5151x** | 59.07 -> 65.64 GiB | 4.21e-04 |
| `seq 1k, batch 8` | 1574.0 | **2375.0** | **1.5089x** | 82.75 -> 77.22 GiB | 0.00e+00 |
| `seq 2k, batch 1` | 1719.0 | **2769.0** | **1.6108x** | 62.45 -> 73.44 GiB | 4.16e-04 |
| `seq 2k, batch 4` | 1559.0 | **2339.0** | **1.5003x** | 82.75 -> 77.22 GiB | 0.00e+00 |
| `seq 4k, batch 1` | 1541.0 | **2404.0** | **1.5600x** | 69.22 -> 74.89 GiB | 0.00e+00 |
| `seq 4k, batch 2` | 1535.0 | **2286.0** | **1.4893x** | 82.75 -> 77.22 GiB | 0.00e+00 |
| `seq 8k, batch 1` | 1496.0 | **2206.0** | **1.4746x** | 82.75 -> 77.12 GiB | 0.00e+00 |
| `seq 8k, batch 2` | OOM | **2114.0** | unlocked | OOM -> 81.79 GiB | - |
| `seq 16k, batch 1` | OOM | **1989.0** | unlocked | OOM -> 81.59 GiB | - |
| `seq 32k, batch 1` | OOM | **1748.0** | unlocked | OOM -> 90.53 GiB | - |

### Additional B200 VRAM Verification (`8k–32k`, batch 1)

| Sequence Length | Base (no-Liger fallback) | Head (`opt-meta`) | Peak VRAM Delta |
|---|---:|---:|---:|
| `8k` | `5,715 tok/s`, `63.1 GiB` | `5,926 tok/s`, `52.4 GiB` | **-10.68 GiB** |
| `16k` | `5,404 tok/s`, `84.4 GiB` | `5,610 tok/s`, `63.1 GiB` | **-21.36 GiB** |
| `32k` | `4,740 tok/s`, `126.90 GiB` | `4,917 tok/s`, `84.19 GiB` | **-42.71 GiB** |

## How to reproduce

```bash
python competition/bench_opt_meta.py --seqs 4096,8192 --repeats 3
# Full 10-point 1k..32k sweep (38 min on 1x RTX 6000 PRO):
# python competition/bench_opt_meta.py --seqs 1024,2048,4096,8192,16384,32768 --repeats 3 --out /tmp/opt_meta_results.json
```

## Platforms used

- **Modal** (`modal`): `1x NVIDIA B200` `8k–32k` VRAM and step-time verification (`-42.71 GiB` peak VRAM delta at `32k`) and Triton numerical parity testing.
- **NVIDIA RTX 6000 PRO (96 GB, AWS SageMaker `ml.g7e.8xlarge`)**: full 10-point `1k–32k` 3-repeat interleaved sweep (`1.5221x` geomean across all 7 paired points, peak `1.6108x`, unlocking `8k x 2`, `16k x 1`, and `32k x 1`).
