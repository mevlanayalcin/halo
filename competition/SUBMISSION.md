# opt-meta: Native Muse-Glimmer-30B Halo Integration & Fused Triton Kernels

- **Track:** `opt-meta`
- **Model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Hardware:** `1x RTX 6000 PRO` (plus B200 VRAM audit)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## What changed and why

Upstream Halo (`37fee13f`) lacked native Muse-Glimmer-30B model-family support and crashed when `use_liger_kernel=true` ran against the VLM wrapper (`MuseGlimmerForConditionalGeneration`). This branch adds:

1. **Text-only Liger integration & chunked FLCE (`halo/models/families/muse_glimmer.py`, `halo/models/head_transform.py`)**: avoids materializing full `[B, S, V]` BF16 logits, cutting peak VRAM by **-42.71 GiB at 32k** on B200 (`126.90 -> 84.19 GiB`) and unlocking long-context training on single-GPU 96–102 GB hardware.
2. **5 fused Triton kernels (`halo/kernels/muse_glimmer_fused.py`)**: fused QK-Norm+RoPE, fused CenteredRMSNorm+Residual, fused Attention Gate×Sigmoid, fused CenteredRMSNorm, and fused SiLU×Mul.
3. **Packing, segment markers, and Ulysses CP registration (`halo/models/segment_markers.py`, `halo/distributed/context_parallel/families.py`)**.

## Verified Results (`1x RTX 6000 PRO`, 3 Interleaved Repeats)

- **Paired geometric mean:** `1509.8 -> 1958.6 tok/s/GPU` (**`1.297x`**)

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Loss Rel Diff |
|---|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | 1660.0 | **1836.0** | **1.106x** | 59.07 -> 56.58 GiB | 4.21e-04 |
| `seq 1k, batch 8` | 1583.0 | **2215.0** | **1.399x** | 82.75 -> 62.82 GiB | 0.00e+00 |
| `seq 2k, batch 1` | 1520.0 | **1789.0** | **1.177x** | 62.46 -> 57.49 GiB | 4.16e-04 |
| `seq 2k, batch 4` | 1379.0 | **1859.0** | **1.348x** | 82.77 -> 62.88 GiB | 0.00e+00 |
| `seq 4k, batch 1` | 1478.0 | **1977.0** | **1.338x** | 69.24 -> 59.27 GiB | 4.75e-04 |
| `seq 4k, batch 2` | 1482.0 | **2040.0** | **1.377x** | 82.78 -> 62.85 GiB | 0.00e+00 |
| `seq 8k, batch 1` | 1482.0 | **2027.0** | **1.368x** | 82.82 -> 62.88 GiB | 0.00e+00 |
| `seq 8k, batch 2` | OOM | **2010.0** | unlocked | OOM -> 70.08 GiB | - |
| `seq 16k, batch 1` | OOM | **1951.0** | unlocked | OOM -> 70.21 GiB | - |
| `seq 32k, batch 1` | OOM | **1854.0** | unlocked | OOM -> 85.23 GiB | - |

### Additional B200 VRAM Verification (`8k–32k`, batch 1)

| Sequence Length | Base (no-Liger fallback) | Head (`opt-meta`) | Peak VRAM Delta |
|---|---:|---:|---:|
| `8k` | `5,715 tok/s`, `63.1 GiB` | `5,926 tok/s`, `52.4 GiB` | **-10.68 GiB** |
| `16k` | `5,404 tok/s`, `84.4 GiB` | `5,610 tok/s`, `63.1 GiB` | **-21.36 GiB** |
| `32k` | `4,740 tok/s`, `126.90 GiB` | `4,917 tok/s`, `84.19 GiB` | **-42.71 GiB** |

## How to reproduce

```bash
python competition/bench_opt_meta.py --seqs 4096,8192 --repeats 3
# Full 10-point 1k..32k sweep (70 min on 1x RTX 6000 PRO):
# python competition/bench_opt_meta.py --seqs 1024,2048,4096,8192,16384,32768 --repeats 3 --out /tmp/opt_meta_results.json
```
## Platforms used

- **Modal** (`modal`): `1x NVIDIA B200` `8k–32k` VRAM and step-time verification (`-42.71 GiB` peak VRAM delta at `32k`) and Triton numerical parity testing.
- **NVIDIA RTX 6000 PRO (96 GB)**: full 10-point `1k–32k` 3-repeat sweep (`1.368x` at `8k x 1`, unlocking `8k x 2`, `16k x 1`, `32k x 1`).
