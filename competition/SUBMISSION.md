# Fused GPT-OSS MoE Grouped-GEMM Bias+GLU & Bias+Weighted-Unpermute (`opt-gpt-oss`)

Optimizes `openai/gpt-oss-20b` Expert-Parallel SFT (`gpt-oss-20b-sft-ep2`) on `2x NVIDIA B200` by fusing interleaved MoE projections, clamped-SwiGLU, and `down_proj_bias` weighted unpermute into Blackwell-tuned atomic-free Triton kernels while preserving bit-accurate BF16 bias rounding parity.

## Key Changes

1. **Single Interleaved `gate_up_proj` Grouped GEMM + Fused Bias+Clamped-SwiGLU (`halo/kernels/gpt_oss_fused_moe.py`, `halo/distributed/expert_parallel/families/gpt_oss.py`):**
   - Eliminates splitting `gate_up_proj` into two separate grouped GEMMs and removes separate expert bias gather/add materializations.
   - Blackwell B200 occupancy tuning (`_FWD_BLOCK_I=512`, `_BWD_BLOCK_I=256`, `max_split_r=64`, `num_warps=8`) with atomic-free segment-reduced bias backward and exact BF16 bias rounding before GLU.
2. **Fused `down_proj_bias` + Weighted Unpermute (`fused_moe_bias_weighted_unpermute`):**
   - Fuses `down_proj_bias` addition directly into weighted expert output unpermute with exact BF16 rounding and atomic-free bias gradient reduction (`0.00e+00` dx/db error vs reference).
3. **Opt-in `GptOssForCausalLM` Fused Linear Cross-Entropy (`halo/models/families/gpt_oss.py`):**
   - Eliminates the `[B*S, 201088]` logits tensor when enabled (`HALO_GPTOSS_FUSED_HEAD_LOSS=1`), preserving exact MoE `load_balancing_loss_func` auxiliary loss; kept opt-in (`0` by default) so `1k–16k` retain peak cuBLAS `lm_head` throughput.

## Official Benchmark Results (`gpt-oss-20b-sft-ep2`, `2x NVIDIA B200`, 3 Interleaved Repeats)

- **Headline geometric-mean throughput (9/10 fitting points):** `19,681.0` -> **`20,215.9 tok/s/GPU`** (**`1.0272x = +2.72%`**, 8 points outside noise).
- **Checks passed on every repeat:** `finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean`.

| Point | Base (`tok/s/GPU`) | Head (`tok/s/GPU`) | Speedup | Peak GiB (Base/Head) | Checks |
|---|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 5,006.1 | **5,345.4** | 1.000 (noise) | 81.7 / 81.7 | 7/7 ok |
| `seq 1k, batch 16` | 29,484.3 | **30,416.7** | **1.032x** | 138.7 / 138.7 | 7/7 ok |
| `seq 2k, batch 1` | 11,217.0 | **11,798.6** | **1.052x** | 81.7 / 81.7 | 7/7 ok |
| `seq 2k, batch 8` | 29,320.4 | **30,115.9** | **1.027x** | 138.7 / 138.7 | 7/7 ok |
| `seq 4k, batch 1` | 18,936.7 | **19,607.2** | **1.035x** | 81.7 / 81.7 | 7/7 ok |
| `seq 4k, batch 5` | 29,281.6 | **29,889.0** | **1.021x** | 157.9 / 157.9 | 7/7 ok |
| `seq 8k, batch 1` | 24,154.2 | **24,864.4** | **1.029x** | 100.4 / 100.4 | 7/7 ok |
| `seq 8k, batch 2` | 27,362.8 | **28,040.4** | **1.025x** | 139.0 / 139.0 | 7/7 ok |
| `seq 16k, batch 1` | 24,902.4 | **25,510.2** | **1.024x** | 138.8 / 138.8 | 7/7 ok |
| `seq 32k, batch 1` | - | - | OOM both | - / - | - |

## Platforms used

- **Modal** (`modal`, `2x NVIDIA B200`, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`): executed kernel ablations, Blackwell occupancy tuning, numerical parity diagnostics, and the full 3-repeat official `compare.py` sweep (`gpt-oss-20b-sft-ep2`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-ep2 \
  --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
