# opt-inkling: Atomic-Free Relative-Logit Attention v2, Fused Softcapped Head CE, and Recompute Frozen-Bank Cache

- **Track:** `opt-inkling` (`sft-step-time`)
- **Model:** `thinkingmachines/Inkling-2-Mini`
- **Category:** `sft-step-time`
- **Reference row:** `inkling2-mini-sft-lora-1gpu`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `opt-inkling`

## What changed and why

`thinkingmachines/Inkling-2-Mini` loops layers 6–17 three times with relative-position bias attention, dynamic/static short convolutions, softcapped SwiGLU, loop message gates, and a 131k-vocab softcapped LM head. Across nine targeted commits (`0` edits to `scripts/benchmarks/reference/`), we replaced these Python/FlexAttention bottlenecks with fused Triton kernels and a recompute-to-backward frozen-bank dequantization cache:

1. **Atomic-free Triton relative-logit attention v2:** 3-way interior split, per-Q-head dKV, and reverse CTA scheduling (`2.16x` at `S=16,384` vs FlexAttention).
2. **Fused softcapped unpadded head CE:** Avoids materializing `[S, 131000]` logits (`2.73x`, `-31.59 GiB` at `S=16,384`).
3. **Fused loop & convolution kernels:** Triton `BlockAttentionResidual`, `DynamicShortConvolution`, `SoftcappedSwiGLU`, `Inkling2LoopMessageGate` (`11.2x` norm+cat, `4.33x` bit-exact tanh blend), `GatedOutputProjection` (`5.01x`), static `ShortConvolution` (`15.83x` on B200), and `L2Clip/LogScale/UnweightedRMSNorm` (`4.36x`).
4. **Recompute-to-backward frozen-bank cache (`Weapon #9`):** Caches dequantized frozen NVFP4/MXFP8 expert weights across gradient-checkpoint recompute into backward (`-33%` dequant work) and skips frozen `dw` reductions under LoRA.

## Official Results (`compare.py run --repeats 3`, 1x `RTX 6000 PRO`, base `37fee13f`)

- **Headline geometric-mean throughput:** `1509.1` -> **`2995.1` tokens/s/GPU** (**1.985x (+98.5%)**)
- **Checks passed on every repeat:** `finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean`

| Point | Base (`tok/s/GPU`) | Ours (`tok/s/GPU`) | Speedup |
|---|---:|---:|---:|
| `seq 1k, batch 1` | 1208.4 | **1392.2** | 1.152x |
| `seq 1k, largest batch that fits (8)` | 1532.9 | **4027.3** | 2.627x |
| `seq 2k, batch 1` | 1549.3 | **2364.5** | 1.526x |
| `seq 2k, largest batch that fits (5)` | 1536.6 | **3887.8** | 2.530x |
| `seq 4k, batch 1` | 1602.0 | **3139.8** | 1.960x |
| `seq 4k, largest batch that fits (2)` | 1595.2 | **3703.5** | 2.322x |
| `seq 8k, batch 1` | 1581.8 | **3607.2** | 2.280x |
| `seq 8k, largest batch that fits (1)` | 1581.8 | **3607.2** | 2.280x |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
## Platforms used

- **Modal** (`modal`): B200 GPU profiling, Triton autotuning, and numerical parity verification across Weapons #1–#9 prior to the official 12-point `RTX 6000 PRO` sweeps.
- **NVIDIA RTX 6000 PRO (96 GB)**: official 3-repeat `compare.py` 12-point benchmark sweep (`inkling2-mini-sft-lora-1gpu`, `1.985x` geomean).
