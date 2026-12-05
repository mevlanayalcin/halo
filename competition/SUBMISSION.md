# opt-inkling v2: Loop-Aware Inkling-2-Mini Optimization (`2.171x` Official `compare.py` Geomean, Peak `2.650x`, `-18.0 GiB` VRAM, `16k` Unlock)

- **Track:** `opt-inkling` (`sft-step-time`)
- **Model:** `thinkingmachines/Inkling-2-Mini` (`24` layers, layers `6–17` looped `3x`)
- **Reference row:** `inkling2-mini-sft-lora-1gpu`
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.8xlarge`)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## Official 3-Repeat `compare.py` Results (`base 37fee13fca39` vs `head a4e22f9697bb`, 7/7 Checks PASS)

| Point | Base (`tok/s/GPU`) | **Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Official Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq 1k, batch 1` | 904.6 | **1,533.5** | **1.695x** | 53.6 | 63.8 | 7/7 PASS |
| `seq 1k, batch 8` | 1,590.0 | **4,213.9** | **2.650x** | 84.2 | **76.2 (-8.0)** | 7/7 PASS |
| `seq 2k, batch 1` | 1,488.3 | **2,790.8** | **1.875x** | 58.0 | 78.7 | 7/7 PASS |
| `seq 2k, batch 5` | 1,603.0 | **4,023.8** | **2.510x** | 92.9 | **74.9 (-18.0)** | 7/7 PASS |
| `seq 4k, batch 1` | 1,670.3 | **3,439.0** | **2.059x** | 66.7 | 79.9 | 7/7 PASS |
| `seq 4k, batch 2` | 1,672.4 | **3,853.2** | **2.304x** | 84.2 | **76.2 (-8.0)** | 7/7 PASS |
| `seq 8k, batch 1` | 1,658.1 | **3,760.3** | **2.268x** | 84.2 | **76.2 (-8.0)** | 7/7 PASS |
| `seq 16k, batch 1` | OOM | **3,685.7** | **Unlocked (2x ctx)** | OOM | **74.1** | Base OOM |
| **Geometric Mean (`7/7` paired)** | **1484.6** | **3223.4** | **`2.171x (+117.1%)`** | — | — | **7/7 outside noise, 7/7 checks PASS** |

## What Changed and Why

1. **Atomic-Free Relative-Position Attention Kernel v2:** Replaces slow fallback/atomic attention paths with a deterministic atomic-free Triton relative-position kernel.
2. **Fused Softcapped Ignored-Row Compacted LM Head CE:** Compacts supervised tokens before computing fused linear cross-entropy with exact tanh softcapping, cutting peak VRAM by up to `-18.0 GiB` (`2k b5`: `92.9 -> 74.9 GiB`) and unlocking `seq 16k, batch 1` (`3,685.7 tok/s/GPU` at `74.1 GiB`) where base OOMs.
3. **Token-Linear Calibrated Dynamic Selective Gradient Checkpointing:** Uncheckpoints tail layers that fit inside spare VRAM (`-18.0 GiB` headroom freed by compacted LM head) with `all_reduce(MIN)` safety across EP/DP ranks and zero per-step CUDA syncs.
4. **Looped-Layer Frozen-Bank Recompute Cache & Text-Only Vision Offload:** Eliminates redundant frozen linear recomputations across the `3x` looped layers `6–17` and offloads unused frozen vision towers on text-only SFT steps.

## Platforms used

- **Modal** (`modal`): B200 Triton numerical parity verification and relative-attention kernel profiling.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.8xlarge`)**: Full 9-point official 3-repeat interleaved `compare.py` sweep (`2.171x` geomean, `7/7` checks PASS on every point).

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
