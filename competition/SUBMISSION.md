# opt-inkling v3: Loop-Aware Inkling-2-Mini Optimization (`2.231x` Official `compare.py` Geomean, Peak `2.744x`, `-9.8 GiB` VRAM at `2k b5`, `16k` Unlock)

- **Track:** `opt-inkling` (`sft-step-time`)
- **Model:** `thinkingmachines/Inkling-2-Mini` (`24` layers, layers `6–17` looped `3x`)
- **Reference row:** `inkling2-mini-sft-lora-1gpu`
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.4xlarge`)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## Official 3-Repeat `compare.py` Results (`base 37fee13fca39` vs `head fd11f171eb4e`, 7/7 Checks PASS)

| Point | Base (`tok/s/GPU`) | **Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Official Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq 1k, batch 1` | 920.4 | **1,576.6** | **1.713x** | 53.6 | 63.8 | 7/7 PASS |
| `seq 1k, batch 8` | 1,590.4 | **4,363.6** | **2.744x** | 84.2 | 86.2 | 7/7 PASS |
| `seq 2k, batch 1` | 1,503.7 | **2,840.0** | **1.889x** | 58.0 | 78.7 | 7/7 PASS |
| `seq 2k, batch 5` | 1,602.7 | **4,127.6** | **2.575x** | 92.9 | **83.1 (-9.8)** | 7/7 PASS |
| `seq 4k, batch 1` | 1,666.2 | **3,595.4** | **2.158x** | 66.7 | 88.5 | 7/7 PASS |
| `seq 4k, batch 2` | 1,671.7 | **3,978.6** | **2.380x** | 84.2 | 86.2 | 7/7 PASS |
| `seq 8k, batch 1` | 1,657.3 | **3,885.4** | **2.344x** | 84.2 | 86.2 | 7/7 PASS |
| `seq 16k, batch 1` | OOM | **3,761.0** | **Unlocked (2x ctx)** | OOM | **82.4** | Base OOM |
| **Geometric Mean (`7/7` paired)** | **1,489.7** | **3,323.9** | **`2.231x (+123.1%)`** | — | — | **7/7 outside noise, 7/7 checks PASS** |

## What Changed and Why

1. **Atomic-Free Relative-Position Attention Kernel v2:** Replaces slow fallback/atomic attention paths with a deterministic atomic-free Triton relative-position kernel.
2. **Fused Softcapped Ignored-Row Compacted LM Head CE + Lazy Argmax (`return_predicted_tokens=False`):** Compacts supervised tokens before computing fused linear cross-entropy with exact tanh softcapping and skips unused predicted-token materialization during training, saving VRAM (`2k b5`: `92.9 -> 83.1 GiB`) and unlocking `seq 16k, batch 1` (`3,761.0 tok/s/GPU` at `82.4 GiB`) where base OOMs.
3. **Exact-Physics Calibrated Dynamic Selective Gradient Checkpointing (`safety=4.0 GiB`):** Uncheckpoints maximal tail layers inside spare VRAM with `all_reduce(MIN)` safety across EP/DP ranks and zero per-step CUDA syncs, turning freed memory directly into throughput across every batch/context point (`2.171x -> 2.231x` geomean, `2.650x -> 2.744x` peak).
4. **Looped-Layer Frozen-Bank Recompute Cache, Rank-Space `addmm` LoRA & Text-Only Vision Offload:** Eliminates redundant frozen linear recomputations across the `3x` looped layers `6–17`, projects LoRA updates in rank space via fused `addmm`, and offloads unused frozen vision towers on text-only SFT steps.

## Platforms used

- **Modal** (`modal`): B200 Triton numerical parity verification and relative-attention kernel profiling.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.4xlarge`)**: Full 9-point official 3-repeat interleaved `compare.py` sweep (`2.231x` geomean, `2.744x` peak, `7/7` checks PASS on every point).

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
