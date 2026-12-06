# opt-inkling v4: Loop-Aware Inkling-2-Mini Optimization (`2.238x` Official `compare.py` Geomean, Peak `2.731x`, `-9.8 GiB` VRAM at `2k b5`, `16k` Unlock)

- **Track:** `opt-inkling` (`sft-step-time`)
- **Model:** `thinkingmachines/Inkling-2-Mini` (`24` layers, layers `6–17` looped `3x`)
- **Reference row:** `inkling2-mini-sft-lora-1gpu`
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.8xlarge`)
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`

## Official 3-Repeat `compare.py` Results (`base 37fee13fca39` vs `head a3f60a519ee0`, 7/7 Checks PASS)

| Point | Base (`tok/s/GPU`) | **Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Official Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq 1k, batch 1` | 915.9 | **1,605.7** | **1.753x** | 53.6 | 63.9 | 7/7 PASS |
| `seq 1k, batch 8` | 1,588.9 | **4,340.0** | **2.731x** | 84.2 | 86.2 | 7/7 PASS |
| `seq 2k, batch 1` | 1,501.8 | **2,849.6** | **1.898x** | 58.0 | 78.7 | 7/7 PASS |
| `seq 2k, batch 5` | 1,601.4 | **4,104.8** | **2.563x** | 92.9 | **83.1 (-9.8)** | 7/7 PASS |
| `seq 4k, batch 1` | 1,675.9 | **3,651.6** | **2.179x** | 66.7 | 88.6 | 7/7 PASS |
| `seq 4k, batch 2` | 1,671.9 | **3,966.2** | **2.372x** | 84.2 | 86.2 | 7/7 PASS |
| `seq 8k, batch 1` | 1,657.7 | **3,872.1** | **2.336x** | 84.2 | 86.2 | 7/7 PASS |
| `seq 16k, batch 1` | OOM | **3,745.2** | **Unlocked (2x ctx)** | OOM | **82.5** | Base OOM |
| **Geometric Mean (`7/7` paired)** | **1,489.4** | **3,333.2** | **`2.238x (+123.8%)`** | — | — | **7/7 outside noise, 7/7 checks PASS** |

## What Changed and Why

1. **Atomic-Free Relative-Position Attention Kernel v2:** Replaces slow fallback/atomic attention paths with a deterministic atomic-free Triton relative-position kernel.
2. **3-Way Batched QKV Message-Gate + `bmm` + Frozen-Norm `grid=(N,)` + Zero-Sync Conv Pos (`v4`):** Fuses the 3-way QKV message-gate projections across looped layers, removes per-step host syncs on short-conv positions, and dispatches frozen-weight norm backward with `grid=(N,)` + `(B, S)`-keyed selective GC (`1k b1: 1.713x -> 1.753x`, `2k b1: 1.889x -> 1.898x`, `4k b1: 2.158x -> 2.179x`, geomean `2.231x -> 2.238x`).
3. **Fused Softcapped Ignored-Row Compacted LM Head CE + Lazy Argmax (`return_predicted_tokens=False`):** Compacts supervised tokens before computing fused linear cross-entropy with exact tanh softcapping and skips unused predicted-token materialization during training, saving VRAM (`2k b5`: `92.9 -> 83.1 GiB`) and unlocking `seq 16k, batch 1` (`3,745.2 tok/s/GPU` at `82.5 GiB`) where base OOMs.
4. **Exact-Physics Calibrated Dynamic Selective Gradient Checkpointing (`safety=4.0 GiB`):** Uncheckpoints maximal tail layers inside spare VRAM with `all_reduce(MIN)` safety across EP/DP ranks and zero per-step CUDA syncs.
5. **Looped-Layer Frozen-Bank Recompute Cache, Rank-Space `addmm` LoRA & Text-Only Vision Offload:** Eliminates redundant frozen linear recomputations across the `3x` looped layers `6–17`, projects LoRA updates in rank space via fused `addmm`, and offloads unused frozen vision towers on text-only SFT steps.

## Platforms used

- **Modal** (`modal`): B200 Triton numerical parity verification and relative-attention kernel profiling.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.8xlarge`)**: Full 9-point official 3-repeat interleaved `compare.py` sweep (`2.238x` geomean, `2.731x` peak, `7/7` checks PASS on every point, `16k` unlocked).

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
