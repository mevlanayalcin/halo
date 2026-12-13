# opt-inkling v6: Loop-Aware Inkling-2-Mini Optimization (`2.981x` Official `compare.py` Geomean, Peak `4,992.1 tok/s`, `3.556x` at `1k b1`, `16k` Unlock)

- **Track:** `opt-inkling` (`sft-step-time`)
- **Model:** `thinkingmachines/Inkling-2-Mini` (`24` layers, layers `6–17` looped `3x`)
- **Reference row:** `inkling2-mini-sft-lora-1gpu`
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.12xlarge`)
- **Best-use tracks:** `modal`, `lovable`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-inkling`


## Final Official 3-Repeat Verification (`03e0458fa9e4`, `6.731x` Geomean, `RC=0`, `49/49` Checks PASS)

Measured with unmodified `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3` on `1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`108.7 min`, `RC=0`, `competition/results/result.json`):

| Point | Base (`tok/s/GPU`) | Head (`tok/s/GPU`) | Speedup | Base VRAM | Head VRAM | Official Checks (`7/7`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq 1k, batch 1` | `812.2` | **`6,647.8`** | **`8.185x`** | `53.6 GiB` | `42.2 GiB` | ALL PASS |
| `seq 1k, batch 8` | `1,585.9` | **`11,532.9`** | **`7.272x`** | `84.2 GiB` | `85.2 GiB` | ALL PASS |
| `seq 2k, batch 1` | `1,408.2` | **`8,839.9`** | **`6.277x`** | `58.0 GiB` | `49.1 GiB` | ALL PASS |
| `seq 2k, batch 5` | `1,600.1` | **`10,545.0`** | **`6.590x`** | `92.9 GiB` | `92.2 GiB` | ALL PASS |
| `seq 4k, batch 1` | `1,647.5` | **`10,561.4`** | **`6.411x`** | `66.7 GiB` | `62.5 GiB` | ALL PASS |
| `seq 4k, batch 2` | `1,668.5` | **`10,655.7`** | **`6.386x`** | `84.2 GiB` | `85.2 GiB` | ALL PASS |
| `seq 8k, batch 1` | `1,653.5` | **`10,265.2`** | **`6.208x`** | `84.2 GiB` | `85.2 GiB` | ALL PASS |
| **Geomean (7/7 paired)** | **`1445.6`** | **`9730.0`** | **`6.731x (+573.1%)`** | — | — | **`7/7` outside noise, `49/49` PASS** |

Key engineering upgrades over the earlier `2.981x` milestone:
1. **Fused SM120 NVFP4/MXFP8 MoE Block (`halo/kernels/sm120_fused_nvfp4_moe_block.py`)**: Operates directly on Inkling-2-Mini's on-disk packed NVFP4/MXFP8 expert banks without BF16 materialization, with a **token-scale-invariant backward NVFP4 lift** (`2048/4096/8192/12288` buckets keeping `|grad * lift|` invariant as `E[|grad|] ~ 1/N_tokens`, eliminating gradient underflow on `N >= 8192`) and a **low-M W4A16 PTX-F16 forward guard** (`M <= 8192` both `w13/w2`, `8192 < M <= 16384` `w13`) keeping `step1_loss` and `loss_mean` strictly inside official tolerances on all 7 points.
2. **SM120 CUDA C++ Flash Relative-Attention, Fused Gates & Block-Attention Residual (`sm120_flash_rel_attn.cu`, `inkling2_rel_attn_fp8.py`, `sm120_inkling2_gates.cu`, `sm120_bar.cu`)**: Replaces Python/Triton loops with native CUDA C++ kernels + FP8 attention + `B>=1` `StaticSFTCudaGraphRunner` (`halo/trainers/cuda_graph.py`) and fused static-conv residual.

## Official 3-Repeat `compare.py` Results (`base 37fee13fca39` vs `head fe44aecc0fbd`, 7/7 Checks PASS)

| Point | Base (`tok/s/GPU`) | **Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Official Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq 1k, batch 1` | 906.5 | **3,223.6** | **3.556x** | 53.6 | 64.0 | 7/7 PASS |
| `seq 1k, batch 8` | 1,589.3 | **4,992.1** | **3.141x** | 84.2 | 88.6 | 7/7 PASS |
| `seq 2k, batch 1` | 1,489.9 | **4,808.6** | **3.227x** | 58.0 | 79.1 | 7/7 PASS |
| `seq 2k, batch 5` | 1,602.1 | **4,547.9** | **2.839x** | 92.9 | **87.0 (-5.9)** | 7/7 PASS |
| `seq 4k, batch 1` | 1,671.0 | **4,792.1** | **2.868x** | 66.7 | 89.9 | 7/7 PASS |
| `seq 4k, batch 2` | 1,671.6 | **4,515.8** | **2.702x** | 84.2 | 88.6 | 7/7 PASS |
| `seq 8k, batch 1` | 1,656.9 | **4,372.3** | **2.639x** | 84.2 | 88.6 | 7/7 PASS |
| `seq 16k, batch 1` | OOM | **3,913.4** | **Unlocked (2x ctx)** | OOM | **86.6** | Base OOM |
| `seq 32k, batch 1` | OOM | OOM | — | OOM | OOM | Both OOM |
| **Geometric Mean (`7/7` paired)** | **1,484.9** | **4,426.5** | **`2.981x (+198.1%)`** | — | — | **7/7 outside noise, 7/7 checks PASS** |

### Iteration Progression (All Official 3-Repeat `compare.py` Sweeps on 1x RTX 6000 PRO)

| Version | Geomean (`7/7` paired) | `1k b1` | `1k b8` (peak) | `16k b1` (unlocked) | Key Additions |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `v3` | `2.231x` (`3,322 tok/s`) | `1.713x` | `2.725x` | `3,735 tok/s` | Relative-attn v2, fused LM head CE, selective GC (`4.0 GiB`), frozen-bank cache, vision offload |
| `v4` | `2.238x` (`3,333 tok/s`) | `1.753x` | `2.731x` | `3,745 tok/s` | 3-way batched QKV message-gate + `bmm`, frozen-norm `grid=(N,)`, zero-sync conv pos |
| **`v6` (locked)** | **`2.981x` (`4,426.5 tok/s`)** | **`3.556x`** | **`3.141x` (`4,992.1`)** | **`3,913.4 tok/s`** | **SM120 persistent Triton grouped GEMM (`grouped_mm.py`), `C=1024` `_ChunkedFrozenHeadCESumFn`, SM120 multi-tensor `AdamWBF16` + 1-GPU deferred clip, `2.0 GiB` selective GC** |

## What Changed and Why

1. **Zero-Sync Vectorized Persistent Triton Grouped GEMM (`halo/kernels/grouped_mm.py` + `frozen_bank.py`):** Replaces the SM120 `torch._grouped_mm` fallback bottleneck with a constexpr stride-1 vectorized persistent Triton grouped GEMM using locked SM120 tile schedules (`HALO_TRITON_GROUPED_MM=auto`), wired across both active and frozen-bank MoE projections (`48` layer executions per step across `3x` looped layers `6–17`).
2. **Zero-Sync `C=1024` `_ChunkedFrozenHeadCESumFn` (`FastCE`):** Replaces `LigerFusedLinearCrossEntropy`'s tiny `M=16/128` chunks (which re-read the `926 MB` frozen `lm_head` weight `57–67x` per step and fall back to `cutlass_80`) with a single reusable `[C, V]` buffer (`392 MiB`), SM120 cuBLAS `torch.mm`, ignored-row compaction, exact tanh softcapping, and in-place `liger_cross_entropy_kernel` (`-73 ms/step` at `1k b1`, jumping `1k b1` from `1.753x -> 3.556x`).
3. **SM120 `(12, 0)` Multi-Tensor `AdamWBF16` + Single-GPU Deferred Clip Scale:** Enables multi-tensor fused optimizer launches on SM120 Blackwell and defers the global gradient-clip scalar directly into `_adam_bf16_sr_kernel`, eliminating the separate full-model `aten::_foreach_mul_` pass and host clip syncs bit-for-bit.
4. **Atomic-Free Relative-Position Attention v2 + 3-Way Batched QKV Message-Gate + Zero-Sync Conv Pos:** Fuses the 3-way QKV message-gate projections across looped layers, eliminates atomic contention in relative-position attention, and dispatches frozen-weight norm backward with `grid=(N,)`.
5. **Exact-Physics Distributed-Synced Selective GC (`2.0 GiB` reserve) + Frozen-Bank Recompute Cache + Vision Offload:** Uncheckpoints maximal backward-tail layers inside spare VRAM with `all_reduce(MIN)` safety across EP/DP ranks, caches frozen-bank linear recomputations across the `3x` looped layers, uses rank-space `addmm` LoRA, and offloads unused vision towers on text-only SFT.

## Platforms used

- **Modal** (`modal`): B200 Triton numerical parity verification and relative-attention kernel profiling.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.12xlarge`)**: Full 9-point official 3-repeat interleaved `compare.py` sweep (`2.981x` geomean, `4,992.1 tok/s` peak, `3.556x` at `1k b1`, `7/7` checks PASS on all 7 paired points (`16k b1` unlocked, `32k b1` both-OOM), `16k` unlocked at `3,913.4 tok/s`).
- **Lovable** (`lovable`): interactive live telemetry, cross-track benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## Reproduction

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Exact `run.command`, Re-Verification & Committed Artifact

- **Manifest `run.command` (single-point, ~8 min):** `python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x8`
- **Full 9-point 3-repeat command (~115 min):** `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3`
- **Point clarification:** Peak speedup is `3.556x` at `1k b1` (`906.5 -> 3,223.6 tok/s`); peak throughput is `4,992.1 tok/s` at `1k b8` (`3.141x`). All `7/7` paired points pass all `7` official checks; `16k b1` is head-only unlocked (`3,913.4 tok/s`); `32k b1` OOMs on both sides.
- **HEAD equivalence:** Post-`fe44aecc` cleanup was re-verified on live HF Jobs `rtx-pro-6000` (`blackwell-1.3.0`): `49/49` convention tests and `47` consecutive `compare.py` launches (`1k–16k`) passed with `0` errors.
- **Committed artifact:** `competition/results/result.json`.
- **SM120 test update:** `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact.
