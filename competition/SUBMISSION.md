- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-inkling`

# opt-inkling: SM120 Fused NVFP4/W4A16 MoE + Flash Relative-Attention + CUDA Graph on Inkling-2-Mini (`6.731x` Geomean, `11,533 tok/s` Peak)

- **Track:** `opt-inkling`
- **Reference row:** `inkling2-mini-sft-lora-1gpu` (`thinkingmachines/Inkling-2-Mini`, LoRA on 24 MoE layers / 48 looped passes)
- **Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff` (`0` edits to `scripts/benchmarks/reference/`)
- **Measured code commit:** `03e0458fa9e40720a765ac7de1c9c6fe99b83813` (follow-up commits update `competition/` docs and `result.json` only)
- **Hardware & image:** `1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
- **Best-use tracks:** `modal`, `lovable`

## Verified Official 3-Repeat Results (`compare.py --repeats 3`, `RC=0`, `49/49` Checks PASS)

| Point | Base (`tok/s/GPU`) | Head (`tok/s/GPU`) | Speedup | Base VRAM | Head VRAM | Official Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq 1k, batch 1` | `812.2` | **`6,647.8`** | **`8.185x`** | `53.6 GiB` | `42.2 GiB` | ALL 7/7 PASS |
| `seq 1k, batch 8` | `1,585.9` | **`11,532.9`** | **`7.272x`** | `84.2 GiB` | `85.2 GiB` | ALL 7/7 PASS |
| `seq 2k, batch 1` | `1,408.2` | **`8,839.9`** | **`6.277x`** | `58.0 GiB` | `49.1 GiB` | ALL 7/7 PASS |
| `seq 2k, batch 5` | `1,600.1` | **`10,545.0`** | **`6.590x`** | `92.9 GiB` | `92.2 GiB` | ALL 7/7 PASS |
| `seq 4k, batch 1` | `1,647.5` | **`10,561.4`** | **`6.411x`** | `66.7 GiB` | `62.5 GiB` | ALL 7/7 PASS |
| `seq 4k, batch 2` | `1,668.5` | **`10,655.7`** | **`6.386x`** | `84.2 GiB` | `85.2 GiB` | ALL 7/7 PASS |
| `seq 8k, batch 1` | `1,653.5` | **`10,265.2`** | **`6.208x`** | `84.2 GiB` | `85.2 GiB` | ALL 7/7 PASS |
| `seq 16k, batch 1` | `OOM` | `OOM` | — | `OOM` | `OOM` | Both OOM |
| `seq 32k, batch 1` | `OOM` | `OOM` | — | `OOM` | `OOM` | Both OOM |
| **Geomean (7/7 paired)** | **`1,445.6`** | **`9,730.0`** | **`6.731x (+573.1%)`** | — | — | **`7/7` outside noise, `49/49` PASS** |

## Optimization Architecture (`0` Edits to Reference Harness)

1. **Fused SM120 NVFP4/MXFP8 MoE Block (`halo/kernels/sm120_fused_nvfp4_moe_block.py`, `halo/kernels/sm120_nvfp4_moe.py`)**:
   - Executes directly on Inkling-2-Mini's on-disk packed NVFP4 (20 layers / 44 passes) and MXFP8 (4 layers) frozen expert banks without full BF16 dequantization, fusing gather-permute + quantization, softcapped SwiGLU + FP8 activation save, and weighted unpermute backward.
   - **Piecewise bucketed backward NVFP4 lift compensation (`_pick_bwd_nvfp4_lift`)**: scales backward lift across 4 token-scale buckets (`2048` for `M <= 8192`, `4096` for `<= 16384`, `8192` for `<= 32768`, `12288` for `> 32768`) to coarsely compensate for `E[|grad|] ~ 1/N_tokens` across batch/sequence regimes, preventing small-gradient subnormal flush-to-zero on `N >= 8192` points while keeping CUDA-Graph safety.
   - **Low-`M` W4A16 PTX-F16 forward guard**: routes low-token batches (`M <= 8192` both `w13/w2`, `8192 < M <= 16384` `w13`) through `_nvfp4_ptx_f16_fwd_kernel` (exact BF16 activations × NVFP4 weights), keeping `step1_loss` and `loss_mean` strictly inside official bands on all 7 points.
2. **SM120 CUDA C++ Flash Relative-Attention, Fused Gates & Block-Attention Residual (`sm120_flash_rel_attn.cu`, `inkling2_rel_attn_fp8.py`, `sm120_inkling2_gates.cu`, `sm120_bar.cu`)**:
   - Custom SM120 CUDA C++ kernels for Inkling-2's relative-logit attention + FP8 attention, batched QKV message-gates, fused static short-conv residual, and block-attention residual.
3. **Full-Step `StaticSFTCudaGraphRunner` (`halo/trainers/cuda_graph.py`)**:
   - Captures `B >= 1` steady-state SFT steps after warmup, eliminating Python/dispatch overhead across 48 looped MoE passes.
4. **SM120 FP8 Linear, Chunked Frozen-Head CE, Multi-Tensor `AdamWBF16` & Selective GC**:
   - `C=1024` chunked frozen-head CE with exact `30.0` tanh softcapping (`cross_entropy.py`), SM120 `(12, 0)` multi-tensor `AdamWBF16` (`adamw_bf16.py`), single-GPU deferred grad-norm clipping (`grad_clipping.py`, `mode_setup.py`), dynamic selective GC, and text-only vision-tower CPU offload.
   - Historical progression: prior BF16/Triton milestone (`fe44aecc`) reached `2.981x` (`4,426.5 tok/s`); adding SM120 fused NVFP4/MXFP8 MoE, CUDA C++ attention/gates, CUDA Graph, and piecewise bucketed backward NVFP4 lift compensation advanced verified official geomean to **`6.731x`** (`9,730.0 tok/s`, `49/49` official checks PASS).

## Platforms used

- **Modal** (`modal`): ran `1x NVIDIA B200` Triton numerical parity verification and relative-attention kernel profiling (~1.5 GPU-hr).
- **Lovable** (`lovable`): interactive 14-track telemetry, benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## How to reproduce

```bash
# Single-point verification (~3 min)
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x8

# Full official 9-point 3-repeat sweep (~109 min on 1x RTX PRO 6000 in blackwell-1.3.0)
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07
