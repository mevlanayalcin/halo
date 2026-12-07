- **Branch of the public fork that holds the final code:** `opt-mistral`

# opt-mistral: Fused packed base+LoRA BF16 Tensor-Core addmm, zero-copy strided RoPE+Llama4Scale, fused RMSNorm/ResAdd/SwiGLU, chunked CE, and vision offload for Ministral-3-14B (1.473x geomean, 1.848x peak)

**Branch (public fork target):** `opt-mistral`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x RTX 6000 PRO`

## Summary

Accelerates Ministral-3-14B-Instruct-2512 LoRA SFT across 1k-32k sequences on 1x RTX 6000 PRO via (1) single-buffer packed base+LoRA BF16 Tensor-Core addmm autograd functions (_M3Packed{1,2,3}ProjLinearLoRAFn) eliminating 4x redundant [M, 2I] buffers and FP32 CUDA-core LoRA GEMMs, (2) zero-copy strided Triton RoPE+Llama4Scale (eliminating 160+ Q/K contiguous copies per step) with per-step scale caching, (3) fused Triton RMSNorm, ResidualAdd+RMSNorm, and packed SiLU-Mul kernels, (4) frozen-vision text-only offload, chunked frozen-head Liger CE, SM120 AdamWBF16, and calibrated selective GC.

- **Geometric mean throughput:** `2651.6 -> 3906.2 tok/s` (**`1.4731x`**, `+47.31%`, peak **`1.8479x`**)
- **Numerical parity (all matched points):** max step-1 relative diff `0.000496`, max mean-loss relative diff `0.000232`
- **Peak VRAM delta:** up to `-28.84 GiB`

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 2708.0 | 5004.0 | 1.8479x | 29.26 -> 34.95 GiB | 0.0 |
| `seq 1k, batch 8` | 2958.5 | 4490.0 | 1.5177x | 42.63 -> 50.9 GiB | 0.000469 |
| `seq 2k, batch 1` | 3074.0 | 5562.0 | 1.8094x | 31.17 -> 43.0 GiB | 0.0 |
| `seq 2k, batch 8` | 2848.0 | 4098.5 | 1.4391x | 57.92 -> 52.87 GiB | 0.0 |
| `seq 4k, batch 1` | 2956.5 | 4676.0 | 1.5816x | 35.0 -> 48.64 GiB | 0.0 |
| `seq 4k, batch 8` | 2768.0 | 3858.5 | 1.3940x | 88.48 -> 59.65 GiB | 0.0 |
| `seq 8k, batch 1` | 2672.0 | 3889.0 | 1.4555x | 42.64 -> 50.82 GiB | 0.000496 |
| `seq 8k, batch 4` | 2626.0 | 3577.5 | 1.3623x | 88.48 -> 59.65 GiB | 0.0 |
| `seq 16k, batch 1` | 2374.0 | 3185.5 | 1.3418x | 57.92 -> 52.72 GiB | 0.0 |
| `seq 16k, batch 2` | 2392.0 | 3154.0 | 1.3186x | 88.49 -> 59.65 GiB | 0.0 |
| `seq 32k, batch 1` | 1992.0 | 2501.0 | 1.2555x | 88.49 -> 59.66 GiB | 0.0 |

## Reproduce

```bash
python competition/bench_opt_mistral.py --base-commit 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3 --steps 12 --probe-max-batch
```

## Platforms used

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-mistral`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07
