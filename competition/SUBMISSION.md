# opt-gpt-oss: Fused Grouped-GEMM Interleaved Bias+GLU, Zero-Error Bias-in-Unpermute, and Fused Residual+RMSNorm

- **Track:** `opt-gpt-oss` (`sft-step-time`)
- **Model:** `openai/gpt-oss-20b`
- **Category:** `sft-step-time`
- **Reference row:** `gpt-oss-20b-sft-ep8`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `opt-gpt-oss`

## What changed and why

`openai/gpt-oss-20b` uses biased grouped-GEMM MoE experts with interleaved gate/up GLU activations and separate `down_proj_bias` addition after unpermute. Our optimizations (`0` edits to `scripts/benchmarks/reference/`) target the MoE FFN and decoder norms:

1. **Single `gate_up_proj` grouped GEMM + interleaved bias/GLU + atomic-free segmented bias backward:** Replaces split expert bias and GLU passes with a Blackwell-tuned Triton kernel (`_FWD_BLOCK_I=512`, `_BWD_BLOCK_I=256`, `max_split_r=64`, `num_warps=8`) achieving **2.38x** on EP2 and **1.66x** on EP8 Bias+GLU (`1.086x` full FFN+unpermute at `E=32, T=32,768`).
2. **Fused `down_proj_bias` inside `MoEWeightedUnpermute` (`Weapon #2`):** Adds expert `down_proj_bias` inline during weighted token scatter (`0.00e+00` `dx`/`db` error vs reference on B200).
3. **Fused Triton `residual_add + GptOssRMSNorm` (`Weapon #3`):** Performs FP32 weight cast and atomic-free backward with frozen-weight `dw` skip on `GptOssDecoderLayer` (`165/165` CPU tests pass).

## Verified Kernel Results (B200 GPU parity & microbenchmarks)

- `Bias+GLU EP2 (E=4, T=16384)`: `17.038 ms -> 1.748 ms` (**9.75x** vs eager; **2.38x** vs compiled)
- `Full FFN+Unpermute (E=32, T=32768)`: `5.248 ms -> 4.852 ms` (**1.086x**; `rel_l2 out=0.00405, db_d=0.00000`)
- Full 8-GPU `compare.py run gpt-oss-20b-sft-ep8 --repeats 3` pending 8x B200/H200 allocation.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-ep8   --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
