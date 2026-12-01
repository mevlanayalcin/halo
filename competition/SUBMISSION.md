# opt-mistral: Fused Triton MLA RoPE+Scale+KVExpand, Mistral3 FLCE (-23.62 GiB), DeepEP Shared-Expert Overlap, and Fused Residual+RMSNorm

- **Track:** `opt-mistral` (`sft-step-time`)
- **Model:** `mistralai/Mistral-Small-4-119B-2603`
- **Category:** `sft-step-time`
- **Reference row:** `mistral-small-4-sft-ep8`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `opt-mistral`

## What changed and why

`Mistral-Small-4` pairs Multi-head Latent Attention (MLA) projection/RoPE/scaling preparation with 36 MoE layers featuring a 12,288-wide shared expert. Our changes in `halo/kernels/mistral4_mla.py`, `halo/models/families/mistral4.py`, and `halo/model_loading/parallel/expert_parallel/families/mistral4.py` (`0` edits to `scripts/benchmarks/reference/`) eliminate four bottlenecks:

1. **Fused Triton MLA `RoPE + Llama4Scale + KVExpand`:** Fuses interleaved/non-interleaved RoPE, Llama4 attention scaling, and KV head expansion into a single kernel (`2.56x` at `S=8,192`, `2.47x` at `S=16,384`, `2.41x` at `S=32,768`; FP32 parity `1.19e-7`, BF16 `3.91e-3`).
2. **Mistral-3 Fused Linear Cross-Entropy (FLCE):** Avoids materializing `[S, 131072]` logits (`30.71 GiB -> 7.08 GiB`, **-23.62 GiB** at `S=16,384`; `loss_rel=0.000000`, `dh_rel=0.00056`).
3. **Default side-stream shared-expert DeepEP overlap (`Weapon #3`):** Runs the 12,288-wide shared expert on a side CUDA stream overlapped with `EPMistral4MoELayer` all-to-all tokens.
4. **Fused Triton `residual_add + Mistral4RMSNorm` (`Weapon #4`):** Eliminates intermediate residual tensor traffic and skips `dw` when norm weights are frozen under LoRA (`61/61` CPU+catalogue tests pass).

## Verified Kernel Results (B200 GPU parity & microbenchmarks)

- `MLA Prep S=8192 (H=32)`: `1.73 ms -> 0.67 ms` (**2.56x**)
- `MLA Prep S=16384 (H=32)`: `3.26 ms -> 1.32 ms` (**2.47x**)
- `MLA Prep S=32768 (H=32)`: `6.29 ms -> 2.61 ms` (**2.41x**)
- `Mistral3 FLCE (S=16384, H=4096, V=131072)`: `30.71 GiB -> 7.08 GiB` (**-23.62 GiB**)
- Full 8-GPU `compare.py run mistral-small-4-sft-ep8 --repeats 3` pending 8x B200/H200 allocation.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run mistral-small-4-sft-ep8   --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
