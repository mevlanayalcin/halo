# opt-gemma: Wide-Head (d=512) Flash Attention, Side-Stream Dense/MoE Overlap, and Fused 8-to-2 Triton Norm+Residual+Scale

- **Track:** `opt-gemma` (`sft-step-time`)
- **Model:** `google/gemma-4-26B-A4B-it`
- **Category:** `sft-step-time`
- **Reference row:** `gemma4-26b-a4b-sft-ep8`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `opt-gemma`

## What changed and why

`google/gemma-4-26B-A4B-it` combines `head_dim=512` global attention layers, parallel dense+MoE feed-forward branches, and 8 separate norm/residual/scale elementwise passes per MoE decoder layer. Our changes in `halo/kernels/gemma4_wide_attention.py`, `halo/kernels/gemma4_fused_norms.py`, `halo/models/attention/sdpa_flex_sliding.py`, and `halo/models/families/gemma4.py` address all three bottlenecks (`0` edits to `scripts/benchmarks/reference/`):

1. **Hybrid Flash-style `head_dim=512` global attention kernel:** Replaces slow fallback paths on packed varlen sequences (`3.28x` at `S=8,192`, `4.41x` at `S=16,384` on B200; `rel_l2 <= 0.0058` on `out/dq/dk/dv`).
2. **Side-stream dense MLP + DeepEP MoE overlap:** Executes the dense `Gemma4TextMLP` branch on a dedicated CUDA stream concurrently with `EPGemma4MoELayer` dispatch/combine communication.
3. **Fused Triton `Gemma4` norm+residual+scale (`Weapon #3`):** Collapses 8 RMSNorm/residual/layer-scalar passes per MoE layer into 2 Triton kernels with register-only backward recompute, frozen-weight `dw` skip under LoRA, and full-SFT trainable `layer_scalar` support (`36/36` CPU + catalogue parity tests pass).

## Verified Kernel Results (B200 GPU parity & microbenchmarks)

- `Gemma4 Varlen Global Attention S=8192 (4x2048)`: `18.415 ms -> 5.612 ms` (**3.28x**; `rel_l2`: `out=0.0044, dq=0.0052, dk=0.0055, dv=0.0046`)
- `Gemma4 Varlen Global Attention S=16384 (4x4096)`: `65.460 ms -> 14.836 ms` (**4.41x**; `rel_l2`: `out=0.0045, dq=0.0053, dk=0.0058, dv=0.0050`)
- Full 8-GPU `compare.py run gemma4-26b-a4b-sft-ep8 --repeats 3` pending 8x B200/H200 allocation.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep8   --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
