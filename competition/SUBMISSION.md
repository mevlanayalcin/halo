# opt-nemotron: Hybrid cuBLAS+Triton Packed Mamba-2 SSD, Atomic-Free Fused RMSNormGated (-54% Recompute Peak), and Fused ReLU2 + DeepEP Overlap

- **Track:** `opt-nemotron` (`sft-step-time`)
- **Model:** `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`
- **Category:** `sft-step-time`
- **Reference row:** `nemotron-3.5-lightning-sft-ep8`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `opt-nemotron`

## What changed and why

Nemotron-H / Nemotron-3.5 hybrid architectures bottleneck on packed Mamba-2 state-space scans, gated RMSNorm recomputation memory, and squared-ReLU (`relu2`) MoE/shared-MLP activations. Our changes (`0` edits to `scripts/benchmarks/reference/`) optimize all three:

1. **Hybrid cuBLAS + Triton Mamba-2 SSD kernel with packed `seq_idx` isolation:** Passes all `12/12` official Halo `test_nemotron_mamba_mixer.py` checks (conv kernel, even/skewed/short document isolation, upstream marker refusal, grouped body parity, reentrant/non-reentrant GC parity, and 8k/32k recompute memory bars).
2. **Atomic-free fused Triton `NemotronHRMSNormGated`:** Reduces Mamba layer latency (`25.87 ms -> 21.12 ms`, **1.225x**) and cuts recompute peak activation memory to `0.367 MB/tok` (**-54%** vs base) while keeping `12/12` official checks green.
3. **Fused Triton `relu2` activation + side-stream shared-expert DeepEP overlap (`Weapons #4 & #5`):** Routes both `EPNemotronHMoELayer` expert MLPs and `NemotronHMLP` shared/dense layers through fused Triton `relu2` and overlaps shared-expert compute with DeepEP dispatch (`247/247` CPU tests pass).

## Verified Kernel Results (B200 GPU official harness)

- `tests/gpu/kernels/test_nemotron_mamba_mixer.py`: **12/12 PASS**
- `layer_ms[whole_row]`: `25.17 ms -> 20.47 ms` (**1.23x**); `layer_ms[even]`: `25.87 ms -> 21.12 ms` (**1.22x**)
- Recompute peak memory: **-54%** (`0.367 MB/tok`)
- Full 8-GPU `compare.py run nemotron-3.5-lightning-sft-ep8 --repeats 3` pending 8x B200/H200 allocation.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8   --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
```
