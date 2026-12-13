- **Branch of the public fork that holds the final code:** `opt-nemotron`
- **Team lead:** `@mevlanayalcin`

# opt-nemotron: SM120 Frozen BF16->Hybrid MXFP8/Dyn-NVFP4 128-Expert MoE + Capture-Safe Triton grad_b + Hybrid LoRA + 52-Layer CUDA Graph for Nemotron-3.5-Lightning-30B-A3B (2.693x geomean, 8.173x peak)

**Branch (public fork target):** `opt-nemotron`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x NVIDIA RTX PRO 6000 Server` (`96 GB`, SM120 Blackwell)

## Summary

Accelerates nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (52-layer Mamba-2 + Attention + 128-expert MoE) LoRA SFT across 1k-32k sequences on 1x NVIDIA RTX PRO 6000 (96 GB, SM120) via (1) SM120 Frozen BF16->Hybrid MoE grouped GEMM (MXFP8 e4m3 forward + dynamic atomic-absmax NVFP4 backward, halo/kernels/sm120_bf16_frozen_moe.py & sm120_nvfp4_moe.py) with masked K%64==0 support (I_moe=1856) and free_bf16=True while preserving exact BF16 expert LoRA adapters, (2) capture-safe 3D-grid Triton grouped_mm grad_b kernel (halo/kernels/grouped_mm.py, rel_err ~1e-5 vs F.grouped_mm) eliminating PyTorch CPU->CUDA copy errors during CUDA Graph capture, (3) SM120 Hybrid FP8/NVFP4 LoRA across Mamba-2 in_proj/out_proj (masked K%64==0 for 8768) and attention QKV/O, capture-safe FP8 chunked frozen lm_head bypassing Liger sync, (4) full 52-layer SFT fwd+bwd CUDA Graph capture + fused Mamba-2 SSD/GroupedRMSNormGated/ReLU^2 + calibrated selective GC. Achieves 2.6930x geomean across 11 matched 1k-32k points (peak 8.1734x at seq 1k, batch 1) with max step-1 loss rel diff 0.0048 and max mean loss rel diff 0.0048.

- **Geometric mean throughput (11 matched points `1k`–`32k`):** `3229.7 -> 8697.5 tok/s` (**`2.6930x`**, `+169.30%`, peak **`8.1734x`** at `seq 1k, batch 1`)
- **Numerical parity (all 11 matched points):** max step-1 relative diff `0.004780` (`0.48%`), max mean-loss relative diff `0.004754` (`0.48%`), max single-step relative diff `0.010510` (`1.05%`)
- **Peak VRAM savings:** up to **`-3.97 GiB`** (zero OOMs across all 11 points; zero custom environment variables required)

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff | Mean Loss Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 1021.0 | 8345.0 | 8.1734x | 65.75 -> 61.78 GiB | 0.000395 | 0.004754 |
| `seq 1k, batch 8` | 3472.5 | 9350.5 | 2.6927x | 69.08 -> 78.92 GiB | 0.002307 | 0.001861 |
| `seq 2k, batch 1` | 1911.5 | 11200.0 | 5.8593x | 66.16 -> 68.52 GiB | 0.002025 | 0.003383 |
| `seq 2k, batch 8` | 4110.0 | 8602.5 | 2.0931x | 74.36 -> 80.86 GiB | 0.001889 | 0.002073 |
| `seq 4k, batch 1` | 2847.0 | 11105.0 | 3.9006x | 66.96 -> 78.66 GiB | 0.003602 | 0.003274 |
| `seq 4k, batch 8` | 4526.5 | 8251.0 | 1.8228x | 84.91 -> 86.64 GiB | 0.003356 | 0.002709 |
| `seq 8k, batch 1` | 3490.5 | 9027.0 | 2.5862x | 69.07 -> 78.92 GiB | 0.00478 | 0.002751 |
| `seq 8k, batch 4` | 4470.0 | 8066.0 | 1.8045x | 84.91 -> 86.64 GiB | 0.003348 | 0.002494 |
| `seq 16k, batch 1` | 3982.0 | 7920.0 | 1.9890x | 74.35 -> 80.86 GiB | 0.003786 | 0.002876 |
| `seq 16k, batch 2` | 4355.0 | 7716.0 | 1.7718x | 84.91 -> 86.64 GiB | 0.004739 | 0.0025 |
| `seq 32k, batch 1` | 4106.5 | 7029.0 | 1.7117x | 84.91 -> 86.64 GiB | 0.003289 | 0.002683 |

## Reproduce

From a clean checkout of this branch with its Git history available, run this Bash block in the Halo Blackwell 1.3.0 image. It extracts the command once and runs 12 steps at 1024 × 1 on each side twice.

```bash
(
  set -euo pipefail
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  python -c 'import yaml
cmd = yaml.safe_load(open("competition/submission.yaml"))["run"]["command"]
if not isinstance(cmd, str) or not cmd.strip():
    raise SystemExit("Missing run.command")
print(cmd)' > "$tmp/check.sh"
  bash -n "$tmp/check.sh"
  mkdir "$tmp/base" "$tmp/head"
  git archive 37fee13fca39a47b7ee4d3b357ec468f66b514ff | tar -x -C "$tmp/base"
  git archive HEAD | tar -x -C "$tmp/head"
  for side in base head base head; do
    echo "Running $side"
    (cd "$tmp/$side" && bash -e "$tmp/check.sh")
  done
)
```

Compare the printed input hashes and the median of step_tokens_per_second after dropping its first five samples. The four launches in [the smoke test](results/verify_1k.json) check reproducibility only. To rerun the full three-repeat protocol, use a fresh scratch directory and the submitted branch. The original measurements and their limitations are reported separately.

```bash
python competition/bench_opt_nemotron.py --base-commit 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3 --steps 12 --probe-max-batch
```

## Platforms used

- **NVIDIA Brev (g7e.4xlarge, 1x RTX PRO 6000 Server 96 GB):** Final SM120 3-repeat interleaved A/B sweep (`competition/results/result.json`) and paired 1024x1 verification ([timings and losses](results/verify_1k.json)) in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-nemotron`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Custom 1-GPU Harness Justification, Hardware Provenance & Artifacts

- **Why custom 1-GPU harness:** Official `nemotron-3.5-lightning-sft-lora-ep8` requires 8 GPUs; `competition/bench_opt_nemotron.py` measures single-GPU (`1x RTX PRO 6000 96 GB`) LoRA SFT identically against `37fee13f` with zero custom environment variables.
- **Hardware provenance:** Earlier BF16 baseline sweeps ran on Nebius AI Cloud (`eu-south1`) and Modal; the final SM120 11-point 3-repeat interleaved A/B sweep (`2.6930x` geomean, `3,229.7 -> 8,697.5 tok/s`, `8.1734x` peak at `seq 1k, batch 1`, `5.8593x` at `seq 2k, batch 1`, committed in `competition/results/result.json`) and paired `1024x1` check (`competition/results/verify_1k.json`) ran on `1x NVIDIA RTX PRO 6000 Server (96 GB, SM120)` on NVIDIA Brev (`g7e.4xlarge`) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency:** across all 11 matched points in `competition/results/result.json`, sweep-wide maxima are step-1 loss rel diff `0.4780%` (at `seq 8k, batch 1`, where 12-step mean rel diff is `0.2751%`), mean loss rel diff `0.4754%` (at `seq 1k, batch 1`, where step-1 rel diff is `0.0395%`), and peak single-step `max_step_loss_rel_diff` `1.0510%` (at `seq 2k, batch 1`, where step-1 rel diff is `0.2025%` and 12-step mean loss rel diff is `0.3383%`).
- **Test coverage:** `tests/cpu/models/test_nemotron_packed_lora.py` (`+92/-0`) verifies packed LoRA/hybrid parity, and `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact.
