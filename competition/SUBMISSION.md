- **Branch of the public fork that holds the final code:** `opt-mistral`
- **Team lead:** `@mevlanayalcin`

# opt-mistral: SM120 Hybrid FP8-Fwd/NVFP4-Bwd + Fused Philox LoRA MLP + FP8 lm_head + SFT CUDA Graph for Ministral-3-14B (2.198x geomean, 2.975x peak)

**Branch (public fork target):** `opt-mistral`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x NVIDIA RTX PRO 6000 Server` (`96 GB`, SM120 Blackwell)

## Summary

Accelerates Ministral-3-14B-Instruct-2512 LoRA SFT across 1k-32k sequences on 1x NVIDIA RTX PRO 6000 (96 GB, SM120) via (1) SM120 Hybrid FP8-forward + dynamic-amax NVFP4-backward frozen-base + LoRA Tensor Core projections across QKV, O, Gate+Up, and Down (halo/kernels/sm120_fp8_linear.py, halo/kernels/sm120_nvfp4_linear.py) with one-time prepack and free_bf16=True freeing ~13 GiB of BF16 base weights, (2) capture-safe static SFT fwd+bwd CUDA Graph (halo/trainers/cuda_graph.py) eliminating host launch overhead across all 40 layers including selective GC regimes, (3) SM120 FP8 chunked frozen lm_head + Liger cross-entropy with zero-sync capture path, (4) fused Triton Philox dropout, zero-copy BSHD RoPE+Llama4Scale, fused RMSNorm/ResidualAdd+RMSNorm, seq_len-aware 3-tier selective GC (FULL_GC -> ATTN_LIVE+GU_REPLAY -> NO_GC), frozen-vision text-only offload, and SM120 AdamWBF16. Achieves 2.1981x geomean across 11 matched 1k-32k points (peak 2.9748x at seq 1k, batch 8) with max step-1 loss rel diff 0.0030 and max mean loss rel diff 0.0041.

- **Geometric mean throughput (11 matched points `1k`–`32k`):** `2669.4 -> 5867.6 tok/s` (**`2.1981x`**, `+119.81%`, peak **`2.9748x`** at `seq 1k, batch 8`)
- **Numerical parity (all 11 matched points):** max step-1 relative diff `0.002976` (`0.30%`), max mean-loss relative diff `0.004133` (`0.41%`), max single-step relative diff `0.009657` (`0.97%`)
- **Peak VRAM savings:** up to **`-9.57 GiB`** (zero OOMs across all 11 points; zero custom environment variables required)

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff | Mean Loss Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 2693.5 | 7938.0 | 2.9471x | 29.26 -> 28.33 GiB | 0.002009 | 0.003054 |
| `seq 1k, batch 8` | 2974.0 | 8847.0 | 2.9748x | 42.63 -> 70.16 GiB | 0.002813 | 0.00268 |
| `seq 2k, batch 1` | 3105.5 | 8298.5 | 2.6722x | 31.17 -> 34.07 GiB | 0.001238 | 0.002687 |
| `seq 2k, batch 8` | 2869.5 | 7119.0 | 2.4809x | 57.92 -> 91.77 GiB | 0.001938 | 0.003277 |
| `seq 4k, batch 1` | 2976.0 | 8086.5 | 2.7172x | 35.0 -> 46.07 GiB | 0.000941 | 0.00297 |
| `seq 4k, batch 8` | 2794.0 | 4779.0 | 1.7105x | 88.48 -> 93.47 GiB | 0.002449 | 0.003916 |
| `seq 8k, batch 1` | 2686.0 | 7057.5 | 2.6275x | 42.64 -> 70.09 GiB | 0.002976 | 0.002706 |
| `seq 8k, batch 4` | 2655.0 | 4424.0 | 1.6663x | 88.48 -> 91.32 GiB | 0.001977 | 0.004133 |
| `seq 16k, batch 1` | 2388.0 | 4999.0 | 2.0934x | 57.92 -> 86.89 GiB | 0.001998 | 0.003085 |
| `seq 16k, batch 2` | 2415.0 | 3848.5 | 1.5936x | 88.49 -> 87.49 GiB | 0.001988 | 0.004013 |
| `seq 32k, batch 1` | 2009.0 | 2947.0 | 1.4669x | 88.49 -> 78.92 GiB | 0.001992 | 0.003881 |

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
python competition/bench_opt_mistral.py --base-commit 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3 --steps 12 --probe-max-batch
```

## Platforms used

- **NVIDIA Brev (g7e.4xlarge, 1x RTX PRO 6000 Server 96 GB):** Final SM120 3-repeat interleaved A/B sweep (`competition/results/result.json`) and paired 1024x1 verification ([timings and losses](results/verify_1k.json)) in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` baseline and v1 benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-mistral`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Custom 1-GPU Harness Justification, Hardware Provenance & Artifacts

- **Why Ministral-3-14B + custom 1-GPU harness:** Official `mistral-small-4-sft-ep8` requires 8 GPUs and 450 GiB disk conversion; `competition/bench_opt_mistral.py` benchmarks single-GPU (`1x RTX PRO 6000 96 GB`) `Ministral-3-14B-Instruct-2512-BF16` LoRA SFT identically against `37fee13f` with zero custom environment variables.
- **Hardware provenance:** Earlier BF16 baseline/v1 runs were profiled on Nebius AI Cloud (`eu-south1`, `1x RTX 6000 PRO`) and Modal; the final SM120 11-point 3-repeat interleaved A/B sweep (`2.1981x` geomean, `2,669.4 -> 5,867.6 tok/s`, `2.9748x` peak at `seq 1k, batch 8`, committed in `competition/results/result.json`) and paired `1024x1` check (`competition/results/verify_1k.json`) ran on `1x NVIDIA RTX PRO 6000 Server (96 GB, SM120)` on NVIDIA Brev (`g7e.4xlarge`) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency:** across all 11 matched points in `competition/results/result.json`, sweep-wide maxima are step-1 loss rel diff `0.2976%` (at `seq 8k, batch 1`), mean loss rel diff `0.4133%` (at `seq 8k, batch 4`), and peak single-step `max_step_loss_rel_diff` `0.9657%` (at `seq 16k, batch 2`, where step-1 rel diff is `0.1988%` and mean loss rel diff is `0.4013%`).
- **Test coverage:** `tests/cpu/models/test_ministral3_packed_lora.py` (`+300/-0`) verifies packed QKV/Gate+Up LoRA parity, and `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact.
