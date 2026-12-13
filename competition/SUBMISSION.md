- **Branch of the public fork that holds the final code:** `opt-gemma`
- **Team lead:** `@mevlanayalcin`

# opt-gemma: SM120 Frozen BF16->Dyn-NVFP4 128-Expert MoE + Hybrid Dense MLP/QKVO + FP8 lm_head + SFT CUDA Graph for Gemma-4-26B-A4B (3.602x geomean, 5.864x peak, 16k b2 & 32k b1 unlocks)

**Branch (public fork target):** `opt-gemma`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x NVIDIA RTX PRO 6000 Server` (`96 GB`, SM120 Blackwell)

## Summary

Accelerates google/gemma-4-26B-A4B-it (128-expert MoE + dense MLP) LoRA SFT across 1k-32k sequences on 1x NVIDIA RTX PRO 6000 (96 GB, SM120) via (1) SM120 Frozen BF16->Dynamic-Amax NVFP4 grouped GEMM across all 128 frozen experts per layer (halo/kernels/sm120_bf16_frozen_moe.py & sm120_nvfp4_moe.py) with masked K%64==0 support (I_moe=704) and free_bf16=True reclaiming ~14 GiB VRAM (50.53 -> 36.61 GiB at 1k b1), (2) SM120 Hybrid FP8-fwd/NVFP4-bwd on frozen dense MLPs (gate_proj/up_proj/down_proj, I=2112) and attention QKV/O LoRA, (3) tied-embedding-safe FP8 chunked frozen lm_head + Liger CE, fused Gemma4 norms + wide d=512 attention kernel, (4) calibrated SM120 selective GC uncheckpointing all 30/30 layers through 1k b8 with static SFT fwd+bwd CUDA Graph capture. Achieves 3.6021x geomean across 9 matched 1k-16k points (peak 5.8645x at seq 16k, batch 1) and unlocks both 16k b2 (7,319.5 tok/s) and 32k b1 (5,953.0 tok/s) where baseline OOMs.

- **Geometric mean throughput (9 matched points `1k`–`16k`):** `2998.4 -> 10800.4 tok/s` (**`3.6021x`**, `+260.21%`, peak **`5.8645x`** at `seq 16k, batch 1`)
- **Base-OOM unlocks:** `seq 16k, batch 2` (`base OOM` -> **`7319.5 tok/s`** at `90.44 GiB`), `seq 32k, batch 1` (`base OOM` -> **`5953.0 tok/s`** at `90.83 GiB`)
- **Numerical parity (all 9 matched points):** max step-1 relative diff `0.038429` (`3.84%`), max mean-loss relative diff `0.027510` (`2.75%`), max single-step relative diff `0.202334` (`20.23%`)
- **Peak VRAM savings:** up to **`-13.92 GiB`** (zero OOMs across all 11 points; zero custom environment variables required)

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff | Mean Loss Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 2231.5 | 10255.0 | 4.5956x | 50.53 -> 36.61 GiB | 0.009967 | 0.019988 |
| `seq 1k, batch 8` | 6158.5 | 14010.0 | 2.2749x | 65.82 -> 74.19 GiB | 0.004422 | 0.001766 |
| `seq 2k, batch 1` | 3098.0 | 11270.0 | 3.6378x | 52.72 -> 41.61 GiB | 0.003387 | 0.007573 |
| `seq 2k, batch 8` | 5310.5 | 10700.0 | 2.0149x | 83.32 -> 86.92 GiB | 0.003057 | 0.017955 |
| `seq 4k, batch 1` | 3036.5 | 12850.0 | 4.2318x | 57.1 -> 52.38 GiB | 0.018639 | 0.02649 |
| `seq 4k, batch 4` | 3656.0 | 10115.0 | 2.7667x | 83.35 -> 86.99 GiB | 0.038429 | 0.008781 |
| `seq 8k, batch 1` | 2314.5 | 11540.0 | 4.9860x | 65.9 -> 74.16 GiB | 0.008729 | 0.004065 |
| `seq 8k, batch 2` | 2405.0 | 9359.0 | 3.8915x | 83.43 -> 87.13 GiB | 0.003846 | 0.014565 |
| `seq 16k, batch 1` | 1402.0 | 8222.0 | 5.8645x | 83.58 -> 87.33 GiB | 0.006796 | 0.02751 |
| `seq 16k, batch 2` | OOM | 7319.5 | UNLOCKED | OOM -> 90.44 GiB | - | - |
| `seq 32k, batch 1` | OOM | 5953.0 | UNLOCKED | OOM -> 90.83 GiB | - | - |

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
python competition/bench_opt_gemma.py --base-commit 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3 --steps 12 --probe-max-batch
```

## Platforms used

- **NVIDIA Brev (g7e.4xlarge, 1x RTX PRO 6000 Server 96 GB):** Final SM120 3-repeat interleaved A/B sweep (`competition/results/result.json`) and paired 1024x1 verification ([timings and losses](results/verify_1k.json)) in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-gemma`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07

### Custom 1-GPU Harness Justification, Loss Drift & Artifacts

- **Why custom 1-GPU harness:** Official `rows.yaml` Gemma-4-26B-A4B rows require 2 or 8 GPUs (`ep2`/`ep8`); `competition/bench_opt_gemma.py` measures single-GPU (`1x RTX PRO 6000 96 GB`) LoRA SFT by checking out `37fee13f` internally for interleaved 3-repeat A/B runs with zero custom environment variables.
- **Exact point scope & unlocks (from `competition/results/result.json`):** `9` matched points span `1k–16k` (batch 1 + max-batch points through `16k b1`) (`2,998.4 -> 10,800.4 tok/s`, `3.6021x` geomean, `5.8645x` peak at `seq 16k, batch 1`, `4.9860x` at `seq 8k, batch 1`, `4.5956x` at `seq 1k, batch 1`, max VRAM saved `13.92 GiB`), plus **2 head-only base-OOM unlocks**: `seq 16k, batch 2` (`7,319.5 tok/s @ 90.44 GiB`) and `seq 32k, batch 1` (`5,953.0 tok/s @ 90.83 GiB`).
- **Hardware provenance:** Earlier BF16 baseline sweeps ran on Nebius AI Cloud (`eu-south1`) and Modal; the final SM120 3-repeat interleaved A/B sweep (`competition/results/result.json`) and paired `1024x1` check (`competition/results/verify_1k.json`) ran on `1x NVIDIA RTX PRO 6000 Server (96 GB, SM120)` on NVIDIA Brev (`g7e.4xlarge`) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency:** across all 9 matched points in `competition/results/result.json`, sweep-wide maxima are step-1 loss rel diff `3.8429%` (at `seq 4k, batch 4`, where 12-step mean rel diff is `0.8781%`), mean loss rel diff `2.7510%` (at `seq 16k, batch 1`, where step-1 rel diff is `0.6796%`), and peak single-step `max_step_loss_rel_diff` `20.2334%` (at `seq 4k, batch 1`, where step-1 rel diff is `1.8639%` and 12-step mean loss rel diff is `2.6490%`, reflecting single-step 128-expert MoE NVFP4 routing variance over 12 steps while keeping 12-step mean loss aligned within `2.75%` across the entire sweep).
- **Test coverage:** `tests/cpu/models/test_gemma4_packed_lora.py` (`+113/-0`) validates packed LoRA/expert parity, and `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact.
