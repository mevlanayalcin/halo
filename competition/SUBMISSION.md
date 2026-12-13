- **Branch of the public fork that holds the final code:** `opt-gpt-oss`
- **Team lead:** `@mevlanayalcin`

# opt-gpt-oss: SM120 Frozen BF16->Hybrid MXFP8/Dyn-NVFP4 MoE Grouped GEMM + Hybrid QKVO + FP8 lm_head + SFT CUDA Graph for gpt-oss-20b (2.734x geomean, 4.016x peak)

**Branch (public fork target):** `opt-gpt-oss`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x NVIDIA RTX PRO 6000 Server` (`96 GB`, SM120 Blackwell)

## Summary

Accelerates unsloth/gpt-oss-20b-BF16 (32-expert MoE) LoRA SFT across 1k-32k sequences on 1x NVIDIA RTX PRO 6000 (96 GB, SM120) via (1) SM120 Frozen BF16->Hybrid MoE grouped GEMM (MXFP8 e4m3 forward + zero-sync dynamic atomic-absmax NVFP4 e2m1 backward, halo/kernels/sm120_bf16_frozen_moe.py & sm120_nvfp4_moe.py) with masked K%64==0 tail support (H=2880), tuned Blackwell tiles (128x128x256/128), and free_bf16=True freeing original BF16 expert banks, (2) SM120 Hybrid FP8-fwd/NVFP4-bwd attention QKV/O LoRA with masked K%64==0 SWIZZLE_32_4_4 quantizers (halo/kernels/sm120_nvfp4_linear.py), (3) SM120 FP8 chunked frozen lm_head + Liger CE and capture-safe static SFT fwd+bwd CUDA Graph (halo/trainers/cuda_graph.py), (4) calibrated selective GC for SM120 96 GB VRAM and SM120 AdamWBF16. Achieves 2.7342x geomean across 11 matched 1k-32k points (peak 4.0156x at seq 1k, batch 1, 3.7547x / 9,751 tok/s at 32k b1) with max step-1 loss rel diff 0.0198 and max mean loss rel diff 0.0239.

- **Geometric mean throughput (11 matched points `1k`–`32k`):** `5606.1 -> 15328.2 tok/s` (**`2.7342x`**, `+173.42%`, peak **`4.0156x`** at `seq 1k, batch 1`)
- **Numerical parity (all 11 matched points):** max step-1 relative diff `0.019764` (`1.98%`), max mean-loss relative diff `0.023903` (`2.39%`), max single-step relative diff `0.068428` (`6.84%`)
- **Peak VRAM savings:** up to **`-5.08 GiB`** (zero OOMs across all 11 points; zero custom environment variables required)

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff | Mean Loss Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 3708.0 | 14890.0 | 4.0156x | 40.45 -> 35.37 GiB | 0.015529 | 0.023903 |
| `seq 1k, batch 8` | 9361.5 | 21125.0 | 2.2566x | 49.53 -> 57.65 GiB | 0.003137 | 0.008866 |
| `seq 2k, batch 1` | 5919.0 | 18670.0 | 3.1542x | 41.75 -> 38.21 GiB | 0.016049 | 0.012109 |
| `seq 2k, batch 8` | 9099.0 | 17580.0 | 1.9321x | 59.93 -> 78.92 GiB | 0.008908 | 0.000828 |
| `seq 4k, batch 1` | 6839.0 | 19610.0 | 2.8674x | 44.36 -> 44.67 GiB | 0.015797 | 0.00966 |
| `seq 4k, batch 8` | 7908.5 | 13710.0 | 1.7336x | 80.77 -> 78.09 GiB | 0.007644 | 0.004557 |
| `seq 8k, batch 1` | 5993.0 | 18765.0 | 3.1312x | 49.59 -> 57.61 GiB | 0.019764 | 0.002539 |
| `seq 8k, batch 4` | 6185.0 | 12960.0 | 2.0954x | 80.9 -> 78.09 GiB | 0.009471 | 0.008503 |
| `seq 16k, batch 1` | 4198.0 | 14275.0 | 3.4004x | 60.15 -> 78.84 GiB | 0.007993 | 0.016616 |
| `seq 16k, batch 2` | 4206.5 | 11680.0 | 2.7767x | 81.15 -> 78.1 GiB | 0.011595 | 0.000261 |
| `seq 32k, batch 1` | 2597.0 | 9751.0 | 3.7547x | 81.65 -> 78.01 GiB | 0.0112 | 0.006834 |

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
python competition/bench_opt_gpt_oss.py --base-commit 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3 --steps 12 --probe-max-batch
```

## Platforms used

- **NVIDIA Brev (g7e.4xlarge, 1x RTX PRO 6000 Server 96 GB):** Final SM120 3-repeat interleaved A/B sweep (`competition/results/result.json`) and paired 1024x1 verification ([timings and losses](results/verify_1k.json)) in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-gpt-oss`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Semantics, Checkpoint Choice, Loss Drift & Artifacts

- **Attention-sink semantics:** Our patch **does not** neutralize attention sinks; it checks Halo's own `stamped_sinks_policy(self) is SinksPolicy.NEUTRALIZED` and routes live sinks to `s_aux=self.sinks` unchanged.
- **Model & harness justification:** Official 1-GPU `gpt-oss-20b-sft-par-ep1` is full fine-tune; `competition/bench_opt_gpt_oss.py` evaluates 1-GPU BF16 LoRA SFT on `unsloth/gpt-oss-20b-BF16` (pinned rev `cc89b3e7...`, BF16 weights of `openai/gpt-oss-20b`) identically on base `37fee13f` and HEAD with zero custom environment variables.
- **Hardware provenance & verification:** Earlier BF16 baseline sweeps ran on Nebius AI Cloud (`eu-south1`) and Modal; the final SM120 11-point 3-repeat interleaved A/B sweep (`2.7342x` geomean, `5,606.1 -> 15,328.2 tok/s`, `4.0156x` peak at `seq 1k, batch 1`, `3.7547x` at `seq 32k, batch 1`, committed in `competition/results/result.json`) and paired `1024x1` check (`competition/results/verify_1k.json`) ran on `1x NVIDIA RTX PRO 6000 Server (96 GB, SM120)` on NVIDIA Brev (`g7e.4xlarge`) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency:** across all 11 matched points in `competition/results/result.json`, sweep-wide maxima are step-1 loss rel diff `1.9764%` (at `seq 8k, batch 1`, where 12-step mean rel diff is `0.2539%`), mean loss rel diff `2.3903%` (at `seq 1k, batch 1`), and peak single-step `max_step_loss_rel_diff` `6.8428%` (at `seq 1k, batch 1`, where step-1 rel diff is `1.5529%` and 12-step mean loss rel diff is `2.3903%`, reflecting bounded MXFP8/dynamic-amax NVFP4 MoE routing step drift over 12 steps).
- **Test coverage:** All 4 touched test files (exact `git diff --numstat` vs base `37fee13f`) preserve existing architecture checks while updating SM120 capability expectations: (1) `tests/cpu/models/test_gptoss_packed_lora.py` (`+142/-0`, new packed 3-proj/1-proj LoRA parity tests), (2) `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`, updates the upstream SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional multi-tensor SM120 Blackwell optimization, leaving all other architecture assertions intact), (3) `tests/cpu/parallelism/test_ep_activation_warmup.py` (`+4/-1`, registers `FusedGptOssInterleavedBiasGLU` and `FusedMoEExpertBiasAdd` in `_GROUPED_COMPUTE_FUNCTIONS` and pins `HALO_GPTOSS_FUSED_MOE=0` in `test_the_backward_check_fails_with_the_tokens_gradient_only` so that unit test keeps verifying the unfused `MoEExpertBiasGather` failure path), and (4) `tests/cpu/parallelism/test_gptoss_etp_grouped_mm.py` (`+21/-6`, parametrizes `test_grouped_gemm_outside_etp_reads_the_gmm_pair` over `fused=(True, False)`, preserving every legacy split-GMM assertion verbatim while adding fused `gate_up_proj`, `gate_up_proj_bias`, and `down_proj_bias` gradient checks).
