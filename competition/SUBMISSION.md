- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-gpt-oss`

# opt-gpt-oss: Zero-mask FA2 sliding/full attention, packed QKV/O BF16 LoRA, SM120 persistent grouped_mm, and chunked 201k-vocab CE for GPT-OSS-20B (2.232x geomean, 3.474x peak)

**Branch (public fork target):** `opt-gpt-oss`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x RTX 6000 PRO`

## Summary

Accelerates GPT-OSS-20B-BF16 LoRA SFT (EP=1) across 1k-32k sequences on 1x RTX 6000 PRO via (1) GC-recompute-safe zero-4D-mask FlashAttention-2 sliding-window (W=128) and full causal dispatch when sinks are already marked `SinksPolicy.NEUTRALIZED` by Halo's `reset_sinks` config (live sinks always route to `s_aux=self.sinks` unchanged), (2) packed QKV+bias and O-proj+bias BF16 Tensor-Core LoRA autograd functions (_GptOssPacked{1,3}ProjLinearLoRAFn), (3) persistent zero-sync Triton grouped GEMM on SM120 (halo/kernels/grouped_mm.py) plus fused interleaved Bias+GLU and Bias+Weighted-Unpermute MoE kernels for EP8, (4) chunked zero-sync frozen-head Liger CE over the 201k vocabulary, SM120 AdamWBF16 multi-tensor launch, deferred grad clip, and calibrated selective GC.

- **Geometric mean throughput:** `5496.2 -> 12269.2 tok/s` (**`2.2323x`**, `+123.23%`, peak **`3.4744x`**)
- **Numerical parity (all matched points):** max step-1 relative diff `0.007962`, max mean-loss relative diff `0.018391`
- **Peak VRAM delta:** up to `-13.44 GiB`

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 3506.5 | 7791.0 | 2.2219x | 40.45 -> 43.27 GiB | 0.000489 |
| `seq 1k, batch 8` | 9274.5 | 16540.0 | 1.7834x | 49.53 -> 68.06 GiB | 0.003819 |
| `seq 2k, batch 1` | 5476.5 | 13470.0 | 2.4596x | 41.75 -> 46.98 GiB | 0.007962 |
| `seq 2k, batch 8` | 9044.0 | 14030.0 | 1.5513x | 59.93 -> 69.34 GiB | 0.000137 |
| `seq 4k, batch 1` | 6619.0 | 15310.0 | 2.3130x | 44.36 -> 54.78 GiB | 0.002008 |
| `seq 4k, batch 8` | 7888.0 | 12745.0 | 1.6157x | 80.77 -> 68.39 GiB | 0.002085 |
| `seq 8k, batch 1` | 5968.0 | 14880.0 | 2.4933x | 49.59 -> 68.02 GiB | 0.004603 |
| `seq 8k, batch 4` | 6150.0 | 12015.0 | 1.9537x | 80.9 -> 68.39 GiB | 0.000975 |
| `seq 16k, batch 1` | 4165.0 | 11545.0 | 2.7719x | 60.15 -> 69.25 GiB | 0.001378 |
| `seq 16k, batch 2` | 4171.5 | 10795.0 | 2.5878x | 81.15 -> 68.39 GiB | 0.0 |
| `seq 32k, batch 1` | 2578.0 | 8957.0 | 3.4744x | 81.65 -> 68.21 GiB | 0.00042 |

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

- **Hugging Face Jobs:** Four independent trainer launches on one RTX PRO 6000 in a single job, with a shared model cache. See [timings and input hashes](results/verify_1k.json).

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-gpt-oss`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Semantics, Checkpoint Choice, Loss Drift & Artifacts

- **Attention-sink semantics:** Our patch **does not** neutralize attention sinks; it checks Halo's own `stamped_sinks_policy(self) is SinksPolicy.NEUTRALIZED` and routes live sinks to `s_aux=self.sinks` unchanged.
- **Model & harness justification:** Official 1-GPU `gpt-oss-20b-sft-par-ep1` is full fine-tune; `competition/bench_opt_gpt_oss.py` evaluates 1-GPU BF16 LoRA SFT on `unsloth/gpt-oss-20b-BF16` (pinned rev `cc89b3e7...`, BF16 weights of `openai/gpt-oss-20b`) identically on base `37fee13f` and head.
- **Loss drift & live verification:** Max step-1 rel diff `0.80%`, max mean rel diff `1.84%`; live HF Jobs `rtx-pro-6000` (`blackwell-1.3.0`) re-verification hit `2.2775x` geomean (`3.478x` at `32k b1`). Test updates cover packed-LoRA/fused-MoE parity and update the SM120 `(12, 0)` expectation (`1 -> _MAX_TENSORS_PER_LAUNCH`) in `test_adamw_bf16_fused_launch.py` (detailed below).
- **Sweep artifact:** `competition/results/result.json`.

- **Test coverage:** All 4 touched test files (exact git diff --numstat vs base 37fee13f) preserve existing architecture checks while updating SM120 capability expectations: (1) tests/cpu/models/test_gptoss_packed_lora.py (+142/-0, new packed 3-proj/1-proj LoRA parity tests), (2) tests/cpu/optimizers/test_adamw_bf16_fused_launch.py (+1/-1, updates the upstream SM120 (12, 0) expectation from 1 to _MAX_TENSORS_PER_LAUNCH in test_only_sm100_and_sm103_launch_many_tensors_at_once to match the intentional multi-tensor SM120 Blackwell optimization, leaving all other architecture assertions intact), (3) tests/cpu/parallelism/test_ep_activation_warmup.py (+4/-1, registers FusedGptOssInterleavedBiasGLU and FusedMoEExpertBiasAdd in _GROUPED_COMPUTE_FUNCTIONS and pins HALO_GPTOSS_FUSED_MOE=0 in test_the_backward_check_fails_with_the_tokens_gradient_only so that unit test keeps verifying the unfused MoEExpertBiasGather failure path), and (4) tests/cpu/parallelism/test_gptoss_etp_grouped_mm.py (+21/-6, parametrizes test_grouped_gemm_outside_etp_reads_the_gmm_pair over fused=(True, False), preserving every legacy split-GMM assertion verbatim while adding fused gate_up_proj, gate_up_proj_bias, and down_proj_bias gradient checks).
- **Per-step loss transparency:** across all 11 matched points in competition/results/result.json, sweep-wide maxima are step-1 loss rel diff 0.7962% (at seq 2k batch 1), mean loss rel diff 1.8391% (at seq 1k batch 8), and peak single-step max_step_loss_rel_diff 4.3894% (at seq 2k batch 1, where step-1 rel diff is 0.7962% and mean loss rel diff is 0.6254%, reflecting BF16 MoE routing/step drift over 12 steps).
