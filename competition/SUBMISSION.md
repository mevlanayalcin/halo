- **Branch of the public fork that holds the final code:** `opt-gpt-oss`
- **Team lead:** `@mevlanayalcin`

# opt-gpt-oss: Pure-BF16 Static SFT CUDA Graph + Fused MoE Interleaved BiasGLU + Packed QKV/O LoRA + Safe Selective GC for gpt-oss-20b (2.300x geomean, 3.533x peak, -8.70 GiB VRAM)

**Branch (public fork target):** `opt-gpt-oss`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x NVIDIA RTX PRO 6000 Server` (`96 GB`, SM120 Blackwell)

## Summary

Accelerates unsloth/gpt-oss-20b-BF16 (32-expert MoE) LoRA SFT in default BF16 across 1k-32k sequences on 1x NVIDIA RTX PRO 6000 (96 GB, SM120) with all SM120 quantization gates off by default via (1) capture-safe static SFT fwd+bwd CUDA Graph (halo/trainers/cuda_graph.py) eliminating host launch overhead across all 24 MoE+Attention layers, (2) fused Triton FusedGptOssInterleavedBiasGLU and FusedMoEExpertBiasAdd kernels (halo/distributed/expert_parallel/families/gpt_oss.py), (3) packed 3-proj QKV and 1-proj O BF16 LoRA with live attention sinks preserved intact (s_aux=self.sinks whenever stamped_sinks_policy is not NEUTRALIZED), (4) chunked frozen BF16 lm_head + Liger CE, SM120 multi-tensor AdamWBF16, and calibrated safe selective GC saving up to 8.70 GiB VRAM (<=74.08 GiB peak across all 11 points). Trades raw throughput vs an earlier experimental MXFP8/NVFP4 configuration (commit 86673d4b: 2.7342x geomean, 4.0156x peak, 1.9764% step-1, 2.3903% mean, 6.8428% max-step, 78.92 GiB peak VRAM, -5.08 GiB max saved vs -8.70 GiB in BF16) to run in default BF16: achieves 2.2995x geomean across 11 matched 1k-32k points (peak 3.5331x at seq 32k, batch 1), passes step-1 <=1% (max 0.7962%) and max single-step <=5% (max 3.7720%) on 11/11 points, while 4/11 points exceed the 0.5% static mean floor (1k b8: 1.8701%; 4k b1: 0.8218%; 8k b1: 0.6384%; 16k b2: 0.5527%; base-vs-base scatter on this 1-GPU harness not measured).

- **Geometric mean throughput (11 matched points `1k`–`32k`, default pure BF16):** `5662.7 -> 13021.2 tok/s` (**`2.2995x`**, `+129.95%`, peak **`3.5331x`** at `seq 32k, batch 1`)
- **Trade-off vs earlier experimental MXFP8/NVFP4 run (`86673d4b`):** intentionally trades raw quantized throughput (`2.7342x` geomean / `4.0156x` peak, which had `1.9764%` step-1, `2.3903%` mean, `6.8428%` max-step, `78.92 GiB` peak VRAM, and `-5.08 GiB` max saved vs `-8.70 GiB` in BF16) for default pure-BF16 execution (`2.2995x` geomean, `0.7962%` max step-1, `3.7720%` max single-step, `74.08 GiB` peak VRAM)
- **BF16 loss metrics across 11 matched points (static-floor disclosure):** `11/11` pass `step1 <= 1%` (`max 0.7962%`), `11/11` pass `max_step <= 5%` (`max 3.7720%`), and `7/11` pass the `0.5%` static mean floor while **4/11 exceed `0.5%`** (`1k b8: 1.8701%`, `4k b1: 0.8218%`, `8k b1: 0.6384%`, `16k b2: 0.5527%`; `<= 0.8218%` on all 10 non-`1k b8` points; per-repeat loss scatter was not recorded on this 1-GPU harness)
- **Peak VRAM savings:** up to **`-8.70 GiB`** (`32k b1: 81.65 -> 72.95 GiB`; sweep-wide peak `<= 74.08 GiB` across all 11 points = `21+ GiB` headroom; zero quantization env vars; `SHARED_ENV={HALO_FLEX_SLIDING: 0}` applied symmetrically to base and head)

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff | Mean Loss Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 3893.0 | 10715.0 | 2.7524x | 40.45 -> 43.34 GiB | 0.000489 | 0.001301 |
| `seq 1k, batch 8` | 9435.0 | 17365.0 | 1.8405x | 49.53 -> 70.47 GiB | 0.003819 | 0.018701 |
| `seq 2k, batch 1` | 6076.0 | 14235.0 | 2.3428x | 41.75 -> 47.05 GiB | 0.007962 | 0.000157 |
| `seq 2k, batch 8` | 9111.0 | 14495.0 | 1.5909x | 59.93 -> 74.08 GiB | 0.000137 | 0.002588 |
| `seq 4k, batch 1` | 6941.0 | 15810.0 | 2.2778x | 44.36 -> 54.84 GiB | 0.002008 | 0.008218 |
| `seq 4k, batch 8` | 7919.5 | 12980.0 | 1.6390x | 80.77 -> 73.13 GiB | 0.002085 | 0.000569 |
| `seq 8k, batch 1` | 6002.5 | 15540.0 | 2.5889x | 49.59 -> 70.42 GiB | 0.004603 | 0.006384 |
| `seq 8k, batch 4` | 6194.5 | 12270.0 | 1.9808x | 80.9 -> 73.13 GiB | 0.000975 | 0.000211 |
| `seq 16k, batch 1` | 4211.5 | 11945.0 | 2.8363x | 60.15 -> 73.99 GiB | 0.001378 | 0.00127 |
| `seq 16k, batch 2` | 4211.5 | 11050.0 | 2.6238x | 81.15 -> 73.13 GiB | 0.0 | 0.005527 |
| `seq 32k, batch 1` | 2604.5 | 9202.0 | 3.5331x | 81.65 -> 72.95 GiB | 0.00042 | 0.000797 |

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

- **Attention-sink semantics:** Our patch **does not** neutralize attention sinks: in `halo/models/families/gpt_oss.py:345`, it checks Halo's own `stamped_sinks_policy(self) is SinksPolicy.NEUTRALIZED`, keeping live sinks active (`s_aux=self.sinks`) whenever the policy is NOT `NEUTRALIZED` and bypassing sinks only when Halo itself explicitly stamps `SinksPolicy.NEUTRALIZED`.
- **Model & harness justification:** Official 1-GPU `gpt-oss-20b-sft-par-ep1` is full fine-tune; `competition/bench_opt_gpt_oss.py` evaluates 1-GPU default BF16 LoRA SFT on `unsloth/gpt-oss-20b-BF16` (pinned rev `cc89b3e7...`, BF16 weights of `openai/gpt-oss-20b`) identically on base `37fee13f` and HEAD with zero quantization env vars (`SHARED_ENV={HALO_FLEX_SLIDING: 0}` applied symmetrically to base and head).
- **Hardware provenance & verification:** Earlier BF16 baseline sweeps ran on Nebius AI Cloud (`eu-south1`) and Modal; the final pure-BF16 11-point 3-repeat interleaved A/B sweep (`2.2995x` geomean, `5,662.7 -> 13,021.2 tok/s`, `3.5331x` peak at `seq 32k, batch 1`, `-8.70 GiB` VRAM saved, committed in `competition/results/result.json` with full `n=3` `base_runs` and `head_runs` arrays, `max spread 0.98%`) and paired `1024x1` 4-launch check (`competition/results/verify_1k.json`) ran on `1x NVIDIA RTX PRO 6000 Server (96 GB, SM120)` on NVIDIA Brev (`g7e.4xlarge`) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency & static-floor disclosure (default pure BF16):** across all 11 matched points in `competition/results/result.json`, per-step medians across 3 repeats yield `11/11` passing `step1 <= 1%` (max `0.7962%` at `2k b1`) and `11/11` passing `max_step <= 5%` (max `3.7720%` at `1k b8`), while **4/11 points exceed the `0.5%` static `loss_mean` floor** (`1k b8: 1.8701%`, `4k b1: 0.8218%`, `8k b1: 0.6384%`, `16k b2: 0.5527%`; `<= 0.8218%` on the other 10 points, `0.0211%` at `8k b4`, `0.0797%` at `32k b1`). Because `bench_opt_gpt_oss.py` saved per-step median diffs rather than per-repeat loss traces, base-vs-base scatter on this 1-GPU harness was not measured; native BF16 MoE top-k routing non-associativity under fused kernels at `lr=2e-4` is hypothesized as a plausible cause, though systematic numerical drift from kernel fusion cannot be ruled out without repeat-level loss traces.
- **Test coverage:** All 4 touched test files (exact `git diff --numstat` vs base `37fee13f`) preserve existing architecture checks while updating SM120 capability expectations: (1) `tests/cpu/models/test_gptoss_packed_lora.py` (`+142/-0`, new packed 3-proj/1-proj LoRA parity tests), (2) `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`, updates the upstream SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional multi-tensor SM120 Blackwell optimization, leaving all other architecture assertions intact), (3) `tests/cpu/parallelism/test_ep_activation_warmup.py` (`+4/-1`, registers `FusedGptOssInterleavedBiasGLU` and `FusedMoEExpertBiasAdd` in `_GROUPED_COMPUTE_FUNCTIONS` and pins `HALO_GPTOSS_FUSED_MOE=0` in `test_the_backward_check_fails_with_the_tokens_gradient_only` so that unit test keeps verifying the unfused `MoEExpertBiasGather` failure path), and (4) `tests/cpu/parallelism/test_gptoss_etp_grouped_mm.py` (`+21/-6`, parametrizes `test_grouped_gemm_outside_etp_reads_the_gmm_pair` over `fused=(True, False)`, preserving every legacy split-GMM assertion verbatim while adding fused `gate_up_proj`, `gate_up_proj_bias`, and `down_proj_bias` gradient checks). Targeted official `blackwell-1.3.0` container pytest: `182 passed (+8 subtests), 0 failed, 0 skipped`.
- **`verify_1k.json` commit provenance:** `competition/results/verify_1k.json` records `tested_head: "e0a4681632f0862b3a8c124f084379d9599fe534"` (the pre-rewrite code commit prior to subject-only cleanup to `1a9c901145147364215cc58c2f3d27de0d9bbf9e`). Both commits share the exact identical git tree `070459ceb4d428533c79b5519911b7e5fdea841a` (verify with `git rev-parse 1a9c901145147364215cc58c2f3d27de0d9bbf9e^{tree}`, which equals `070459ceb4d428533c79b5519911b7e5fdea841a`, identical to `e0a4681632f0862b3a8c124f084379d9599fe534^{tree}`, with `0` diff across `halo/`, `tests/`, and `scripts/` between `1a9c901145147364215cc58c2f3d27de0d9bbf9e` and HEAD).
