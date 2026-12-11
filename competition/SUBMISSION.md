- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-gemma`

# opt-gemma: Folded-GQA wide-head (d=512) Triton FlashAttention, SM120 persistent grouped_mm, chunked softcap CE, and calibrated selective GC for Gemma-4-26B-A4B (2.7465x geomean, 4.771x peak)

**Branch (public fork target):** `opt-gemma`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x RTX 6000 PRO`

## Summary

Accelerates google/gemma-4-26B-A4B-it LoRA SFT (EP=1) across 1k-32k sequences on 1x RTX 6000 PRO via (1) folded-GQA block-tiled cuBLAS+Triton FlashAttention for head_dim=512 global layers and FlashAttention-2 sliding-window dispatch for head_dim=256 layers, (2) persistent zero-sync Triton grouped GEMM for 128-expert MoE layers, (3) packed QKV/QK/O BF16 Tensor-Core LoRA and adaptive dense/chunked frozen-head Liger CE with exact final_logit_softcapping=30.0, (4) SM120 AdamWBF16 multi-tensor launch, single-GPU deferred grad clip, and calibrated selective GC.

- **Geometric mean throughput:** `2865.4 -> 7869.6 tok/s` (**`2.7465x`**, `+174.65%`, peak **`4.7711x`**)
- **Numerical parity (all matched points):** max step-1 relative diff `0.005814`, max mean-loss relative diff `0.025787`
- **Peak VRAM delta:** up to `-15.83 GiB` Unlocked OOM points: seq 16k, batch 2, seq 32k, batch 1.

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 1772.5 | 6072.5 | 3.4260x | 50.53 -> 55.71 GiB | 0.005814 |
| `seq 1k, batch 8` | 6087.0 | 9451.5 | 1.5527x | 65.82 -> 65.47 GiB | 0.000105 |
| `seq 2k, batch 1` | 2706.0 | 8163.5 | 3.0168x | 52.72 -> 63.05 GiB | 0.00508 |
| `seq 2k, batch 8` | 5279.0 | 8482.0 | 1.6067x | 83.32 -> 70.28 GiB | 0.001476 |
| `seq 4k, batch 1` | 2988.0 | 8920.0 | 2.9853x | 57.1 -> 63.5 GiB | 0.000932 |
| `seq 4k, batch 4` | 3644.0 | 8071.5 | 2.2150x | 83.35 -> 68.1 GiB | 0.000312 |
| `seq 8k, batch 1` | 2305.5 | 8026.0 | 3.4812x | 65.9 -> 65.68 GiB | 0.0 |
| `seq 8k, batch 2` | 2396.0 | 7523.0 | 3.1398x | 83.43 -> 67.6 GiB | 0.000962 |
| `seq 16k, batch 1` | 1404.5 | 6701.0 | 4.7711x | 83.58 -> 67.8 GiB | 0.000971 |
| `seq 16k, batch 2` | OOM | 6557.5 | UNLOCKED | None -> 74.85 GiB | None |
| `seq 32k, batch 1` | OOM | 5387.5 | UNLOCKED | None -> 75.41 GiB | None |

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

- **Hugging Face Jobs:** Four independent trainer launches on one RTX PRO 6000 in a single job, with a shared model cache. See [timings and input hashes](results/verify_1k.json).

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-gemma`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07

### Custom 1-GPU Harness Justification, Loss Drift & Artifacts

- **Why custom 1-GPU harness:** Official `rows.yaml` Gemma-4-26B-A4B rows require 2 or 8 GPUs (`ep2`/`ep8`); `competition/bench_opt_gemma.py` measures single-GPU (`1x RTX 6000 PRO 96 GB`) LoRA SFT by checking out `37fee13f` internally for interleaved 3-repeat A/B runs.
- **Exact point scope & unlocks (from `competition/results/result.json`):** `9` matched points span `1k–16k` (batch 1 + max-batch points through `16k b1`) (`2,865.4 -> 7,869.6 tok/s`, `2.7465x` geomean, `4.7711x` peak at `16k b1`), plus **2 head-only base-OOM unlocks**: `16k b2` (`6,557.5 tok/s @ 74.85 GiB`) and `32k b1` (`5,387.5 tok/s @ 75.41 GiB`).
- **Loss drift & live HEAD verification:** Committed sweep max step-1 rel diff `0.5814%`, max mean rel diff `2.5787%`; an uncommitted live HF Jobs HEAD verification log with canonical `flash_attention_deterministic()` recorded `2.8175x` geomean, `4.8168x` peak, `1.76%` sweep-wide max mean rel diff, `16k b2` at `6,571 tok/s`, and `2/2` unit tests PASS (no point-level JSON committed for that rerun; all headline figures strictly reflect committed `competition/results/result.json`).
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency:** across all 9 matched points in competition/results/result.json, sweep-wide maxima are step-1 loss rel diff 0.5814% (at seq 1k batch 1), mean loss rel diff 2.5787% (at seq 2k batch 8), and peak single-step max_step_loss_rel_diff 9.2934% (at seq 2k batch 8, where step-1 rel diff is 0.1476% and mean loss rel diff is 2.5787%, reflecting BF16 accumulated step drift over 12 steps).
- **SM120 test update:** `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact.
