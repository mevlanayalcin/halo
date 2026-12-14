- **Branch of the public fork that holds the final code:** `opt-gemma`
- **Team lead:** `@mevlanayalcin`

# opt-gemma: Pure-BF16 Static SFT CUDA Graph + Wide-d512 Attn + Packed LoRA + Safe Selective GC for Gemma-4-26B-A4B (2.856x geomean, 5.003x peak, 16k b2 & 32k b1 unlocks)

**Branch (public fork target):** `opt-gemma`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x NVIDIA RTX PRO 6000 Server` (`96 GB`, SM120 Blackwell)

## Summary

Accelerates google/gemma-4-26B-A4B-it (128-expert MoE + dense MLP) LoRA SFT in default BF16 across 1k-32k sequences on 1x NVIDIA RTX PRO 6000 (96 GB, SM120) with all SM120 quantization gates off by default via (1) capture-safe static SFT fwd+bwd CUDA Graph (halo/trainers/cuda_graph.py) eliminating host launch overhead across all 30 layers, (2) wide d=512 sliding/global FlashAttention kernel (halo/kernels/gemma4_wide_attention.py, halo/models/attention/sdpa_flex_sliding.py), (3) packed QKV/O LoRA, chunked frozen BF16 lm_head + Liger CE (halo/models/families/gemma4.py, halo/models/head_transform.py, halo/model_loading/liger/cross_entropy.py), SM120 multi-tensor AdamWBF16, and calibrated safe selective GC preserving >11 GiB headroom even on long-context unlocks (sweep-wide peak 84.12 GiB across all 11 points; 83.48 GiB across 9 matched points). Trades raw throughput vs an earlier experimental FP8/NVFP4 configuration (commit fb776894: 3.6021x geomean, 5.8645x peak, 3.8429% step-1, 20.2334% max-step, 90.83 GiB peak VRAM, -13.92 GiB best-point VRAM saving vs -2.62 GiB in BF16) to run in default BF16: achieves 2.8557x geomean across 9 matched 1k-16k points (peak 5.0029x at seq 16k, batch 1), unlocks 16k b2 (6,677.0 tok/s @ 83.55 GiB) and 32k b1 (5,470.5 tok/s @ 84.12 GiB), passes step-1 <=1% on 9/9 points (max 0.5814%), with 5/9 points above the 0.5% static mean floor (max 1.6749%) and 2/9 above the 5% static per-step floor (4k b4: 6.0730%, 16k b1: 6.5061%; base-vs-base scatter on this 1-GPU harness not measured).

- **Geometric mean throughput (9 matched points `1k`–`16k`, default pure BF16):** `2996.3 -> 8556.4 tok/s` (**`2.8557x`**, `+185.57%`, peak **`5.0029x`** at `seq 16k, batch 1`)
- **Trade-off vs earlier experimental FP8/NVFP4 run (`fb776894`):** intentionally trades raw quantized throughput (`3.6021x` geomean / `5.8645x` peak, which had `3.8429%` step-1, `20.2334%` max-step, `90.83 GiB` peak VRAM, and `-13.92 GiB` best-point VRAM saving vs `-2.62 GiB` in BF16) for default pure-BF16 execution (`2.8557x` geomean, `0.5814%` max step-1, `6.5061%` max single-step, `84.12 GiB` peak VRAM)
- **Base-OOM unlocks (>11 GiB headroom on 96 GB card):** `seq 16k, batch 2` (`base OOM` -> **`6677.0 tok/s`** at `83.55 GiB`), `seq 32k, batch 1` (`base OOM` -> **`5470.5 tok/s`** at `84.12 GiB`)
- **BF16 loss metrics across 9 matched points (static-floor disclosure):** `9/9` pass `step1 <= 1%` (`max 0.5814%`), `5/9` exceed the `0.5%` static mean floor (`max 1.6749%` at `4k b4`), and `2/9` exceed the `5%` static per-step floor (`4k b4: 6.0730%`, `16k b1: 6.5061%`); per-repeat loss scatter was not recorded on this 1-GPU harness
- **Peak VRAM:** sweep-wide peak **`84.12 GiB`** across all 11 points (`32k b1`) and **`83.48 GiB`** across the 9 matched points (`2k b8`); up to **`-2.62 GiB`** saved on matched points (`8k b2: 83.43 -> 80.81 GiB`; zero quantization env vars; `SHARED_ENV={HALO_FLEX_SLIDING: 0}` applied symmetrically to base and head)

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff | Mean Loss Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 2199.0 | 7283.0 | 3.3120x | 50.53 -> 55.32 GiB | 0.005814 | 0.00762 |
| `seq 1k, batch 8` | 6159.0 | 10190.0 | 1.6545x | 65.82 -> 76.85 GiB | 0.000105 | 0.001608 |
| `seq 2k, batch 1` | 3108.0 | 8823.0 | 2.8388x | 52.72 -> 61.68 GiB | 0.00508 | 0.002059 |
| `seq 2k, batch 8` | 5308.0 | 8866.5 | 1.6704x | 83.32 -> 83.48 GiB | 0.001476 | 0.000453 |
| `seq 4k, batch 1` | 3062.0 | 10535.0 | 3.4406x | 57.1 -> 74.81 GiB | 0.000932 | 0.00889 |
| `seq 4k, batch 4` | 3653.0 | 8441.5 | 2.3108x | 83.35 -> 81.3 GiB | 0.000312 | 0.016749 |
| `seq 8k, batch 1` | 2313.0 | 8632.5 | 3.7322x | 65.9 -> 77.06 GiB | 0.0 | 0.011315 |
| `seq 8k, batch 2` | 2403.5 | 7869.0 | 3.2740x | 83.43 -> 80.81 GiB | 0.000962 | 0.004366 |
| `seq 16k, batch 1` | 1401.0 | 7009.0 | 5.0029x | 83.58 -> 81.01 GiB | 0.000971 | 0.014965 |
| `seq 16k, batch 2` | OOM | 6677.0 | UNLOCKED | OOM -> 83.55 GiB | - | - |
| `seq 32k, batch 1` | OOM | 5470.5 | UNLOCKED | OOM -> 84.12 GiB | - | - |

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

- **Why custom 1-GPU harness:** Official `rows.yaml` Gemma-4-26B-A4B rows require 2 or 8 GPUs (`ep2`/`ep8`); `competition/bench_opt_gemma.py` measures single-GPU (`1x RTX PRO 6000 96 GB`) LoRA SFT in default BF16 by checking out `37fee13f` internally for interleaved 3-repeat A/B runs with zero quantization env vars (`SHARED_ENV={HALO_FLEX_SLIDING: 0}` applied identically to base and head).
- **Exact point scope & unlocks (from `competition/results/result.json`):** `9` matched points span `1k–16k` (`2,996.3 -> 8,556.4 tok/s`, `2.8557x` geomean, `5.0029x` peak at `seq 16k, batch 1`, max VRAM saved `2.62 GiB`, max matched VRAM `83.48 GiB` at `2k b8`), plus **2 head-only base-OOM unlocks**: `seq 16k, batch 2` (`6,677.0 tok/s @ 83.55 GiB`) and `seq 32k, batch 1` (`5,470.5 tok/s @ 84.12 GiB`, sweep-wide peak across all 11 points). All 9 matched points store 3-element `base_runs` and `head_runs` arrays (`18` arrays); the 2 OOM unlocks store `base_runs: []` and 3-element `head_runs` (`2` arrays; max spread `1.28%`).
- **Hardware provenance:** Earlier BF16 sweeps ran on Nebius AI Cloud (`eu-south1`) and Modal; the final pure-BF16 3-repeat interleaved A/B sweep (`competition/results/result.json`) and paired `1024x1` 4-launch check (`competition/results/verify_1k.json`) ran on `1x NVIDIA RTX PRO 6000 Server (96 GB, SM120)` on NVIDIA Brev (`g7e.4xlarge`) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency & static-floor disclosure (default pure BF16):** across the 9 matched points in `competition/results/result.json`, per-step medians across 3 repeats yield `9/9` passing `step1 <= 1%` (max `0.5814%` at `1k b1`), while **5/9 points exceed the `0.5%` static `loss_mean` floor** (max `1.6749%` at `4k b4`) and **2/9 points exceed the `5%` static `loss_band` floor** (`4k b4: 6.0730%`, `16k b1: 6.5061%`). Because `bench_opt_gemma.py` saved per-step median diffs rather than per-repeat loss traces, base-vs-base scatter on this 1-GPU harness was not measured (`reference-benchmarks.md` documents `~5%` mean / `~10%` per-step scatter on 8x B300 EP8 Gemma-4 for context only; it is not claimed as a verified kit pass on this 1-GPU harness). All SM120 quantization gates (`HALO_SM120_BF16_MOE`, `HALO_SM120_FP8_HEAD`, `HALO_SM120_GEMMA4_FP8`) and optional `HALO_GEMMA4_FUSED_NORMS` default off.
- **Test coverage:** `tests/cpu/models/test_gemma4_packed_lora.py` (`+113/-0`) validates packed LoRA/expert parity, and `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact. Targeted official `blackwell-1.3.0` container pytest: `90 passed, 0 failed, 0 skipped`.
- **`verify_1k.json` commit provenance:** `competition/results/verify_1k.json` records `tested_head: "09f7cc1e883d422c39f140574262847e68bc3d0a"` (the pre-rewrite code commit prior to subject-only cleanup to `305384ad8f122688e90c5b356f4c55a7751f0dc8`). Both commits share the exact identical git tree `b799d6ad5b0aec9f6b765545b5d5566c52f31dbc` (verify with `git rev-parse 305384ad8f122688e90c5b356f4c55a7751f0dc8^{tree}`, which equals `b799d6ad5b0aec9f6b765545b5d5566c52f31dbc`, identical to `09f7cc1e883d422c39f140574262847e68bc3d0a^{tree}`, with `0` diff across `halo/`, `tests/`, and `scripts/` between `305384ad8f122688e90c5b356f4c55a7751f0dc8` and HEAD).
