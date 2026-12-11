- **Branch of the public fork that holds the final code:** `opt-mistral`
- **Team lead:** `@mevlanayalcin`

# opt-mistral: All-4-projection stateless Philox dropout, fused GU_REPLAY packed LoRA MLP, zero-copy BSHD FA2 RoPE+Llama4Scale, and 3-tier selective GC for Ministral-3-14B (1.662x geomean, 1.998x peak, 32k b2 unlock)

**Branch (public fork target):** `opt-mistral`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x RTX 6000 PRO` (`96 GB`)

## Summary

Accelerates Ministral-3-14B-Instruct-2512 LoRA SFT across 1k-32k sequences on 1x RTX 6000 PRO via (1) all-4-projection stateless Triton Philox dropout fused into packed BF16 Tensor-Core base+LoRA addmm (QKV, O, Gate+Up, Down), eliminating 3.85 GiB/layer of PEFT lora_dropout=0.05 activation copies and masks at 32k with exact backward gradient parity, (2) _M3FusedPackedLoRAMLPFn supporting both NO_GC (save_gu=True, dropping act for -1.0 GiB/layer @ 32k) and GU_REPLAY (save_gu=False, recomputing W_gu in backward for -3.0 GiB/layer @ 32k) with single-pass Triton SiLU-Mul backward kernels, (3) zero-copy BSHD Triton RoPE+Llama4Scale feeding FlashAttention-2 directly with per-step scale caching and fused RMSNorm/ResidualAdd+RMSNorm, (4) seq_len-aware 3-tier selective gradient checkpointing (FULL_GC -> ATTN_LIVE+GU_REPLAY -> NO_GC), frozen-vision text-only offload, chunked frozen-head Liger CE, and SM120 AdamWBF16, unlocking seq 32k batch 2 (2,610.0 tok/s, 72.57 GiB) where base OOMs.

- **Geometric mean throughput (11 matched points `1k`–`32k`):** `2679.6 -> 4453.0 tok/s` (**`1.6618x`**, `+66.18%`, peak **`1.9981x`** at `seq 1k, batch 8`)
- **Base-OOM unlock:** `seq 32k, batch 2` (`base OOM` -> **`2,610.0 tok/s` at `72.57 GiB`**, 3/3 zero-OOM)
- **Numerical parity (all 11 matched points):** max step-1 relative diff `0.000803` (`0.0` on 9/11 points), max mean-loss relative diff `0.000451` (`0.0` on `2k b8` & `32k b1`)
- **Peak VRAM delta:** up to **`-11.79 GiB`** (`88.49 -> 76.70 GiB` on `16k b2`, `88.49 -> 78.76 GiB` on `32k b1`)

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff | Mean Loss Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 2959.5 | 5310.0 | 1.7942x | 29.26 -> 32.53 GiB | 0.000803 | 0.000359 |
| `seq 1k, batch 8` | 2911.5 | 5817.5 | 1.9981x | 42.63 -> 67.11 GiB | 0.0 | 0.00013 |
| `seq 2k, batch 1` | 3070.5 | 5561.0 | 1.8111x | 31.17 -> 38.16 GiB | 0.000413 | 4.6e-05 |
| `seq 2k, batch 8` | 2815.5 | 4892.0 | 1.7375x | 57.92 -> 79.45 GiB | 0.0 | 0.0 |
| `seq 4k, batch 1` | 2979.0 | 5491.5 | 1.8434x | 35.0 -> 49.67 GiB | 0.0 | 0.000139 |
| `seq 4k, batch 8` | 2741.0 | 4134.0 | 1.5082x | 88.48 -> 81.49 GiB | 0.0 | 4.6e-05 |
| `seq 8k, batch 1` | 2668.0 | 5065.0 | 1.8984x | 42.64 -> 72.68 GiB | 0.0 | 0.000451 |
| `seq 8k, batch 4` | 2621.0 | 3866.0 | 1.4750x | 88.48 -> 79.89 GiB | 0.0 | 0.000186 |
| `seq 16k, batch 1` | 2412.0 | 3871.0 | 1.6049x | 57.92 -> 85.7 GiB | 0.0 | 4.5e-05 |
| `seq 16k, batch 2` | 2408.0 | 3421.0 | 1.4207x | 88.49 -> 76.7 GiB | 0.0 | 4.7e-05 |
| `seq 32k, batch 1` | 2070.0 | 2759.5 | 1.3331x | 88.49 -> 78.76 GiB | 0.0 | 0.0 |
| `seq 32k, batch 2` | OOM | 2610.0 | UNLOCKED | OOM -> 72.57 GiB | - | - |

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

- **Hugging Face Jobs:** Four independent trainer launches on one RTX PRO 6000 in a single job, with a shared model cache. See [timings and input hashes](results/verify_1k.json).

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` baseline and v1 benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-mistral`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Custom 1-GPU Harness Justification, Hardware Provenance & Artifacts

- **Why Ministral-3-14B + custom 1-GPU harness:** Official `mistral-small-4-sft-ep8` requires 8 GPUs and 450 GiB disk conversion; `competition/bench_opt_mistral.py` benchmarks single-GPU (`1x RTX 6000 PRO 96 GB`) `Ministral-3-14B-Instruct-2512-BF16` LoRA SFT against `37fee13f`.
- **Hardware provenance:** Initial baseline and v1 sweeps ran on Nebius AI Cloud (`eu-south1`, `1x RTX 6000 PRO`); the final v2.3 12-point 3-repeat sweep (`1.6618x` geomean, `1.9981x` peak, `32k b2` unlocked, committed in `competition/results/result.json`) ran on `1x RTX 6000 PRO` (`AWS SageMaker ml.g7e.12xlarge` single-GPU pinned) with follow-up live verification on `HF Jobs` (`blackwell-1.3.0`).
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency:** across all 11 matched points in competition/results/result.json, sweep-wide maxima are step-1 loss rel diff 0.0803% (at seq 1k batch 1), mean loss rel diff 0.0451% (at seq 8k batch 1), and peak single-step max_step_loss_rel_diff 0.1565% (at seq 4k batch 1, where step-1 rel diff is 0.0000% and mean loss rel diff is 0.0139%).
- **SM120 test update:** `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact.
