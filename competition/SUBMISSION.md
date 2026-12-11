- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-nemotron`

# opt-nemotron: SM120 persistent Triton grouped_mm, fused Mamba-2 SSD + GroupedRMSNormGated + ReLU^2, chunked frozen-head CE, and calibrated selective GC for Nemotron-3.5-Lightning-30B-A3B (1.945x geomean, 2.377x peak)

**Branch (public fork target):** `opt-nemotron`
**Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
**Hardware:** `1x RTX 6000 PRO`

## Summary

Accelerates NVIDIA-Nemotron-3.5-Lightning-30B-A3B LoRA SFT (EP=1) across 1k-32k sequences on 1x RTX 6000 PRO via (1) persistent zero-sync Triton grouped GEMM (halo/kernels/grouped_mm.py) replacing PyTorch GroupMM.cu serial host loops, (2) fused Triton Mamba-2 SSD scan, GroupedRMSNormGated, and ReLU^2 kernels, (3) dropout-aware packed BF16 Tensor-Core LoRA across attention QKV/O, MLP up/down, and Mamba-2 in/out projections plus adaptive dense/chunked frozen-head Liger CE (halo/models/families/nemotron_h.py), (4) SM120 AdamWBF16 multi-tensor launch and single-GPU deferred grad clip, and (5) calibrated selective gradient checkpointing.

- **Geometric mean throughput:** `3079.9 -> 5990.3 tok/s` (**`1.9449x`**, `+94.49%`, peak **`2.3773x`**)
- **Numerical parity (all matched points):** max step-1 relative diff `0.000923`, max mean-loss relative diff `0.001419`
- **Peak VRAM delta:** up to `-4.49 GiB`

## 3-Repeat Benchmark Results

| Point | Base (tok/s) | Head (tok/s) | Speedup | Peak VRAM | Step-1 Rel Diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 823.4 | 1957.5 | 2.3773x | 65.75 -> 65.55 GiB | 0.000395 |
| `seq 1k, batch 8` | 3415.5 | 7121.0 | 2.0849x | 69.08 -> 67.9 GiB | 0.000923 |
| `seq 2k, batch 1` | 1712.5 | 3736.0 | 2.1816x | 66.16 -> 65.81 GiB | 0.000405 |
| `seq 2k, batch 8` | 4064.0 | 7658.0 | 1.8844x | 74.36 -> 72.07 GiB | 0.0 |
| `seq 4k, batch 1` | 2586.0 | 5972.0 | 2.3094x | 66.96 -> 66.34 GiB | 0.0009 |
| `seq 4k, batch 8` | 4486.0 | 7881.0 | 1.7568x | 84.91 -> 80.42 GiB | 0.0 |
| `seq 8k, batch 1` | 3444.5 | 6942.0 | 2.0154x | 69.07 -> 67.9 GiB | 0.0 |
| `seq 8k, batch 4` | 4425.0 | 7702.5 | 1.7407x | 84.91 -> 80.42 GiB | 0.000478 |
| `seq 16k, batch 1` | 3904.0 | 7115.5 | 1.8226x | 74.35 -> 72.07 GiB | 0.000473 |
| `seq 16k, batch 2` | 4303.0 | 7386.5 | 1.7166x | 84.91 -> 80.42 GiB | 0.000474 |
| `seq 32k, batch 1` | 4069.0 | 6756.0 | 1.6604x | 84.91 -> 80.42 GiB | 0.0 |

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

- **Hugging Face Jobs:** Four independent trainer launches on one RTX PRO 6000 in a single job, with a shared model cache. See [timings and input hashes](results/verify_1k.json).

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Nebius:** official 3-repeat interleaved `1x RTX 6000 PRO` benchmark sweeps on Nebius AI Cloud (`eu-south1`) using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal:** iterative B200/RTX kernel profiling and numerical parity verification during development of `opt-nemotron`.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Custom 1-GPU Harness Justification, Live Re-Verification & Artifacts

- **Why custom 1-GPU harness:** Official `nemotron-3.5-lightning-sft-lora-ep8` requires 8 GPUs; `competition/bench_opt_nemotron.py` measures single-GPU (`1x RTX 6000 PRO 96 GB`) LoRA SFT against `37fee13f`.
- **Live HF Jobs HEAD verification:** Re-verified on HF Jobs `rtx-pro-6000` (`blackwell-1.3.0`) at `2.0159x` geomean with `mean_rel=0.000046`. `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (+1/-1) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once`.
- **Sweep artifact:** `competition/results/result.json`.
- **Per-step loss transparency:** across all 11 matched points in competition/results/result.json, sweep-wide maxima are step-1 loss rel diff 0.0923% (at seq 1k batch 8), mean loss rel diff 0.1419% (at seq 1k batch 1), and peak single-step max_step_loss_rel_diff 1.1046% (at seq 1k batch 1, where step-1 rel diff is 0.0395% and mean loss rel diff is 0.1419%).
