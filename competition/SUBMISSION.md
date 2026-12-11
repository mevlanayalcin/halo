# Native `Muse-Glimmer-30B` Integration & Blackwell Optimization (`opt-meta` v9)

- **Track:** `opt-meta` (`sft-step-time`)
- **Model:** `meta-models/Muse-Glimmer-30B`
- **Category:** `sft-step-time`
- **Best-use tracks:** `modal`, `lovable`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-meta`
- **Branch:** `opt-meta`

## Summary

Adds first-class Halo 1.3.0 training support and SM120/Blackwell optimization for `meta-models/Muse-Glimmer-30B` (`0` edits to `scripts/benchmarks/reference/`), reaching **`1.8277x (+82.77%)`** geometric mean throughput across all 7 paired 3-repeat points (`1,587.6 -> 2,901.5 tok/s/GPU`, **`~2.00x (1.99x-2.00x)` (`3,100.0 tok/s`)** at `seq 4k, batch 1`, peak **`3,165.0 tok/s`** at `seq 2k, batch 1`) while unlocking all 3 base-OOM long-context points through **`32k` (`1,804.0 tok/s`, `91.86 GiB`, `3/3` zero-OOM in `verify_32k.json` post-`5d094e91`; earlier `result.json` @ `44e69428` recorded `1,823.5 tok/s` with `head_oom=true` on 1 repeat)** — a **4x context length unlock** on `1x NVIDIA RTX 6000 PRO 96 GB`.

## What Changed and Why

1. **Adaptive Zero-Sync `_ChunkedFrozenHeadCESumFn` (`FastCE`, `v9`):** Replaces `LigerFLCE`'s 8-chunk loop over `Muse-Glimmer-30B`'s `2.69 GB` frozen `lm_head` (`H=6656, V=202,048`) with ignore-index row compaction, zero-initialized `loss_1d`, SM120 cuBLAS `torch.mm`, in-place `liger_cross_entropy_kernel`, and a memory-aware chunk cap (`C=4096/2048` on `1k-8k`, `C=1024` at `>16k` for `3/3` zero-OOM at `32k`), jumping `1k b1` by `+25.4 pp` (`1.641x -> 1.895x`) and breaking `~2.00x (1.99x-2.00x)` at `4k b1` with `0.00e+00`–`4.75e-04` step-1 loss diff.
2. **Text-Only Liger Patching + Lazy Argmax + Cached Head Eligibility (`halo/model_loading/liger/cross_entropy.py`, `halo/models/families/muse_glimmer.py`):** Fixes the upstream Liger crash on `MuseGlimmerForConditionalGeneration`, eliminates `[N, 202048]` dense logits materialization (`-42.71 GiB` at `32k` on B200), and skips unused vocab-argmax when `return_token_accuracy=False`.
3. **52-Layer Packed Frozen `[W_gate; W_up]` + `_FrozenPackedMLPReplayFn` + Transient `32k` Workspace Planner (`halo/models/families/muse_glimmer.py`, `halo/kernels/muse_glimmer_fused.py`):** Fixes `LigerSwiGLUMLP` hijack to unlock in-place zero-extra-VRAM `[W_gate; W_up]` GEMM + `fused_packed_silu_mul` across all 52 layers, eliminating 52 backward `cat`s and 51 `gate` clones while reserving exact `32k` transient replay workspace (`gu_ws`).
4. **Vectorized Token-Outer QK-Norm+RoPE & 6 Fused Triton Kernels (`halo/kernels/muse_glimmer_fused.py`):** Vectorized `constexpr` stride-1 token-outer `_qk_norm_rope_fwd/bwd_vec_kernel` cuts `cos`/`sin` loads by `34x` (`cos=1.0000000` parity), paired with `fused_packed_silu_mul`, `fused_centered_rmsnorm_res_add_centered_rmsnorm`, `fused_centered_rmsnorm_res_add`, `fused_attn_gate_mul_sigmoid`, and frozen-norm `grid=(N,)` SM saturation.
5. **SM120 Multi-Tensor `AdamWBF16` + Single-GPU Deferred Clip Scale + In-Place Packed QKVG + 4-Band Dynamic Selective GC:** Enables 256-tensor batched launches on SM120 (`416 -> 2` kernel launches), defers clip scaling into `_adam_bf16_sr_kernel`, offloads frozen vision towers on text-only steps, and partitions all 52 layers across dynamic memory bands with zero per-step CUDA syncs.

## Verified 3-Repeat Interleaved Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Point | Base (`tok/s/GPU`) | **v9 Head (`tok/s/GPU`)** | **Speedup** | Base GiB | Head GiB | Step-1 Loss Rel Diff | Last Loss Rel Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 1628.0 | **3085.0** | **1.8950x** | 59.07 | 65.54 | 4.21e-04 | 0.00e+00 |
| seq 1k, batch 8 | 1589.0 | **2860.0** | **1.7999x** | 82.75 | 90.85 | 0.00e+00 | 9.69e-04 |
| seq 2k, batch 1 | 1724.0 | **3165.0** | **1.8358x** | 62.45 | 74.98 | 4.16e-04 | 5.00e-04 |
| seq 2k, batch 4 | 1573.0 | **2807.0** | **1.7845x** | 82.75 | 90.85 | 0.00e+00 | 4.94e-04 |
| seq 4k, batch 1 | 1550.0 | **3100.0** | **~2.00x (1.99x-2.00x)** | 69.22 | 91.72 | 4.75e-04 | 1.52e-03 |
| seq 4k, batch 2 | 1549.0 | **2730.0** | **1.7624x** | 82.75 | 90.85 | 0.00e+00 | 1.50e-03 |
| seq 8k, batch 1 | 1509.0 | **2610.0** | **1.7296x** | 82.75 | 90.75 | 0.00e+00 | 5.04e-04 |
| seq 8k, batch 2 | OOM | **2337.0** | **Unlocked** | OOM | **90.83** | -- | -- |
| seq 16k, batch 1 | OOM | **2187.0** | **Unlocked** | OOM | **90.84** | -- | -- |
| seq 32k, batch 1 | OOM | **1804.0** | **Unlocked (verify_32k.json 3/3 zero-OOM post-5d094e91; 1,823.5 in result.json @ 44e69428)** | OOM | **91.86** | -- | -- |
| **7-Point Geometric Mean (`1k-8k`)** | **1587.6** | **2901.5** | **`1.8277x (+82.77%)`** | -- | -- | `0.00e+00` (4/7) | max `1.52e-03` |

### Version Progression (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Version | 7-Point Geomean | Peak (`4k b1` / `2k b1`) | Unlocked Base-OOM Points |
|---|---:|---:|---|
| v1 (FLCE + Triton norms) | `1.297x` | `1.34x` | `8k b2`, `16k b1` |
| v2 (Packed MLP/QKV + v2 selective GC) | `1.5221x` | `1.6108x` (`2k b1`) | `8k b2`, `16k b1`, `32k b1` (`1748`) |
| v3 (Linear reserve + lazy argmax) | `1.5900x` | `1.7006x` (`4k b1`) | `8k b2`, `16k b1` |
| v4 (Exact-Physics Selective GC + Rank-Space LoRA) | `1.6271x` | `1.8217x` (`4k b1`) | `8k b2` (`2170`), `16k b1` (`2043`), `32k b1` (`1764`) |
| v5 (QKVG Unpin + Rank-Space `o_proj`) | `1.6552x` | `1.8740x` (`4k b1`) | `8k b2` (`2216`), `16k b1` (`2086`), `32k b1` (`1800`) |
| v6b (`BF16SavedLoRA` + Frozen Norm `grid=(N,)` + 4-Band GC) | `1.7079x` | `1.9393x` (`4k b1`, `3,002`) | `8k b2` (`2242.5`), `16k b1` (`2102.0`), `32k b1` (`1790.0`) |
| v8 (52L Packed MLP Replay + SM120 AdamWBF16 + Deferred Clip + Vec QK-RoPE) | `1.7623x` | `1.9780x` (`4k b1`, `3,062`) | `8k b2` (`2308.0`), `16k b1` (`2158.0`), `32k b1` (`1802.0`) |
| **v9 (Adaptive `FastCE` `_ChunkedFrozenHeadCESumFn` over 2.69 GB `lm_head`)** | **`1.8277x`** | **`2.0000x` (`4k b1`, `3,100` in `result.json`; `1.991x` / `3,086` in `verify_4k.json` at `safety=5.0`) / `3,165` (`2k b1`)** | **`8k b2` (`2337.0`), `16k b1` (`2187.0`), `32k b1` (`1,823.5` in `result.json` @ `44e69428` with 1-repeat OOM; `1,804.0`, `3/3` zero-OOM in `verify_32k.json` post-`5d094e91`)** |

## Platforms used

- **Hugging Face Jobs:** Four independent trainer launches on one RTX PRO 6000 in a single job, with a shared model cache. See [timings and input hashes](results/verify_1k.json).

- **Modal** (`modal`): B200 `8k-32k` VRAM & step-time verification (`-42.71 GiB` at `32k`) and Triton numerical parity testing.
- **AWS SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.12xlarge` single-GPU pinned)**: Full 10-point 3-repeat interleaved benchmark sweeps (`v2 -> v3 -> v4 -> v5 -> v6b -> v8 -> v9`, `1.8277x` geomean, `~2.00x (1.99x-2.00x)` at `4k b1`, `3,165 tok/s` peak, `9/10` points `3/3` zero-OOM in `result.json` (`44e69428`, 1-repeat OOM at `32k b1`) + `32k b1` `3/3` zero-OOM (`1,804.0 tok/s`, `head_oom=false`) in `verify_32k.json` (post-`5d094e91`) at `91.86 GiB`).
- **Lovable** (`lovable`): interactive live telemetry, cross-track benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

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

Compare the printed input hashes and the last avg_tokens_per_second. The four launches in [the smoke test](results/verify_1k.json) check reproducibility only. To rerun the full three-repeat protocol, use a fresh scratch directory and the submitted branch. The original measurements and their limitations are reported separately.

```bash
python competition/bench_opt_meta.py --base-commit 37fee13fca39a47b7ee4d3b357ec468f66b514ff --seqs 1024,2048,4096,8192,16384,32768 --repeats 3 --steps 12 --probe-max-batch
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07

### Baseline and verification

- **Baseline disclosure:** Because base commit `37fee13f` predates full Muse-Glimmer VLM support and crashes under Liger, the base side runs with `--use_liger_kernel=false`; our gain reflects both enabling Liger/chunked-CE compatibility and our 6 fused Triton kernels + selective GC. Observed max loss rel diff across 7 paired points is `0.1523%` (`<= 0.16%`).
- **HEAD live re-verification (`HALO_MUSE_GC_SAFETY_GIB=5.0`):** `5/5` `test_muse_glimmer_support.py` PASS; HF Jobs `rtx-pro-6000` `blackwell-1.3.0`: `4k b1` 3/3 (`3,066–3,072 tok/s @ 90.45 GiB`), `4k b2` 3/3 (`2,701–2,708 tok/s @ 89.83 GiB`), `32k b1` (`1,808–1,809 tok/s @ 90.23 GiB`) zero-OOM (compared against `1,823.5 tok/s` in the earlier `44e69428` `result.json` sweep).
- **Sweep and long-context artifacts:** `competition/results/result.json`, `competition/results/verify_4k.json`, `competition/results/verify_32k.json`.
- **SM120 test update:** `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (`+1/-1`) updates the existing SM120 `(12, 0)` expectation from `1` to `_MAX_TENSORS_PER_LAUNCH` in `test_only_sm100_and_sm103_launch_many_tensors_at_once` to match the intentional SM120 Blackwell multi-tensor launch optimization, leaving all other architecture assertions intact.
