# opt-hf: Direct Rust Parquet Streaming, Fused C/OpenMP EOS+BFD Packer, and Zero-Copy Arrow IPC Writer

- **Track:** `opt-hf` (`data-processing`, plus `tokenization` across all 6 reference model families)
- **Branch:** `opt-hf`
- **Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `opt-hf`

## Summary of Changes

Primary `opt-hf` data-preparation edits live in `halo/data/preprocessed/fast_prep_engine.py`, `halo/data/preprocessed/preparation.py`, and `halo/data/preprocessed/prepare_dataset_tool.py` (with secondary Qwen3/GRPO GPU kernel & trainer files and the `tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` (+1/-1) SM120 `(12, 0)` expectation update (`1 -> _MAX_TENSORS_PER_LAUNCH`) making up the full 27-file diff (24 code/manifest/test files + 3 committed result JSON artifacts); `0` changes to `scripts/benchmarks/reference/`):

1. **Direct Rust Parquet streaming & immutable snapshot cache (`fast_prep_engine.py`):**
   - Streams local `.parquet` text columns directly through `gigatoken.ParquetFileSource`, bypassing intermediate Arrow string materialization and Python multiprocessing IPC.
   - Replaces Python `AutoTokenizer` GIL contention with a Rust `tokenizers.Tokenizer` proxy (`_FastTextTokenizerProxy`) cached per immutable local snapshot `(realpath, tok_mtime_ns, tok_size, cfg_mtime_ns, cfg_size)` (bounded at 8 entries) while verifying parity against 16 live rows from the input Parquet file on every run.
2. **Fused C/OpenMP EOS injection + exact BFD packing (`fast_pack_ak_tokenized_bfd`):**
   - `bfd_plan_create_ex` and `bfd_plan_gather_u32_with_eos_i32` read directly from `gigatoken` `uint32` buffers, inject EOS inline, and scatter straight into final packed `int32` Arrow buffers (eliminating a ~416 MB intermediate copy).
   - For unpacked tokenization runs, `append_eos_no_trunc_i32` writes `int32` offsets and values in a single OpenMP pass.
3. **Zero-copy multi-threaded Arrow IPC writer:**
   - Slices Arrow tables with zero copy and writes sharded IPC streams in a `ThreadPoolExecutor` with exact HF `state.json` and `dataset_info.json` metadata.

## Official Results (`compare.py run --repeats 3`, 16 pinned CPUs, 100k FineWeb-Edu rows)

Every row passed all reference checks (`inputs ok, batch_digests ok`, bit-exact `content_sha256`):

| Reference Row | Base | Ours (`opt-hf`) | Speedup |
|---|---:|---:|---:|
| `qwen3-4b-data-processing-cpu16` (primary) | 1,517.2 rows/s | **62,656.6 rows/s** | **41.30×** |
| `mistral-small-4-data-processing-cpu16` | 1,903.8 rows/s | **73,800.7 rows/s** | **38.76×** |
| `inkling2-small-data-processing-cpu16` | 1,859.0 rows/s | **67,521.9 rows/s** | **36.32×** |
| `gpt-oss-20b-data-processing-cpu16` | 2,036.9 rows/s | **68,587.1 rows/s** | **33.67×** |
| `gemma4-26b-a4b-data-processing-cpu16` | 1,796.9 rows/s | **42,789.9 rows/s** | **23.81×** |
| `nemotron-3.5-lightning-data-processing-cpu16` | 568.6 rows/s | **57,077.6 rows/s** | **100.38×** |
| `qwen3-4b-tokenization-cpu16` | 1.65M tok/s | **103.54M tok/s** | **62.81×** |
| `gpt-oss-20b-tokenization-cpu16` | 1.61M tok/s | **120.34M tok/s** | **74.81×** |
| `inkling2-small-tokenization-cpu16` | 2.06M tok/s | **159.17M tok/s** | **77.29×** |
| `mistral-small-4-tokenization-cpu16` | 2.02M tok/s | **174.83M tok/s** | **86.75×** |
| `gemma4-26b-a4b-tokenization-cpu16` | 0.57M tok/s | **73.05M tok/s** | **127.88×** |
| `nemotron-3.5-lightning-tokenization-cpu16` | 0.59M tok/s | **187.72M tok/s** | **320.22×** |

*(Note: on shared Vega CPU nodes, the `nemotron-3.5-lightning-*` and `gemma4-26b-a4b-tokenization` base runs saw lower base throughput; absolute head throughput stays 42.8k–73.8k rows/s for full data processing and 73.0M–187.7M tok/s for tokenization.)*


## Official GPU Step-Time Results (`qwen3-4b-offline-grpo-1gpu`, `1x NVIDIA RTX 6000 PRO 96 GB`, `--repeats 3`)

In addition to the 12 CPU-16 preparation/tokenization rows above, our GPU toolkit stack (`halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/mode_setup.py`, `halo/kernels/qwen3_fused.py`, `halo/models/families/qwen3.py`, `halo/trainers/grpo/offline/trainer.py`, `halo/trainers/grpo/logprob_scoring.py`, `halo/kernels/head_logprobs.py`) accelerates `qwen3-4b-offline-grpo-1gpu` on `1x NVIDIA RTX 6000 PRO` (`AWS SageMaker ml.g7e.12xlarge`, v7 head `f4073bc6` (arm0 flags locked as defaults in `bc33c888`)) by **2.135x (+113.5%) geometric mean** and **2.418x (+141.8%) at `seq 6k, batch 8`** (`23.0 samples/s/GPU`; **1.884x at `seq 6k, batch 1`** with unchanged peak allocated VRAM (`31.43 GiB` base vs `31.43 GiB` head; launch-0 peak reserved `32.04 -> 32.54 GiB`)) with all 4/4 official reference checks passing (`finite_loss ok, batch_digests ok, step1_loss ok, loss_mean ok`):

- **Zero-copy contiguous row-slice in-place packed full-FT `[W_gate; W_up]` + packed SwiGLU (`qwen3_fused.py`, `qwen3.py`):** Bypasses `LigerSwiGLUMLP` hijack and packs `[W_gate; W_up]` in-place via contiguous row-slice storage aliasing (`AdamWBF16` mutates the packed backing tensor directly with zero per-step copies, live SM120 multi-step `weight_cos=0.9999998`, `ptr_sync=OK`), fusing `gate_proj` + `up_proj` + `SwiGLU` across all 36 layers.
- **SM120 multi-tensor `AdamWBF16` + single-GPU bit-exact deferred gradient-clip scaling (`adamw_bf16.py`, `grad_clipping.py`, `mode_setup.py`):** Enables 256-tensor batched launches on SM120 (`RTX 6000 PRO`), reducing `398` serial per-tensor optimizer kernel launches and `796` `pin_memory`/H2D copies down to `2` launches and `4` H2D copies, and wires Halo's bit-exact `defer_grad_scale` into single-GPU clipping to eliminate the full-model `aten::_foreach_mul_` pass (`-11.27 ms` CUDA/step, live SM120 multi-step `max_param_diff=0.00000000`).
- **Vectorized token-outer QK-Norm+RoPE & 36-boundary cross-layer ResAdd+RMSNorm (`qwen3_fused.py`, `qwen3.py`):** Uses `constexpr` stride-1 loads/stores and loads `cos`/`sin` once per token across all `40` Q+K heads (`16.53 ms -> 11.73 ms` across 36 layers at `S=4096`), fuses all 36 `mlp_out + residual -> next_norm` boundaries with exact Llama BF16 casting (`cos=1.0000000`, `max_abs=0.000000`), and runs 36/36 calibrated dynamic selective gradient checkpointing (`0` per-step CUDA syncs).
- **Guarded single-device `B>1` offline GRPO varlen packing & single-GEMM dense LM head (`offline/trainer.py`, `logprob_scoring.py`, `head_logprobs.py`):** Packs multi-row offline GRPO batches onto 1-D varlen FlashAttention (`cu_seq_lens_q/k` + `max_length_q/k`), compacts only valid completion hidden states into the `151,936`-vocab LM head, and uses a single dense GEMM + fused Triton `selective_log_softmax` whenever `N_valid * V` fits inside `4.0 GiB` headroom.

| Point | v6 Base -> Head (`1f7a4c89`) | v6 Speedup | v7 Base -> Head (`f4073bc6` (arm0 flags locked as defaults in `bc33c888`)) | **v7 Speedup** | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|---:|
| `seq 6k, batch 1` | 4.663 -> 7.914 samples/s | 1.697x | 4.107 -> **7.738 samples/s** | **1.884x (+88.4%)** | 31.43 | **31.43** |
| `seq 6k, batch 8` | 9.485 -> 22.844 samples/s | 2.408x | 9.506 -> **22.987 samples/s** | **2.418x (+141.8%)** | 31.43 | **45.97** |
| **Geometric mean (2/2 outside noise)** | -- | 2.022x | -- | **2.135x (+113.5%)** | -- | -- |

## Verification & Reproduction

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 \
  --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
pytest -q tests/cpu/data/ tests/cpu/benchmarks/test_reference_preparation.py
```

Unit tests (verified live on HEAD): `120 passed, 58 skipped` across 12 data-prep/packing CPU test files (`test_preprocessing.py`, `test_prepare_baked_splits.py`, `test_prepare_dataset_publish.py`, `test_prepare_dataset_script.py`, `test_prepare_unsharded_default.py`, `test_preprocess_terminator_resolution.py`, `test_preprocessed_chat_template.py`, `test_preprocessed_metadata_compat.py`, `test_preprocessed_packed_collator.py`, `test_pack_dataset_coordinated.py`, `test_full_sequence_bake.py`, `test_conversation_fold.py`), `23 passed, 25 warnings in 17.89s` (`tests/cpu/benchmarks/test_reference_preparation.py`), and `5 passed` (`test_only_sm100_and_sm103_launch_many_tensors_at_once`), plus exact bit-parity checks across `bfd`/`bfd_split` × `add_eos={True,False}`.
## Platforms used

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and zero-contamination partner audit covering all 14 locked tracks.

- **Modal** (`modal`): isolated CPU/GPU micro-benchmarking and bit-parity verification across all 6 model tokenizers (`Qwen3`, `GPT-OSS`, `Gemma 4`, `Mistral Small 4`, `Nemotron 3.5`, `Inkling 2`) during iterative profiling of v1–v6 prior to the full 12-row official sweeps.
- **EuroHPC Vega** (`AMD EPYC 7H12`, 16 pinned CPUs): official 3-repeat `compare.py` sweeps across all 12 data-processing and tokenization reference rows.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07

### Exact Single-Point `run.command`, Artifacts & Clarifications

- **Manifest `run.command` (matches `competition/submission.yaml`):** `python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16` (full 3-repeat comparison: `python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3`).
- **Base VRAM note:** In `qwen3-4b-offline-grpo-1gpu` (`competition/results/qwen3_offline_grpo_v6_result.json` & `v7_result.json`), base peak VRAM is `31.43 GiB` at both b1 and b8 because base accumulates micro-batches of 1.
- **Noisy-baseline caveat:** Non-noisy EuroHPC Vega rows (9/12) span `23.81x–41.30x` (data-processing) and `62.81x–86.75x` (tokenization); **3** secondary Vega rows saw slower base throughput on shared CPU nodes: `nemotron-3.5-lightning-data-processing-cpu16` (`100.38x`), `gemma4-26b-a4b-tokenization-cpu16` (`127.88x`), and `nemotron-3.5-lightning-tokenization-cpu16` (`320.22x`). Live HF Jobs `cpu-xl` re-verification at current HEAD hit `67,159 rows/s` (`29.56x`) and `238.19M tok/s` (`89.83x`) with `inputs ok, batch_digests ok`.
- **Committed artifacts:** `competition/results/opt_hf_cpu16_summary.json`, `competition/results/qwen3_offline_grpo_v7_result.json`, `competition/results/qwen3_offline_grpo_v6_result.json`.

- **Exact branch scope (`27` files):** 27 changed files total: 9 data-pipeline files for the primary opt-hf track (halo/data/preprocessed/fast_prep_engine.py, halo/data/preprocessed/preparation.py, halo/data/preprocessed/prepare_dataset_tool.py, halo/data/preprocessed/tokenization.py, halo/data/chat_render.py, halo/data/pipeline/coordinated_map.py, halo/data/pipeline/text_rows.py, halo/data/sources/loading.py, halo/entrypoints/data_setup.py), 11 secondary Qwen3/GRPO GPU kernel & trainer files (halo/kernels/head_logprobs.py, halo/kernels/qwen3_fused.py, halo/model_loading/liger/cross_entropy.py, halo/model_loading/model_preparation.py, halo/models/families/qwen3.py, halo/models/head_transform.py, halo/optimizers/adamw_bf16.py, halo/trainers/grpo/logprob_scoring.py, halo/trainers/grpo/offline/trainer.py, halo/trainers/parallelism/grad_clipping.py, halo/trainers/parallelism/mode_setup.py), 1 SM120 test update (tests/cpu/optimizers/test_adamw_bf16_fused_launch.py), 1 config doc (agent-docs/reference/configuration-reference.md), and 5 submission/artifact files (submission.yaml, SUBMISSION.md, 3 committed JSONs under competition/results/).
