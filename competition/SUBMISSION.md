# opt-hf: Direct Rust Parquet Streaming, Fused C/OpenMP EOS+BFD Packer, and Zero-Copy Arrow IPC Writer

- **Track:** `opt-hf` (`data-processing`, plus `tokenization` across all 6 reference model families)
- **Branch:** `opt-hf`
- **Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
- **Team lead:** `@mevlanayalcin`

## Summary of Changes

All edits are contained in `halo/data/preprocessed/fast_prep_engine.py`, `halo/data/preprocessed/preparation.py`, and `halo/data/preprocessed/prepare_dataset_tool.py` (`0` changes to `scripts/benchmarks/reference/`):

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
| `mistral-small-4-data-processing-cpu16` | 1,903.8 rows/s | **73,800.7 rows/s** | **38.77×** |
| `inkling2-small-data-processing-cpu16` | 1,859.0 rows/s | **67,521.9 rows/s** | **36.32×** |
| `gpt-oss-20b-data-processing-cpu16` | 2,036.9 rows/s | **68,587.1 rows/s** | **33.67×** |
| `gemma4-26b-a4b-data-processing-cpu16` | 1,796.9 rows/s | **42,789.9 rows/s** | **23.81×** |
| `nemotron-3.5-lightning-data-processing-cpu16` | 568.6 rows/s | **57,077.6 rows/s** | **100.39×** |
| `qwen3-4b-tokenization-cpu16` | 1.65M tok/s | **103.54M tok/s** | **62.81×** |
| `gpt-oss-20b-tokenization-cpu16` | 1.61M tok/s | **120.34M tok/s** | **74.81×** |
| `inkling2-small-tokenization-cpu16` | 2.06M tok/s | **159.17M tok/s** | **77.29×** |
| `mistral-small-4-tokenization-cpu16` | 2.02M tok/s | **174.83M tok/s** | **86.75×** |
| `gemma4-26b-a4b-tokenization-cpu16` | 0.57M tok/s | **73.05M tok/s** | **127.88×** |
| `nemotron-3.5-lightning-tokenization-cpu16` | 0.59M tok/s | **187.72M tok/s** | **320.22×** |

*(Note: on shared Vega CPU nodes, the `nemotron-3.5-lightning-*` and `gemma4-26b-a4b-tokenization` base runs saw lower base throughput; absolute head throughput stays 42.8k–73.8k rows/s for full data processing and 73.0M–187.7M tok/s for tokenization.)*


## Official GPU Step-Time Results (`qwen3-4b-offline-grpo-1gpu`, `1x NVIDIA RTX 6000 PRO 96 GB`, `--repeats 3`)

In addition to the 12 CPU-16 preparation/tokenization rows above, our GPU toolkit stack (`halo/kernels/qwen3_fused.py`, `halo/models/families/qwen3.py`, `halo/trainers/grpo/offline/trainer.py`, `halo/trainers/grpo/logprob_scoring.py`, `halo/kernels/head_logprobs.py`) accelerates `qwen3-4b-offline-grpo-1gpu` on `1x NVIDIA RTX 6000 PRO` (`AWS SageMaker ml.g7e.12xlarge`, head `863202ce`) by **1.858x (+85.8%) geometric mean** and **2.282x (+128.2%) at `seq 6k, batch 8`** (and **7.09 samples/s/GPU = 1.512x at `seq 6k, batch 1`** with zero extra VRAM) with all 4/4 official reference checks passing (`finite_loss ok, batch_digests ok, step1_loss ok, loss_mean ok`):

- **Fused Qwen3 Triton kernels with exact Llama BF16 cast (`halo/kernels/qwen3_fused.py`, `halo/models/families/qwen3.py`):** Fused QK-Norm+RoPE (`fused_qwen3_qk_norm_rope`) and Residual-Add+RMSNorm (`fused_res_add_rmsnorm`) matching upstream `Qwen3RMSNorm` bit-for-bit (`max_abs=0.000000`, `cos=1.0000000` on live SM120 GPU) plus 36/36 calibrated dynamic selective gradient checkpointing (`0` per-step CUDA syncs).
- **Guarded single-device `B>1` offline GRPO varlen packing (`offline/trainer.py`, `logprob_scoring.py`):** Packs multi-row offline GRPO batches onto 1-D varlen FlashAttention (`cu_seq_lens_q/k` + `max_length_q/k`) and compacts only valid completion hidden states into the `151,936`-vocab LM head, eliminating padding compute across all 36 layers and the LM head.
- **Single-GEMM dense LM head + fused Triton `selective_log_softmax` (`head_logprobs.py`):** Replaces chunked vocab-tile recomputation whenever `N_valid * V` fits inside the dynamic safety headroom (`4.0 GiB`, live GPU parity `max_abs=1e-6`, `cos=0.9999999`).

| Point | Base (`37fee13f`) | v3 Head | **v5 Head (`863202ce`)** | **Speedup** | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|---:|
| `seq 6k, batch 1` | 4.69 samples/s/GPU | 6.75 | **7.09 samples/s/GPU** | **1.512x (+51.2%)** | 31.4 | **31.4** |
| `seq 6k, batch 8` | 9.50 samples/s/GPU | 21.9 | **21.7 samples/s/GPU** | **2.282x (+128.2%)** | 31.4 | **46.0** |
| **Geometric mean (2/2 outside noise)** | -- | 1.818x | **1.858x (+85.8%)** | **1.858x (+85.8%)** | -- | -- |

## Verification & Reproduction

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 \
  --base 37fee13fca39a47b7ee4d3b357ec468f66b514ff --repeats 3
pytest -q tests/cpu/data/ tests/cpu/benchmarks/test_reference_preparation.py
```

Unit tests: 132 passed on CPU (`tests/cpu/data/` + `test_reference_preparation.py`), plus exact bit-parity checks across `bfd`/`bfd_split` × `add_eos={True,False}` and sequence boundary lengths (`seq-1, seq, seq+1, 2*seq+1`).
## Platforms used

- **Modal** (`modal`): isolated CPU/GPU micro-benchmarking and bit-parity verification across all 6 model tokenizers (`Qwen3`, `GPT-OSS`, `Gemma 4`, `Mistral Small 4`, `Nemotron 3.5`, `Inkling 2`) during iterative profiling of v1–v6 prior to the full 12-row official sweeps.
- **EuroHPC Vega** (`AMD EPYC 7H12`, 16 pinned CPUs): official 3-repeat `compare.py` sweeps across all 12 data-processing and tokenization reference rows.
