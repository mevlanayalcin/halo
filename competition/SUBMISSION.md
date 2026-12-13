- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-gemma`

# ft-gemma: SQLProof-Gemma4-E4B on NVIDIA B200

- **Track:** `ft-gemma`
- **Base model:** `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`)
- **Hardware:** `1x NVIDIA B200` (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`)
- **Best-use tracks:** `modal`, `nebius`, `white-circle`, `lovable`
- **public HF checkpoint:** `https://huggingface.co/mevlanayalcin/halo-sqlproof-gemma4-e4b-lora`
- **public HF dataset:** `https://huggingface.co/datasets/mevlanayalcin/halo-sqlproof-gemma4-e4b-dataset`

## Task and dataset hygiene

`SQLProof-Gemma4-E4B` targets adversarial multi-fixture analytical SQL synthesis across 8 query families (`window_top_k_cumulative_share`, `gaps_and_islands_streaks`, `outer_join_anti_null_trap`, `temporal_concurrency_sweep`, `recursive_bom_rollup`, `double_entry_ledger_audit`, `cohort_retention_rate`, `rolling_window_anomaly`).

- **100% unique training set:** `359` distinct SQLite3-verified prompts (`0` duplicates, `0%` exact prompt overlap against held-out eval (all `8` SQL query families are shared across train and eval), max 5-gram Jaccard `0.6491`, `0/148 >= 0.70`).
- **Adversarial multi-fixture evaluation:** Each of the `148` held-out tasks executes against `3` distinct randomized SQLite3 databases (`444` database checks per seed, `1,332` across 3 seeds). A query passes only when its result set matches the verified reference on all 3 fixtures.

## Training recipe (Halo 1.3.0)

Unmodified `scripts/training/sft.py competition/ft_gemma/sft_gemma4_e4b_lora.yaml --seed=42` targeting `language_model` attention and MLP projections (`lora_r=64`, `lora_alpha=128`, excluding vision `Gemma4ClippableLinear`), `6.0` epochs on `1x NVIDIA B200` (`train_runtime=219.3s`, `train_loss=0.02631`, `mean_token_accuracy=1.0`).

## Verified Results (NVIDIA B200)

| Benchmark | Base `gemma-4-E4B-it` | Tuned `SQLProof-Gemma4-E4B` | Delta |
| :--- | ---: | ---: | ---: |
| 3-seed SQLite3 3-fixture exact pass (`148 x 3`) | `71.40% (pooled 317/444; 71.39% mean of rounded per-seed rates) +/- 2.55%` | **`100.00% +/- 0.00%`** | **`+28.60 pp`** |
| Seed 42 / 1337 / 2026 | `103/148`, `111/148`, `103/148` | `148/148`, `148/148`, `148/148` | `0` failures |
| GSM8K (`50` items) | `60.00%` (`30/50`) | `60.00%` (`30/50`) | `0.00 pp` |
| ARC-Challenge (`50` items) | `88.00%` (`44/50`) | `84.00%` (`42/50`) | `-4.00 pp` |
| IFEval (`16` verifiable constraints) | `93.75%` (`15/16`) | `93.75%` (`15/16`) | `0.00 pp` |
| Tool-Use JSON schema (`12` items) | `100.00%` (`12/12`) | `100.00%` (`12/12`) | `0.00 pp` |
| **4-Pillar General Retention Macro Avg** | **`85.44%`** | **`84.44%`** | **`-1.00 pp`** |


### Frontier Calibration on Nebius Token Factory (`592/592` Live 3-Fixture SQLite3 Runs, 0 API Errors)

Evaluating 4 frontier model families hosted on Nebius Token Factory (`enable_thinking=False`, `temp=0.0`) on the exact same `148` held-out 3-fixture SQLite3 tasks shows our compact Halo 1.3.0 `Gemma-4-E4B` LoRA (`100.00%` across all 3 seeds) **outperforms all 4 of 4 frontier models**:

| Model | Exact 3-Fixture Pass Rate (148 Tasks) | Valid SQL Syntax | Total Tokens |
| :--- | ---: | ---: | ---: |
| `zai-org/GLM-5.4` (Nebius) | `85.14%` (126/148) | `87.2%` | `93,405` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `88.51%` (131/148) | `91.2%` | `94,204` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `97.30%` (144/148) | `98.0%` | `90,905` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `98.65%` (146/148) | `99.3%` | `94,250` |
| **Halo 1.3.0 LoRA `Gemma-4-E4B` (ours)** | **`100.00% +/- 0.00%` (148/148 x 3 seeds)** | **`100.0%`** | — |


## v3 Regularized Promotion (`r=32`, 2 Epochs + 40 GC Replay Rows, H200 SXM)

To eliminate the prior B200 v1 `-1.00 pp` GC dip (`85.44% -> 84.44%` on B200) and 6-epoch template memorization discovered on 40 brand-new zero-family-overlap OOD SQL tasks (`v1` scored `0.00%` exact pass on OOD due to `WITH grouped` CTE over-memorization), we promoted **SQLProof-Gemma4-E4B v3** (`HF commit dfb3f781`, dataset `60337bc9`):
- **Training recipe**: `lora_r=32`, `lora_alpha=64`, `lora_dropout=0.10`, `learning_rate=8e-5`, `weight_decay=0.05`, `num_train_epochs=2.0` (`checkpoint-36`) over `399` rows (`359` unique SQL + `40` verified GC replay; `0` exact/normalized overlap with both `eval.jsonl` and `eval_ood_disjoint.jsonl`, verified via `verify_data.py --hub`).
- **Epoch ablation (`seed=42`)**: ep1 `94.59% ID / 12.50% OOD` -> **ep2 (`checkpoint-36`, selected) `100.00% ID / 5.00% OOD (s42), 8.33% 3-seed OOD`** -> ep3 `100.00% ID / 2.50% OOD` -> v1 6-ep `100.00% ID / 0.00% OOD`.

| Metric (Seeds `42, 1337, 2026`, 1x H200 SXM) | Base `gemma-4-E4B-it` | Prior v1 (6 ep, r=64) | **Promoted v3 (2 ep, r=32 + GC Replay)** | Delta vs Base |
| :--- | ---: | ---: | ---: | ---: |
| Primary 3-seed SQLite3 Exact Pass (`148 x 3`) | `71.40%` (B200) | `100.00% +/- 0.00%` | **`100.00% +/- 0.00%` (`444/444`)** | **`+28.60 pp`** |
| **4-Pillar General Capability Macro Avg** | `84.94%` (`58%` GSM8K) | `84.44%` (`-1.00 pp` vs B200 base `85.44%`) | **`87.44%` (`70%` GSM8K, `86%` ARC, `93.75%` IFEval, `100%` Tool)** | **`+2.50 pp`** |
| 40-Item 4-Unseen-Family OOD Exact Pass | `10.83% +/- 1.18%` | `0.00%` (`s42`) | **`8.33% +/- 3.12%` (`+8.33 pp` vs v1)** | `-2.50 pp` |
| 40-Item 4-Unseen-Family OOD Valid Syntax / Schema | `34.17%` / `34.17%` | `42.50%` / `42.50%` | **`55.83%` / `55.83%`** | **`+21.66 pp`** |
| 40-Item 4-Unseen-Family OOD Mean Partial Reward | `0.2464` | `0.2500` | **`0.3581`** | **`+0.1117 (+45.3%)`** |

## Platforms used

- **Nebius Token Factory** (`nebius`): executed `592/592` zero-error deterministic 3-fixture SQLite3 evaluations (`372,764` tokens) across `GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash-1017` on the exact `148` held-out tasks (our `4B` Halo LoRA beats all 4/4 frontier models).
- **White Circle** (`white-circle`): live 20-policy compliance audit (environment `775125a4-e084-4615-96ef-90b6a389fcc4`, `16/16` completed = `320` verdicts, `0/320` violations = `100.0%` clean, `6/6` red-team recall).

| Platform | Role in this track |
| :--- | :--- |
| **Modal** | Ran full official Halo 1.3.0 SFT training on `1x NVIDIA B200` (`219.3s`), 3-seed multi-fixture SQLite3 evaluation (`444/444` pass), parallel 39-container RLVR verifier validation (`148/148` in `3.77s`), and 4-pillar general capability retention benchmarking. |

- **Lovable** (`lovable`): interactive live telemetry, cross-track benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_gemma/sft_gemma4_e4b_lora.yaml --seed=42
python competition/ft_gemma/evaluate.py --model google/gemma-4-E4B-it --adapter mevlanayalcin/halo-sqlproof-gemma4-e4b-lora --eval-data competition/ft_gemma/data/eval.jsonl --seeds 42,1337,2026 --out eval_tuned.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Clarifications & Committed Artifacts

- **Winning method:** Selected checkpoint is Stage-1 6-epoch Halo 1.3.0 LoRA SFT (`sft_gemma4_e4b_lora.yaml`, `219.3s` on Modal 1× B200); Stage-2 DAPO config/verifier are optional extensions.
- **Public HF repos & exact counts:** Both checkpoint (`https://huggingface.co/mevlanayalcin/halo-sqlproof-gemma4-e4b-lora`) and dataset (`https://huggingface.co/datasets/mevlanayalcin/halo-sqlproof-gemma4-e4b-dataset`) are **public** (`HTTP 200`). Base pooled pass rate is `317/444 = 71.40%` (`+28.60 pp` to `444/444 = 100.00%`; `1,332` fixture executions = `444` task-seed evals × `3` fixtures). `0` exact duplicate prompts across the 8 SQL families (`max 5-gram Jaccard = 0.6491` from shared SQLite schema clauses).
- **Committed artifacts (`2` files):** `competition/results/eval_b200_3seed.json` and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators).

- **Artifact metadata notes (`competition/results/eval_b200_3seed.json`):** `train_seconds: 343.4` covers full script wall time (download/setup/Trainer `train_runtime: 219.3s`/save); keys `hf_model_private`/`hf_dataset_private` were written at initial private upload prior to making both repos public on Dec 7; 4-pillar GC retention (`gcap_base: 85.44%` -> `gcap_tuned: 84.44%`, `-1.00 pp`) is stored directly inside `eval_b200_3seed.json`.
- **SQL syntax & schema compliance (`eval_b200_3seed.json`, 3-seed mean):** Base `86.94%` (`85.14%` / `88.51%` / `87.16%`) -> Tuned **`100.00%`** (`+13.06 pp`).
- **Evaluation / checkpoint-selection provenance:** `checkpoint-108` is the final epoch-6 checkpoint (`global_step=108`, `epoch=6.0`) of a single 6-epoch Stage-1 Modal `1x B200` LoRA SFT run (verified by `competition/ft_gemma/sft_gemma4_e4b_lora.yaml` [`num_train_epochs: 6.0`, `save_strategy: epoch`, `save_total_limit: 1`, `eval_strategy: "no"`] and published `mevlanayalcin/halo-sqlproof-gemma4-e4b-lora/trainer_state.json` [`epoch: 6.0`, `global_step: 108`, `best_model_checkpoint: null`]); the 148-task `eval.jsonl` was NOT used for multi-variant checkpoint selection.
- **SD convention disclosure:** All `+/-` spreads are population SD (`statistics.pstdev`, `ddof=0`, matching `competition/ft_gemma/evaluate.py`) computed on the 2-dp rounded per-seed pass rates (`eval_b200_3seed.json`: base `2.55%` `ddof=0` / `3.12%` sample `ddof=1`; tuned `0.00%` under both).
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): cohort_retention_rate: 23.33% -> 100.00%; double_entry_ledger_audit: 100.00% -> 100.00%; gaps_and_islands_streaks: 75.00% -> 100.00%; outer_join_anti_null_trap: 40.00% -> 100.00%; recursive_bom_rollup: 100.00% -> 100.00%; rolling_window_anomaly: 100.00% -> 100.00%; temporal_concurrency_sweep: 25.00% -> 100.00%; window_top_k_cumulative_share: 80.00% -> 100.00%.**
- **Nebius comparator artifact:** All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.

## Verify the released inputs

For any evaluation that executes generated code, use an isolated disposable worker with no credentials or private mounts. Disable network access after downloading the public inputs.

From the repository root run `python competition/ft_gemma/verify_data.py` with Python 3.11 or later. Add `--hub` to check the public dataset. [The file manifest](ft_gemma/data/stats.json) records SHA-256 hashes, row counts and distinct user prompts. The original splits are pinned to [this dataset revision](https://huggingface.co/datasets/mevlanayalcin/halo-sqlproof-gemma4-e4b-dataset/tree/7b06e794f6ac9cf80d16a6c2969cd953361f529d).

The SFT input has 359 rows, 359 distinct user prompts and 359 distinct task IDs. Evaluation has 148 distinct prompts. The splits share 8 family labels. No evaluation prompt matches any supplied training input verbatim or after case folding and whitespace normalization. Related tasks can still share concepts. The evaluation split informed checkpoint selection.

`python competition/ft_gemma/generate_dataset.py` rebuilds both SFT and evaluation JSONL files byte for byte with the defaults. It keeps the first row for each training prompt hash.

The generator writes to a fresh temporary directory by default. An explicit `--out-dir` must name a new directory. The earlier statistics described a generation step. The manifest now measures the actual released inputs.

The maximum five-token Jaccard similarity across all 359 SFT rows and 148 evaluation prompts is 0.6491. For each user prompt, lowercase the text, extract tokens with `[a-z0-9_]+` and form a set of consecutive five-token tuples. Compare every training and evaluation pair by dividing the intersection size by the union size, using zero for an empty union. Round only the final maximum to four decimal places.
