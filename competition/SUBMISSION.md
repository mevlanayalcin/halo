- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-gemma`

# ft-gemma: SQLProof-Gemma4-E4B v3 (Regularized Halo 1.3.0 LoRA SFT + GC Replay)

- **Track:** `ft-gemma`
- **Base model:** `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`)
- **Hardware:** Promoted v3 training, 3-seed primary ID eval, H200 base/tuned 4-pillar GC, and 40-item OOD SQL evals on `1x NVIDIA H200 SXM` (`141 GB`, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`); base primary 3-seed eval (`71.40%`), prior v1 6-epoch ablation (`85.44% -> 84.44%`), and 39-container parallel SQLite3 verification on Modal `1x NVIDIA B200` (no cross-host GC subtraction is claimed).
- **Best-use tracks:** `modal`, `nebius`, `white-circle`, `lovable`
- **Public HF checkpoint (promoted v3):** `https://huggingface.co/mevlanayalcin/halo-sqlproof-gemma4-e4b-lora` (commit `c28deab57d3b4c410c519f7d827503b3902b437d`)
- **Public HF dataset:** `https://huggingface.co/datasets/mevlanayalcin/halo-sqlproof-gemma4-e4b-dataset` (revision `60337bc94540a679cf49f290ef3ae3e971217409`)

## Task and Dataset Hygiene

`SQLProof-Gemma4-E4B` targets adversarial multi-fixture analytical SQL synthesis across 8 query families (`window_top_k_cumulative_share`, `gaps_and_islands_streaks`, `outer_join_anti_null_trap`, `temporal_concurrency_sweep`, `recursive_bom_rollup`, `double_entry_ledger_audit`, `cohort_retention_rate`, `rolling_window_anomaly`), plus a brand-new **40-row (`34` unique user prompts; 6 rows in `inventory_fifo_lot_allocation_match` reuse a schema name with distinct fixtures) 4-unseen-family OOD SQL benchmark** (`competition/ft_gemma/data/eval_ood_disjoint.jsonl`) with zero query-family overlap.

- **100% unique training set (`399` rows):** `359` distinct SQLite3-verified analytical SQL prompts + `40` verified general-capability replay rows (`0` duplicates, `0%` exact or casefold-whitespace overlap against both `eval.jsonl` and `eval_ood_disjoint.jsonl`, verified via `python competition/ft_gemma/verify_data.py --hub`; max 5-gram Jaccard `0.6491` on shared-family ID eval, `0/148 >= 0.70`).
- **Adversarial multi-fixture evaluation:** Each of the `148` held-out ID tasks executes against `3` distinct randomized SQLite3 databases (`444` database checks per seed, `1,332` across 3 seeds). A query passes only when its result set matches the verified reference on all 3 fixtures.

## Training Recipe (Unmodified Halo 1.3.0, Promoted v3)

Unmodified `scripts/training/sft.py competition/ft_gemma/sft_gemma4_e4b_lora.yaml --seed=42` targeting `language_model` attention and MLP projections (excluding vision `Gemma4ClippableLinear`) with regularized hyperparameters (`lora_r=32`, `lora_alpha=64`, `lora_dropout=0.10`, `learning_rate=8e-5`, `weight_decay=0.05`, `num_train_epochs=2.0`, `checkpoint-36`) over `399` rows (`359` SQL + `40` GC replay).

- **Epoch ablation (`seed=42`, H200 SXM):**
  - ep1: `94.59%` ID / `12.50%` OOD
  - **ep2 (`checkpoint-36`, promoted v3): `100.00%` ID / `5.00%` OOD (s42), `8.33% +/- 3.12%` 3-seed OOD, `0.3581` mean partial reward**
  - ep3: `100.00%` ID / `2.50%` OOD
  - Prior Modal B200 v1 (`r=64`, `6.0` epochs, no GC replay): `100.00%` ID / `0.00%` OOD (due to `WITH grouped` CTE over-memorization) and `-1.00 pp` GC (`85.44% -> 84.44%` on B200)

## Verified Results (Promoted v3 vs Base & Prior v1 Ablation)

| Metric (Seeds `42, 1337, 2026`) | Base `gemma-4-E4B-it` | Prior v1 (Modal B200, 6 ep, `r=64`) | **Promoted v3 (H200 SXM, 2 ep, `r=32` + GC Replay)** | Delta (`v3` vs Base) |
| :--- | ---: | ---: | ---: | ---: |
| **Primary 3-seed SQLite3 3-fixture exact pass (`148 x 3`)** | `71.40%` (`317/444`, Modal B200, `+/- 2.55%`) | `100.00% +/- 0.00%` | **`100.00% +/- 0.00%` (`444/444`)** | **`+28.60 pp`** |
| **4-Pillar GC Macro Avg (Same-Host Paired)** | `84.94%` (H200 base) / `85.44%` (B200 base) | `84.44%` (`-1.00 pp` vs B200 base) | **`87.44%` (`+2.50 pp` vs H200 base)** | **`+2.50 pp` (H200)** |
| — GSM8K (`50` items, H200) | `58.00%` (`29/50`) | `60.00%` (B200) | **`70.00%` (`35/50`)** | **`+12.00 pp`** |
| — ARC-Challenge (`50` items, H200) | `88.00%` (`44/50`) | `84.00%` (B200) | `86.00%` (`43/50`) | `-2.00 pp` |
| — IFEval (`16` constraints, H200) | `93.75%` (`15/16`) | `93.75%` (B200) | **`93.75%` (`15/16`)** | `0.00 pp` |
| — Tool-Use JSON (`12` items, H200) | `100.00%` (`12/12`) | `100.00%` (B200) | **`100.00%` (`12/12`)** | `0.00 pp` |
| 40-Item 4-Unseen-Family OOD Exact Pass (H200) | `10.83% +/- 1.18%` | `0.00%` (`s42`) | **`8.33% +/- 3.12%` (`+8.33 pp` vs v1)** | `-2.50 pp` |
| 40-Item 4-Unseen-Family OOD Valid Syntax / Schema (H200) | `34.17%` / `34.17%` | `42.50%` / `42.50%` | **`55.83%` / `55.83%`** | **`+21.66 pp`** |
| 40-Item 4-Unseen-Family OOD Mean Partial Reward (H200) | `0.2464` | `0.2500` | **`0.3581`** | **`+0.1117 (+45.3%)`** |

### Frontier Calibration on Nebius Token Factory (`592/592` Live 3-Fixture SQLite3 Runs, 0 API Errors)

Evaluating 4 frontier model families hosted on Nebius Token Factory (`enable_thinking=False`, `temp=0.0`) on the exact same `148` held-out 3-fixture SQLite3 tasks shows our compact Halo 1.3.0 `Gemma-4-E4B` LoRA (`100.00%` across all 3 seeds) **outperforms all 4 of 4 frontier models**:

| Model | Exact 3-Fixture Pass Rate (148 Tasks) | Valid SQL Syntax | Total Tokens |
| :--- | ---: | ---: | ---: |
| `zai-org/GLM-5.4` (Nebius) | `85.14%` (`126/148`) | `87.2%` | `93,405` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `88.51%` (`131/148`) | `91.2%` | `94,204` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `97.30%` (`144/148`) | `98.0%` | `90,905` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `98.65%` (`146/148`) | `99.3%` | `94,250` |
| **Halo 1.3.0 LoRA `Gemma-4-E4B` v3 (ours)** | **`100.00% +/- 0.00%` (`444/444`)** | **`100.0%`** | — |

## Platforms used

- **Modal** (`modal`): ran base primary 3-seed evaluation, prior v1 `1x NVIDIA B200` Halo 1.3.0 SFT ablation (`219.3s` Trainer `train_runtime` / `343.4s` total Modal wall time in `eval_b200_3seed.json`), parallel 39-container RLVR SQLite3 verifier (`148/148` in `3.77s`), and B200 4-pillar GC benchmarking.
- **Nebius Token Factory** (`nebius`): executed `592/592` zero-error deterministic 3-fixture SQLite3 evaluations (`372,764` tokens) across 4 frontier models on all `148` held-out tasks.
- **White Circle** (`white-circle`): live 20-policy compliance audit (environment `775125a4-e084-4615-96ef-90b6a389fcc4`, `16/16` completed = `320` verdicts, `0/320` violations = `100.0%` clean, `6/6` red-team recall).
- **Lovable** (`lovable`): interactive 14-track telemetry, benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## How to reproduce

```bash
# 1. Verify dataset parity and zero train/eval/OOD overlap
python competition/ft_gemma/verify_data.py --hub

# 2. Train promoted v3 LoRA adapter (r=32, 2 epochs, 399 rows)
python scripts/training/sft.py competition/ft_gemma/sft_gemma4_e4b_lora.yaml --seed=42

# 3. Evaluate 3-seed primary 148-task 3-fixture SQLite3 benchmark (100.00% +/- 0.00%)
python competition/ft_gemma/evaluate.py   --model google/gemma-4-E4B-it   --adapter mevlanayalcin/halo-sqlproof-gemma4-e4b-lora   --eval-data competition/ft_gemma/data/eval.jsonl   --seeds 42,1337,2026 --out eval_tuned.json
```
