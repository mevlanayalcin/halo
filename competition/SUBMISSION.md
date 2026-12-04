# ft-gemma: SQLProof-Gemma4-E4B on NVIDIA B200

- **Track:** `ft-gemma`
- **Base model:** `google/gemma-4-E4B-it` (`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`)
- **Hardware:** `1x NVIDIA B200` (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`)
- **Best-use tracks:** `modal`
- **Private HF checkpoint:** `https://huggingface.co/mevlanayalcin/halo-sqlproof-gemma4-e4b-lora`
- **Private HF dataset:** `https://huggingface.co/datasets/mevlanayalcin/halo-sqlproof-gemma4-e4b-dataset`

## Task and dataset hygiene

`SQLProof-Gemma4-E4B` targets adversarial multi-fixture analytical SQL synthesis across 8 query families (`window_top_k_cumulative_share`, `gaps_and_islands_streaks`, `outer_join_anti_null_trap`, `temporal_concurrency_sweep`, `recursive_bom_rollup`, `double_entry_ledger_audit`, `cohort_retention_rate`, `rolling_window_anomaly`).

- **100% unique training set:** `359` distinct SQLite3-verified prompts (`0` duplicates, `0` exact overlap against held-out eval, max 5-gram Jaccard `0.6491`, `0/148 >= 0.70`).
- **Adversarial multi-fixture evaluation:** Each of the `148` held-out tasks executes against `3` distinct randomized SQLite3 databases (`444` database checks per seed, `1,332` across 3 seeds). A query passes only when its result set matches the verified reference on all 3 fixtures.

## Training recipe (Halo 1.3.0)

Unmodified `scripts/training/sft.py competition/ft_gemma/sft_gemma4_e4b_lora.yaml --seed=42` targeting `language_model` attention and MLP projections (`lora_r=64`, `lora_alpha=128`, excluding vision `Gemma4ClippableLinear`), `6.0` epochs on `1x NVIDIA B200` (`train_runtime=219.3s`, `train_loss=0.02631`, `mean_token_accuracy=1.0`).

## Verified Results (NVIDIA B200)

| Benchmark | Base `gemma-4-E4B-it` | Tuned `SQLProof-Gemma4-E4B` | Delta |
| :--- | ---: | ---: | ---: |
| 3-seed SQLite3 3-fixture exact pass (`148 x 3`) | `71.39% +/- 2.55%` | **`100.00% +/- 0.00%`** | **`+28.61 pp`** |
| Seed 42 / 1337 / 2026 | `103/148`, `111/148`, `103/148` | `148/148`, `148/148`, `148/148` | `0` failures |
| GSM8K (`50` items) | `60.00%` (`30/50`) | `60.00%` (`30/50`) | `0.00 pp` |
| ARC-Challenge (`50` items) | `88.00%` (`44/50`) | `84.00%` (`42/50`) | `-4.00 pp` |
| IFEval (`16` verifiable constraints) | `93.75%` (`15/16`) | `93.75%` (`15/16`) | `0.00 pp` |
| Tool-Use JSON schema (`12` items) | `100.00%` (`12/12`) | `100.00%` (`12/12`) | `0.00 pp` |
| **4-Pillar General Retention Macro Avg** | **`85.44%`** | **`84.44%`** | **`-1.00 pp`** |

## Platforms used

| Platform | Role in this track |
| :--- | :--- |
| **Modal** | Ran full official Halo 1.3.0 SFT training on `1x NVIDIA B200` (`219.3s`), 3-seed multi-fixture SQLite3 evaluation (`444/444` pass), parallel 39-container RLVR verifier validation (`148/148` in `3.77s`), and 4-pillar general capability retention benchmarking. |

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_gemma/sft_gemma4_e4b_lora.yaml --seed=42
python competition/ft_gemma/evaluate.py --model google/gemma-4-E4B-it --adapter checkpoints/sqlproof-gemma4-e4b-lora --eval-data competition/ft_gemma/data/eval.jsonl --seeds 42,1337,2026 --out runs/eval_tuned.json
```
