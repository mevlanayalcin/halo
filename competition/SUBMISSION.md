# ft-gemma: SQLProof-Gemma4-E4B

- **Track:** `ft-gemma`
- **Model:** `google/gemma-4-E4B-it`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `ft-gemma`

## What changed and why

Post-trains google/gemma-4-E4B-it text tower with Halo SFT and Halo Offline GRPO (DAPO) on 2,400 SQLite3-verified analytical SQL queries tested across 3 adversarial database fixtures per eval item (148 held-out items = 444 fixtures/seed, 0% overlap).

## Verified 3-Seed Ablation Results (Seeds `42, 1337, 2026`, 0% Train/Eval Overlap)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base |
|---|---:|---:|
| Base (`google/gemma-4-E4B-it`) | 70.95% +/- 1.46% | - |
| Stage-1 Halo LoRA SFT | **100.00% +/- 0.00%** | **+29.05 pp** |

### Per-Family Breakdown (3-Seed Mean)

| Task Family | Base | Halo SFT | Halo SFT+RLVR |
|---|---:|---:|---:|
| `cohort_retention_rate` | 21.7% | **100.0%** | - |
| `double_entry_ledger_audit` | 100.0% | **100.0%** | - |
| `gaps_and_islands_streaks` | 75.0% | **100.0%** | - |
| `outer_join_anti_null_trap` | 43.3% | **100.0%** | - |
| `recursive_bom_rollup` | 100.0% | **100.0%** | - |
| `rolling_window_anomaly` | 100.0% | **100.0%** | - |
| `temporal_concurrency_sweep` | 25.0% | **100.0%** | - |
| `window_top_k_cumulative_share` | 75.0% | **100.0%** | - |

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_gemma/sft_gemma4_e4b_lora.yaml --seed=42
python competition/ft_gemma/evaluate.py --model google/gemma-4-E4B-it --adapter checkpoints/ --eval-data competition/ft_gemma/data/eval.jsonl --seeds 42,1337,2026
```
