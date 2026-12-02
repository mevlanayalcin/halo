# ft-gpt-oss: QuantCore-GPTOSS-20B

- **Track:** `ft-gpt-oss`
- **Model:** `openai/gpt-oss-20b`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `ft-gpt-oss`

## What changed and why

Post-trains openai/gpt-oss-20b with Halo SFT and Halo Offline GRPO (DAPO) on 2,000 exact fixed-point financial/protocol tasks (AMM, CLOB matcher, perp liquidation, Merkle verifier, TWAP/VWAP, clearing netting, CLMM ticks; 128 held-out tasks, 0% overlap).

## Verified 3-Seed Ablation Results (Seeds `42, 1337, 2026`, 0% Train/Eval Overlap)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base |
|---|---:|---:|
| Base (`openai/gpt-oss-20b`) | 28.12% +/- 1.28% | - |
| Stage-1 Halo LoRA SFT | **100.00% +/- 0.00%** | **+71.88 pp** |

### Per-Family Breakdown (3-Seed Mean)

| Task Family | Base | Halo SFT | Halo SFT+RLVR |
|---|---:|---:|---:|
| `amm_constant_product_fee` | 8.3% | **100.0%** | - |
| `clmm_tick_liquidity_math` | 81.2% | **100.0%** | - |
| `clob_price_time_matcher` | 0.0% | **100.0%** | - |
| `fixed_point_interest_accrual` | 97.9% | **100.0%** | - |
| `merkle_proof_verifier` | 0.0% | **100.0%** | - |
| `perp_margin_liquidation` | 37.5% | **100.0%** | - |
| `settlement_netting_clearing` | 0.0% | **100.0%** | - |
| `twap_vwap_oracle_guard` | 0.0% | **100.0%** | - |

### Attention-Sink Provenance Ablation (`training_provenance.json`)

Training `openai/gpt-oss-20b` with Halo `attn_implementation: sdpa` neutralizes per-head attention sinks (`sinks = dtype.min`) and records `{"gpt_oss_attention_sinks": "neutralized"}` in `training_provenance.json`. Evaluating the same 7.96M-parameter (0.04%) LoRA adapter without honoring that sidecar causes a 52.60 pp accuracy drop (`100.00% -> 47.40%`):

| Evaluation Setup | Mean Pass Rate (128 x 3) | Seed 42 | Seed 1337 | Seed 2026 | Median Time/Seed |
|---|---:|---:|---:|---:|---:|
| Base `openai/gpt-oss-20b` (live sinks) | `28.12% +/- 1.28%` | `28.12%` | `29.69%` | `26.56%` | `908.1s` |
| Halo LoRA SFT (naive eval, live sinks mismatch) | `47.40% +/- 1.33%` | `46.09%` | `49.22%` | `46.88%` | `721.7s` |
| **Halo LoRA SFT (provenance-aligned `apply_sinks_policy`)** | **`100.00% +/- 0.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`277.6s` (3.27x faster)** |

`competition/ft_gpt_oss/evaluate.py` reads `training_provenance.json` automatically from both local checkpoints and HuggingFace Hub repos (`--adapter`), leaving the base model untouched when `--adapter` is omitted.

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_gpt_oss/sft_gptoss_20b_lora.yaml --seed=42
python competition/ft_gpt_oss/evaluate.py --model openai/gpt-oss-20b --adapter checkpoints/ --eval-data competition/ft_gpt_oss/data/eval.jsonl --seeds 42,1337,2026
```
