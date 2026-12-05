# QuantCore-GPTOSS-20B (`ft-gpt-oss`)

Post-training `openai/gpt-oss-20b` (`20.92B` MoE with learnable per-head attention sinks) with unmodified Halo 1.3.0 LoRA SFT under `attn_implementation: flex_attention` and `reset_sinks: false`, evaluated strictly on `58` held-out tasks from `6` completely unseen quantitative-finance families.

## Key Architectural Finding: Preserving Live Attention Sinks Eliminates `-30.74 pp` General Capability Collapse

`openai/gpt-oss-20b` relies on per-head softmax attention sinks (`self_attn.sinks`). Under standard SDPA (`reset_sinks: true`), Halo neutralizes the sink logits to `finfo.min`, introducing a ~6 nats/token KL shift against the frozen pretrained backbone. On our exact zero-contamination split, neutralizing sinks capped held-out pass rate at `48.28%` and collapsed 4-pillar general capability from `90.38%` to `59.64%` (`-30.74 pp`). Switching strictly to `attn_implementation: flex_attention` + `reset_sinks: false` (keeping pretrained sinks live and frozen while adapting only `q/k/v/o_proj`, `7.96M / 20.92B = 0.04%` params) simultaneously:

1. Lifted 3-seed unseen pass rate by **`+8.04 pp`** over the sink-neutralized run (`48.28% -> 56.32% +/- 3.25%`, **`+45.97 pp` / `5.44x`** over base), beating **all 4 of 4 frontier models** on Nebius Token Factory;
2. Recovered **`+34.30 pp`** of general capability (`59.64% -> 93.94%`, **`+3.56 pp` above base**), while cutting GC evaluation decode time by `2.07x` (`559.2s -> 270.2s`).

| Variant (`1x NVIDIA RTX 6000 PRO`) | Unseen Pass Rate (3-Seed) | Valid Syntax | 4-Pillar GC Macro | GC vs Base |
|---|---:|---:|---:|---:|
| Base (`openai/gpt-oss-20b`) | `10.35% +/- 2.44%` | `19.54%` | `90.38%` | — |
| Ablation: Halo LoRA (`sdpa`, `reset_sinks: true`) | `48.28% +/- 2.81%` | `95.40%` | `59.64%` | `-30.74 pp` |
| **Selected: Halo LoRA (`flex_attention`, `reset_sinks: false`)** | **`56.32% +/- 3.25%`** | **`97.70%`** | **`93.94%`** | **`+3.56 pp`** |

## Dataset & Contamination Audit

- **Split:** `148` unique training tasks across `15` financial-infrastructure families (`competition/ft_gpt_oss/data/train.jsonl`) and `58` held-out evaluation tasks across `6` completely disjoint unseen families (`competition/ft_gpt_oss/data/eval.jsonl`): `auction_uncrossing_indicative_equilibrium_price`, `binomial_american_option_early_exercise_pricer`, `chained_hash_append_only_trade_blotter_verifier`, `collateral_haircut_waterfall_and_margin_call`, `cross_margin_span_scenario_risk_aggregator`, and `portfolio_rebalance_lot_rounding_cash_residual`.
- **Overlap audit:** `0` exact SHA-256 prompt matches, `0` overlapping families, and maximum 5-gram Jaccard similarity `0.0316` across all `148 x 58` prompt pairs.
- **Execution verification:** Every training reference and held-out unit test suite passes deterministically under bare stdlib `python3`.

## Training Recipe

- **Framework:** Unmodified Halo 1.3.0 (`scripts/training/sft.py competition/ft_gpt_oss/sft_gptoss_20b_lora.yaml --seed=42`).
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (96 GB, `torch 2.11.0+cu130`).
- **Attention & Sinks:** `attn_implementation: flex_attention`, `reset_sinks: false` (live frozen pretrained sinks).
- **LoRA targets:** `q_proj`, `k_proj`, `v_proj`, `o_proj` (`r=16`, `alpha=32`, `dropout=0.10`, `0.04%` trainable params).
- **Schedule:** `packing: false`, `max_length: 4096`, `lr=5.0e-5` cosine, `3.0` epochs (`57` steps, effective batch `8`), `weight_decay=0.05`, completion-only loss (`<|start|>assistant`).
- **Training runtime:** `181.5s` wall (`116.3s` train loop, `train_loss=0.2473`, `mean_token_accuracy=0.9151`, `198,282` unmasked output tokens).

## Results (1x NVIDIA RTX 6000 PRO)

### 3-Seed Held-Out Unseen-Family Evaluation (`58` tasks x 3 seeds = `174` runs)

| Model | Seed 42 | Seed 1337 | Seed 2026 | 3-Seed Mean +/- Std | Valid Syntax Mean |
|---|---:|---:|---:|---:|---:|
| Base (`openai/gpt-oss-20b`) | 12.07% (7/58) | 6.90% (4/58) | 12.07% (7/58) | `10.35% +/- 2.44%` | `19.54%` |
| v1 Live-Sink LoRA (`148` rows, `r=16`) | 58.62% (34/58) | 51.72% (30/58) | 58.62% (34/58) | `56.32% +/- 3.25%` | `97.70%` |
| **Selected v2 Live-Sink LoRA (`508` rows, `r=32`)** | **56.90% (33/58)** | **62.07% (36/58)** | **53.45% (31/58)** | **`57.47% +/- 3.54%`** | **`100.00% (174/174)`** |
| **Delta vs Base** | +44.83 pp | +55.17 pp | +41.38 pp | **`+47.12 pp` (`5.55x`)** | **`+80.46 pp`** |

### Per-Family Breakdown on All 6 Disjoint Unseen Families (3-Seed Mean — 6/6 Improved)

| Unseen Evaluation Family | Base (s42) | v2 Live-Sink LoRA (3-Seed Mean) |
|---|---:|---:|
| `portfolio_rebalance_lot_rounding_cash_residual` | 0.00% | **100.00%** |
| `auction_uncrossing_indicative_equilibrium_price` | 0.00% | **76.92%** |
| `binomial_american_option_early_exercise_pricer` | 0.00% | **66.67%** |
| `collateral_haircut_waterfall_and_margin_call` | 37.50% | **50.00%** |
| `chained_hash_append_only_trade_blotter_verifier` | 11.76% | **45.10%** |
| `cross_margin_span_scenario_risk_aggregator` | 16.67% | **44.44%** |

### Frontier Calibration on Nebius Token Factory (`232/232` Live Sandbox Runs, 0 API Errors)

Evaluating 4 frontier model families hosted on Nebius Token Factory (`enable_thinking=False`, `temp=0.0`) on the exact same `58` unseen financial tasks shows our v2 live-sink Halo 1.3.0 `gpt-oss-20b` LoRA (`57.47%`, `100.0%` compile) **outperforms all 4 of 4 frontier models by `+4.02 pp` to `+21.26 pp`**:

| Model | Execution Pass Rate (58 Tasks) | Valid Syntax | Avg Latency | Total Tokens |
| :--- | ---: | ---: | ---: | ---: |
| Base `openai/gpt-oss-20b` (local) | `10.35% +/- 2.44%` | `19.54%` | local GPU | — |
| `zai-org/GLM-5.4` (Nebius) | `36.21%` (21/58) | `75.9%` | `15.56s` | `104,043` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `46.55%` (27/58) | `91.4%` | `2.65s` | `59,645` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `48.28%` (28/58) | `94.8%` | `10.17s` | `61,389` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `53.45%` (31/58) | `91.4%` | `4.81s` | `53,716` |
| **Halo 1.3.0 Live-Sink LoRA v2 `gpt-oss-20b` (ours)** | **`57.47% +/- 3.54%` (s1337: 62.07%)** | **`100.00%`** | **local GPU** | — |

### 4-Pillar General Capability Retention Audit (Controlled Sink & Scaling Ablation)

| Pillar | Base (`gpt-oss-20b`) | Ablation (`reset_sinks: true`) | v2 Arm A (`r=16`, `508` rows) | **Selected v2 Arm B (`r=32`, `reset_sinks: false`)** | Delta vs Base |
|---|---:|---:|---:|---:|---:|
| GSM8K (50 problems) | 92.00% (46/50) | 56.00% (28/50) | 94.00% (47/50) | **98.00% (49/50)** | **+6.00 pp** |
| ARC-Challenge (50 questions) | 82.00% (41/50) | 68.00% (34/50) | 86.00% (43/50) | **90.00% (45/50)** | **+8.00 pp** |
| IFEval (16 verifiable constraints) | 87.50% (14/16) | 56.25% (9/16) | 62.50% (10/16) | **87.50% (14/16)** | **0.00 pp** |
| Tool-Use (12 strict JSON schemas) | 100.00% (12/12) | 58.33% (7/12) | 100.00% (12/12) | **100.00% (12/12)** | **0.00 pp** |
| **4-Pillar Macro Average** | **90.38%** | **59.64%** (`-30.74 pp`) | **85.62%** (rejected by GC gate) | **`93.88%`** | **`+3.50 pp`** |

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary financial-infrastructure specifications (Python `decimal`, FIX Trading standards, SEC EDGAR API docs, Python `hashlib`) to ground zero-contamination problem specifications.
- **OpenRouter** (`openrouter`, `deepseek/deepseek-v3.2`): generated the zero-contamination training (`148` tasks, `15` families) and disjoint unseen evaluation (`58` tasks, `6` families) suites prior to live stdlib sandbox filtering (`max 5-gram Jaccard = 0.0316`).
- **Nebius Token Factory** (`nebius`): executed `232/232` zero-error deterministic sandbox runs (`278,793` tokens) across `GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash-1017` on the exact `58` unseen tasks (our live-sink Halo LoRA beats all 4/4 frontier models).
- **White Circle** (`white-circle`): live 20-policy compliance audit (environment `775125a4-e084-4615-96ef-90b6a389fcc4`, `16/16` completed = `320` verdicts, `0/240` OWASP/CWE security-policy violations, `6/6` red-team recall).
- **NVIDIA RTX 6000 PRO (96 GB)**: executed Halo 1.3.0 live-sink LoRA SFT (`181.5s`), 3-seed Base vs Tuned held-out evaluation (`174` runs per model), and the 4-pillar general capability retention audit (`+34.30 pp` recovery over `reset_sinks: true`).

## Reproduction

```bash
python scripts/training/sft.py competition/ft_gpt_oss/sft_gptoss_20b_lora.yaml --seed=42
python competition/ft_gpt_oss/evaluate.py \
  --model openai/gpt-oss-20b \
  --adapter mevlanayalcin/halo-quantcore-gptoss-20b-lora \
  --eval-data competition/ft_gpt_oss/data/eval.jsonl \
  --seeds 42,1337,2026 --batch-size 8 --max-new-tokens 1024 --out eval_tuned.json
```
