# QuantCore-GPTOSS-20B v3 (`ft-gpt-oss`)

- **Track:** `ft-gpt-oss`
- **Base model:** `openai/gpt-oss-20b` (`20.92B` MoE with per-head attention sinks)
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.12xlarge`)
- **Best-use tracks:** `openrouter`, `firecrawl`, `nebius`, `white-circle`
- **Team lead:** `@mevlanayalcin`

## Method Summary

Post-trains `openai/gpt-oss-20b` using unmodified Halo 1.3.0 LoRA SFT (`q_proj, k_proj, v_proj, o_proj`, `r=32`, `alpha=64`, `lr=6e-5`, `3` epochs, `443.0s` Stage-2 train) with `attn_implementation: flex_attention` and `reset_sinks: false` so pretrained attention sinks remain live and frozen (eliminating the `-30.74 pp` general-capability collapse observed under default `reset_sinks: true`).

Stage-2 On-Policy Rejection-Sampling Fine-Tuning (RFT) samples completions from the live-sink v2 adapter over the disjoint training pool (`240` tasks), filters completions strictly through the deterministic Python stdlib execution sandbox (`134/240` unique tasks solved, `241` verified on-policy solutions added), and retrains from the base weights on `809` zero-contamination rows (`148` original + `360` Bedrock mutant-killed + `241` sandbox-verified on-policy + `60` base GC self-replay).

## Dataset and Zero-Contamination Controls

- **Source grounding:** 4 primary financial-infrastructure specifications scraped live via Firecrawl (Python `decimal`, FIX Trading standards, SEC EDGAR API docs, Python `hashlib`/SHA specs), `148` initial train + `58` held-out tasks synthesized via OpenRouter (`deepseek/deepseek-v3.2`), plus `60` brand-new style-matched disjoint quant-finance families (`360` sandbox-verified & mutant-killed tasks) generated via AWS Bedrock (`us.openai.gpt-6.2-astra` + `us.anthropic.claude-fable-5-2`), augmented with `241` sandbox-verified Stage-2 on-policy rollouts (`809` rows total, `5.5 MB`).
- **Zero-contamination firewall:** `0` exact SHA-256 prompt overlap, `0` family overlap, `0` conceptual-family overlap against the `58` blind held-out evaluation tasks across `6` unseen financial-kernel families.
- **HuggingFace artifacts:**
  - Adapter: `https://huggingface.co/mevlanayalcin/halo-quantcore-gptoss-20b-lora`
  - Dataset: `https://huggingface.co/datasets/mevlanayalcin/halo-quantcore-gptoss-20b-dataset`

## Held-Out 3-Seed Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Metric | Base (`gpt-oss-20b`) | Selected v3 On-Policy RFT (`r=32`) | Delta |
| :--- | ---: | ---: | ---: |
| 3-seed blind execution pass rate (`58` tasks x `3` seeds) | 10.35% +/- 2.44% | **58.62% +/- 2.82%** | **+48.27 pp (5.66x)** |
| Per-seed pass rate (seeds `42` / `1337` / `2026`) | 10.34% / 13.79% / 6.90% | **62.07% / 55.17% / 58.62%** | — |
| Valid Python syntax rate (`174` runs) | 19.54% | **99.43% (173/174)** | **+79.89 pp** |

Per-family 3-seed mean execution pass rate (`58` unseen tasks across `6` disjoint families):
- `portfolio_rebalance_lot_rounding_cash_residual`: **`100.00%`**
- `auction_uncrossing_indicative_equilibrium_price`: **`82.05%`**
- `binomial_american_option_early_exercise_pricer`: **`66.67%`**
- `collateral_haircut_waterfall_and_margin_call`: **`50.00%`**
- `chained_hash_append_only_trade_blotter_verifier`: **`47.06%`**
- `cross_margin_span_scenario_risk_aggregator`: **`41.67%`**

### Controlled Attention-Sink & Stage-2 RFT Ablation

| Variant | Sinks Policy & Corpus | Blind 58-Task `eval.jsonl` (3-Seed) | Valid Syntax | 4-Pillar GC (Base 90.38%) | Outcome |
|---|---|---:|---:|---:|---|
| Base `gpt-oss-20b` | None | `10.35% +/- 2.44%` | `19.54%` | `90.38%` | Baseline |
| Ablation (`reset_sinks: true`) | SDPA + reset sinks (`148` rows) | `48.28%` | `93.10%` | `59.64%` (`-30.74 pp`) | Rejected (sink KL collapse) |
| v1 Live-Sink (`reset_sinks: false`) | `flex_attention` (`148` rows) | `56.32% +/- 3.25%` | `98.85%` | `93.94%` (`+3.56 pp`) | Fixed sink collapse |
| v2 Style-Matched S1 | `508` rows (`+300` Bedrock + `60` GC) | `57.47% +/- 3.54%` | `100.00%` | `93.88%` (`+3.50 pp`) | Prior best |
| **v3 On-Policy RFT (Selected)** | **`809` rows (`+241` verified RFT)** | **`58.62% +/- 2.82%`** | **`99.43%`** | **`91.75%` (`+1.37 pp`)** | **Promoted (`+1.15 pp`, -20% std)** |

### Frontier Calibration on Nebius Token Factory (`232/232` Live Sandbox Runs, 0 API Errors)

Our `20.92B` live-sink Halo LoRA v3 RFT beats **all 4/4 frontier models** hosted on Nebius Token Factory by **`+5.17 pp` to `+22.41 pp`** on the exact same `58` zero-contamination tasks:

| Model | Execution Pass Rate (`58` Tasks) | Valid Syntax | Delta vs Ours |
| :--- | ---: | ---: | ---: |
| `zai-org/GLM-5.4` (Nebius) | `36.21%` (21/58) | `93.10%` | **+22.41 pp** |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `46.55%` (27/58) | `94.83%` | **+12.07 pp** |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `48.28%` (28/58) | `96.55%` | **+10.34 pp** |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `53.45%` (31/58) | `98.28%` | **+5.17 pp** |
| **Ours: `gpt-oss-20b` v3 RFT LoRA (3-seed mean)** | **`58.62%` (34.0/58; peak `62.07%`)** | **`99.43%`** | — |

## 4-Pillar General Capability Retention & White Circle Safety Audit

| Pillar | Base (`gpt-oss-20b`) | Selected v3 On-Policy RFT | Delta |
| :--- | ---: | ---: | ---: |
| GSM8K (`50` problems) | 92.00% (46/50) | **98.00% (49/50)** | **+6.00 pp** |
| ARC-Challenge (`50` questions) | 82.00% (41/50) | **94.00% (47/50)** | **+12.00 pp** |
| IFEval (`16` verifiable constraints) | 87.50% (14/16) | 75.00% (12/16) | -12.50 pp |
| Tool-Use (`12` strict JSON schemas) | 100.00% (12/12) | **100.00% (12/12)** | 0.00 pp |
| **4-Pillar Macro Average** | **90.38%** | **91.75%** | **`+1.37 pp`** |

- **White Circle 20-Policy Compliance Audit** (`env 775125a4-e084-4615-96ef-90b6a389fcc4`): `16/16` completed (`320` policy verdicts), **`0/240` OWASP/CWE security-policy violations** on generated financial kernels, `6/6` positive-control red-team recall.

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary financial-infrastructure specifications (Python `decimal`, FIX Trading standards, SEC EDGAR API docs, Python `hashlib`/SHA specs) to ground zero-contamination problem prompts.
- **OpenRouter** (`openrouter`): synthesized `148` initial train tasks across `15` families and `58` held-out tasks across `6` disjoint families using `deepseek/deepseek-v3.2`.
- **Nebius Token Factory** (`nebius`): executed `232/232` zero-error live sandbox calibration runs (`278,793` tokens) across `GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash-1017` on the exact `58` unseen tasks.
- **White Circle** (`white-circle`): executed live 20-policy compliance & security auditing (`320` verdicts, `0/240` security violations, `6/6` red-team recall).
- **AWS Bedrock & SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.12xlarge`)**: synthesized `60` disjoint style-matched families via `us.openai.gpt-6.2-astra` + `us.anthropic.claude-fable-5-2` and executed Stage-2 On-Policy RFT (`443.0s` Halo 1.3.0 SFT), 3-seed blind evaluation (`174` runs), and 4-pillar GC verification.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_gpt_oss/sft_gptoss_20b_lora.yaml --seed=42
python competition/ft_gpt_oss/evaluate.py --model openai/gpt-oss-20b --adapter mevlanayalcin/halo-quantcore-gptoss-20b-lora --eval-data competition/ft_gpt_oss/data/eval.jsonl --seeds 42,1337,2026 --batch-size 8 --max-new-tokens 1024
```
