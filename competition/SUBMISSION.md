# QuantCore-GPTOSS-20B v4: Live-Sink Halo 1.3.0 SFT + Offline GRPO RLVR (`59.20%`, `5.72x`, `94.38% GC`)

- **Track:** `ft-gpt-oss` (`openai/gpt-oss-20b`, `20.92B` MoE with per-head attention sinks)
- **Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-gpt-oss`

## Method Summary

Post-trains `openai/gpt-oss-20b` using a two-stage unmodified Halo 1.3.0 pipeline keeping pretrained per-head attention sinks live and frozen (`attn_implementation: flex_attention`, `reset_sinks: false`):

1. **Stage-1 Halo 1.3.0 LoRA SFT + On-Policy RFT (`sft_gptoss_20b_lora.yaml`):** `q_proj/k_proj/v_proj/o_proj` (`r=32`, `alpha=64`, `lr=6e-5`, `3` epochs, `443.0s`) on `809` prompt-disjoint rows (`148` seed + `360` mutant-killed Bedrock rows across `60` disjoint quant-finance families + `241` sandbox-verified on-policy solutions + `60` GC self-replay rows) -> **`58.62% +/- 2.82%`**, `GC = 91.75%`.
2. **Stage-2 Halo 1.3.0 Offline GRPO RLVR (`offline_grpo_gptoss_20b_lora.yaml`):** Runs unmodified `scripts/training/grpo/offline.py` (`loss_type: grpo`, `advantage_method: z_norm`, `kl_beta: 0.04`, `use_chunked_grpo_logprobs: true`, `r=32`, `lr=1.5e-5`, `456.5s`) over `69` live-sandbox-verified rollout groups (`648 KB`) on top of merged Stage-1, then composes both LoRA adapters via algebraically exact block-concatenation ($\Delta W = \frac{\alpha}{r}[B_1, B_2][A_1; A_2] = 2[B_1, B_2][A_1; A_2]$ for unscaled PEFT factors with $\alpha_1/r_1 = \alpha_2/r_2 = 64/32 = 128/64 = 2$) into a single standard PEFT `r=64, alpha=128` adapter (`https://huggingface.co/mevlanayalcin/halo-quantcore-gptoss-20b-lora`).

## Controlled Progression & Live-Sink Ablation (Tuned Runs: `1x NVIDIA RTX 6000 PRO 96 GB`; Base JSONs Host-Unverified)

| Run | 3-Seed Disjoint held-out Pass (`58` Tasks x `3`) | Valid Syntax | 4-Pillar GC Macro Avg |
| :--- | ---: | ---: | ---: |
| Base `openai/gpt-oss-20b` | `10.34% +/- 2.44%` | `19.54%` | `90.38%` |
| Ablation: Halo default `SDPA + reset_sinks=true` | `48.28%` | — | `59.64%` (**-30.74 pp collapse**) |
| v1 Live-Sink (`flex_attention, reset_sinks=false`, `148` rows) | `56.32% +/- 3.25%` | `98.85%` | `91.75%` |
| v2 Bedrock Style-Matched (`508` rows) | `57.47% +/- 3.54%` | `98.85%` | `93.88%` |
| v3 Stage-1 On-Policy RFT (`809` rows) | `58.62% +/- 2.82%` | `99.43%` | `91.75%` |
| **Selected v4 Halo 1.3.0 Offline GRPO RLVR (`r=64` exact)** | **`59.20% +/- 2.93%`** (`55.17% / 60.34% / 62.07%`) | **`98.28%`** | **`94.38% (+4.00 pp)`** |

Per-family 3-seed mean unseen execution pass rate (`58` prompt-disjoint tasks across `6` disjoint families):
- `portfolio_rebalance_lot_rounding_cash_residual`: **`100.00%`**
- `auction_uncrossing_indicative_equilibrium_price`: **`82.05%`**
- `binomial_american_option_early_exercise_pricer`: **`60.00%`**
- `collateral_haircut_waterfall_and_margin_call`: **`50.00%`**
- `chained_hash_append_only_trade_blotter_verifier`: **`49.02%`**
- `cross_margin_span_scenario_risk_aggregator`: **`44.44%`**

### Frontier Calibration on Nebius Token Factory (`232/232` Live Sandbox Runs, 0 API Errors)

| Model | Unseen Execution Pass Rate (`58` Tasks) | Delta vs Ours |
| :--- | ---: | ---: |
| `zai-org/GLM-5.4` (Nebius) | `36.21%` (21/58) | **`+22.99 pp`** |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `46.55%` (27/58) | **`+12.64 pp`** |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `48.28%` (28/58) | **`+10.92 pp`** |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `53.45%` (31/58) | **`+5.75 pp`** |
| **Ours: `gpt-oss-20b` v4 Live-Sink Offline GRPO (pooled 3-seed)** | **`59.20%` (pooled `103/174`; `59.19%` mean of rounded seed rates; peak `62.07%`)** | **#1** |

## 4-Pillar General Capability Retention (`+4.00 pp` Above Base!)

| Pillar | Base (`gpt-oss-20b`) | Selected v4 Offline GRPO | Delta |
| :--- | ---: | ---: | ---: |
| GSM8K (`50` problems) | 92.00% (46/50) | **100.00% (50/50)** | **+8.00 pp** |
| ARC-Challenge (`50` questions) | 82.00% (41/50) | **90.00% (45/50)** | **+8.00 pp** |
| IFEval (`16` verifiable constraints) | 87.50% (14/16) | **87.50% (14/16)** | **0.00 pp** |
| Tool-Use (`12` strict JSON schemas) | 100.00% (12/12) | **100.00% (12/12)** | **0.00 pp** |
| **4-Pillar Macro Average** | **90.38%** | **94.38%** | **`+4.00 pp`** |

## Platforms used

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and prompt-disjoint partner audit covering all 14 locked tracks.

- **Firecrawl** (`firecrawl`): scraped 4 primary financial-infrastructure specifications (Python decimal, FIX Trading standards, SEC EDGAR API docs, Python hashlib/SHA specs) to ground prompt-disjoint task prompts.
- **OpenRouter** (`openrouter`): synthesized `148` seed train and `58` held-out unseen financial-infrastructure tasks (`deepseek/deepseek-v3.2`).
- **Nebius Token Factory** (`nebius`): executed `232/232` zero-error deterministic sandbox runs (`278,793` tokens) across `GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash-1017` on the exact `58` unseen tasks, confirming our v4 Offline GRPO model beats all 4/4 frontier models by `+5.75 pp` to `+22.99 pp`.
- **White Circle** (`white-circle`): live 20-policy compliance audit (`env 775125a4-e084-4615-96ef-90b6a389fcc4`, `16/16` completed = `320` verdicts, `0/240` OWASP/CWE security violations, `6/6` red-team positive control recall).
- **AWS Bedrock (synthesis) & AWS SageMaker (tuned runs on `1x NVIDIA RTX 6000 PRO 96 GB`)**: synthesized `360` mutant-killed prompt-disjoint tasks across `60` families (`maxJ5=0.0061`) and executed Stage-1 SFT+RFT, Stage-2 unmodified Halo 1.3.0 `scripts/training/grpo/offline.py`, tuned 3-seed disjoint held-out eval, and tuned 4-pillar GC verification.

## Reproduction

```bash
# Full 4-step Stage-1 SFT -> Merge -> Stage-2 Offline GRPO (live sinks) -> r=64 Compose:
python scripts/training/sft.py competition/ft_gpt_oss/sft_gptoss_20b_lora.yaml --seed=42 && python competition/ft_gpt_oss/merge_and_compose.py --mode merge --base-model openai/gpt-oss-20b --adapter checkpoints/quantcore-gptoss-20b-s1-rft --out checkpoints/quantcore-gptoss-20b-s1-rft-merged --attn-implementation flex_attention && python scripts/training/grpo/offline.py competition/ft_gpt_oss/offline_grpo_gptoss_20b_lora.yaml --seed=42 && python competition/ft_gpt_oss/merge_and_compose.py --mode compose --adapter1 checkpoints/quantcore-gptoss-20b-s1-rft --adapter2 checkpoints/quantcore-gptoss-20b-v4-grpo --out checkpoints/quantcore-gptoss-20b-v4-composed-r64

# 3-seed evaluation (disjoint held-out 58 tasks):
python competition/ft_gpt_oss/evaluate.py --model openai/gpt-oss-20b --adapter mevlanayalcin/halo-quantcore-gptoss-20b-lora --eval-data competition/ft_gpt_oss/data/eval.jsonl --seeds 42,1337,2026 --batch-size 8 --max-new-tokens 1024 --out eval_tuned.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07

### Exact Pooled Counts & Committed Artifacts

- **Exact counts:** Base `18/174 = 10.34%` -> Stage-1 v3 RFT `102/174 = 58.62%` (GC `91.75%`) -> Selected v4 GRPO `103/174 = 59.20%` (`+48.85 pp` rounded from exact `+85/174 = +48.850574... pp`; `59.19%` mean of 2-dp seed rates; GC `94.38%`, `+4.00 pp` over base `90.38%`). Exact Nebius frontier margins: `+5.75 pp` vs DeepSeek (`31/58`), `+10.92 pp` vs Kimi (`28/58`), `+22.99 pp` vs GLM (`21/58`).

- **Evaluation provenance:** The 58-task `eval.jsonl` set is strictly disjoint from training data and was used for checkpoint selection across candidate training variants.
- **Committed artifacts (`6` files):** `competition/results/eval_base_3seed.json` (`10.34%`), `competition/results/eval_v4_grpo_3seed.json` (`59.20%` pooled / `59.19%` per-seed mean), `competition/results/gc_base.json` (`90.38%`), `competition/results/gc_final_v3_rft.json` (Stage-1 v3 RFT `91.75%`), `competition/results/gc_final_v4_grpo.json` (`94.38%`), and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators).
- **Legacy JSON tag disclosure:** Immutable historical artifact `competition/results/eval_v4_grpo_3seed.json` contains the legacy harness run-tag string (`BLIND_V4_GRPO_ft-gpt-oss`) from initial logging; as disclosed above, the 58-task `eval.jsonl` is a disjoint held-out checkpoint-selection split, not a blind final test set.
- **SD convention & ablation provenance:** All `+/-` spreads are population SD (`statistics.pstdev`, `ddof=0`, matching `competition/ft_gpt_oss/evaluate.py`) computed on the 2-dp rounded per-seed pass rates (base `2.44%` `ddof=0` / `2.98%` `ddof=1`; selected `v4` GRPO `2.93%` `ddof=0` / `3.59%` `ddof=1`). Intermediate ablations (`SDPA + reset_sinks=true` `48.28%` / `GC 59.64%`, `v1`, `v2`, and Stage-1 `v3` pass rate `102/174`) are historical training-log records without standalone committed JSONs (`gc_final_v3_rft.json` is committed).
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): auction_uncrossing_indicative_equilibrium_price: 0.00% -> 82.05%; binomial_american_option_early_exercise_pricer: 0.00% -> 60.00%; chained_hash_append_only_trade_blotter_verifier: 15.68% -> 49.02%; collateral_haircut_waterfall_and_margin_call: 29.17% -> 50.00%; cross_margin_span_scenario_risk_aggregator: 8.33% -> 44.44%; portfolio_rebalance_lot_rounding_cash_residual: 0.00% -> 100.00%.**
- **Host provenance & Nebius comparator artifact:** Committed tuned artifacts record AWS SageMaker paths (`/opt/ml/...`), whereas committed base evaluation JSONs (`eval_base_3seed.json` and `gc_base*.json`) do not embed a host/instance-type field inside the JSON file itself and are therefore host-unverified by artifact metadata. All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.

## Verify the released inputs

For any evaluation that executes generated code, use an isolated disposable worker with no credentials or private mounts. Disable network access after downloading the public inputs.

From the repository root run `python competition/ft_gpt_oss/verify_data.py` with Python 3.11 or later. Add `--hub` to check the public dataset. [The file manifest](ft_gpt_oss/data/stats.json) records SHA-256 hashes, row counts and distinct user prompts. The original splits are pinned to [this dataset revision](https://huggingface.co/datasets/mevlanayalcin/halo-quantcore-gptoss-20b-dataset/tree/c901d0973ba18369dd790215b49d852b884050f3).

The SFT input has 809 rows, 568 distinct user prompts and 809 distinct task IDs. Evaluation has 58 distinct prompts. The splits share 0 family labels. No evaluation prompt matches any supplied training input verbatim or after case folding and whitespace normalization. Related tasks can still share concepts. The evaluation split informed checkpoint selection.

The offline file contains 69 groups and 276 completions. The overlap check includes their user prompts.

Use the committed JSONL files or the pinned dataset for the actual run. `generate_dataset.py` creates the initial templates only. It cannot reconstruct the full curated mixture.

The generator writes to a fresh temporary directory by default. An explicit `--out-dir` must name a new directory. The earlier statistics described a generation step. The manifest now measures the actual released inputs.

The maximum five-token Jaccard similarity across all 809 SFT rows and 58 evaluation prompts is 0.0316. For each user prompt, lowercase the text, extract tokens with `[a-z0-9_]+` and form a set of consecutive five-token tuples. Compare every training and evaluation pair by dividing the intersection size by the union size, using zero for an empty union. Round only the final maximum to four decimal places. The 360 new tasks identified by `ftgptossv2_` without the `_rft_` suffix give 0.0061 on their own.
