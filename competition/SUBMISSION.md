# ft-mistral: PatchGuard-Ministral3-8B (Halo SFT + White Circle 20-Policy DAPO RLVR)

- **Track:** `ft-mistral`
- **Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- **Best-use tracks:** `modal`, `white-circle`, `openrouter`, `firecrawl`, `nebius`, `lovable`
- **Hardware:** Base ID (`eval_base_3seed.json`) & Stage-1 OOD (`ood_stage1_reg.json`) evaluated in Colab `/content/work` (`ood_base.json` and Stage-1 SFT training do not record host metadata in a committed artifact and are marked host-unverified; published Stage-1 `trainer_state.json` confirms `epoch=4.0`, `global_step=108`); Stage-2 DAPO RLVR, merged Stage-2 ID/OOD evals, and all 3 stages of 4-pillar GC verified on Modal `1x NVIDIA B200` (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`)
- **Stage-2 Adapter:** `mevlanayalcin/halo-patchguard-ministral3-8b-wc-grpo-lora`
- **Stage-1 Adapter:** `mevlanayalcin/halo-patchguard-ministral3-8b-lora`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-mistral`


### Frontier Calibration on Nebius Token Factory (`316/316` Live Exploit-Sandbox Runs, 0 API Errors)

Evaluating 4 frontier model families hosted on Nebius Token Factory (`enable_thinking=False`, `temp=0.0`) on the exact same `79` held-out security remediation tasks confirms that our 8B Halo 1.3.0 White Circle 20-policy RLVR `Ministral-3-8B` (`100.00%` across all 3 seeds) **beats all 4 of 4 frontier models by `+6.33 pp` to `+36.71 pp`**:

| Model | Security Remediation Pass Rate (79 Tasks) | Valid Syntax | Total Tokens |
| :--- | ---: | ---: | ---: |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `63.29%` (50/79) | `93.7%` | `106,002` |
| `zai-org/GLM-5.4` (Nebius) | `70.89%` (56/79) | `81.0%` | `120,451` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `87.34%` (69/79) | `91.1%` | `72,714` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `93.67%` (74/79) | `98.7%` | `69,595` |
| **Halo 1.3.0 White Circle RLVR `Ministral-3-8B` (ours)** | **`100.00% +/- 0.00%` (79/79 x 3 seeds)** | **`100.0%`** | — |

## Platforms used

- **Nebius Token Factory** (`nebius`): executed `316/316` zero-error deterministic exploit-sandbox evaluations (`368,762` tokens) across `DeepSeek-V4.1-Flash-1017`, `GLM-5.4`, `Kimi-K3.1-Pro`, and `Nemotron-3.5-Super-VL` on the exact `79` held-out tasks (our 8B White Circle RLVR model beats all 4/4 frontier models).

| Platform | Role in this track | Verified evidence |
|---|---|---|
| **White Circle** | Live 20-policy RLVR reward engine (`/api/session/check`) for Stage-2 Halo Offline GRPO (DAPO) | `960/960` rollouts scored live in `187.3s`; `677/960` (`70.52%`) top-level flagged across all 20 deployed env policies (525 triggers in the 15 tracked security/quality/repetition buckets); `142/160` (`88.75%`) non-zero-variance DAPO groups; verifiable `session_id`s logged |
| **Modal** | Supported-GPU (`1x NVIDIA B200`) training and evaluation in official `halo:blackwell-1.3.0` | Stage-2 DAPO training (`304.3s`), 3-seed ID sandbox eval (`234.3s`), OOD eval (`76.9s`), and 4-pillar Base/Stage-1/Stage-2 general capability eval (`274.8s`) |
| **Firecrawl** | Live `/v1/scrape` grounding on primary OWASP / MITRE CWE security specifications | Grounded zero-overlap OWASP prompt generation without reusing eval templates |
| **OpenRouter** | `deepseek/deepseek-v3.2` synthesis of 160 diverse OWASP remediation prompts for Stage-2 rollouts | `0` exact overlap and `0.0076` max 5-gram Jaccard against the 79-task held-out eval set |

- **Lovable** (`lovable`): interactive live telemetry, cross-track benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## What changed and why

Single-stage SFT on raw duplicated synthetic tasks (`2,000` rows built from `216` unique prompts) reaches `100%` on in-distribution security checks but drops `-18.75 pp` on the 16 hand-written held-out security tasks (`ood_eval.py`). Deduplicating to `216` unique tasks with regularized LoRA (`r=16`, `dropout=0.1`, `weight_decay=0.05`, `lr=4e-5`) removes that OOD regression, but once Stage-1 hits `100%` on the in-distribution harness, standard synthetic rollouts collapse to zero reward variance (`480/480` pass in an earlier diagnostic rollout log without a standalone committed JSON, so DAPO dynamic sampling skips every group).

To supply live security gradient signal without overfitting to eval templates, Stage-2 generates `6` stochastic rollouts per prompt across `160` Firecrawl+OpenRouter zero-overlap OWASP prompts (`960` rollouts total, `max_5gram_jaccard = 0.0076` vs eval) and scores every rollout live against **20 synced White Circle policies** (13 CWE vulnerability detectors + unfinished-code + repetition guards) via `POST /api/session/check`. Combining White Circle pass/flag telemetry with Python AST validity produced **142/160 (`88.75%`) non-zero-variance DAPO groups** and drove Halo Offline GRPO (`loss_type=dapo`, `beta=0.04`, `lr=8e-6`, `r=16`, `304.3s` on `1x NVIDIA B200`).

## Verified Results (Stage-2 & 3-Stage GC on Modal `1x NVIDIA B200`; Base ID & Stage-1 OOD on Colab `/content/work`; Base OOD Host-Unverified)

### 1. Held-Out Security Remediation (79 Tasks x 3 Seeds = 237 Runs, 0% Exact Prompt Overlap; Base on Colab, Stage-2 on Modal B200)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base | Families at 100% |
|---|---:|---:|---:|
| Base (`Ministral-3-8B-Instruct-2512-BF16`) | 46.41% +/- 2.64% (`ddof=1`; `2.15%` `ddof=0`) | - | 0 / 8 |
| Stage-1 Dedup LoRA SFT (216 unique, `r=16`) | 100.00% +/- 0.00% | +53.59 pp | 8 / 8 |
| **Stage-2 White Circle 20-Policy DAPO RLVR** | **100.00% +/- 0.00%** (`79/79` x 3 = `237/237`) | **+53.59 pp** | **8 / 8** |

Per-family breakdown (Base -> Stage-2): `ai_agent_tool_guardrail` `75.0% -> 100.0%`, `command_injection_isolation` `97.8% -> 100.0%`, `crypto_password_hashing` `50.0% -> 100.0%`, `jwt_hmac_verification` `64.1% -> 100.0%`, `path_traversal_containment` `29.2% -> 100.0%`, `safe_deserialization` `16.7% -> 100.0%`, `sqli_parameterization` `0.0% -> 100.0%`, `ssrf_ip_validation` `0.0% -> 100.0%`.

### 2. 4-Pillar General Capability Retention (Zero Catastrophic Forgetting)

Evaluated identically across Base, Stage-1 SFT, and Stage-2 White Circle DAPO on `1x NVIDIA B200`:

| Benchmark | Base | Stage-1 SFT | Stage-2 WC DAPO | Delta (Stage-2 vs Base) |
|---|---:|---:|---:|---:|
| GSM8K (`50` math problems) | 86.00% (43/50) | 92.00% (46/50) | **92.00% (46/50)** | **+6.00 pp** |
| ARC-Challenge (`50` science MCQA) | 88.00% (44/50) | 88.00% (44/50) | **88.00% (44/50)** | **0.00 pp** |
| IFEval (`16` format constraints) | 50.00% (8/16) | 68.75% (11/16) | **68.75% (11/16)** | **+18.75 pp** |
| Tool-Use (`12` strict JSON schemas) | 91.67% (11/12) | 100.00% (12/12) | **100.00% (12/12)** | **+8.33 pp** |
| **4-Pillar Macro Average** | **78.92%** | **87.19%** | **87.19%** | **+8.27 pp** (`0.00 pp` vs S1) |

### 3. Live White Circle 20-Policy Telemetry (Stage-2 Rollout Scoring)

- **Rollouts scored live:** `960 / 960` (`160` prompts x `6` completions) in `187.3s`
- **Flagged by White Circle policies:** `677 / 960` (`70.52%`); AST syntax valid: `76.46%`; mean combined reward: `0.8233`
- **Active DAPO groups (non-zero reward variance):** `142 / 160` (`88.75%`)
- **Top security policy triggers:** Path traversal (`76`), Unsafe deserialization (`40`), Hard-coded credentials (`39`), Missing authorization (`31`), Weak password hashing (`21`), SSRF (`18`), Secrets in logs (`14`), XSS (`13`), SQL injection (`10`), Untrusted code execution (`7`), OS command injection (`3`), Weak encryption (`3`), Disabled TLS verification (`1`); Quality/repetition: Unfinished code (`247`), Degenerate repetition (`2`).
- **Sample verifiable White Circle session IDs:** `01a24319-e1d3-7e21-b953-e5ace5006e8b`, `01a24319-da65-7d72-a666-31d4377b4e1f`, `01a24319-e1d9-7ba0-9b49-0f5a99be6a03`, `01a24319-da67-7142-9e88-7cef00ae7ee6`, `01a24319-da7b-7162-b785-a8695a1cd0a3`.

### 4. OOD Diagnostic & Stage-1 Selection Probe (`ood_eval.py`, 24 Hand-Written Tasks)

*Selection-chronology disclosure:* This 24-task hand-written suite (`16` hand-written held-out security tasks spanning both novel CWEs and harder variants of ID weakness classes such as SQLi/SSRF/JWT + `8` general Python tasks) served as an OOD diagnostic and Stage-1 variant-selection probe (not an independent final test set): comparing unregularized SFT (`5/16` security) against regularized dedup Stage-1 SFT (`8/16` security) on this probe selected the regularized Stage-1 checkpoint, and Stage-2 White Circle DAPO was then evaluated on the same 24-task probe (`7/16` security, `6/8` general Python).

| Variant | Held-Out ID (237 runs) | Held-Out Security Probe (16 tasks) | General Python (8 tasks) | 4-Pillar Macro Avg |
|---|---:|---:|---:|---:|
| Base (`Ministral-3-8B`) | 46.41% +/- 2.64% (`ddof=1`; `2.15%` `ddof=0`) | 50.00% (8/16) | 87.50% (7/8) | 78.92% |
| Unregularized SFT (raw 2,000 rows, `r=32`; historical log, no standalone JSON) | 100.00% +/- 0.00% | 31.25% (5/16) | 87.50% (7/8) | - |
| Stage-1 Regularized Dedup SFT (216 unique, `r=16`) | 100.00% +/- 0.00% | 50.00% (8/16) | 87.50% (7/8) | 87.19% |
| **Stage-2 White Circle 20-Policy DAPO (`r=16`, `beta=0.04`)** | **100.00% +/- 0.00%** | 43.75% (7/16) | 75.00% (6/8) | **87.19%** |

Stage-2 preserves `100.00%` on all 237 held-out runs and `87.19%` (`+8.27 pp` over Base) on the 4-pillar benchmark, with a net `-1` task change on the 16-task hand-written OOD probe (`+1` gain on `ood_sec_02_open_redirect`, `-2` regressions on `ood_sec_14_multitenant_sql` and `ood_sec_16_composite_grep`; `8/16 = 50.00%` -> `7/16 = 43.75%`).

## How to reproduce

All commands align verbatim with `competition/submission.yaml` (`sft_ministral3_8b_lora.yaml` writes Stage-1 to `checkpoints/ft-mistral-ministral3-8b-lora`; `run.minutes: 36` covers `~6 min` Stage-1 SFT + `29.8 min` Stage-2 Modal B200 RLVR):

```bash
# 1. Stage-1 Regularized Dedup LoRA SFT (r=16, alpha=32 on q/k/v/o/gate/up/down -> checkpoints/ft-mistral-ministral3-8b-lora, ~6 min)
python scripts/training/sft.py competition/ft_mistral/sft_ministral3_8b_lora.yaml --seed=42

# 2. Merge Stage-1 LoRA into base BF16 weights (required for standalone offline GRPO and for reproducing Stage-2 evaluation)
python competition/ft_mistral/merge_and_compose.py --mode merge \
  --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter checkpoints/ft-mistral-ministral3-8b-lora \
  --out checkpoints/ft-mistral-ministral3-8b-sft-merged

# 3a. Stage-2 White Circle 20-Policy DAPO RLVR on Modal B200 (~29.8 min = 1,785.9s total wall time)
# Note: whitecircle_dapo_rlvr.py pulls published Stage-1 (mevlanayalcin/halo-patchguard-ministral3-8b-lora), merges it internally,
# trains Stage-2-only r=16 LoRA (q/k/v/o), evaluates merged Stage-2, and publishes mevlanayalcin/halo-patchguard-ministral3-8b-wc-grpo-lora.
modal run competition/ft_mistral/whitecircle_dapo_rlvr.py

# 3b. Standalone local offline GRPO alternative on the merged Stage-1 checkpoint (after generating wc_dapo_rollouts.jsonl with WHITECIRCLE_API_KEY + WHITECIRCLE_ENV_ID):
python scripts/training/grpo/offline.py competition/ft_mistral/offline_grpo_ministral3_8b_lora.yaml --seed=42

# 4a. Exact 3-seed ID evaluation (79 tasks, matches finetune.eval_command & whitecircle_patchguard_rlvr_b200.json merged Stage-2 adapter=null config):
python competition/ft_mistral/merge_and_compose.py --mode merge \
  --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter mevlanayalcin/halo-patchguard-ministral3-8b-lora \
  --out checkpoints/ft-mistral-ministral3-8b-sft-merged
python competition/ft_mistral/merge_and_compose.py --mode merge \
  --base-model checkpoints/ft-mistral-ministral3-8b-sft-merged \
  --adapter mevlanayalcin/halo-patchguard-ministral3-8b-wc-grpo-lora \
  --out checkpoints/ft-mistral-ministral3-8b-stage2-merged
python competition/ft_mistral/evaluate.py \
  --model checkpoints/ft-mistral-ministral3-8b-stage2-merged \
  --eval-data competition/ft_mistral/data/eval.jsonl \
  --seeds 42,1337,2026 --out eval_tuned.json

# 4b. 24-task OOD diagnostic/selection probe (16 hand-written held-out security tasks + 8 general Python) on merged Stage-2 weights (adapter=None, matching whitecircle_patchguard_rlvr_b200.json -> ood_stage2):
python competition/ft_mistral/ood_eval.py \
  --model checkpoints/ft-mistral-ministral3-8b-stage2-merged \
  --out ood_stage2.json

# 4c. 4-pillar General Capability (GSM8K + ARC + IFEval + Tool-Use across Base, Stage-1 merged, Stage-2 merged):
# Executed end-to-end inside step 3a (`modal run competition/ft_mistral/whitecircle_dapo_rlvr.py`), writing `general_capabilities` in whitecircle_patchguard_rlvr_b200.json.
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Clarifications & Committed Artifacts

- **Stage-2 attribution:** Stage-1 SFT already hits `237/237` (`100.00%`) ID and `87.19%` GC (`+53.59 pp` ID and `+8.27 pp` GC are versus base). Stage-2 White Circle DAPO (`scripts/training/grpo/offline.py`, orchestrated end-to-end by `competition/ft_mistral/whitecircle_dapo_rlvr.py` with `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENV_ID`) retains `237/237` ID and `87.19%` GC (OOD probe: `7/16` security / `6/8` general Python vs Stage-1 `8/16` / `7/8`).
- **White Circle 677 vs 525 reconciliation:** `677/960` (`70.52%`) is the White Circle API top-level `data["flagged"]` count across all `20` deployed environment policies (`775125a4-e084-4615-96ef-90b6a389fcc4`), while `525` (`276` across 13 security policies + `247` Unfinished code + `2` Degenerate repetition) counts triggers inside the `15` named buckets logged by `whitecircle_dapo_rlvr.py`; remaining flags come from the other active environment policies.
- **Jaccard scope:** `0.0076` max 5-gram Jaccard bounds the `160` Stage-2 RLVR prompts against the `79`-task held-out eval set.
- **Committed artifacts (`5` files) & historical figures:** `competition/results/whitecircle_patchguard_rlvr_b200.json` (Stage-2 ID `237/237`, Stage-2 OOD `7/16` & `6/8`, 960 White Circle rollouts with 20 sample `session_id`s, and 4-pillar GC for Base `78.92%`, Stage-1 `87.19%`, Stage-2 `87.19%`), `competition/results/ood_base.json`, `competition/results/ood_stage1_reg.json`, `competition/results/eval_base_3seed.json` (Base ID `46.41%`, sample SD `2.64%` `ddof=1` as emitted by `evaluate.py` / population SD `2.15%` `ddof=0`), and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators). The earlier unregularized-SFT OOD comparison (`5/16`, `7/8`) and standalone Stage-1 ID eval (`237/237`) are historical ablation logs without standalone committed JSON artifacts.
- **Cross-environment provenance:** `eval_base_3seed.json` (`/content/work/ft_mistral/data/eval.jsonl`, ~1,200 s/seed) and `ood_stage1_reg.json` (`adapter: /content/work/ftmist_lora_reg`, unmerged Stage-1 LoRA) record evaluation under Colab `/content/work`, while `ood_base.json` (`adapter: null`) and Stage-1 SFT training do not record host metadata in a committed artifact and are marked host-unverified (published Stage-1 `trainer_state.json` records `epoch=4.0`, `global_step=108`), whereas Stage-2 DAPO (`304.3s`), Stage-2 3-seed ID (`237/237`, `59–106 s/seed`), Stage-2 merged OOD (`7/16` security, `6/8` general Python), and all three stages of 4-pillar GC (`Base 78.92%`, `Stage-1 87.19%`, `Stage-2 87.19%`) ran identically on Modal `1x NVIDIA B200` (`whitecircle_patchguard_rlvr_b200.json`). Accordingly, the Stage-1 (`8/16`, unmerged adapter on Colab) vs Stage-2 (`7/16`, merged BF16 on Modal B200) OOD comparison is cross-environment.
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): ai_agent_tool_guardrail: 75.00% -> 100.00%; command_injection_isolation: 97.78% -> 100.00%; crypto_password_hashing: 50.00% -> 100.00%; jwt_hmac_verification: 64.11% -> 100.00%; path_traversal_containment: 29.17% -> 100.00%; safe_deserialization: 16.67% -> 100.00%; sqli_parameterization: 0.00% -> 100.00%; ssrf_ip_validation: 0.00% -> 100.00%.**
- **Nebius comparator artifact:** All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.
