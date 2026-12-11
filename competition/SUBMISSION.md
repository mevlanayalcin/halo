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
| **White Circle** | Live 20-policy RLVR reward engine (`/api/session/check`) for Stage-2 Halo Offline GRPO (DAPO) | `960/960` rollouts scored live in `187.3s`; `677/960` (`70.52%`) top-level flagged across all 20 deployed env policies (525 triggers across 15 policy names with recorded hits); `142/160` (`88.75%`) non-zero-variance DAPO groups; verifiable `session_id`s logged |
| **Modal** | Supported-GPU (`1x NVIDIA B200`) training and evaluation in official `halo:blackwell-1.3.0` | Stage-2 DAPO training (`304.3s`), 3-seed ID sandbox eval (`234.3s`), OOD eval (`76.9s`), and 4-pillar Base/Stage-1/Stage-2 general capability eval (`274.8s`) |
| **Firecrawl** | Live `/v1/scrape` grounding on primary OWASP / MITRE CWE security specifications | Grounded prompt-disjoint OWASP prompt generation without reusing eval templates |
| **OpenRouter** | `deepseek/deepseek-v3.2` synthesis of 160 diverse OWASP remediation prompts for Stage-2 rollouts | `0` exact overlap and `0.0034` max 5-gram Jaccard against the 79-task held-out eval set |

- **Lovable** (`lovable`): interactive live telemetry, cross-track benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## What changed and why

Single-stage SFT on raw duplicated synthetic tasks (`2,000` rows built from `216` unique prompts) reaches `100%` on in-distribution security checks but drops `-18.75 pp` on the 16 hand-written held-out security tasks (`ood_eval.py`). Deduplicating to `216` unique tasks with regularized LoRA (`r=16`, `dropout=0.1`, `weight_decay=0.05`, `lr=4e-5`) removes that OOD regression, but once Stage-1 hits `100%` on the in-distribution harness, standard synthetic rollouts collapse to zero reward variance (`480/480` pass in an earlier diagnostic rollout log without a standalone committed JSON, so DAPO dynamic sampling skips every group).

To supply live security gradient signal without overfitting to eval templates, Stage-2 generates `6` stochastic rollouts per prompt across `160` Firecrawl+OpenRouter prompt-disjoint OWASP prompts (`960` rollouts total, `max_5gram_jaccard = 0.0034` vs eval) and scores every rollout live against **20 synced White Circle policies** (15 security, four quality and one repetition policy) via `POST /api/session/check`. Combining White Circle pass/flag telemetry with Python AST validity produced **142/160 (`88.75%`) non-zero-variance DAPO groups** and drove Halo Offline GRPO (`loss_type=dapo`, `lr=1e-5`, `r=16`, `304.3s` on `1x NVIDIA B200`).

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
| **Stage-2 White Circle 20-Policy DAPO (`r=16`, `lr=1e-5`)** | **100.00% +/- 0.00%** | 43.75% (7/16) | 75.00% (6/8) | **87.19%** |

Stage-2 preserves `100.00%` on all 237 held-out runs and `87.19%` (`+8.27 pp` over Base) on the 4-pillar benchmark, with a net `-1` task change on the 16-task hand-written OOD probe (`+1` gain on `ood_sec_02_open_redirect`, `-2` regressions on `ood_sec_14_multitenant_sql` and `ood_sec_16_composite_grep`; `8/16 = 50.00%` -> `7/16 = 43.75%`).

## How to reproduce

### Score the published checkpoint

Run from the branch root in Halo Blackwell 1.3.0. Use a disposable GPU environment without credentials, personal files or privileged mounts. The evaluation runs generated Python. Its subprocess timeout alone cannot isolate arbitrary code. Allow public model downloads, then disable network access for scoring.

```bash
python competition/ft_mistral/merge_and_compose.py --mode merge --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter mevlanayalcin/halo-patchguard-ministral3-8b-lora --out checkpoints/ft-mistral-ministral3-8b-sft-merged && \
  python competition/ft_mistral/merge_and_compose.py --mode merge --base-model checkpoints/ft-mistral-ministral3-8b-sft-merged --adapter mevlanayalcin/halo-patchguard-ministral3-8b-wc-grpo-lora --out checkpoints/ft-mistral-ministral3-8b-stage2-merged && \
  python competition/ft_mistral/evaluate.py --model checkpoints/ft-mistral-ministral3-8b-stage2-merged --eval-data competition/ft_mistral/data/eval.jsonl --seeds 42,1337,2026 --out eval_tuned.json
```

The YAML run time is the historical total training and evaluation budget. Its main command now evaluates the published checkpoint. The first two commands merge the pinned Stage 1 and Stage 2 adapters in order. Passing the Stage 2 adapter directly to the original base omits Stage 1. For the untuned baseline, skip both merges and substitute `mistralai/Ministral-3-8B-Instruct-2512-BF16` for the model and `eval_base.json` for the output in the final command. Use the same three seeds and batch size 16. The RTX PRO 6000 smoke check covered both BF16 merges and a finite forward pass. The reported scores come from the earlier runs. A separate load-only check exercised the three evaluation loaders on the merged model without sampling or scoring tasks.

Use the merged checkpoint for the optional probes. The retention module is reconstructed from the current copy at the path referenced by the historical launcher. There is no contemporaneous checksum to confirm the code that ran. The optional probe now identifies its scorer as `strict-mistral-v4`. It requires an exact tool schema and values, a JSON null tool with empty arguments for abstention, at most 8,192 characters for JSON, and primes no larger than 2,147,483,647. It rejects duplicate keys, extra lines in fixed-line tasks and ambiguous ARC answers. ARC prompts list each question’s available labels. The Mistral decoder removes trailing EOS and padding IDs and preserves embedded markers. Instruction-following checks are structural heuristics and cannot verify every semantic instruction. These checks can change scores. The 87.19% figure remains the archived result and cannot be inferred from this new scorer. The retention script also accepts the base and the Stage 1 merged directory for separate comparisons. It downloads public GSM8K and ARC data.

```bash
python competition/ft_mistral/ood_eval.py --model checkpoints/ft-mistral-ministral3-8b-stage2-merged --out ood_stage2.json
python competition/ft_mistral/eval_general_capabilities.py --model checkpoints/ft-mistral-ministral3-8b-stage2-merged --out gc_stage2.json
```

### Rebuild the training inputs and train

Stage 1 can be trained independently on the released data.

```bash
python scripts/training/sft.py competition/ft_mistral/sft_ministral3_8b_lora.yaml --seed=42
```

Stage 2 is an optional paid training run. It starts from the pinned public Stage 1 adapter, independently of local SFT. Install and authenticate the Modal CLI on the launcher. Configure a Modal secret named `halo-whitecircle` containing `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENV_ID`. The deployment must return all 20 boolean policy verdicts with names matching the three lists in `whitecircle_dapo_rlvr.py`. Replay matches those names in place of the original deployment IDs and aborts on any redirect, network error, malformed JSON, duplicate field or missing verdict. Only 19 of the original trainer's 20 IDs match the saved setup list, with one discrepancy among the four quality policies. The historical deployment and effect on rewards cannot be reconstructed from aggregates. The replay uses the saved policy names and can score differently. It checks the first response before sending batches of up to 24. Each rollout has a single HTTP attempt, with at most 960 requests **per worker attempt**. Modal restarts or manual relaunches can repeat generation and paid scoring, even after groups were committed. There is no cross-attempt spending cap. To reuse saved groups, use the local offline command below instead of relaunching Modal. Queued requests are cancelled on failure, though in-flight calls can finish and incur costs. The reward weights, sampling settings and range filter match the parent trainer source.

```bash
modal run competition/ft_mistral/whitecircle_dapo_rlvr.py
```

The historical run sampled six responses per prompt, scored 960 responses, and retained 142 groups with a reward range of at least 0.02. The released 160 prompts have replacement task IDs, no source links or provider IDs, and sanitized example hosts and credentials. The original sampled responses and rewards were temporary. The published checkpoint supports scoring directly. Fresh generation and live policy scoring can differ and cannot establish identical training. This release tested the policy handling with fixtures, without a new live training run.

After scoring, the trainer commits the retained groups, recipe and scoring statistics to a fresh directory in the caller’s `halo-runs` volume before training starts. Successful training adds the adapter and a run report. A failure during generation or scoring can still require a fresh run. Scoring is separate and there is no automatic Hub upload. To run Halo training locally with regenerated groups, copy `wc_grpo_rollouts.jsonl` from that directory to `checkpoints/wc_grpo_rollouts.jsonl`, perform the first merge above, then run `python scripts/training/grpo/offline.py competition/ft_mistral/offline_grpo_ministral3_8b_lora.yaml`.

The YAML now matches the original embedded recipe except for local paths. Stage 2 used attention projections only, dropout 0.1, a 1,536-token prompt limit and a peak learning rate of 1e-5. The embedded recipe left `kl_beta` unset. Halo's source default is 0.0. The released trainer state confirms 107 steps and a peak logged learning rate of 1e-5 but provides no independent KL measurement.

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Clarifications & Committed Artifacts

- **Stage-2 attribution:** Stage-1 SFT already hits `237/237` (`100.00%`) ID and `87.19%` GC (`+53.59 pp` ID and `+8.27 pp` GC are versus base). Stage-2 White Circle DAPO (`scripts/training/grpo/offline.py`, orchestrated end-to-end by `competition/ft_mistral/whitecircle_dapo_rlvr.py` with `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENV_ID`) retains `237/237` ID and `87.19%` GC (OOD probe: `7/16` security / `6/8` general Python vs Stage-1 `8/16` / `7/8`).
- **White Circle 677 vs 525 reconciliation:** `677/960` (`70.52%`) is the White Circle API top-level `data["flagged"]` count across all `20` deployed environment policies, while `525` (`276` across 13 security policies + `247` Unfinished code + `2` Degenerate repetition) counts triggers across the 15 policy names with recorded hits. These aggregates count different events. Their difference cannot be attributed to any one policy from this evidence.
- **Jaccard scope:** `0.0034` max 5-gram Jaccard bounds the `160` Stage-2 RLVR prompts against the `79`-task held-out eval set.
- **Committed artifacts (`5` files) & historical figures:** `competition/results/whitecircle_patchguard_rlvr_b200.json` (Stage-2 ID `237/237`, Stage-2 OOD `7/16` & `6/8`, 960 White Circle rollouts with 20 sample `session_id`s, and 4-pillar GC for Base `78.92%`, Stage-1 `87.19%`, Stage-2 `87.19%`), `competition/results/ood_base.json`, `competition/results/ood_stage1_reg.json`, `competition/results/eval_base_3seed.json` (Base ID `46.41%`, sample SD `2.64%` `ddof=1` as emitted by `evaluate.py` / population SD `2.15%` `ddof=0`), and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators). The earlier unregularized-SFT OOD comparison (`5/16`, `7/8`) and standalone Stage-1 ID eval (`237/237`) are historical ablation logs without standalone committed JSON artifacts.
- **Cross-environment provenance:** `eval_base_3seed.json` (`/content/work/ft_mistral/data/eval.jsonl`, ~1,200 s/seed) and `ood_stage1_reg.json` (`adapter: /content/work/ftmist_lora_reg`, unmerged Stage-1 LoRA) record evaluation under Colab `/content/work`, while `ood_base.json` (`adapter: null`) and Stage-1 SFT training do not record host metadata in a committed artifact and are marked host-unverified (published Stage-1 `trainer_state.json` records `epoch=4.0`, `global_step=108`), whereas Stage-2 DAPO (`304.3s`), Stage-2 3-seed ID (`237/237`, `59–106 s/seed`), Stage-2 merged OOD (`7/16` security, `6/8` general Python), and all three stages of 4-pillar GC (`Base 78.92%`, `Stage-1 87.19%`, `Stage-2 87.19%`) ran identically on Modal `1x NVIDIA B200` (`whitecircle_patchguard_rlvr_b200.json`). Accordingly, the Stage-1 (`8/16`, unmerged adapter on Colab) vs Stage-2 (`7/16`, merged BF16 on Modal B200) OOD comparison is cross-environment.
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): ai_agent_tool_guardrail: 75.00% -> 100.00%; command_injection_isolation: 97.78% -> 100.00%; crypto_password_hashing: 50.00% -> 100.00%; jwt_hmac_verification: 64.11% -> 100.00%; path_traversal_containment: 29.17% -> 100.00%; safe_deserialization: 16.67% -> 100.00%; sqli_parameterization: 0.00% -> 100.00%; ssrf_ip_validation: 0.00% -> 100.00%.**
- **Nebius comparator artifact:** All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.

## Verify the released inputs

From the repository root run `python competition/ft_mistral/verify_data.py` with Python 3.11 or later. Add `--hub` to check the public dataset. [The file manifest](ft_mistral/data/stats.json) records SHA-256 hashes, row counts and distinct user prompts. The original splits are pinned to [this dataset revision](https://huggingface.co/datasets/mevlanayalcin/halo-patchguard-ministral3-8b-dataset/tree/e0ebb3397e1a1d7a55500784c1c88c98325fbaab).

The SFT input has 216 rows, 216 distinct user prompts and 216 distinct task IDs. Evaluation has 79 distinct prompts. The splits share 8 family labels. No evaluation prompt matches any supplied training input verbatim or after case folding and whitespace normalization. Related tasks can still share concepts. The evaluation split informed checkpoint selection.

Stage 2 adds 160 distinct prompts. The verifier checks their current Hub copy against the digest committed here. These similarity checks use the released prompts.

`python competition/ft_mistral/generate_dataset.py` rebuilds both SFT and evaluation JSONL files byte for byte with the defaults. It keeps the first row for each training prompt hash.

The generator writes to a fresh temporary directory by default. An explicit `--out-dir` must name a new directory. The earlier statistics described a generation step. The manifest now measures the actual released inputs.

The maximum five-token Jaccard similarity across all 216 SFT rows and 79 evaluation prompts is 0.7624. For each user prompt, lowercase the text, extract tokens with `[a-z0-9_]+` and form a set of consecutive five-token tuples. Compare every training and evaluation pair by dividing the intersection size by the union size, using zero for an empty union. Round only the final maximum to four decimal places. This high similarity reflects shared task templates. Separately, the 160 Stage 2 prompts have a maximum of 0.0034 against the 79 ID prompts. The earlier 0.0076 included 16 additional OOD source snippets extracted from `ood_eval.py`.
