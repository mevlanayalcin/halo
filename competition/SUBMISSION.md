# CompilerForge-MuseGlimmer-30B v10 (`ft-meta`)

- **Track:** `ft-meta`
- **Base model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Promoted HF adapter (`r=48`, `alpha=96`):** `https://huggingface.co/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora` (commit `7a45ca0f047d405cf2d787dcc706b7040f109e62`, `adapter_model.safetensors` sha256 `a9a4168d605b8e537f2f4644a6ee4e1dc00e1aa2261351388ab917431e207917`)
- **Public HF dataset:** `https://huggingface.co/datasets/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-dataset` (revision `b1ae217b0a7bbb4dd9c10a83005215d062125b20`)
- **Hardware:** Stage-1 SFT (`v8-clean`) on `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.8xlarge`, `819.8s`); Stage-2 on-policy RLVR rollouts, Halo Offline GRPO DAPO, exact `r=48` LoRA composition, and all promoted v10 primary & 4-pillar GC evaluations on `1x NVIDIA H200 SXM` (`141 GB`). Committed base JSONs (`eval_base_3seed.json`, `gc_base.json`) carry no embedded host field, and none of the committed eval JSONs embeds `max_new_tokens` inside the JSON file itself (`evaluate.py` defaults to `--max-new-tokens 1024`, used for base and `v10_1024`, while `v10_1400` and pre-v10 `v8-clean` `eval_command` used `--max-new-tokens 1400`).
- **Best-use tracks:** `openrouter`, `firecrawl`, `nebius`, `white-circle`, `lovable`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-meta`

## Method Summary (Two-Stage Halo 1.3.0 SFT + Offline GRPO DAPO)

Post-trains `meta-models/Muse-Glimmer-30B` in two unmodified Halo 1.3.0 stages (on top of our Muse-Glimmer-30B model-support patch shared with our `opt-meta` branch):
1. **Stage-1 Full-Linear LoRA SFT (`v8-clean`, `r=32`, `alpha=64`, `lr=5e-5`, 3 epochs):** `scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42` targeting all 7 linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) over `471` strictly audited, prompt-disjoint rows (`124` original + `287` Bedrock = `411`-task executable compiler pool with `test_code`, plus `60` `gc_clean_replay` rows; `0` exact prompt or family-label overlap, `max 5-gram Jaccard = 0.0389`).
2. **Stage-2 On-Policy Sandbox RLVR + Halo Offline GRPO DAPO (`v10`, `r=16`, `beta=0.02`, `lr=2e-5`):** `competition/ft_meta/build_rlvr_rollouts.py --tasks-data competition/ft_meta/data/train.jsonl --limit 200 --num-generations 6` merges Stage-1 into `checkpoints/compilerforge-muse-glimmer-30b-sft-merged` and samples `1,200` on-policy rollouts (`200` strictly disjoint executable train tasks sampled from the `411`-task compiler pool in `train.jsonl` x `6` generations -> `345/1200` passing, `1,172/1200` syntactically valid -> **`81` nonzero-variance DAPO groups**, `0` eval/family overlap, summary in `competition/results/rlvr_v10_rollouts_stats.json`). Unmodified `scripts/training/grpo/offline.py competition/ft_meta/offline_grpo_muse_glimmer_30b_dapo.yaml --seed=42` optimizes the Stage-2 `r=16` adapter, which `competition/ft_meta/compose_lora_r48.py` losslessly composes algebraically with Stage-1 (`r=32`) into a single exact rank `32+16=48`, `alpha=96` PEFT adapter.

## Verified Held-Out 3-Seed Results (`65` Strictly Disjoint Compiler/IR Tasks)

| Metric | Base (`Muse-Glimmer-30B`) | Stage-1 `v8-clean` (`r=32`, SageMaker harness) | **Promoted Stage-2 `v10` (`r=48`, H200 SXM)** | Delta (`v10` vs Base) |
| :--- | ---: | ---: | ---: | ---: |
| **Primary `@1024` pass rate (`65 x 3`, matched seeds `42,1337,2026`)** | `7.69% +/- 0.00%` (`15/195`) | — | **`57.43% +/- 0.73%` mean (`112/195 = 57.44%` pooled)** | **`+49.74 pp` (`7.47x`, conditional on unembedded base token budget)** |
| Per-seed `@1024` pass rate (`42 / 1337 / 2026`) | `7.69% / 7.69% / 7.69%` | — | **`56.92% / 58.46% / 56.92%`** | — |
| Secondary `@1400` pass rate (`65 x 3`, seeds `42,43,44`) | `null` (no `@1400` base JSON committed) | `56.41% +/- 1.92%` (`110/195`, `100.0%` compile) | **`58.46% +/- 0.00%` (`114/195`; `38/65` x 3; `+2.05 pp` vs `v8-clean`, conditional on unembedded `v8-clean` token budget)** | `n/a (no @1400 base JSON committed)` |
| Valid Python syntax rate (`@1024` / `@1400`) | `13.85%` | `100.00%` | **`96.92%` (`@1024`) / `100.00%` (`@1400`)** | **`+83.07 pp` (`@1024`) / n/a (no `@1400` base JSON committed)** |
| **4-Pillar General Capability Macro Avg** | `25.12%` (`25.125%`) | `57.31%` (`57.3125%`) | **`58.88%` (`58.875%`, `+1.56 pp` vs `v8-clean`)** | **`+33.75 pp`** |

Complete per-family 3-seed means at `@1024` across all 6 eval families (`65` tasks x `3` = `195` runs; Base -> Promoted Stage-2 `v10`, summing `0+31+41+13+5+22 = 112/195`):
- `brzozowski_regex_derivative_matcher (n=1)`: `0.00%` -> `0.00%` (`0/3`)
- `chaitin_briggs_graph_coloring_register_allocator (n=15)`: `0.00%` -> **`68.89%`** (`31/45`)
- `escape_analysis_stack_vs_heap_allocation_pass (n=18)`: `16.67%` -> **`75.93%` pooled (`41/54`; `75.92%` rounded-seed mean)**
- `lr0_closure_goto_and_slr1_conflict_checker (n=8)`: `0.00%` -> **`54.17%`** (`13/24`)
- `ssa_phi_insertion_and_variable_renaming (n=7)`: `0.00%` -> **`23.81%`** (`5/21`; `42.86%` at `@1400`)
- `tail_call_elimination_to_loop_ir_transform (n=16)`: `12.50%` -> **`45.83%`** (`22/48`)

## 4-Pillar General Capability Retention (`gc_base.json` vs `gc_v10_tuned.json`)

| Pillar | Base | Stage-1 `v8-clean` | **Promoted Stage-2 `v10`** | Delta (`v10` vs Base) |
| :--- | ---: | ---: | ---: | ---: |
| GSM8K (`50` problems) | `68.00%` (`34/50`) | `98.00%` (`49/50`) | **`98.00%` (`49/50`)** | **`+30.00 pp`** |
| ARC-Challenge (`50` questions) | `20.00%` (`10/50`) | `0.00%` (`0/50`) | `0.00%` (`0/50`) | `-20.00 pp` |
| IFEval (`16` verifiable constraints) | `12.50%` (`2/16`) | `31.25%` (`5/16`) | **`37.50%` (`6/16`)** | **`+25.00 pp`** |
| Tool-Use (`12` strict JSON schemas) | `0.00%` (`0/12`) | `100.00%` (`12/12`) | **`100.00%` (`12/12`)** | **`+100.00 pp`** |
| **4-Pillar Macro Average** | **`25.12%` (`25.125%`)** | **`57.31%` (`57.3125%`)** | **`58.88%` (`58.875%`)** | **`+33.75 pp` (`+1.56 pp` vs `v8-clean`)** |

### Frontier Calibration on Nebius Token Factory (`260/260` Live Sandbox Runs, 0 API Errors)

| Model | Execution Pass Rate (65 Tasks) | Valid Syntax | Avg Latency | Total Tokens |
| :--- | ---: | ---: | ---: | ---: |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `47.69%` (`31/65`) | `96.92%` | `1.51s` | `62,724` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `56.92%` (`37/65`) | `93.85%` | `2.46s` | `56,792` |
| **Ours: `Muse-Glimmer-30B` Stage-2 `v10` (`r=48`, 3-seed `@1024`, H200 SXM)** | **`57.43%` (`112/195 = 57.44%` pooled)** | **`96.92%`** | — | — |
| **Ours: `Muse-Glimmer-30B` Stage-2 `v10` (`r=48`, 3-seed `@1400`, H200 SXM)** | **`58.46%` (`114/195`)** | **`100.00%`** | — | — |
| `zai-org/GLM-5.4` (Nebius) | `58.46%` (`38/65`) | `96.92%` | `13.85s` | `75,165` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `60.00%` (`39/65`) | `93.85%` | `2.61s` | `61,002` |

## Dataset Hygiene & Committed Artifacts

- **Verify released inputs:** `python competition/ft_meta/verify_data.py --hub` verifies `471` distinct SFT rows (`124` original + `287` Bedrock + `60` `gc_clean_replay`), `65` distinct held-out eval prompts, `0` shared family labels, `0` exact/normalized overlap, `max 5-gram Jaccard = 0.0389`, SHA-256 parity with HF dataset revision `b1ae217b`.
- **Committed artifacts (`8` files):** `eval_base_3seed.json`, `eval_v8_clean_3seed.json`, `gc_base.json`, `nebius_frontier_eval.json`, `rlvr_v10_rollouts_stats.json`, `eval_v10_3seed_1024.json`, `eval_v10_3seed_1400.json`, and `gc_v10_tuned.json`.

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary compiler/IR specifications (`16,000` chars).
- **OpenRouter** (`openrouter`): executed `236` synthesis calls generating the initial `124` train and `65` held-out tasks.
- **Nebius Token Factory** (`nebius`): executed `260/260` zero-error deterministic sandbox runs (`255,683` tokens) across 4 frontier models on all `65` held-out tasks.
- **White Circle** (`white-circle`): live 20-policy compliance & security audit (`24` sessions x `20` policies = `480` total verdicts: `0/360` OWASP/CWE security violations, `2/24` sessions flagged on non-security policy checks (`3` non-security flags, `0` security hits) in env `775125a4-e084-4615-96ef-90b6a389fcc4`).
- **Lovable** (`lovable`): interactive 14-track telemetry & audit workbench at https://halo-gain-keeper.lovable.app.

## Full 2-Stage Reproduction (Stage-1 SFT + Stage-2 DAPO + Exact `r=48` Composition)

```bash
# 1. Stage-1 full-linear LoRA SFT (r=32)
python scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42

# 2. Merge Stage-1 adapter and generate on-policy sandbox RLVR rollouts (200 disjoint tasks from 411-task compiler pool in train.jsonl x 6 -> 81 nonzero-variance groups)
python competition/ft_meta/build_rlvr_rollouts.py \
  --model meta-models/Muse-Glimmer-30B \
  --adapter checkpoints/compilerforge-muse-glimmer-30b-lora \
  --tasks-data competition/ft_meta/data/train.jsonl \
  --save-merged checkpoints/compilerforge-muse-glimmer-30b-sft-merged \
  --limit 200 --num-generations 6 \
  --out competition/ft_meta/data/rlvr_rollouts.jsonl

# 3. Stage-2 Halo Offline GRPO DAPO (beta=0.02, lr=2e-5, r=16 full-linear)
python scripts/training/grpo/offline.py competition/ft_meta/offline_grpo_muse_glimmer_30b_dapo.yaml --seed=42

# 4. Exact algebraic block-diagonal LoRA composition (r=32+16=48, alpha=96)
python competition/ft_meta/compose_lora_r48.py \
  --stage1 checkpoints/compilerforge-muse-glimmer-30b-lora \
  --stage2 checkpoints/compilerforge-muse-glimmer-30b-rlvr-lora \
  --out checkpoints/compilerforge-muse-glimmer-30b-v10-r48

# 5. Evaluate the newly composed local rank-48 adapter (@1024 matched seeds -> 57.43% +/- 0.73% mean, 112/195 = 57.44% pooled)
python competition/ft_meta/evaluate.py \
  --model meta-models/Muse-Glimmer-30B \
  --adapter checkpoints/compilerforge-muse-glimmer-30b-v10-r48 \
  --eval-data competition/ft_meta/data/eval.jsonl \
  --seeds 42,1337,2026 --batch-size 8 --max-new-tokens 1024 --out eval_tuned_local.json

# Secondary local extended-budget evaluation (@1400 tokens -> 58.46% +/- 0.00%, 100% syntax; matches GLM-5.4 58.46%)
python competition/ft_meta/evaluate.py \
  --model meta-models/Muse-Glimmer-30B \
  --adapter checkpoints/compilerforge-muse-glimmer-30b-v10-r48 \
  --eval-data competition/ft_meta/data/eval.jsonl \
  --seeds 42,43,44 --batch-size 8 --max-new-tokens 1400 --out eval_tuned_local_1400.json

# Separately verify the immutable published HuggingFace Hub snapshot directly (revision a86dba85666a031bda03e693f5b25393fe86b2fb, SHA-256 verified)
python competition/ft_meta/evaluate.py \
  --model meta-models/Muse-Glimmer-30B \
  --adapter mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora \
  --adapter-revision a86dba85666a031bda03e693f5b25393fe86b2fb \
  --verify-adapter-sha256 a9a4168d605b8e537f2f4644a6ee4e1dc00e1aa2261351388ab917431e207917 \
  --eval-data competition/ft_meta/data/eval.jsonl \
  --seeds 42,1337,2026 --batch-size 8 --max-new-tokens 1024 --out eval_tuned_hub.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07
