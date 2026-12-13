# CompilerForge-MuseGlimmer-30B v10 (`ft-meta`)

- **Track:** `ft-meta`
- **Base model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Promoted HF adapter (`r=48`):** `https://huggingface.co/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora` (commit `dba6b72124cc862df01a2150364d29e3e988eb36`)
- **Public HF dataset:** `https://huggingface.co/datasets/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-dataset` (revision `b1ae217b0a7bbb4dd9c10a83005215d062125b20`)
- **Hardware:** Stage-1 SFT (`v8-clean`) on `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.8xlarge`, `819.8s`); Stage-2 on-policy RLVR rollouts, Halo Offline GRPO DAPO, exact `r=48` LoRA composition, and all promoted v10 primary & 4-pillar GC evaluations on `1x NVIDIA H200 SXM` (`141 GB`); committed base JSONs (`eval_base_3seed.json`, `gc_base.json`) carry no embedded host field and are host-unverified by artifact metadata.
- **Best-use tracks:** `openrouter`, `firecrawl`, `nebius`, `white-circle`, `lovable`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-meta`

## Method Summary (Two-Stage Halo 1.3.0 SFT + Offline GRPO DAPO)

Post-trains `meta-models/Muse-Glimmer-30B` in two unmodified Halo 1.3.0 stages (on top of our Muse-Glimmer-30B model-support patch shared with our `opt-meta` branch):
1. **Stage-1 Full-Linear LoRA SFT (`v8-clean`, `r=32`, `alpha=64`, `lr=5e-5`, 3 epochs):** `scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42` targeting all 7 linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) over `471` strictly audited, prompt-disjoint compiler/IR/VM + clean verified general-capability replay rows (`0` exact prompt or family-label overlap, `max 5-gram Jaccard = 0.0389`).
2. **Stage-2 On-Policy Sandbox RLVR + Halo Offline GRPO DAPO (`v10`, `r=16`, `beta=0.02`, `lr=2e-5`):** `competition/ft_meta/build_rlvr_rollouts.py` merges Stage-1 into `checkpoints/compilerforge-muse-glimmer-30b-sft-merged` and samples `1,200` on-policy rollouts (`200` strictly disjoint train tasks x `6` generations -> `345/1200` passing, `1,172/1200` syntactically valid -> **`81` nonzero-variance DAPO groups**, `0` eval/family overlap, summary in `competition/results/rlvr_v10_rollouts_stats.json`). Unmodified `scripts/training/grpo/offline.py competition/ft_meta/offline_grpo_muse_glimmer_30b_dapo.yaml --seed=42` optimizes the Stage-2 `r=16` adapter, which `competition/ft_meta/compose_lora_r48.py` losslessly composes algebraically with Stage-1 (`r=32`) into a single exact rank `32+16=48` PEFT adapter (`HF commit dba6b721 (`adapter_model.safetensors` sha256 `a9a4168d605b`)`).

## Verified Held-Out 3-Seed Results (`65` Strictly Disjoint Compiler/IR Tasks)

| Metric | Base (`Muse-Glimmer-30B`) | Stage-1 `v8-clean` (`r=32`) | **Promoted Stage-2 `v10` (`r=48`)** | Delta (`v10` vs Base) |
| :--- | ---: | ---: | ---: | ---: |
| **Primary `@1024` pass rate (`65 x 3`)** | `7.69% +/- 0.00%` (`15/195`, seeds `42,1337,2026`) | `56.41% +/- 1.92%` (`110/195`, seeds `42,43,44`) | **`57.43% +/- 0.73%` mean (`112/195 = 57.44%` pooled, matched seeds `42,1337,2026`)** | **`+49.74 pp` (`7.47x`)** |
| Per-seed `@1024` pass rate | `7.69% / 7.69% / 7.69%` | `53.85% / 58.46% / 56.92%` | **`56.92% / 58.46% / 56.92%`** (`+1.02 pp` & `2.6x` lower std vs `v8-clean`) | — |
| Secondary `@1400` pass rate (`65 x 3`, seeds `42,43,44`) | — | — | **`58.46% +/- 0.00%` (`114/195`; `38/65` x 3)** | **Ties `GLM-5.4` (`58.46%`)** |
| Valid Python syntax rate (`@1024` / `@1400`) | `13.85%` | `100.00%` | **`96.92%` (`@1024`) / `100.00%` (`@1400`)** | **`+83.07 pp` / `+86.15 pp`** |
| **4-Pillar General Capability Macro Avg** | `25.12%` | `57.31%` | **`58.88%`** (`+1.56 pp` vs `v8-clean`) | **`+33.75 pp`** |

Keyed per-family 3-seed means at `@1024` (matched seeds `42, 1337, 2026`; Base -> Promoted Stage-2 `v10`, from `eval_base_3seed.json` and `eval_v10_3seed_1024.json`):
- `escape_analysis_stack_vs_heap_allocation_pass`: `16.67%` -> **`75.93%` (`41/54` pooled; `75.92%` mean of rounded per-seed rates)**
- `chaitin_briggs_graph_coloring_register_allocator`: `0.00%` -> **`68.89%`**
- `lr0_closure_goto_and_slr1_conflict_checker`: `0.00%` -> **`54.17%`**
- `tail_call_elimination_to_loop_ir_transform`: `12.50%` -> **`45.83%`**
- `ssa_phi_insertion_and_variable_renaming`: `0.00%` -> **`23.81%`** (`42.86%` at `@1400`)
- `brzozowski_regex_derivative_matcher`: `0.00%` -> `0.00%`

## 4-Pillar General Capability Retention (`gc_base.json` vs `gc_v10_tuned.json`)

| Pillar | Base | Stage-1 `v8-clean` | **Promoted Stage-2 `v10`** | Delta (`v10` vs Base) |
| :--- | ---: | ---: | ---: | ---: |
| GSM8K (`50` problems) | `68.00%` (`34/50`) | `98.00%` (`49/50`) | **`98.00%` (`49/50`)** | **`+30.00 pp`** |
| ARC-Challenge (`50` questions) | `20.00%` (`10/50`) | `0.00%` (`0/50`) | `0.00%` (`0/50`) | `-20.00 pp` |
| IFEval (`16` verifiable constraints) | `12.50%` (`2/16`) | `31.25%` (`5/16`) | **`37.50%` (`6/16`)** | **`+25.00 pp`** |
| Tool-Use (`12` strict JSON schemas) | `0.00%` (`0/12`) | `100.00%` (`12/12`) | **`100.00%` (`12/12`)** | **`+100.00 pp`** |
| **4-Pillar Macro Average** | **`25.12%`** | **`57.31%`** | **`58.88%`** | **`+33.75 pp` (`+1.56 pp` vs `v8-clean`)** |

## Controlled Scaling, Purity, GC-Repair & Stage-2 RLVR Ablation

| Variant | Corpus & Method | LoRA Modules / Rank | Disjoint 65-Task Eval (3-Seed) | Valid Syntax | 4-Pillar GC (Base `25.12%`) | Outcome |
|---|---|---|---:|---:|---:|---|
| Base `Muse-Glimmer-30B` | None | None | `7.69% +/- 0.00%` | `13.85%` | `25.12%` | Baseline |
| v1 Incumbent (hist. log) | `124` tasks (`~55%` classes) | `q,k,v,o` (`r=16`) | `51.79% +/- 1.45%` | `96.92%` | `56.79%` | Prior baseline |
| v2 Style-Mismatched (hist. log) | `536` tasks (`0%` classes) | `q,k,v,o` (`r=16`) | `47.69%` (s42) | `96.92%` | — | Rejected (style mismatch) |
| v4 On-Policy RFT (hist. log) | `744` rows (`201` on-policy) | `full7` (`r=32`) | `54.36%` | `99.49%` | `53.25%` | Rejected |
| v3-Pure (hist. log) | `471` pure rows (corrupted GC replay) | `full7` (`r=32`) | `55.90% +/- 1.92%` | `100.00%` | `38.21%` | Superseded by `v8-clean` |
| v8-Clean 3-Seed Soup (hist. log) | `471` clean rows (3-seed concat) | `full7` (`r=96`) | `53.85% +/- 1.25%` | `100.00%` | `58.88%` | Rejected (subspace damping) |
| Stage-1 `v8-clean` (committed) | `471` clean prompt-disjoint rows | `full7` (`r=32`) | `56.41% +/- 1.92%` | `100.00%` | `57.31%` | Stage-1 base for Stage-2 |
| **Stage-2 `v10` DAPO (Promoted)** | **Stage-1 + `81` nonzero-var RLVR DAPO groups (`beta=0.02, lr=2e-5`)** | **`full7` exact composed `r=32+16=48`** | **`57.43% +/- 0.73%` (`@1024`) / `58.46% +/- 0.00%` (`@1400`)** | **`96.92%` / `100.00%`** | **`58.88%` (`+33.75 pp`)** | **Promoted (`+1.02 pp`, `2.6x` lower std, `+1.56 pp` GC)** |

### Frontier Calibration on Nebius Token Factory (`260/260` Live Sandbox Runs, 0 API Errors)

| Model | Execution Pass Rate (65 Tasks) | Valid Syntax | Avg Latency | Total Tokens |
| :--- | ---: | ---: | ---: | ---: |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `47.69%` (`31/65`) | `96.92%` | `1.51s` | `62,724` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `56.92%` (`37/65`) | `93.85%` | `2.46s` | `56,792` |
| **Ours: `Muse-Glimmer-30B` Stage-2 `v10` (`r=48`, 3-seed `@1024`, H200 SXM)** | **`57.43%` (`112/195`)** | **`96.92%`** | — | — |
| **Ours: `Muse-Glimmer-30B` Stage-2 `v10` (`r=48`, 3-seed `@1400`, H200 SXM)** | **`58.46%` (`114/195`)** | **`100.00%`** | — | — |
| `zai-org/GLM-5.4` (Nebius) | `58.46%` (`38/65`) | `96.92%` | `13.85s` | `75,165` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `60.00%` (`39/65`) | `93.85%` | `2.61s` | `61,002` |

## Dataset Hygiene & GC-Replay Defect Repair

- **Source grounding:** 4 primary specifications scraped live via Firecrawl (`16,000` chars across WebAssembly Core Spec, LLVM LangRef, Python `ast`, and Python `dis`), original `124` train / `65` held-out tasks via `236` OpenRouter calls, plus `48` strictly disjoint compiler/PL/VM families (`287` sandbox-verified & mutant-killed tasks, `50%+` stateful classes) generated via AWS Bedrock (`us.openai.gpt-6.2-astra` + `us.anthropic.claude-fable-5-2`).
- **Root-cause GC-replay repair:** Forensic inspection of `v3-pure` GC (`38.21%`) revealed `59/60` (`98.3%`) of its `gc_self_replay` rows contained raw-decode `to=self<prompt echo>` garbage. Replacing all 60 rows one-for-one with clean verified answers lifted 4-pillar GC by `+19.10 pp` (`38.21% -> 57.31%`), and Stage-2 DAPO lifted it further to **`58.88%`**.
- **Verify released inputs:** Run `python competition/ft_meta/verify_data.py --hub` (Python 3.11+). Verified `471` distinct SFT rows, `65` distinct held-out eval prompts, `0` shared family labels, `0` exact or normalized overlap, `max 5-gram Jaccard = 0.0389`, bit-for-bit SHA-256 parity with [dataset revision `b1ae217b`](https://huggingface.co/datasets/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-dataset/tree/b1ae217b0a7bbb4dd9c10a83005215d062125b20).
- **Committed artifacts (`8` files):** `eval_base_3seed.json`, `eval_v8_clean_3seed.json`, `gc_base.json`, `nebius_frontier_eval.json`, `rlvr_v10_rollouts_stats.json`, `eval_v10_3seed_1024.json`, `eval_v10_3seed_1400.json`, and `gc_v10_tuned.json`.
- **SD convention:** All `+/-` spreads are population SD (`statistics.pstdev`, `ddof=0`, matching `evaluate.py`): `v10 @1024` `0.73%` (`ddof=0`) / `0.89%` (`ddof=1`); `v10 @1400` `0.00%`.

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary compiler and IR specifications (`16,000` chars).
- **OpenRouter** (`openrouter`): executed `236` synthesis calls generating the initial `124` train and `65` held-out tasks.
- **Nebius Token Factory** (`nebius`): executed `260/260` zero-error deterministic sandbox runs (`255,683` tokens) across 4 frontier models on the exact `65` held-out tasks.
- **White Circle** (`white-circle`): live 20-policy compliance & security audit (`24/24` completed = `480` verdicts, `0/360` security violations, `6/6` red-team recall in env `775125a4-e084-4615-96ef-90b6a389fcc4`).
- **Lovable** (`lovable`): interactive 14-track telemetry & audit workbench at https://halo-gain-keeper.lovable.app.

## Full 2-Stage Reproduction (Stage-1 SFT + Stage-2 DAPO + Exact `r=48` Composition)

```bash
# 1. Stage-1 full-linear LoRA SFT (r=32)
python scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42

# 2. Merge Stage-1 adapter for Stage-2 and generate on-policy sandbox RLVR rollouts (200 disjoint tasks x 6 -> 81 nonzero-variance groups)
python competition/ft_meta/build_rlvr_rollouts.py   --model meta-models/Muse-Glimmer-30B   --adapter checkpoints/compilerforge-muse-glimmer-30b-lora --tasks-data competition/ft_meta/data/train.jsonl --save-merged checkpoints/compilerforge-muse-glimmer-30b-sft-merged   --limit 200 --num-generations 6   --out competition/ft_meta/data/rlvr_rollouts.jsonl

# 3. Stage-2 Halo Offline GRPO DAPO (beta=0.02, lr=2e-5, r=16 full-linear)
python scripts/training/grpo/offline.py competition/ft_meta/offline_grpo_muse_glimmer_30b_dapo.yaml --seed=42

# 4. Exact algebraic block-diagonal LoRA composition (r=32+16=48)
python competition/ft_meta/compose_lora_r48.py   --stage1 checkpoints/compilerforge-muse-glimmer-30b-lora   --stage2 checkpoints/compilerforge-muse-glimmer-30b-rlvr-lora   --out checkpoints/compilerforge-muse-glimmer-30b-v10-r48

# 5. Primary matched-seed evaluation (@1024 tokens -> 57.43% +/- 0.73%)
python competition/ft_meta/evaluate.py   --model meta-models/Muse-Glimmer-30B   --adapter mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora   --eval-data competition/ft_meta/data/eval.jsonl   --seeds 42,1337,2026 --batch-size 8 --max-new-tokens 1024 --out eval_tuned.json

# Secondary extended-budget evaluation (@1400 tokens -> 58.46% +/- 0.00%, 100% syntax)
python competition/ft_meta/evaluate.py   --model meta-models/Muse-Glimmer-30B   --adapter mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora   --eval-data competition/ft_meta/data/eval.jsonl   --seeds 42,43,44 --batch-size 8 --max-new-tokens 1400 --out eval_tuned_1400.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07
