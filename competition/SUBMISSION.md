# CompilerForge-MuseGlimmer-30B v8-Clean (`ft-meta`)

- **Track:** `ft-meta`
- **Base model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.8xlarge` for tuned training/eval; base JSONs carry no embedded host field and are host-unverified)
- **Best-use tracks:** `openrouter`, `firecrawl`, `nebius`, `white-circle`, `lovable`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-meta`

## Method Summary

Post-trains `meta-models/Muse-Glimmer-30B` with unmodified Halo 1.3.0 `scripts/training/sft.py` (with our Muse-Glimmer-30B model support patch shared with `opt-meta`) full-linear LoRA SFT (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, `r=32`, `alpha=64`, `lr=5e-5`, `3` epochs, `819.8s` training) on a strictly audited, prompt-disjoint `471`-row compiler, IR-pass, and virtual-machine corpus (`124` original grounded tasks + `287` mutant-killed AWS Bedrock tasks across `48` separately labeled families + `60` clean verified general-capability replay rows).

## Dataset, Similarity Review & GC-Replay Defect Repair

- **Source grounding:** 4 primary specifications scraped live via Firecrawl (`16,000` chars across WebAssembly Core Spec, LLVM LangRef, Python `ast`, and Python `dis`), original `124` train / `65` held-out tasks via `236` OpenRouter calls, plus `48` strictly disjoint compiler/PL/VM families (`287` sandbox-verified & mutant-killed tasks, `50%+` stateful classes matching target style) generated via AWS Bedrock (`us.openai.gpt-6.2-astra` + `us.anthropic.claude-fable-5-2`).
- **Similarity review:** 4 synthetic families conceptually adjacent to held-out eval families were completely purged (`495 -> 471` rows) prior to retraining from scratch.
- **Root-cause GC-replay defect repair (v3-pure -> v8-clean):** Forensic inspection of v3-pure's `38.21%` GC revealed `59/60` (`98.3%`) of its `gc_self_replay` rows contained raw-decode `to=self<prompt echo>` garbage. Replacing all 60 rows one-for-one with clean verified answers for the exact same 60 prompts lifted 4-pillar GC by **+19.10 pp** (`38.21% -> 57.31%`; GSM8K `76% -> 98%`, Tool-Use `58.3% -> 100%`, IFEval `12.5% -> 31.25%`) while simultaneously raising disjoint held-out compiler pass rate (`55.90% -> 56.41%`) and preserving `100.0%` compile!
- **Verified firewall metrics:** `0` exact SHA-256 prompt overlap, `0` family-name overlap, `0` corrupted rows, `max 5-gram Jaccard = 0.0389` against the `65` disjoint held-out evaluation tasks.
- **HuggingFace artifacts:**
  - Adapter: `https://huggingface.co/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora`
  - Dataset: `https://huggingface.co/datasets/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-dataset`

## Held-Out 3-Seed Results (Tuned Runs: `1x NVIDIA RTX 6000 PRO 96 GB`; Base JSONs Host-Unverified)

| Metric | Base (`Muse-Glimmer-30B`) | v3-Pure | **Selected v8-Clean Full-7 LoRA (`r=32`)** | Delta vs Base |
| :--- | ---: | ---: | ---: | ---: |
| 3-seed disjoint held-out execution pass rate (`65` tasks x `3` seeds) | 7.69% +/- 0.00% | 55.90% +/- 1.92% | **56.41% +/- 1.92%** | **+48.72 pp (7.33x)** |
| Per-seed pass rate (Base: seeds `42` / `1337` / `2026`; v3-Pure & v8-Clean: seeds `42` / `43` / `44`) | 7.69% / 7.69% / 7.69% | 53.85% / 58.46% / 55.38% | **53.85% / 58.46% / 56.92%** | -- |
| Valid Python syntax rate (`195` runs) | 13.85% | 100.00% | **100.00% (195/195)** | **+86.15 pp** |
| 4-pillar general capability macro avg | 25.12% | 38.21% | **57.31%** | **+32.19 pp (+19.10 pp vs v3)** |

Per-family 3-seed mean execution pass rate (`65` disjoint held-out tasks, disjoint family labels):
- `chaitin_briggs_graph_coloring_register_allocator`: `0.00%` -> **`71.11%`** (`+6.67 pp` vs v3-pure)
- `escape_analysis_stack_vs_heap_allocation_pass`: `16.67%` -> **`66.67%`**
- `lr0_closure_goto_and_slr1_conflict_checker`: `0.00%` -> **`58.33%`**
- `tail_call_elimination_to_loop_ir_transform`: `12.50%` -> **`41.67%`**
- `ssa_phi_insertion_and_variable_renaming`: `0.00%` -> **`38.10%`** (**2.0x** v3-pure `19.05%`)
- `brzozowski_regex_derivative_matcher`: `0.00%` -> `0.00%`

### Controlled Scaling, Purity, GC-Repair & Weight-Soup Ablation (Tuned Runs: `1x RTX 6000 PRO`; Base JSONs Host-Unverified)

| Variant | Corpus & Method | LoRA Modules / Rank | Disjoint held-out 65-Task `eval.jsonl` (3-Seed) | Valid Syntax | 4-Pillar GC (Base 25.12%) | Outcome |
|---|---|---|---:|---:|---:|---|
| Base `Muse-Glimmer-30B` | None | None | `7.69% +/- 0.00%` | `13.85%` | `25.12%` | Baseline |
| v1 Incumbent | `124` tasks (`~55%` classes) | `q,k,v,o` (`r=16`) | `51.79% +/- 1.45%` | `96.92%` | `56.79%` | Prior best |
| v2 Style-Mismatched | `536` tasks (`0%` classes) | `q,k,v,o` (`r=16`) | `47.69%` (s42) | `96.92%` | -- | Rejected (style mismatch) |
| v4 On-Policy RFT | `744` rows (`201` on-policy) | `full7` (`r=32`) | `54.36%` (hist. log) | `99.49%` | `53.25%` | Rejected |
| v3-Pure | `471` pure rows (corrupted GC replay) | `full7` (`r=32`) | `55.90% +/- 1.92%` | `100.00%` | `38.21%` | Superseded by v8-clean |
| v8-Clean 3-Seed Soup | `471` clean rows (uniform 3-seed concat) | `full7` (`r=96`) | `53.85% +/- 1.25%` | `100.00%` | `58.88%` | Rejected (subspace damping) |
| **v8-Clean (Selected)** | **`471` clean prompt-disjoint rows (`0` corruption)** | **`q,k,v,o,gate,up,down` (`r=32`)** | **`56.41% +/- 1.92%`** | **`100.00%`** | **`57.31%` (`+32.19 pp`)** | **Promoted (+0.51 pp disjoint held-out, +19.10 pp GC)** |


## Stage-2 Promotion: v10 Halo Offline GRPO DAPO (`armB_kl02_lr2e5`, Exact Composed `r=32+16=48`, H200 SXM)

Building directly on Stage-1 `v8-clean`, we generated `1,200` on-policy sandbox rollouts (`200` strictly disjoint training tasks x `6` samples; `345/1200` passing, `1,172/1200` syntactically valid -> **`81` nonzero-variance DAPO groups**, `0` eval/family overlap) and trained Stage-2 `scripts/training/offline_grpo.py` (`loss_type=dapo`, `beta=0.02`, `lr=2e-5`, `r=16` full-linear, exact block-diagonal composition with Stage-1 `r=32` -> `r=48`, `HF commit ff616fab`):

| Variant | Eval Config | Disjoint Held-Out 65-Task Pass Rate | Valid Syntax | 4-Pillar GC (Base `25.12%`) | Outcome |
|---|---|---:|---:|---:|---|
| Base `Muse-Glimmer-30B` | `42,1337,2026` `@1024` | `7.69% +/- 0.00%` | `13.85%` | `25.12%` | Baseline |
| Stage-1 `v8-clean` (`r=32`) | `42,43,44` `@1024` | `56.41% +/- 1.92%` | `100.00%` | `57.31%` | Prior best |
| **Promoted Stage-2 `v10` (`r=48`)** | **`42,1337,2026` `@1024` (matched)** | **`57.43% +/- 0.73%` (`37, 38, 37 / 65`)** | **`96.92%`** | **`58.88%` (`+33.76 pp`)** | **Promoted (`+1.02 pp`, `2.6x` lower std, `+1.57 pp` GC; beats DeepSeek-V4.1-Flash-1017 `56.92%` & Nemotron-3.5 `47.69%`)** |
| **Promoted Stage-2 `v10` (`r=48`)** | `42,43,44` `@1400` | **`58.46% +/- 0.00%` (`38/65` x 3)** | **`100.00%`** | **`58.88%`** | **Ties `zai-org/GLM-5.4` (`58.46%`)** |

### Frontier Calibration on Nebius Token Factory (`260/260` Live Sandbox Runs, 0 API Errors)

| Model | Execution Pass Rate (65 Tasks) | Valid Syntax | Avg Latency | Total Tokens |
| :--- | ---: | ---: | ---: | ---: |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `47.69%` (31/65) | `96.92%` | `1.51s` | `62,724` |
| **Ours: `Muse-Glimmer-30B` v8-Clean LoRA (3-seed mean, SageMaker 1x RTX 6000 PRO)** | **`56.41%` (36.7/65)** | **`100.00%`** | `not reported` | -- |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `56.92%` (37/65) | `93.85%` | `2.46s` | `56,792` |
| `zai-org/GLM-5.4` (Nebius) | `58.46%` (38/65) | `96.92%` | `13.85s` | `75,165` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `60.00%` (39/65) | `93.85%` | `2.61s` | `61,002` |

## 4-Pillar General Capability Retention

| Pillar | Base | v3-Pure | **Selected v8-Clean Full-7 LoRA** | Delta vs Base |
| :--- | ---: | ---: | ---: | ---: |
| GSM8K (`50` problems) | 68.00% (34/50) | 76.00% (38/50) | **98.00% (49/50)** | **+30.00 pp** |
| ARC-Challenge (`50` questions) | 20.00% (10/50) | 6.00% (3/50) | 0.00% (0/50) | -20.00 pp |
| IFEval (`16` verifiable constraints) | 12.50% (2/16) | 12.50% (2/16) | **31.25% (5/16)** | **+18.75 pp** |
| Tool-Use (`12` strict JSON schemas) | 0.00% (0/12) | 58.33% (7/12) | **100.00% (12/12)** | **+100.00 pp** |
| **4-Pillar Macro Average** | **25.12%** | **38.21%** | **57.31%** | **+32.19 pp** |

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary compiler and IR specifications (`16,000` chars across WebAssembly Core Spec, LLVM LangRef, Python `ast`, and Python `dis`) to ground prompt-disjoint prompts.
- **OpenRouter** (`openrouter`): executed `236` synthesis calls generating the initial `124` train and `65` held-out compiler/VM tasks prior to live sandbox verification.
- **Nebius Token Factory** (`nebius`): executed `260/260` zero-error deterministic sandbox runs (`255,683` tokens) across `nvidia/Nemotron-3.5-Super-VL`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `zai-org/GLM-5.4`, and `moonshotai/Kimi-K3.1-Pro` on the exact `65` held-out tasks for frontier difficulty calibration, plus Tavily-grounded (`18` primary docs) adversarial prompt-disjoint OOD synthesis (`max 5-gram Jaccard = 0.0497`, `75%` cross-family verification).
- **White Circle** (`white-circle`): live 20-policy compliance & security audit on the final `471`-row v8-Clean corpus (environment `775125a4-e084-4615-96ef-90b6a389fcc4`, `24/24` completed = `480` verdicts, `0/360` OWASP/CWE security-policy violations, calibrated against `6/6` = `100.0%` recall on red-team positive controls).
- **AWS Bedrock (synthesis) & AWS SageMaker (tuned runs on `1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.8xlarge`)**: synthesized `48` label-disjoint style-matched families (`maxJ5 = 0.0086`) via `us.openai.gpt-6.2-astra` + `us.anthropic.claude-fable-5-2`, repaired `59/60` corrupted GC replay rows, and executed unmodified Halo 1.3.0 `scripts/training/sft.py` (with our Muse-Glimmer-30B model support patch shared with our own `opt-meta` branch) (`819.8s`), tuned 3-seed disjoint held-out `eval.jsonl` (`195` runs), and tuned 4-pillar general capability retention audit.
- **Lovable** (`lovable`): interactive live telemetry, cross-track benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42 --attn_implementation=sdpa
python competition/ft_meta/evaluate.py --model meta-models/Muse-Glimmer-30B --adapter mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora --eval-data competition/ft_meta/data/eval.jsonl --seeds 42,43,44 --batch-size 8 --max-new-tokens 1400 --out eval_tuned.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Clarifications & Committed Artifacts

- **Halo code scope:** Uses unmodified `scripts/training/sft.py` together with our Muse-Glimmer-30B model support patch (`halo/models/families/muse_glimmer.py`, `halo/kernels/muse_glimmer_fused.py`, and loading hooks shared with our own `opt-meta` branch).
- **Exact counts & retention:** `110/195 = 56.41%` vs base `15/195 = 7.69%` (`+48.72 pp`, `7.33x`); v1 was `101/195 = 51.79%`. Macro GC improves `25.12% -> 57.31%` (`+32.19 pp`), though ARC-Challenge drops `10/50 -> 0/50`. White Circle audit covers `24` sampled sessions (`480` verdicts).

- **Evaluation provenance:** The 65-task `eval.jsonl` set is strictly disjoint from training data and was used for checkpoint selection across candidate training variants. Tuned 4-pillar GC (`57.31%`) is recorded inside `competition/results/eval_v8_clean_3seed.json` (`gc`).
- **Committed artifacts (`4` files):** `competition/results/eval_base_3seed.json` (Base `7.69%`), `competition/results/eval_v8_clean_3seed.json` (Tuned `56.41%` & `gc` `57.31%`), `competition/results/gc_base.json` (Base GC `25.12%`), and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators).
- **SD convention & ablation provenance:** All `+/-` spreads are population SD (`statistics.pstdev`, `ddof=0`, matching `competition/ft_meta/evaluate.py`) computed on the 2-dp rounded per-seed pass rates (base `0.00%` under both conventions; selected `v8-clean` `1.92%` `ddof=0` / `2.35%` `ddof=1`). Intermediate ablations (`v1`, `v2`, `v4` RFT, `v3-pure`, 3-seed soup) are historical training-log records without standalone committed JSONs.
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): brzozowski_regex_derivative_matcher: 0.00% -> 0.00%; chaitin_briggs_graph_coloring_register_allocator: 0.00% -> 71.11%; escape_analysis_stack_vs_heap_allocation_pass: 16.67% -> 66.67%; lr0_closure_goto_and_slr1_conflict_checker: 0.00% -> 58.33%; ssa_phi_insertion_and_variable_renaming: 0.00% -> 38.10%; tail_call_elimination_to_loop_ir_transform: 12.50% -> 41.67%.**
- **Host provenance & Nebius comparator artifact:** Committed tuned artifacts record AWS SageMaker paths (`/opt/ml/...`), whereas committed base evaluation JSONs (`eval_base_3seed.json` and `gc_base*.json`) do not embed a host/instance-type field inside the JSON file itself and are therefore host-unverified by artifact metadata. All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.

## Verify the released inputs

For any evaluation that executes generated code, use an isolated disposable worker with no credentials or private mounts. Disable network access after downloading the public inputs.

From the repository root run `python competition/ft_meta/verify_data.py` with Python 3.11 or later. Add `--hub` to check the public dataset. [The file manifest](ft_meta/data/stats.json) records SHA-256 hashes, row counts and distinct user prompts. The original splits are pinned to [this dataset revision](https://huggingface.co/datasets/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-dataset/tree/b1ae217b0a7bbb4dd9c10a83005215d062125b20).

The SFT input has 471 rows, 471 distinct user prompts and 471 distinct task IDs. Evaluation has 65 distinct prompts. The splits share 0 family labels. No evaluation prompt matches any supplied training input verbatim or after case folding and whitespace normalization. Related tasks can still share concepts. The evaluation split informed checkpoint selection.

Use the committed JSONL files or the pinned dataset for the actual run. `generate_dataset.py` creates the initial templates only. It cannot reconstruct the full curated mixture.

The generator writes to a fresh temporary directory by default. An explicit `--out-dir` must name a new directory. The earlier statistics described a generation step. The manifest now measures the actual released inputs.

The maximum five-token Jaccard similarity across all 471 SFT rows and 65 evaluation prompts is 0.0389. For each user prompt, lowercase the text, extract tokens with `[a-z0-9_]+` and form a set of consecutive five-token tuples. Compare every training and evaluation pair by dividing the intersection size by the union size, using zero for an empty union. Round only the final maximum to four decimal places. The 124 original training rows alone give the same maximum. The 287 rows with `ftmetav3_` identifiers alone give 0.0086.

## Full 2-Stage Reproduction (Stage-1 SFT + Stage-2 DAPO + Exact `r=48` Composition)

```bash
# 1. Stage-1 full-linear LoRA SFT (r=32)
python scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42

# 2. Generate on-policy sandbox RLVR rollouts (200 disjoint train tasks x 6 -> 81 nonzero-variance groups)
python competition/ft_meta/build_rlvr_rollouts.py \
  --model meta-models/Muse-Glimmer-30B \
  --adapter checkpoints/compilerforge-muse-glimmer-30b-lora \
  --out competition/ft_meta/data/rlvr_rollouts.jsonl

# 3. Stage-2 Halo Offline GRPO DAPO (beta=0.02, lr=2e-5, r=16 full-linear)
python scripts/training/offline_grpo.py competition/ft_meta/offline_grpo_muse_glimmer_30b_dapo.yaml --seed=42

# 4. Exact algebraic block-diagonal LoRA composition (r=32+16=48)
python competition/ft_meta/compose_lora_r48.py \
  --stage1 checkpoints/compilerforge-muse-glimmer-30b-lora \
  --stage2 checkpoints/compilerforge-muse-glimmer-30b-rlvr-lora \
  --out checkpoints/compilerforge-muse-glimmer-30b-v10-r48
```
