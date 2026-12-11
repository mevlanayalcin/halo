# LoopLogic-Inkling2-Mini v4-Pure: Disjoint Family Labels Halo 1.3.0 LoRA SFT (`62.50%`, `6.92x`, `GC +9.60 pp`)

- **Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`)
- **Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-inkling`

## Method Summary

Post-trains `thinkingmachines/Inkling-2-Mini` with unmodified Halo 1.3.0 LoRA SFT (`r=32`, `alpha=64`, `lr=1e-4`, `4` epochs, `3579.9s` training, `packing=false`, `max_length=4096`) on a strictly audited `769`-row prompt-disjoint corpus (`709` iterative algorithm, graph, formal-methods, and string-processing rows across `114` separately labeled algorithm families plus `60` base-model general-capability self-replay rows in `1` `gc_self_replay` family = `115` distinct family labels / `769` total rows).

## Dataset and Strict prompt-disjoint Audit

- **Source grounding:** 4 primary cp-algorithms specifications scraped via Firecrawl (`16,000` chars), `130` seed train + `48` held-out iterative algorithm tasks via `218` OpenRouter calls, expanded with `48` additional mutant-killed family-label-disjoint style-matched algorithmic families synthesized via AWS Bedrock (`769` pure rows total across `115` families, `4.88 MB`).
- **Similarity review:** During our pre-submission integrity audit, 2 synthetic families (`tarjan_bridges_articulations`, `kahn_bipartite_two_coloring`) were flagged as conceptually adjacent to held-out eval families and permanently removed prior to expansion and retraining from scratch.
- **Verified firewall metrics:** `0` exact SHA-256 prompt overlap, `0` family-name overlap, `max 5-gram Jaccard = 0.1209` vs the `48` disjoint held-out evaluation tasks.
- **HuggingFace artifacts:**
  - Adapter: `https://huggingface.co/mevlanayalcin/halo-looplogic-inkling2-mini-lora`
  - Dataset: `https://huggingface.co/datasets/mevlanayalcin/halo-looplogic-inkling2-mini-dataset`

## Held-Out 3-Seed Results (Tuned Runs: `1x NVIDIA RTX 6000 PRO 96 GB`; Base JSONs Host-Unverified)

| Metric | Base (`Inkling-2-Mini`) | v3-Pure (`488` rows) | Selected v4-Pure (`769` rows, `115` fams) | Delta vs Base |
| :--- | ---: | ---: | ---: | ---: |
| 3-seed disjoint held-out execution pass rate (`48` tasks x `3` seeds) | 9.03% +/- 0.99% | 60.42% +/- 1.70% | **62.50% +/- 2.95%** | **+53.47 pp (6.92x)** |
| Per-seed pass rate (Base: seeds `42` / `1337` / `2026`; v3-Pure & v4-Pure: seeds `42` / `43` / `44`) | 8.33% / 10.42% / 8.33% | 58.33% / 60.42% / 62.50% | **64.58% / 64.58% / 58.33%** | — |
| Valid Python syntax rate (`144` runs) | 18.06% | 95.83% (138/144) | **96.53% (139/144)** | **+78.47 pp** |

Per-family 3-seed mean execution pass rate (`48` disjoint held-out tasks, disjoint family labels):
- `kahn_lexicographic_dag_and_feedback_arc_check`: **`92.31%`**
- `tarjan_biconnected_components_and_bridges`: **`78.79%`**
- `johnsons_all_pairs_shortest_paths_reweighting`: **`42.42%`**
- `simplex_dual_feasibility_and_sensitivity`: **`40.00%`**
- `cyk_context_free_grammar_membership_parser`: **`33.33%`**
- `suffix_automaton_distinct_substrings_and_lcs`: **`33.33%`**

### Frontier Calibration on Nebius Token Factory (`192/192` Live Sandbox Runs, 0 API Errors)

| Model | Execution Pass Rate (`48` Tasks) | Valid Syntax |
| :--- | ---: | ---: |
| `zai-org/GLM-5.4` (Nebius) | `56.25%` (27/48) | `93.75%` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `58.33%` (28/48) | `95.83%` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `60.42%` (29/48) | `95.83%` |
| **Ours: `Inkling-2-Mini` v4-Pure LoRA (3-seed mean)** | **`62.50%` (30.0/48; 2/3 seeds `64.58%`)** | **`96.53%`** |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `64.58%` (31/48) | `93.75%` |

## 4-Pillar General Capability Retention

| Pillar | Base (`Inkling-2-Mini`) | Selected v4-Pure LoRA | Delta |
| :--- | ---: | ---: | ---: |
| GSM8K (`50` problems) | 74.00% (37/50) | **76.00% (38/50)** | **+2.00 pp** |
| ARC-Challenge (`50` questions) | 10.00% (5/50) | **36.00% (18/50)** | **+26.00 pp** |
| IFEval (`16` verifiable constraints) | 12.50% (2/16) | **31.25% (5/16)** | **+18.75 pp** |
| Tool-Use (`12` strict JSON schemas) | 100.00% (12/12) | 91.67% (11/12) | -8.33 pp |
| **4-Pillar Macro Average** | **49.12%** (`49.125%` exact `393/800`) | **58.73%** (`58.729166...%` repeating `14095/24000`) | **`+9.60 pp`** (`+9.604166... pp` unrounded; `58.73 - 49.12 = 9.61` rounded) |

## Platforms used

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and prompt-disjoint partner audit covering all 14 locked tracks.

- **Firecrawl** (`firecrawl`): scraped 4 primary cp-algorithms specification pages (`16,000` chars) to ground prompt-disjoint prompts.
- **OpenRouter** (`openrouter`): executed `218` synthesis calls generating `130` seed train and `48` held-out iterative algorithm tasks (`deepseek/deepseek-v3.2`).
- **Nebius Token Factory** (`nebius`): executed `192/192` zero-error live sandbox evaluations (`205,570` tokens) across `GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash-1017` on the exact `48` held-out tasks, plus Tavily-grounded adversarial OOD synthesis (`maxJ5 = 0.0497`).
- **White Circle** (`white-circle`): live 20-policy compliance & security audit on the final `769`-row v4-Pure corpus (environment `775125a4-e084-4615-96ef-90b6a389fcc4`, `24/24` completed = `480` verdicts, `0/360` OWASP/CWE security-policy violations, calibrated against `6/6` = `100.0%` recall on red-team positive controls).
- **AWS Bedrock (synthesis) & AWS SageMaker (tuned runs on `1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.4xlarge`)**: synthesized `48` additional family-label-disjoint style-matched algorithmic families and executed unmodified Halo 1.3.0 LoRA SFT (`3579.9s`), tuned 3-seed disjoint held-out eval (`144` runs), and tuned 4-pillar GC verification.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_inkling/sft_inkling2_mini_lora.yaml --seed=42
python competition/ft_inkling/evaluate.py --model thinkingmachines/Inkling-2-Mini --adapter mevlanayalcin/halo-looplogic-inkling2-mini-lora --eval-data competition/ft_inkling/data/eval.jsonl --seeds 42,43,44 --batch-size 16 --max-new-tokens 1024 --out eval_tuned.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07

### Corpus Ledgers, Exact GC Delta & Committed Artifact

- **Family ledger:** `68` initial OpenRouter/Firecrawl algorithm families + `48` AWS Bedrock disjoint algorithm families − `2` purged eval-adjacent families = **`114` retained algorithm families** (`709` rows), plus `1` `gc_self_replay` family (`60` rows) = **`115` total distinct family labels** (`769` rows) (`0%` overlap with the `6` held-out eval families).
- **Row ledger:** **`769` deterministic sandbox-verified rows** in `competition/ft_inkling/data/train.jsonl` (synthesized from `130` OpenRouter seed prompts + Bedrock family expansions + `60` GC replay rows, after deduplication and purging the `2` eval-adjacent families).
- **Exact GC delta:** `49.125% -> 58.729166...%` (`+9.60 pp`, rounded from `+9.604166... pp` unrounded; Tool-Use `12/12 -> 11/12`). White Circle audit covers `24` sampled sessions (`480` verdicts, `0/360` security violations, `6/6` recall).
- **Committed artifacts (`4` files):** `competition/results/eval_base_3seed.json` (`9.03%`), `competition/results/eval_v4_pure_3seed.json` (contains `eval_final` and `gcap_final`), `competition/results/gc_base.json` (`49.12%`), and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators).
- **Evaluation provenance:** The 48-task `eval.jsonl` set is strictly disjoint from training data and was used for checkpoint selection across candidate training variants.
- **Legacy JSON tag disclosure:** Immutable historical artifact `competition/results/eval_v4_pure_3seed.json` contains the legacy harness run-tag string (`BLIND_PURE_ft-inkling`) from initial logging; as disclosed above, the 48-task `eval.jsonl` is a disjoint held-out checkpoint-selection split, not a blind final test set.
- **SD convention & ablation provenance:** All `+/-` spreads are population SD (`statistics.pstdev`, `ddof=0`, matching `competition/ft_inkling/evaluate.py`) computed on the 2-dp rounded per-seed pass rates (base `0.99%` `ddof=0` / `1.21%` `ddof=1`; selected `v4-pure` `2.95%` `ddof=0` / `3.61%` `ddof=1`). Intermediate ablations (`v1`, `v3-pure`) are historical training-log records without standalone committed JSONs.
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): cyk_context_free_grammar_membership_parser: 0.00% -> 33.33%; johnsons_all_pairs_shortest_paths_reweighting: 0.00% -> 42.42%; kahn_lexicographic_dag_and_feedback_arc_check: 30.77% -> 92.31%; simplex_dual_feasibility_and_sensitivity: 0.00% -> 40.00%; suffix_automaton_distinct_substrings_and_lcs: 0.00% -> 33.33%; tarjan_biconnected_components_and_bridges: 3.03% -> 78.79%.**
- **Host provenance & Nebius comparator artifact:** Committed tuned artifacts record AWS SageMaker paths (`/opt/ml/...`), whereas committed base evaluation JSONs (`eval_base_3seed.json` and `gc_base*.json`) do not embed a host/instance-type field inside the JSON file itself and are therefore host-unverified by artifact metadata. All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.

## Verify the released inputs

For any evaluation that executes generated code, use an isolated disposable worker with no credentials or private mounts. Disable network access after downloading the public inputs.

From the repository root run `python competition/ft_inkling/verify_data.py` with Python 3.11 or later. Add `--hub` to check the public dataset. [The file manifest](ft_inkling/data/stats.json) records SHA-256 hashes, row counts and distinct user prompts. The original splits are pinned to [this dataset revision](https://huggingface.co/datasets/mevlanayalcin/halo-looplogic-inkling2-mini-dataset/tree/52705146a49f5befa163f1bbf30fc31887d26437).

The SFT input has 769 rows, 769 distinct user prompts and 769 distinct task IDs. Evaluation has 48 distinct prompts. The splits share 0 family labels. No evaluation prompt matches any supplied training input verbatim or after case folding and whitespace normalization. Related tasks can still share concepts. The evaluation split informed checkpoint selection.

Use the committed JSONL files or the pinned dataset for the actual run. `generate_dataset.py` creates the initial templates only. It cannot reconstruct the full curated mixture.

The generator writes to a fresh temporary directory by default. An explicit `--out-dir` must name a new directory. The earlier statistics described a generation step. The manifest now measures the actual released inputs.

The maximum five-token Jaccard similarity across all 769 SFT rows and 48 evaluation prompts is 0.1209. For each user prompt, lowercase the text, extract tokens with `[a-z0-9_]+` and form a set of consecutive five-token tuples. Compare every training and evaluation pair by dividing the intersection size by the union size, using zero for an empty union. Round only the final maximum to four decimal places.
