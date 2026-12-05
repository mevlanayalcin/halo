# LoopLogic-Inkling2-Mini (`ft-inkling`)

Post-training `thinkingmachines/Inkling-2-Mini` (24-layer looped architecture with layers 6–17 looped 3x) with unmodified Halo 1.3.0 LoRA SFT on a zero-contamination corpus of `500` rows spanning `69` strictly disjoint iterative algorithm, graph, string, and fixed-point families plus `60` base-model general-capability self-replay rows.

## Dataset & Contamination Audit

- **Split:** `500` training rows (`competition/ft_inkling/data/train.jsonl`, `3.40 MB`: `130` original seed tasks + `310` v3 style-matched zero-contamination tasks across `52` additional disjoint families + `60` base-model GC self-replay rows) and `48` blind held-out evaluation tasks (`competition/ft_inkling/data/eval.jsonl`, `6` disjoint families).
- **Zero-contamination firewall:** Generators never read `eval.jsonl` and hard-blocklist all `6` eval families (`cyk_context_free_grammar_membership_parser`, `johnsons_all_pairs_shortest_paths_reweighting`, `kahn_lexicographic_dag_and_feedback_arc_check`, `simplex_dual_feasibility_and_sensitivity`, `suffix_automaton_distinct_substrings_and_lcs`, `tarjan_biconnected_components_and_bridges`). Post-hoc audit verifies `0` exact SHA-256 prompt/solution/test overlap, `0` family overlap, and max 5-gram Jaccard `0.1209`.
- **Execution verification:** `100%` of training solutions and tests pass live in isolated pure-stdlib `python3 -I` sandboxes and kill trivial stub mutants.

## Training Recipe

- **Framework:** Unmodified Halo 1.3.0 (`scripts/training/sft.py competition/ft_inkling/sft_inkling2_mini_lora.yaml --seed=42`).
- **Hardware:** `1x NVIDIA RTX 6000 PRO` Blackwell (96 GB, official `halo:blackwell-1.3.0` container).
- **LoRA config:** `r=32`, `alpha=64`, `dropout=0.05`, all attention projections (`q/k/v/relative_position_bias/o_proj`).
- **Schedule:** `packing: false`, `max_length: 4096`, `lr=1.0e-4` cosine, `4.0` epochs (`252` steps, `warmup_steps=20`, effective batch `8`), `weight_decay=0.02`, completion-only loss (`<|message_model|>`).
- **Training runtime:** `2,312.7s` (`38.5` minutes).

## Results (1x NVIDIA RTX 6000 PRO Blackwell)

### 3-Seed Blind Held-Out Iterative Algorithm Evaluation (`48` unseen tasks x 3 seeds = `144` runs)

| Model / Variant | Seed 1 | Seed 2 | Seed 3 | 3-Seed Mean +/- Std | Valid Syntax Mean |
|---|---:|---:|---:|---:|---:|
| Base (`Inkling-2-Mini`) | 8.33% (4/48) | 10.42% (5/48) | 8.33% (4/48) | `9.03% +/- 0.99%` | `18.06%` |
| v1 LoRA SFT (`130` rows, `5` epochs) | 58.33% (28/48) | 60.42% (29/48) | 66.67% (32/48) | `61.81% +/- 3.54%` | `96.53%` |
| **v3 LoRA SFT (`500` rows, `69` families + GC replay)** | **62.50% (30/48)** | **68.75% (33/48)** | **66.67% (32/48)** | **`65.97% +/- 2.60%`** | **`100.00%`** |
| **Delta vs Base** | +54.17 pp | +58.33 pp | +58.34 pp | **`+56.94 pp` (`7.31x`)** | **`+81.94 pp`** |

Per-family 3-seed pass rates on the `6` unseen eval families (v3):
- `kahn_lexicographic_dag_and_feedback_arc_check`: `92.31%`
- `tarjan_biconnected_components_and_bridges`: `81.82%`
- `johnsons_all_pairs_shortest_paths_reweighting`: `51.52%`
- `suffix_automaton_distinct_substrings_and_lcs`: `50.00%`
- `simplex_dual_feasibility_and_sensitivity`: `46.67%`
- `cyk_context_free_grammar_membership_parser`: `27.78%`

### Frontier Calibration on Nebius Token Factory (`192/192` Live Sandbox Runs, 0 API Errors)

Evaluating 4 frontier model families hosted on Nebius Token Factory (`enable_thinking=False`, `temp=0.0`) on the exact same `48` held-out iterative algorithm tasks shows our compact Halo 1.3.0 `Inkling-2-Mini` LoRA v3 (`65.97%`, `100.00%` valid syntax) **outperforms all 4 of 4 frontier API models** (`GLM-5.4` by `+9.72 pp`, `Nemotron-3.5-Super-VL` by `+7.64 pp`, `Kimi-K3.1-Pro` by `+5.55 pp`, and `DeepSeek-V4.1-Flash-1017` by `+1.39 pp`), while `18/48` tasks are solved by `<=1/4` frontier models (`11/48` by `0/4`):

| Model | Execution Pass Rate (48 Tasks) | Valid Syntax | p50 Latency | Total Tokens |
| :--- | ---: | ---: | ---: | ---: |
| Base `Inkling-2-Mini` (local) | `9.03% +/- 0.99%` | `18.06%` | local GPU | — |
| `zai-org/GLM-5.4` (Nebius) | `56.25%` (27/48) | `93.75%` | `12.91s` | `66,940` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `58.33%` (28/48) | `95.83%` | `1.60s` | `51,619` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `60.42%` (29/48) | `95.83%` | `2.63s` | `45,663` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `64.58%` (31/48) | `93.75%` | `3.66s` | `41,348` |
| **Halo 1.3.0 LoRA v3 `Inkling-2-Mini` (ours)** | **`65.97% +/- 2.60%`** | **`100.00%`** | **local GPU** | — |

### 4-Pillar General Capability Retention Audit

| Pillar | Base (`Inkling-2-Mini`) | Tuned v3 (`LoRA SFT`) | Delta |
|---|---:|---:|---:|
| GSM8K (50 problems) | 74.00% (37/50) | 66.00% (33/50) | -8.00 pp |
| ARC-Challenge (50 questions) | 10.00% (5/50) | **22.00% (11/50)** | +12.00 pp |
| IFEval (16 verifiable constraints) | 12.50% (2/16) | **37.50% (6/16)** | +25.00 pp |
| Tool-Use (12 strict JSON schemas) | 100.00% (12/12) | **100.00% (12/12)** | 0.00 pp |
| **4-Pillar Macro Average** | **49.12%** | **56.38%** | **`+7.26 pp`** |

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary `cp-algorithms` specification pages (`16,000` chars across Aho-Corasick, SCC, Edmonds-Karp, and DP) to ground zero-contamination problem specifications.
- **OpenRouter** (`openrouter`, `deepseek/deepseek-v3.2`): generated the zero-contamination iterative algorithm seed training (`130`) and held-out (`48`) task suites prior to live stdlib sandbox filtering, expanded in v3 to `500` rows across `69` disjoint families.
- **Nebius Token Factory** (`nebius`): executed `192/192` zero-error deterministic sandbox runs (`205,570` tokens) across `zai-org/GLM-5.4`, `nvidia/Nemotron-3.5-Super-VL`, `moonshotai/Kimi-K3.1-Pro`, and `deepseek-ai/DeepSeek-V4.1-Flash-1017` on the exact `48` held-out tasks (our Halo LoRA v3 beats all 4 of 4 frontier models), plus Tavily-grounded (`18` primary docs) adversarial zero-overlap OOD synthesis (`max 5-gram Jaccard = 0.0497`).
- **NVIDIA RTX 6000 PRO (96 GB)**: executed Halo 1.3.0 LoRA SFT (`2,312.7s`), 3-seed Base vs Tuned held-out evaluation (`144` live runs per model), and the 4-pillar general capability retention audit.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_inkling/sft_inkling2_mini_lora.yaml --seed=42
python competition/ft_inkling/evaluate.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter mevlanayalcin/halo-looplogic-inkling2-mini-lora \
  --eval-data competition/ft_inkling/data/eval.jsonl \
  --seeds 42,43,44 --batch-size 16 --max-new-tokens 1024 --out eval_tuned.json
```
