# LoopLogic-Inkling2-Mini v3-Pure (`ft-inkling`)

- **Track:** `ft-inkling`
- **Base model:** `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, 24 layers with layers 6-17 looped 3x)
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.4xlarge`)
- **Best-use tracks:** `openrouter`, `firecrawl`, `nebius`
- **Team lead:** `@mevlanayalcin`

## Method Summary

Post-trains `thinkingmachines/Inkling-2-Mini` with unmodified Halo 1.3.0 LoRA SFT (`r=32`, `alpha=64`, `lr=1e-4`, `4` epochs, `2270.0s` training, `packing=false`, `max_length=4096`) on a strictly audited `488`-row zero-contamination corpus across `67` conceptually disjoint iterative algorithm, graph, formal-methods, and string-processing families plus `60` base-model general-capability self-replay rows.

## Dataset and Strict Zero-Contamination Audit

- **Source grounding:** 4 primary cp-algorithms specifications scraped via Firecrawl (`16,000` chars), `130` seed train + `48` held-out iterative algorithm tasks via `218` OpenRouter calls, plus mutant-killed zero-conceptual-overlap style-matched families synthesized via AWS Bedrock.
- **Conceptual-overlap purge:** During our pre-submission integrity audit, 2 synthetic families (`tarjan_bridges_articulations`, `kahn_bipartite_two_coloring`) were flagged as conceptually adjacent to held-out eval families and completely removed (`500 -> 488` pure rows) prior to retraining from scratch.
- **Verified firewall metrics:** `0` exact SHA-256 prompt overlap, `0` family-name overlap, `0` conceptual-family overlap, `max 5-gram Jaccard = 0.1209` vs the `48` blind held-out evaluation tasks.
- **HuggingFace artifacts:**
  - Adapter: `https://huggingface.co/mevlanayalcin/halo-looplogic-inkling2-mini-lora`
  - Dataset: `https://huggingface.co/datasets/mevlanayalcin/halo-looplogic-inkling2-mini-dataset`

## Held-Out 3-Seed Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Metric | Base (`Inkling-2-Mini`) | Selected v3-Pure LoRA (`r=32`) | Delta |
| :--- | ---: | ---: | ---: |
| 3-seed blind execution pass rate (`48` tasks x `3` seeds) | 9.03% +/- 0.99% | **60.42% +/- 1.70%** | **+51.39 pp (6.69x)** |
| Per-seed pass rate (seeds `42` / `43` / `44`) | 8.33% / 10.42% / 8.33% | **58.33% / 60.42% / 62.50%** | — |
| Valid Python syntax rate (`144` runs) | 18.06% | **95.83% (138/144)** | **+77.77 pp** |

Per-family 3-seed mean execution pass rate (`48` blind held-out tasks, zero conceptual overlap):
- `kahn_lexicographic_dag_and_feedback_arc_check`: **`84.62%`**
- `tarjan_biconnected_components_and_bridges`: **`81.82%`**
- `suffix_automaton_distinct_substrings_and_lcs`: **`50.00%`**
- `simplex_dual_feasibility_and_sensitivity`: **`40.00%`**
- `johnsons_all_pairs_shortest_paths_reweighting`: **`39.39%`**
- `cyk_context_free_grammar_membership_parser`: **`27.78%`**

### Frontier Calibration on Nebius Token Factory (`192/192` Live Sandbox Runs, 0 API Errors)

| Model | Execution Pass Rate (`48` Tasks) | Valid Syntax |
| :--- | ---: | ---: |
| `zai-org/GLM-5.4` (Nebius) | `56.25%` (27/48) | `91.67%` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `58.33%` (28/48) | `95.83%` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `60.42%` (29/48) | `93.75%` |
| **Ours: `Inkling-2-Mini` v3-Pure LoRA (3-seed mean)** | **`60.42%` (29.0/48; peak `62.50%`)** | **`95.83%`** |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `64.58%` (31/48) | `97.92%` |

## 4-Pillar General Capability Retention

| Pillar | Base (`Inkling-2-Mini`) | Selected v3-Pure LoRA | Delta |
| :--- | ---: | ---: | ---: |
| GSM8K (`50` problems) | 74.00% (37/50) | **80.00% (40/50)** | **+6.00 pp** |
| ARC-Challenge (`50` questions) | 10.00% (5/50) | **14.00% (7/50)** | **+4.00 pp** |
| IFEval (`16` verifiable constraints) | 12.50% (2/16) | **50.00% (8/16)** | **+37.50 pp** |
| Tool-Use (`12` strict JSON schemas) | 100.00% (12/12) | 91.67% (11/12) | -8.33 pp |
| **4-Pillar Macro Average** | **49.12%** | **58.92%** | **`+9.80 pp`** |

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary cp-algorithms specification pages (`16,000` chars) to ground zero-contamination prompts.
- **OpenRouter** (`openrouter`): executed `218` synthesis calls generating `130` seed train and `48` held-out iterative algorithm tasks (`deepseek/deepseek-v3.2`).
- **Nebius Token Factory** (`nebius`): executed `192/192` zero-error live sandbox evaluations (`205,570` tokens) across `GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash-1017` on the exact `48` held-out tasks, plus Tavily-grounded adversarial OOD synthesis (`maxJ5 = 0.0497`).
- **AWS Bedrock & SageMaker (`1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.4xlarge`)**: synthesized zero-conceptual-overlap style-matched algorithmic families and executed unmodified Halo 1.3.0 LoRA SFT (`2270.0s`), 3-seed blind eval (`144` runs), and 4-pillar GC verification.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_inkling/sft_inkling2_mini_lora.yaml --seed=42
python competition/ft_inkling/evaluate.py --model thinkingmachines/Inkling-2-Mini --adapter mevlanayalcin/halo-looplogic-inkling2-mini-lora --eval-data competition/ft_inkling/data/eval.jsonl --seeds 42,43,44 --batch-size 16 --max-new-tokens 1024
```
