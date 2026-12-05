# CompilerForge-MuseGlimmer-30B (`ft-meta`)

Post-trains `meta-models/Muse-Glimmer-30B` (`29.8B` parameters) with unmodified Halo 1.3.0 LoRA SFT (`r=16`, `alpha=32`, `lr=5e-5`, 4 epochs, `packing=false`, `max_length=4096`, `36.8M` = `0.12%` trainable parameters) on a zero-contamination compiler, IR-pass, and virtual-machine synthesis benchmark.

## Dataset and Contamination Controls

- **Source grounding:** 4 primary specifications scraped live via Firecrawl (`16,000` chars across WebAssembly Core Spec, LLVM LangRef, Python `ast`, and Python `dis`), synthesized via `236` OpenRouter calls and filtered through live Python sandbox execution.
- **Zero-contamination split:** `124` unique train tasks / `65` unseen held-out eval tasks, `0` exact overlap, `max 5-gram Jaccard = 0.0343`, public AST function signatures only (no solution leakage).
- **Private HuggingFace artifacts:**
  - Adapter: `https://huggingface.co/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora`
  - Dataset: `https://huggingface.co/datasets/mevlanayalcin/halo-compilerforge-muse-glimmer-30b-dataset`

## Held-Out 3-Seed Results (`1x NVIDIA RTX 6000 PRO 96 GB`)

| Metric | Base (`Muse-Glimmer-30B`) | Tuned (Halo 1.3.0 LoRA SFT) | Delta |
| :--- | ---: | ---: | ---: |
| 3-seed execution pass rate (`65` tasks x `3` seeds) | 7.69% +/- 0.00% | **51.80% +/- 1.45%** | **+44.11 pp (6.74x)** |
| Seed 42 / 1337 / 2026 pass rate | 7.69% / 7.69% / 7.69% | **50.77% / 50.77% / 53.85%** | — |
| Valid Python syntax rate | 13.85% | **96.92%** | **+83.07 pp** |

Per-family accuracy (seed 42):
- `lr0_closure_goto_and_slr1_conflict_checker`: `0.00%` -> **`62.50%`**
- `escape_analysis_stack_vs_heap_allocation_pass`: `16.67%` -> **`61.11%`**
- `chaitin_briggs_graph_coloring_register_allocator`: `0.00%` -> **`60.00%`**
- `tail_call_elimination_to_loop_ir_transform`: `12.50%` -> **`43.75%`**
- `ssa_phi_insertion_and_variable_renaming`: `0.00%` -> **`14.29%`**
- `brzozowski_regex_derivative_matcher`: `0.00%` -> `0.00%`

## 4-Pillar General Capability Retention

| Pillar | Base | Tuned | Delta |
| :--- | ---: | ---: | ---: |
| GSM8K (`50` problems) | 68.00% (34/50) | **98.00% (49/50)** | +30.00 pp |
| ARC-Challenge (`50` questions) | 20.00% (10/50) | 0.00% (0/50) | -20.00 pp |
| IFEval (`16` verifiable constraints) | 12.50% (2/16) | **37.50% (6/16)** | +25.00 pp |
| Tool-Use (`12` strict JSON schemas) | 0.00% (0/12) | **91.67% (11/12)** | +91.67 pp |
| **4-Pillar Macro Average** | **25.12%** | **56.79%** | **`+31.67 pp`** |

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary compiler and IR specifications (`16,000` chars across WebAssembly Core Spec, LLVM LangRef, Python `ast`, and Python `dis`) to ground zero-contamination prompts.
- **OpenRouter** (`openrouter`): executed `236` synthesis calls generating the `124` train and `65` held-out compiler/VM tasks prior to live sandbox verification.
- **NVIDIA RTX 6000 PRO (96 GB)**: executed Halo 1.3.0 LoRA SFT (`260.6s`, final train loss `0.1815`), 3-seed Base vs Tuned held-out evaluation (`195` runs per model), and the 4-pillar general capability audit.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42 --attn_implementation=sdpa
python competition/ft_meta/evaluate.py --model meta-models/Muse-Glimmer-30B --adapter mevlanayalcin/halo-compilerforge-muse-glimmer-30b-lora --eval-data competition/ft_meta/data/eval.jsonl --seeds 42,1337,2026 --batch-size 4 --max-new-tokens 1280
```
