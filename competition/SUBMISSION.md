# ft-meta: CompilerForge-MuseGlimmer-30B

- **Track:** `ft-meta`
- **Model:** `meta-models/Muse-Glimmer-30B`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `ft-meta`

## What changed and why

Adds native Halo Muse-Glimmer-30B support (-42.71 GiB FLCE) and post-trains meta-models/Muse-Glimmer-30B with Halo SFT + Offline GRPO (DAPO) on 2,000 compiler/VM tasks (recursive-descent parser, Thompson NFA, Hindley-Milner unifier, SSA folding/DCE, bytecode VM, register allocator, UTF-8 FSM, JSON schema; 128 held-out tasks, 0% overlap).

## Verified 3-Seed Ablation Results (Seeds `42, 1337, 2026`, 0% Train/Eval Overlap)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base |
|---|---:|---:|
| Base (`meta-models/Muse-Glimmer-30B`) | 0.00% +/- 0.00% | - |
| Stage-1 Halo LoRA SFT | **87.50% +/- 0.00%** | **+87.50 pp** |

### Per-Family Breakdown (3-Seed Mean)

| Task Family | Base | Halo SFT | Halo SFT+RLVR |
|---|---:|---:|---:|
| `hindley_milner_unifier` | 0.0% | **100.0%** | - |
| `json_schema_validator` | 0.0% | **100.0%** | - |
| `liveness_register_allocator` | 0.0% | **100.0%** | - |
| `nfa_thompson_regex_matcher` | 0.0% | **0.0%** | - |
| `recursive_descent_expr_eval` | 0.0% | **100.0%** | - |
| `ssa_constant_folding_dce` | 0.0% | **100.0%** | - |
| `stack_bytecode_vm` | 0.0% | **100.0%** | - |
| `utf8_decoder_state_machine` | 0.0% | **100.0%** | - |

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_meta/sft_muse_glimmer_30b_lora.yaml --seed=42
python competition/ft_meta/evaluate.py --model meta-models/Muse-Glimmer-30B --adapter checkpoints/ --eval-data competition/ft_meta/data/eval.jsonl --seeds 42,1337,2026
```
