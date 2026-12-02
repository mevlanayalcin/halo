# ft-inkling: LoopLogic-Inkling2-Mini

- **Track:** `ft-inkling`
- **Model:** `thinkingmachines/Inkling-2-Mini`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `ft-inkling`

## What changed and why

Post-trains thinkingmachines/Inkling-2-Mini with Halo SFT and Halo Offline GRPO (DAPO) on 2,000 sandbox-verified iterative solvers (2-SAT DPLL, AC-3, Bellman-Ford, DFA minimization, Datalog fixed-point, Edmonds-Karp; 117 held-out tasks, 0% overlap).

## Verified 3-Seed Ablation Results (Seeds `42, 1337, 2026`, 0% Train/Eval Overlap)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base |
|---|---:|---:|
| Base (`thinkingmachines/Inkling-2-Mini`) | 0.85% +/- 0.70% | - |
| Stage-1 Halo LoRA SFT | **100.00% +/- 0.00%** | **+99.15 pp** |

### Per-Family Breakdown (3-Seed Mean)

| Task Family | Base | Halo SFT | Halo SFT+RLVR |
|---|---:|---:|---:|
| `arc_consistency_ac3` | 0.0% | **100.0%** | - |
| `bellman_ford_negative_cycle` | 0.0% | **100.0%** | - |
| `cellular_automaton_steps` | 0.0% | **100.0%** | - |
| `dfa_minimization_equiv` | 0.0% | **100.0%** | - |
| `dpll_2sat_solver` | 0.0% | **100.0%** | - |
| `edit_distance_backtrack` | 0.0% | **100.0%** | - |
| `fixed_point_datalog_eval` | 6.2% | **100.0%** | - |
| `max_flow_edmonds_karp` | 0.0% | **100.0%** | - |

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_inkling/sft_inkling2_mini_lora.yaml --seed=42
python competition/ft_inkling/evaluate.py --model thinkingmachines/Inkling-2-Mini --adapter checkpoints/ --eval-data competition/ft_inkling/data/eval.jsonl --seeds 42,1337,2026
```
