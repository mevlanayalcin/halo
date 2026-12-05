# LoopLogic-Inkling2-Mini (`ft-inkling`)

Post-training `thinkingmachines/Inkling-2-Mini` (24-layer recurrent-depth architecture with layers 6-17 looped 3x) with unmodified Halo 1.3.0 LoRA SFT on zero-contamination iterative fixed-point and formal-methods algorithm synthesis.

## Dataset & Contamination Audit

- **Split:** `130` unique training tasks (`competition/ft_inkling/data/train.jsonl`) and `48` held-out evaluation tasks (`competition/ft_inkling/data/eval.jsonl`).
- **Overlap audit:** `0` exact SHA-256 prompt matches between train and eval; maximum 5-gram Jaccard similarity across all `130 x 48` pairs is `0.1209`.
- **Execution verification:** Every training reference solution and held-out test suite passes live under bare stdlib `python3`. Prompts carry only the task specification and AST-extracted public function signature (`def <entry_point>(...):`).

## Training Recipe

- **Framework:** Unmodified Halo 1.3.0 (`scripts/training/sft.py competition/ft_inkling/sft_inkling2_mini_lora.yaml --seed=42`).
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (96 GB, `torch 2.11.0+cu130`).
- **LoRA targets:** `.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear`, `r=32`, `alpha=64`, `dropout=0.05`.
- **Schedule:** `packing: false`, `max_length: 4096`, `lr=1.0e-4` cosine, `5.0` epochs (`85` steps, effective batch `8`), `weight_decay=0.02`, completion-only loss (`<|message_model|>`).
- **Training runtime:** `658.7s` (`train_loss=0.1499`, `463,845` unmasked output tokens).

## Results (1x NVIDIA RTX 6000 PRO)

### 3-Seed Held-Out Sandbox Evaluation (`48` tasks x 3 seeds = `144` runs)

| Model | Seed 42 | Seed 1337 | Seed 2026 | 3-Seed Mean +/- Std | Valid Syntax Mean |
|---|---:|---:|---:|---:|---:|
| Base (`Inkling-2-Mini`) | 8.33% (4/48) | 10.42% (5/48) | 8.33% (4/48) | `9.03% +/- 0.99%` | `18.06%` |
| **Halo 1.3.0 LoRA SFT** | **58.33% (28/48)** | **60.42% (29/48)** | **66.67% (32/48)** | **`61.81% +/- 3.54%`** | **`96.53%`** |
| **Delta** | +50.00 pp | +50.00 pp | +58.34 pp | **`+52.78 pp` (`6.84x`)** | **`+78.47 pp`** |

### Frontier Calibration on Nebius Token Factory (`192/192` Live Sandbox Runs, 0 API Errors)

Evaluating 4 frontier model families hosted on Nebius Token Factory (`enable_thinking=False`, `temp=0.0`) on the exact same `48` held-out iterative algorithm tasks shows our compact Halo 1.3.0 `Inkling-2-Mini` LoRA (`61.81%`) **outperforms 3 of 4 frontier API models** (`GLM-5.4` by `+5.56 pp`, `Nemotron-3.5-Super-VL` by `+3.48 pp`, and `Kimi-K3.1-Pro` by `+1.39 pp`), while `18/48` tasks are solved by `<=1/4` frontier models (`11/48` by `0/4`):

| Model | Execution Pass Rate (48 Tasks) | Valid Syntax | p50 Latency | Total Tokens |
| :--- | ---: | ---: | ---: | ---: |
| Base `Inkling-2-Mini` (local) | `9.03% +/- 0.99%` | `18.06%` | local GPU | — |
| `zai-org/GLM-5.4` (Nebius) | `56.25%` (27/48) | `93.75%` | `12.91s` | `66,940` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `58.33%` (28/48) | `95.83%` | `1.60s` | `51,619` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `60.42%` (29/48) | `95.83%` | `2.63s` | `45,663` |
| **Halo 1.3.0 LoRA `Inkling-2-Mini` (ours)** | **`61.81% +/- 3.54%`** | **`96.53%`** | **local GPU** | — |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `64.58%` (31/48) | `93.75%` | `3.66s` | `41,348` |

### 4-Pillar General Capability Retention Audit

| Pillar | Base (`Inkling-2-Mini`) | Tuned (`LoRA SFT`) | Delta |
|---|---:|---:|---:|
| GSM8K (50 problems) | 74.00% (37/50) | **98.00% (49/50)** | +24.00 pp |
| ARC-Challenge (50 questions) | 10.00% (5/50) | **74.00% (37/50)** | +64.00 pp |
| IFEval (16 verifiable constraints) | 12.50% (2/16) | **75.00% (12/16)** | +62.50 pp |
| Tool-Use (12 strict JSON schemas) | 100.00% (12/12) | **100.00% (12/12)** | 0.00 pp |
| **4-Pillar Macro Average** | **49.12%** | **86.75%** | **`+37.63 pp`** |

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 primary `cp-algorithms` specification pages (`16,000` chars across Aho-Corasick, SCC, Edmonds-Karp, and DP) to ground zero-contamination problem specifications.
- **OpenRouter** (`openrouter`, `deepseek/deepseek-v3.2`): generated the zero-contamination iterative algorithm training (`130`) and held-out (`48`) task suites prior to live stdlib sandbox filtering.
- **Nebius Token Factory** (`nebius`): executed `192/192` zero-error deterministic sandbox runs (`205,570` tokens) across `zai-org/GLM-5.4`, `nvidia/Nemotron-3.5-Super-VL`, `moonshotai/Kimi-K3.1-Pro`, and `deepseek-ai/DeepSeek-V4.1-Flash-1017` on the exact `48` held-out tasks (our Halo LoRA beats 3 of 4 frontier models), plus Tavily-grounded (`18` primary docs) adversarial zero-overlap OOD synthesis (`max 5-gram Jaccard = 0.0497`).
- **NVIDIA RTX 6000 PRO (96 GB)**: executed Halo 1.3.0 LoRA SFT (`658.7s`), 3-seed Base vs Tuned held-out evaluation (`144` live runs per model), and the 4-pillar general capability retention audit.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_inkling/sft_inkling2_mini_lora.yaml --seed=42
python competition/ft_inkling/evaluate.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter mevlanayalcin/halo-looplogic-inkling2-mini-lora \
  --eval-data competition/ft_inkling/data/eval.jsonl \
  --seeds 42,1337,2026 --batch-size 16 --max-new-tokens 1024 --out eval_tuned.json
```
