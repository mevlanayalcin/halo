# KernelForge-Qwen3-4B (`ft-hf`)

Post-training `Qwen/Qwen3-4B-Instruct-2507` with unmodified Halo 1.3.0 LoRA SFT on zero-contamination PyTorch custom autograd, block-FP8 STE linear, ring-attention LSE merge, fused KL+entropy, and dropless MoE scatter/gather kernels.

## Dataset & Contamination Audit

- **Split:** `161` unique training tasks (`competition/ft_hf/data/train.jsonl`) and `59` held-out evaluation tasks (`competition/ft_hf/data/eval.jsonl`) across 6 PyTorch kernel families.
- **Overlap audit:** `0` exact SHA-256 prompt matches between train and eval; maximum 5-gram Jaccard similarity across all `161 x 59` pairs is `0.0567`.
- **Execution verification:** Every reference solution and held-out test suite (including analytical backward checks and `torch.autograd.gradcheck`) passes live under PyTorch. Prompts expose only the specification and AST-extracted public function signature.

## Training Recipe

- **Framework:** Unmodified Halo 1.3.0 (`scripts/training/sft.py competition/ft_hf/sft_qwen3_4b_lora.yaml --seed=42 --attn_implementation=sdpa`).
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (96 GB, `torch 2.11.0+cu130`).
- **LoRA config:** `r=32`, `alpha=64`, `dropout=0.05`, all attention + MLP projections (`q/k/v/o/gate/up/down_proj`).
- **Schedule:** `packing: false`, `max_length: 4096`, `lr=1.0e-4` cosine, `5.0` epochs (`105` steps, effective batch `8`), `weight_decay=0.02`, completion-only loss (`<|im_start|>assistant\n`).
- **Training runtime:** `122.8s` (`train_loss=0.252`, `360,460` unmasked output tokens).

## Results (1x NVIDIA RTX 6000 PRO)

### 3-Seed Held-Out PyTorch Kernel Evaluation (`59` tasks x 3 seeds = `177` runs)

| Model | Seed 42 | Seed 1337 | Seed 2026 | 3-Seed Mean +/- Std | Compile Mean |
|---|---:|---:|---:|---:|---:|
| Base (`Qwen3-4B-Instruct-2507`) | 6.78% (4/59) | 11.86% (7/59) | 8.47% (5/59) | `9.04% +/- 2.59%` | `68.93%` |
| **Halo 1.3.0 LoRA SFT (`lr=1e-4, 5ep`)** | **20.34% (12/59)** | **13.56% (8/59)** | **16.95% (10/59)** | **`16.95% +/- 3.39%`** | **`94.92%`** |
| **Delta** | +13.56 pp | +1.70 pp | +8.48 pp | **`+7.91 pp` (`1.88x`)** | **`+25.99 pp`** |

### 4-Pillar General Capability Retention Audit

| Pillar | Base (`Qwen3-4B`) | Tuned (`LoRA SFT`) | Delta |
|---|---:|---:|---:|
| GSM8K (50 problems) | 78.00% (39/50) | **100.00% (50/50)** | +22.00 pp |
| ARC-Challenge (50 questions) | 86.00% (43/50) | **90.00% (45/50)** | +4.00 pp |
| IFEval (16 verifiable constraints) | 93.75% (15/16) | **93.75% (15/16)** | 0.00 pp |
| Tool-Use (12 strict JSON schemas) | 83.33% (10/12) | **83.33% (10/12)** | 0.00 pp |
| **4-Pillar Macro Average** | **85.27%** | **91.77%** | **`+6.50 pp`** |

## Platforms used

- **Firecrawl** (`firecrawl`): scraped 4 official PyTorch primary documentation pages (`16,000` chars across SDPA, `nn.functional`, extending autograd, and AMP) to ground zero-contamination problem specifications.
- **OpenRouter** (`openrouter`, `deepseek/deepseek-v3.2`): generated the zero-contamination PyTorch kernel training (`161`) and held-out (`59`) task suites prior to live PyTorch sandbox filtering.
- **NVIDIA RTX 6000 PRO (96 GB)**: executed Halo 1.3.0 LoRA SFT (`122.8s`), 3-seed Base vs Tuned held-out execution evaluation (`177` live runs per model), and the 4-pillar general capability retention audit.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_hf/sft_qwen3_4b_lora.yaml --seed=42 --attn_implementation=sdpa
python competition/ft_hf/evaluate.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter mevlanayalcin/halo-kernelforge-qwen3-4b-lora \
  --eval-data competition/ft_hf/data/eval.jsonl \
  --seeds 42,1337,2026 --batch-size 16 --max-new-tokens 1024 --out eval_tuned.json
```
