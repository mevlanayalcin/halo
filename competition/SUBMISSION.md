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


### Controlled Stage-2 Ablation: Halo 1.3.0 Offline GRPO (DAPO) on `1x RTX 6000 PRO`

To test whether execution-verified offline RL lifts 4B performance further on unseen custom-autograd/FP8 families, we generated `966` (`161 x 6`) PyTorch sandbox-verified rollouts strictly from `train.jsonl` (`27.54%` train rollout pass rate, yielding `86` active non-zero-variance DAPO groups) and ran unmodified `scripts/training/grpo/offline.py competition/ft_hf/offline_grpo_qwen3_4b_lora.yaml` (`loss_type: dapo`, `1,979.5s`):

| Variant (`1x NVIDIA RTX 6000 PRO`) | 3-Seed Unseen Pass Rate | Compile Rate | 4-Pillar GC Macro |
|---|---:|---:|---:|
| Base (`Qwen3-4B-Instruct-2507`) | `9.04% +/- 2.59%` | `68.93%` | `85.27%` |
| Stage-1 LoRA SFT (`lr=4e-5, 3ep`) | `15.82%` | `93.22%` | `88.77%` |
| **Stage-1 LoRA SFT (`lr=1e-4, 5ep`, selected)** | **`16.95% +/- 3.39%`** | `94.92%` | **`91.77%`** (`+6.50 pp`) |
| Stage-2 Halo Offline GRPO DAPO (`86` active groups) | `16.38% +/- 0.98%` | **`96.05%`** | `91.27%` (`+6.00 pp`) |

Stage-2 DAPO tightened seed variance (`3.39% -> 0.98%`) and raised compile validity (`94.92% -> 96.05%`), while Stage-1 LoRA SFT kept a `+0.57 pp` edge on mean pass rate and `+0.50 pp` on 4-pillar GC and is therefore selected.

### Frontier Calibration on Nebius Token Factory (`236/236` Live PyTorch Sandbox Runs, 0 API Errors)

Evaluating 4 frontier model families hosted on Nebius Token Factory (`enable_thinking=False`, `temp=0.0`) on the exact same `59` unseen PyTorch kernel tasks confirms that even frontier models solve less than half of the suite (`29/59` tasks passed by `<=1/4` frontier models, `16/59` by `0/4`):

| Model | PyTorch Execution Pass Rate (59 Tasks) | Valid Syntax | Avg Latency | Total Tokens |
| :--- | ---: | ---: | ---: | ---: |
| Base `Qwen3-4B-Instruct-2507` (local) | `9.04% +/- 2.59%` | `68.93%` | local GPU | — |
| **Halo 1.3.0 LoRA SFT `Qwen3-4B` (ours)** | **`16.95% +/- 3.39%`** | **`94.92%`** | **local GPU** | — |
| `zai-org/GLM-5.4` (Nebius) | `37.29%` (22/59) | `91.5%` | `19.24s` | `90,596` |
| `nvidia/Nemotron-3.5-Super-VL` (Nebius) | `38.98%` (23/59) | `88.1%` | `3.46s` | `80,162` |
| `moonshotai/Kimi-K3.1-Pro` (Nebius) | `49.15%` (29/59) | `96.6%` | `6.27s` | `63,004` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) | `49.15%` (29/59) | `93.2%` | `5.94s` | `67,481` |

## Platforms used

- **Nebius Token Factory** (`nebius`): executed `236/236` zero-error deterministic PyTorch-sandbox evaluations (`301,243` tokens) across `GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash-1017` on the exact `59` unseen tasks.
- **White Circle** (`white-circle`): live 20-policy compliance audit (environment `775125a4-e084-4615-96ef-90b6a389fcc4`, `16/16` completed = `320` verdicts, `0/240` OWASP/CWE security-policy violations, `6/6` red-team recall).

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
