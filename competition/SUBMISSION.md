# ft-hf: KernelForge-Qwen3-4B

- **Track:** `ft-hf`
- **Model:** `Qwen/Qwen3-4B-Instruct-2507`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `ft-hf`

## What changed and why

Post-trains Qwen/Qwen3-4B-Instruct-2507 with Halo SFT and Halo Offline GRPO (DAPO, chunked logprobs) on 2,400 execution-verified PyTorch/autograd/attention/loss kernel tasks with 0% SHA-256 overlap against 163 held-out sandbox eval tasks.

## Verified 3-Seed Ablation Results (Seeds `42, 1337, 2026`, 0% Train/Eval Overlap)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base |
|---|---:|---:|
| Base (`Qwen/Qwen3-4B-Instruct-2507`) | 16.97% +/- 0.36% | - |
| Stage-1 Halo LoRA SFT | **100.00% +/- 0.00%** | **+83.03 pp** |
| Stage-2 Halo Offline GRPO (DAPO) | Skipped (480/480 = 100.0% rollout pass; 0 variance groups) | - |

### Per-Family Breakdown (3-Seed Mean)

| Task Family | Base | Halo SFT | Halo SFT+RLVR |
|---|---:|---:|---:|
| `attention_gqa_sink_rope` | 0.0% | **100.0%** | 100.0% (no-op) |
| `block_scaled_quant` | 40.0% | **100.0%** | 100.0% (no-op) |
| `chunked_loss_logprobs` | 1.3% | **100.0%** | 100.0% (no-op) |
| `custom_autograd_act` | 22.2% | **100.0%** | 100.0% (no-op) |
| `custom_autograd_norm` | 0.0% | **100.0%** | 100.0% (no-op) |
| `kernel_parity_bugfix` | 29.2% | **100.0%** | 100.0% (no-op) |
| `moe_routing_dispatch` | 47.1% | **100.0%** | 100.0% (no-op) |
| `packed_doc_isolation` | 17.6% | **100.0%** | 100.0% (no-op) |

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_hf/sft_qwen3_4b_lora.yaml --seed=42
python competition/ft_hf/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/ --eval-data competition/ft_hf/data/eval.jsonl --seeds 42,1337,2026
```
