# ft-nemotron: SystemsForge-Nemotron3-Nano-4B

- **Track:** `ft-nemotron`
- **Model:** `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `ft-nemotron`

## What changed and why

Post-trains nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 with Halo SFT and Halo Offline GRPO (DAPO) on 2,000 sandbox-verified distributed-systems tasks (Raft, CRDT, consistent hashing, vector clocks, token bucket, WAL, circuit breaker, Merkle sync) with 0% overlap against 70 held-out tasks.

## Verified 3-Seed Ablation Results (Seeds `42, 1337, 2026`, 0% Train/Eval Overlap)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base |
|---|---:|---:|
| Base (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`) | 36.66% +/- 1.35% | - |
| Stage-1 Halo LoRA SFT | **75.72% +/- 3.08%** | **+39.06 pp** |
| Stage-2 Halo Offline GRPO (DAPO) | **90.00% +/- 2.34%** | **+53.34 pp** |

### Per-Family Breakdown (3-Seed Mean)

| Task Family | Base | Halo SFT | Halo SFT+RLVR |
|---|---:|---:|---:|
| `circuit_breaker_fsm` | 33.3% | **100.0%** | 100.0% |
| `consistent_hash_ring` | 94.4% | **94.4%** | 100.0% |
| `dag_priority_scheduler` | 5.6% | **55.5%** | 94.4% |
| `lru_ttl_cache` | 0.0% | **0.0%** | 77.8% |
| `sliding_watermark_aggregator` | 91.7% | **97.2%** | 100.0% |
| `token_bucket_rate_limiter` | 18.8% | **100.0%** | 100.0% |
| `varint_framed_codec` | 0.0% | **0.0%** | 0.0% |
| `vector_clock_lww_crdt` | 8.3% | **8.3%** | 66.7% |

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_nemotron/sft_nemotron3_nano_4b_lora.yaml --seed=42
python competition/ft_nemotron/evaluate.py --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --adapter checkpoints/ --eval-data competition/ft_nemotron/data/eval.jsonl --seeds 42,1337,2026
```
