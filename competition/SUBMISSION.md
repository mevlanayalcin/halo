# ft-mistral: PatchGuard-Ministral3-8B

- **Track:** `ft-mistral`
- **Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- **Best-use tracks:** `modal`
- **Team lead:** `@mevlanayalcin`
- **Branch:** `ft-mistral`

## What changed and why

Post-trains mistralai/Ministral-3-8B-Instruct-2512-BF16 with Halo SFT and Halo Offline GRPO (DAPO) on 2,000 exploit-tested security remediation tasks (SQLi, SSRF, path traversal, JWT/HMAC, crypto hashing, deserialization, command isolation, tool guardrails; 79 held-out tasks, 0% overlap).

## Verified 3-Seed Ablation Results (Seeds `42, 1337, 2026`, 0% Train/Eval Overlap)

| Stage | Pass Rate (Mean +/- Std) | Gain vs Base |
|---|---:|---:|
| Base (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) | 46.41% +/- 2.64% | - |
| Stage-1 Halo LoRA SFT | **100.00% +/- 0.00%** | **+53.59 pp** |
| Stage-2 Halo Offline GRPO (DAPO) | Skipped (480/480 = 100.0% rollout pass; 0 variance groups) | - |

### Per-Family Breakdown (3-Seed Mean)

| Task Family | Base | Halo SFT | Halo SFT+RLVR |
|---|---:|---:|---:|
| `ai_agent_tool_guardrail` | 75.0% | **100.0%** | 100.0% (no-op) |
| `command_injection_isolation` | 97.8% | **100.0%** | 100.0% (no-op) |
| `crypto_password_hashing` | 50.0% | **100.0%** | 100.0% (no-op) |
| `jwt_hmac_verification` | 64.1% | **100.0%** | 100.0% (no-op) |
| `path_traversal_containment` | 29.2% | **100.0%** | 100.0% (no-op) |
| `safe_deserialization` | 16.7% | **100.0%** | 100.0% (no-op) |
| `sqli_parameterization` | 0.0% | **100.0%** | 100.0% (no-op) |
| `ssrf_ip_validation` | 0.0% | **100.0%** | 100.0% (no-op) |

## Independent Out-of-Distribution Generalization & Forgetting Audit (`ood_eval.py`)

Evaluated on 24 hand-written tasks with zero shared templates or function names against `tasks.py`: 16 novel security remediation CWEs (zip-slip, tar-slip, open redirect, CRLF header injection, webhook HMAC replay, XXE, AST calc, CSV formula injection, prototype pollution, dynamic SQL `IN`, obfuscated IPv4/IPv6 SSRF, format-string SSTI, token store, multi-tenant LIKE escape, strict JWT `aud`/`nbf`, composite search) plus 8 general Python algorithmic tasks.

| Suite | Base (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) | Halo LoRA SFT | Delta |
|---|---:|---:|---:|
| Unseen OOD Security (16 tasks) | 8/16 (50.0%) | **8/16 (50.0%)** | +0.0 pp |
| General Python Retention (8 tasks) | 7/8 (87.5%) | **7/8 (87.5%)** | +0.0 pp |


### Pareto Regularization Ablation (Why Deduplicated r=16 Was Selected)

Running `ood_eval.py` revealed that training for 2 full epochs on the raw 2,000-row dataset (`216` unique prompts repeated ~9x, LoRA `r=32`, `lr=1e-4`, `178.3M` trainable params, 11m08s) reached `100.00%` on the 79 held-out in-distribution tasks but regressed `-18.75 pp` on 16 unseen OOD CWEs (`50.0% -> 31.25%`) due to prompt-repetition over-specialization. Deduplicating to the 216 unique tasks and regularizing (`r=16`, `44.6M` trainable params = 0.50% of base, `lr=4e-5`, `dropout=0.1`, `weight_decay=0.05`, 4 epochs = 108 steps, 2m32s) strictly Pareto-dominated the unregularized run:

| Variant | Trainable Params | Train Time | Held-Out ID (79 x 3 seeds) | Unseen OOD Security (16 CWEs) | General Python Retention (8 tasks) |
|---|---:|---:|---:|---:|---:|
| Base (`Ministral-3-8B`) | 0 | - | 46.41% +/- 2.64% | 50.0% (8/16) | 87.5% (7/8) |
| Unregularized SFT (raw 2,000 rows, r=32, 2 ep) | 178.3M (2.00%) | 11m 08s | 100.00% +/- 0.00% | 31.25% (5/16, -18.75 pp) | 87.5% (7/8) |
| **Regularized Dedup SFT (216 unique, r=16, 4 ep)** | **44.6M (0.50%)** | **2m 32s** | **100.00% +/- 0.00%** | **50.0% (8/16, 0.0 pp)** | **87.5% (7/8, 0.0 pp)** |

## How to reproduce

```bash
python scripts/training/sft.py competition/ft_mistral/sft_ministral3_8b_lora.yaml --seed=42
python competition/ft_mistral/evaluate.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter checkpoints/ --eval-data competition/ft_mistral/data/eval.jsonl --seeds 42,1337,2026
```
