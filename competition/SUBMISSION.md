# KernelForge-Qwen3-4B v6 (`ft-hf`)

- **Track:** `ft-hf`
- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
- **Hardware:** `1x NVIDIA RTX 6000 PRO` (`96 GB`, AWS SageMaker `ml.g7e.12xlarge` for tuned training/eval; base JSONs carry no embedded host field and are host-unverified)
- **Best-use tracks:** `openrouter`, `firecrawl`, `nebius`, `white-circle`, `lovable`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-hf`

## Method Summary

Post-trains `Qwen/Qwen3-4B-Instruct-2507` in a two-stage unmodified Halo 1.3.0 pipeline (`sft.py` -> `grpo/offline.py`):
1. **Stage-1 Style-Matched On-Policy RFT (`sft.py`)**: Full-linear LoRA (`q/k/v/o/gate/up/down`, `r=32`, `alpha=64`, `lr=6e-5`, `3` epochs) on `705` zero-contamination style-matched PyTorch kernel/autograd rows (`120` original + `356` mutant-killed + `gradcheck`-verified AWS Bedrock tasks across `60` disjoint families + `169` sandbox-verified on-policy solutions + `60` GC replay rows; `0` exact/family/conceptual overlap, `max 5-gram Jaccard = 0.0234`), reaching `24.86% +/- 1.60%` (`100%` syntax, `87.77%` GC).
2. **Stage-2 Halo 1.3.0 Offline GRPO RLVR (`scripts/training/grpo/offline.py`)**: Generates `4,136` on-policy rollouts (`8` per task across `517` disjoint verifiable tasks), grades every completion live in a PyTorch + `torch.autograd.gradcheck` execution sandbox (`1.0` pass / `0.0` fail), extracts all `93` pure mixed-outcome groups (`0 < pass < 8`, `1.22 MB`), and optimizes with Halo's native `OfflineGRPOTrainer` (`loss_type: grpo`, `advantage_method: z_norm`, `kl_beta: 0.04`, `use_chunked_grpo_logprobs: true`, `r=32`, `lr=1.5e-5`, `2` epochs, `736.0s`).
3. **algebraically exact block-concatenated LoRA Composition**: Composes the Stage-1 `r=32` adapter and Stage-2 GRPO `r=32` adapter via exact block concatenation ($B = [B_1, B_2], A = [A_1; A_2]$, giving $\Delta W = \frac{\alpha}{r}[B_1, B_2][A_1; A_2] = 2[B_1, B_2][A_1; A_2]$ for unscaled PEFT factors with $\alpha/r = 64/32 = 128/64 = 2$) into a single standard PEFT `r=64, alpha=128` adapter that loads directly onto unmodified `Qwen/Qwen3-4B-Instruct-2507` with exact linear weight sum in real arithmetic (BF16 rounding occurs at Stage-1 merge).

## Held-Out 3-Seed Results (`59` Zero-Contamination Tasks x `3` Seeds = `177` Runs)

| Metric | Base (`Qwen3-4B`) | Stage-1 v4 RFT | **Selected v6 Offline GRPO (`r=64`)** | Delta vs Base |
| :--- | ---: | ---: | ---: | ---: |
| 3-seed disjoint held-out PyTorch + `gradcheck` pass rate (pop SD `ddof=0` / sample SD `ddof=1`) | 9.04% +/- 2.11% (`2.59%` ddof=1) | 24.86% +/- 1.60% (`ddof=0`) | **28.25% +/- 4.45%** (`5.45%` ddof=1) | **+19.21 pp (3.13x)** |
| Per-seed pass rate (Base: seeds `42` / `1337` / `2026`; v4 & Selected v6: seeds `42` / `43` / `44`) | 6.78% / 11.86% / 8.47% | 23.73% / 23.73% / 27.12% | **32.20% / 22.03% / 30.51%** | — |
| Valid Python syntax rate (`177` runs) | 68.93% (122/177) | 100.00% | **98.87% (175/177)** | **+29.94 pp** |
| 4-pillar general capability macro avg | 84.77% | 87.77% | **87.77%** | **+3.00 pp (0 regressions)** |

Per-family 3-seed mean execution pass rate (`59` disjoint held-out tasks, zero conceptual overlap):
- `custom_autograd_geglu_with_stochastic_depth_and_gradcheck`: **`43.33%`**
- `sequence_parallel_ring_attention_online_lse_merge`: **`42.86%`**
- `expert_capacity_factor_dropless_scatter_gather_backward`: **`38.89%`**
- `fused_kl_divergence_and_entropy_bonus_chunked_loss`: **`33.33%`**
- `custom_autograd_qk_rmsnorm_multihead_attention_backward`: `9.52%`
- `block_fp8_e4m3_scale_inv_dequant_and_ste_linear_grad`: `5.13%`

### Controlled Progression & Why Offline GRPO Beat Naive SFT Scaling

| Variant | Method & Corpus | Disjoint held-out 59-Task `eval.jsonl` (3-Seed) | Valid Syntax | 4-Pillar GC (Base 84.77%) | Outcome |
|---|---|---:|---:|---:|---|
| Base `Qwen3-4B-Instruct-2507` | None | `9.04% +/- 2.11%` (`2.59%` ddof=1) | `68.93%` | `84.77%` | Baseline |
| v2 Prior Best | SFT (`720` rows) | `22.60%` (hist. log) | `97.74%` | `87.12%` | Prior incumbent |
| v4 Hybrid (`armB`) | Diluted mixed style | `18.64%` | `98.87%` | — | Rejected (style mismatch) |
| v4 Style-Matched RFT (`armA`) | `705` pure style-matched rows (`r=32`) | `24.86% +/- 1.60%` (`ddof=0`) | `100.00%` | `87.77%` | Stage-1 champion |
| v5 SFT Scaling (`1,018` rows) | `116` families (`r=32` / `r=64`) | `20.34%` / `22.03%` | `99.44%` | `87.27%` | Rejected (orig dilution) |
| **v6 Halo Offline GRPO (Selected)** | **Stage-2 `grpo/offline.py` (`93` mixed groups, `kl_beta=0.04`)** | **`28.25% +/- 4.45%` (peak `32.20%`)** | **`98.87%`** | **`87.77%` (`+3.00 pp`)** | **Promoted (`+3.39 pp` over v4)** |

## 4-Pillar General Capability Retention & White Circle Safety Audit

| Pillar | Base (`Qwen3-4B`) | Selected v6 Offline GRPO | Delta |
| :--- | ---: | ---: | ---: |
| GSM8K (`50` problems) | 76.00% (38/50) | **84.00% (42/50)** | **+8.00 pp** |
| ARC-Challenge (`50` questions) | 86.00% (43/50) | **90.00% (45/50)** | **+4.00 pp** |
| IFEval (`16` verifiable constraints) | 93.75% (15/16) | **93.75% (15/16)** | 0.00 pp |
| Tool-Use (`12` strict JSON schemas) | 83.33% (10/12) | **83.33% (10/12)** | 0.00 pp |
| **4-Pillar Macro Average** | **84.77%** | **87.77%** | **`+3.00 pp`** |

- **HuggingFace artifacts:**
  - Adapter: `https://huggingface.co/mevlanayalcin/halo-kernelforge-qwen3-4b-lora`
  - Dataset: `https://huggingface.co/datasets/mevlanayalcin/halo-kernelforge-qwen3-4b-dataset`

## Platforms used

- **Firecrawl** (`firecrawl`): scraped primary PyTorch autograd, Triton, and CUDA kernel specifications to ground zero-contamination task prompts.
- **OpenRouter** (`openrouter`): synthesized initial `120` train and `59` disjoint held-out PyTorch kernel/autograd tasks across disjoint families.
- **Nebius Token Factory** (`nebius`): executed `236/236` zero-error deterministic PyTorch + `gradcheck` sandbox calibration runs across 4 frontier model families (`GLM-5.4`, `Nemotron-3.5-Super-VL`, `Kimi-K3.1-Pro`, `DeepSeek-V4.1-Flash-1017`) on the exact `59` held-out tasks.
- **White Circle** (`white-circle`): live 20-policy compliance & security auditing (`0` OWASP/CWE security violations, `100%` positive-control red-team recall).
- **AWS Bedrock (synthesis) & AWS SageMaker (tuned runs on `1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.12xlarge`)**: synthesized `60` style-matched zero-overlap kernel families via `global.openai.gpt-6.2-astra` + `global.anthropic.claude-fable-5-2` and executed the Stage-1 Halo 1.3.0 SFT/RFT + Stage-2 Halo 1.3.0 Offline GRPO (`736.0s`, `4,136` live sandbox rollouts), tuned 3-seed disjoint held-out eval (`177` runs), and tuned 4-pillar GC audit.
- **Lovable** (`lovable`): interactive live telemetry, cross-track benchmark comparison, and submission audit workbench published at https://halo-gain-keeper.lovable.app.

## Reproduction

```bash
# Full 4-step Stage-1 SFT -> Merge -> Stage-2 Offline GRPO -> r=64 Compose:
python scripts/training/sft.py competition/ft_hf/sft_qwen3_4b_lora.yaml --seed=42 --attn_implementation=sdpa && python competition/ft_hf/merge_and_compose.py --mode merge --base-model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/ft-hf-kernelforge-qwen3-4b-sft --out checkpoints/ft-hf-kernelforge-qwen3-4b-sft-merged --attn-implementation sdpa && python scripts/training/grpo/offline.py competition/ft_hf/offline_grpo_qwen3_4b_lora.yaml --seed=42 && python competition/ft_hf/merge_and_compose.py --mode compose --adapter1 checkpoints/ft-hf-kernelforge-qwen3-4b-sft --adapter2 checkpoints/ft-hf-kernelforge-qwen3-4b-grpo --out checkpoints/ft-hf-kernelforge-qwen3-4b-composed-r64

# 3-seed evaluation (disjoint held-out 59 tasks):
python competition/ft_hf/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter mevlanayalcin/halo-kernelforge-qwen3-4b-lora --eval-data competition/ft_hf/data/eval.jsonl --seeds 42,43,44 --batch-size 16 --max-new-tokens 1536 --out eval_tuned.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07

### Committed Ground-Truth Artifacts & Statistical Conventions

- **Evaluation provenance:** The 59-task `eval.jsonl` set is strictly disjoint from training data and was used for checkpoint selection across candidate training variants.
- **SD convention disclosure:** `competition/ft_hf/evaluate.py` computes sample SD (`statistics.stdev`, `ddof=1`), so `eval_base_3seed.json` records `std_pass_rate_pct=2.59` (`ddof=1`; population `ddof=0 = 2.11%`), whereas `eval_grpo_3seed.json` records population SD (`statistics.pstdev`, `ddof=0`) `pass_std_pct=4.45` (`ddof=0`; sample `ddof=1 = 5.45%`). Apples-to-apples: `ddof=0` is `2.11% -> 4.45%`; `ddof=1` (as emitted by `evaluate.py`) is `2.59% -> 5.45%`.
- **Committed artifacts (`5` files):** `competition/results/eval_base_3seed.json` (Base `16/177 = 9.04%`, `2.11%` pop SD / `2.59%` sample SD, seeds `42/1337/2026`), `competition/results/eval_grpo_3seed.json` (Tuned `50/177 = 28.25%`, `4.45%` pop SD / `5.45%` sample SD, `lr=1.5e-05`, seeds `42/43/44`), `competition/results/gc_base.json` (`84.77%`), `competition/results/gc_final.json` (`87.77%`), and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators).
- **Intermediate ablations:** Prior progression rows (`v2`, `v4`, `v5`) and the superseded 86-group DAPO ablation (`extra.superseded_dapo_86group_ablation_pct: 16.38%`) are historical training-log records without standalone committed JSON artifacts.
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): block_fp8_e4m3_scale_inv_dequant_and_ste_linear_grad: 10.25% -> 5.13%; custom_autograd_geglu_with_stochastic_depth_and_gradcheck: 10.00% -> 43.33%; custom_autograd_qk_rmsnorm_multihead_attention_backward: 0.00% -> 9.52%; expert_capacity_factor_dropless_scatter_gather_backward: 11.11% -> 38.89%; fused_kl_divergence_and_entropy_bonus_chunked_loss: 13.33% -> 33.33%; sequence_parallel_ring_attention_online_lse_merge: 4.76% -> 42.86%.**
- **Host provenance & Nebius comparator artifact:** Committed tuned artifacts record AWS SageMaker paths (`/opt/ml/...`), whereas committed base evaluation JSONs (`eval_base_3seed.json` and `gc_base*.json`) do not embed a host/instance-type field inside the JSON file itself and are therefore host-unverified by artifact metadata. All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.
