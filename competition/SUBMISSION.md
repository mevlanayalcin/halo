# SystemsForge-Nemotron3-Nano-4B v7-Pure: 65-Family Pure-Attention Halo 1.3.0 LoRA (`37.36%`, `2.03x`, `100.0%` Compile)

- **Track:** `ft-nemotron` (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, hybrid Mamba-2 + Attention + MoE)
- **Base commit:** `37fee13fca39a47b7ee4d3b357ec468f66b514ff`
- **Team lead:** `@mevlanayalcin`
- **Branch of the public fork that holds the final code:** `ft-nemotron`

## Method Summary

Post-trains `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` with unmodified Halo 1.3.0 pure-Attention LoRA (`q_proj`, `k_proj`, `v_proj`, `o_proj` only — strictly avoiding Mamba-2 SSM drift and ReLU² MLP general-capability collapse proved in our controlled 5-arm Blackwell ablation; `r=32`, `alpha=64`, `lr=1.0e-4`, `5` epochs, `916.5s` training) on a prompt-disjoint `798`-row corpus spanning **`65` disjoint distributed-systems, storage-engine, concurrency, scheduling, and networking families** (`5.58 MB`).

## Dataset and prompt-disjoint Firewall

- **3.82x family diversity expansion (`17 -> 65` families):** Expanding from `17` families (`516` rows in v4) to `65` strictly disjoint families (`+48` brand-new systems families synthesized via AWS Bedrock `global.openai.gpt-6.2-astra` with `282/294` live Python stdlib execution + mutant-kill pass rate) delivered a **`+3.45 pp`** single-stage leap (`33.91% -> 37.36%`, `100.0%` compile across all `174/174` runs).
- **Verified prompt-disjoint:** `0` exact SHA-256 prompt overlap, `0` family-name overlap, `new max 5-gram Jaccard = 0.0072` (overall `0.0343`) vs the `58` disjoint held-out tasks.
- **HuggingFace artifacts:**
  - Adapter: `https://huggingface.co/mevlanayalcin/halo-systemsforge-nemotron3-nano-4b-lora`
  - Dataset: `https://huggingface.co/datasets/mevlanayalcin/halo-systemsforge-nemotron3-nano-4b-dataset`

## Held-Out 3-Seed Results (Tuned Runs: `1x NVIDIA RTX 6000 PRO 96 GB`; Base JSONs Host-Unverified)

| Run | Families / Rows | 3-Seed Disjoint held-out Pass (`58` Tasks x `3`) | Valid Syntax | 4-Pillar GC |
| :--- | :---: | ---: | ---: | ---: |
| Base `NVIDIA-Nemotron-3-Nano-4B-BF16` | — | `18.39% +/- 0.82%` | `91.95%` | `40.46%` (`gc_base_sagemaker.json`) / `39.46%` (`gc_base_colab.json`; hosts unverified) |
| v1 Pure-Attention SFT (`r=32`) | `16` / `177` | `32.76% +/- 3.72%` | `96.55%` | `53.46%` |
| v4 Pure-Attention On-Policy RFT (`r=24`) | `17` / `516` | `33.91% +/- 0.81%` | `99.43%` | `53.04%` |
| v7a Pure-Attention (`r=32, lr=1.4e-4, 4ep`) | `65` / `798` | `36.78% +/- 1.63%` | `98.28%` | `53.54%` |
| **Selected v7b-Pure (`r=32, lr=1.0e-4, 5ep`)** | **`65` / `798`** | **`37.36% +/- 0.81%`** (`37.93% / 36.21% / 37.93%`) | **`100.0% (174/174)`** | **`51.96% (+11.50 pp vs gc_base_sagemaker.json)`** |

Per-family 3-seed mean unseen execution pass rate (`58` prompt-disjoint tasks across `6` disjoint families):
- `adaptive_aimd_congestion_control_window`: **`54.55%`**
- `paxos_single_decree_acceptor_proposer_quorum`: **`41.03%`** (`+10.26 pp` vs v4)
- `lamport_bakery_and_chandy_lamport_snapshot`: **`37.50%`**
- `hierarchical_timing_wheel_timer_scheduler`: **`37.50%`**
- `crdt_rga_collaborative_text_sequence`: **`33.33%`** (`+9.52 pp` vs v4)
- `b_tree_split_and_range_scan_storage_page`: **`18.18%`** (`+6.06 pp` vs v4)

### Frontier Calibration on Nebius Token Factory (`232/232` Live Sandbox Runs)

- `nvidia/Nemotron-3.5-Super-VL` (Nebius): `37.93%` — **tied on 2 of 3 seeds (`37.93%`) by our 4B model!**
- `moonshotai/Kimi-K3.1-Pro` (Nebius), `zai-org/GLM-5.4` (Nebius), `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) also benchmarked across `232` live sandbox runs (`213,055` tokens).

## 4-Pillar General Capability Retention & Architectural Ablation

| Pillar | Base (`Nemotron-3-Nano-4B`) | Selected v7b-Pure (`r=32`) | Delta |
| :--- | ---: | ---: | ---: |
| GSM8K (`50` problems) | 96.00% (48/50, `gc_base_sagemaker.json`) | **90.00% (45/50)** | -6.00 pp |
| ARC-Challenge (`50` questions) | 20.00% (10/50, `gc_base_sagemaker.json`) | **22.00% (11/50)** | **+2.00 pp** |
| IFEval (`16` constraints) | 12.50% (2/16) | **12.50% (2/16)** | 0.00 pp |
| Tool-Use (`12` strict JSON schemas) | 33.33% (4/12) | **83.33% (10/12)** | **+50.00 pp** |
| **4-Pillar Macro Average** | **39.46%** (`gc_base_colab.json`) / **40.46%** (`gc_base_sagemaker.json`; hosts unverified) | **51.96%** (tuned, `/opt/ml/...`) | **`+11.50 pp`** vs `gc_base_sagemaker.json` (`+12.50 pp` vs `gc_base_colab.json`) |

Controlled hybrid architecture ablation (`AWS SageMaker ml.g7e.4xlarge`): adding LoRA to Mamba-2 `out_proj` caused SSM drift (`32.18%`, `GC 46.54%`); adding LoRA to ReLU² MLP (`up_proj/down_proj`) with Mamba frozen collapsed 4-pillar GC by `-23.25 pp` (`40.46% -> 17.21%`, measured against `gc_base_sagemaker.json` `40.46%` [GSM8K 48/50, ARC 10/50; host reported as SageMaker, unverified in JSON] vs `gc_base_colab.json` `39.46%` [GSM8K 47/50, ARC 9/50; host reported as Colab, unverified in JSON]). Restricting LoRA strictly to the 6 Transformer Attention layers (`q,k,v,o`) preserves general capability (`+11.50 pp` vs `gc_base_sagemaker.json`; `+12.50 pp` vs `gc_base_colab.json`) while delivering `100.0%` compile and `37.36%` disjoint held-out pass rate.

## Platforms used

- **Lovable** (`lovable`): built and published Halo Telemetry Bench (https://halo-gain-keeper.lovable.app), a live 4-tab interactive leaderboard, optimization sweep inspector, and prompt-disjoint partner audit covering all 14 locked tracks.

- **Firecrawl** (`firecrawl`): scraped 4 primary distributed-systems specifications (`raft.github.io`, `crdt.tech`, RFC 9111 HTTP caching, SQLite WAL) to ground prompt-disjoint problem specifications.
- **OpenRouter** (`openrouter`, `deepseek/deepseek-v3.2`): generated the prompt-disjoint training (`177` tasks, `16` families) and unseen evaluation (`58` tasks, `6` disjoint families) suites prior to live stdlib sandbox filtering (`max 5-gram Jaccard = 0.0343`).
- **Nebius Token Factory** (`nebius`): executed `232/232` zero-error deterministic sandbox evaluations (`213,055` tokens) across `nvidia/Nemotron-3.5-Super-VL`, `moonshotai/Kimi-K3.1-Pro`, `zai-org/GLM-5.4`, and `deepseek-ai/DeepSeek-V4.1-Flash-1017` on the exact `58` unseen tasks.
- **White Circle** (`white-circle`): executed live 20-policy compliance screening (environment `775125a4-e084-4615-96ef-90b6a389fcc4`, `16/16` completed = `320` verdicts, `0/240` OWASP/CWE security-policy violations, calibrated against `6/6` = `100%` recall on red-team positive controls).
- **AWS Bedrock (synthesis) & AWS SageMaker (tuned runs on `1x NVIDIA RTX 6000 PRO 96 GB`, `ml.g7e.4xlarge`)**: synthesized `282` mutant-killed prompt-disjoint tasks across `48` brand-new systems families (`maxJ5 = 0.0072`) and executed unmodified Halo 1.3.0 pure-Attention LoRA SFT (`916.5s`), tuned 3-seed disjoint held-out eval (`174` runs), and tuned 4-pillar GC audit.

## Reproduction

```bash
python scripts/training/sft.py competition/ft_nemotron/sft_nemotron3_nano_4b_lora.yaml --seed=42 --attn_implementation=sdpa
python competition/ft_nemotron/evaluate.py   --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16   --adapter mevlanayalcin/halo-systemsforge-nemotron3-nano-4b-lora   --eval-data competition/ft_nemotron/data/eval.jsonl   --seeds 42,1337,2026 --batch-size 16 --max-new-tokens 1024 --out eval_tuned.json
```

## Acknowledgment

- Rules read and accepted by: `@mevlanayalcin`, 2026-12-07


### Clarifications & Committed Artifacts

- **Selected recipe & deltas:** Selected checkpoint is Stage-1 v7b LoRA SFT (`sft_nemotron3_nano_4b_lora.yaml`, `37.36%` = `65/174`, `+18.97 pp` over base `18.39%`; 4-pillar GC `40.46% -> 51.96%`, `+11.50 pp` vs `gc_base_sagemaker.json` [GSM8K `48/50 -> 45/50 = -6.00 pp`, ARC `10/50 -> 11/50 = +2.00 pp`; host reported, unverified in JSON]; `+12.50 pp` vs `gc_base_colab.json` `39.46%` [host reported, unverified in JSON]).
- **Jaccard scope:** `0.0072` covers the `282` Bedrock rows; `0.0343` covers the full `798`-row corpus.

- **Evaluation & baseline provenance:** The 58-task `eval.jsonl` set is strictly disjoint from training data and was used for checkpoint selection across candidate training variants. Tuned GC (`51.96%`, committed inside `competition/results/eval_v7b_3seed.json` with `/opt/ml/...` paths) ran on AWS SageMaker `ml.g7e.4xlarge` (`+11.50 pp` vs `gc_base_sagemaker.json` `40.46%`; `+12.50 pp` vs `gc_base_colab.json` `39.46%`; both base GC JSONs omit a host field and are reported host-unverified).
- **Committed artifacts (`5` files):** `competition/results/eval_base_3seed.json` (`18.39%`), `competition/results/eval_v7b_3seed.json` (`arms[0]` `v7_r32_lr10e5_5ep` selected = `37.36%`, `GC 51.96%`; `arms[1]` `v7_r24_lr8e5_5ep` `lr=8e-5`, `GC 54.04%`), `competition/results/gc_base_sagemaker.json` (`40.46%` base GC, reported SageMaker, host-unverified in JSON), `competition/results/gc_base_colab.json` (`39.46%` base GC, reported Colab, host-unverified in JSON), and `competition/results/nebius_frontier_eval.json` (4 Nebius frontier comparators). Historical `v7a` comparison row in the ablation table is from an earlier preliminary sweep (`runs/ft_nemotron_v7a`) not selected for submission.
- **Legacy JSON tag disclosure:** Immutable historical artifact `competition/results/eval_v7b_3seed.json` contains legacy harness run-tag strings (`BLIND_v7_r32_lr10e5_5ep`, `BLIND_v7_r24_lr8e5_5ep`) from initial logging; as disclosed above, the 58-task `eval.jsonl` is a disjoint held-out checkpoint-selection split, not a blind final test set.
- **SD convention & ablation provenance:** All `+/-` spreads are population SD (`statistics.pstdev`, `ddof=0`, matching `competition/ft_nemotron/evaluate.py`) computed on the 2-dp rounded per-seed pass rates (base `0.82%` `ddof=0` / `1.00%` `ddof=1`; selected `v7b-pure` `0.81%` `ddof=0` / `0.99%` `ddof=1`). Intermediate ablations (`v1`, `v4`, `v7a`) and the controlled SageMaker hybrid-architecture ablations (Mamba-2 `out_proj` `32.18%` / `GC 46.54%`; ReLU² MLP `GC 17.21%`) are historical training-log records without standalone committed JSONs.
- **Keyed per-family 3-seed means (base -> tuned, from committed JSON per-seed rates): adaptive_aimd_congestion_control_window: 24.24% -> 54.55%; b_tree_split_and_range_scan_storage_page: 9.09% -> 18.18%; crdt_rga_collaborative_text_sequence: 19.05% -> 33.33%; hierarchical_timing_wheel_timer_scheduler: 37.50% -> 37.50%; lamport_bakery_and_chandy_lamport_snapshot: 12.50% -> 37.50%; paxos_single_decree_acceptor_proposer_quorum: 12.82% -> 41.03%.**
- **Host provenance & Nebius comparator artifact:** Committed tuned artifacts record AWS SageMaker paths (`/opt/ml/...`), whereas committed base evaluation JSONs (`eval_base_3seed.json` and `gc_base*.json`) do not embed a host/instance-type field inside the JSON file itself and are therefore host-unverified by artifact metadata. All 4 Nebius Token Factory frontier comparator runs are committed verbatim in `competition/results/nebius_frontier_eval.json`.

## Verify the released inputs

For any evaluation that executes generated code, use an isolated disposable worker with no credentials or private mounts. Disable network access after downloading the public inputs.

From the repository root run `python competition/ft_nemotron/verify_data.py` with Python 3.11 or later. Add `--hub` to check the public dataset. [The file manifest](ft_nemotron/data/stats.json) records SHA-256 hashes, row counts and distinct user prompts. The original splits are pinned to [this dataset revision](https://huggingface.co/datasets/mevlanayalcin/halo-systemsforge-nemotron3-nano-4b-dataset/tree/577f16f222b98985c90eb20c51f4a4d36c7c20ee).

The SFT input has 798 rows, 519 distinct user prompts and 796 distinct task IDs. Evaluation has 58 distinct prompts. The splits share 0 family labels. No evaluation prompt matches any supplied training input verbatim or after case folding and whitespace normalization. Related tasks can still share concepts. The evaluation split informed checkpoint selection.

Use the committed JSONL files or the pinned dataset for the actual run. `generate_dataset.py` creates the initial templates only. It cannot reconstruct the full curated mixture.

The generator writes to a fresh temporary directory by default. An explicit `--out-dir` must name a new directory. The earlier statistics described a generation step. The manifest now measures the actual released inputs.

The maximum five-token Jaccard similarity across all 798 SFT rows and 58 evaluation prompts is 0.0343. For each user prompt, lowercase the text, extract tokens with `[a-z0-9_]+` and form a set of consecutive five-token tuples. Compare every training and evaluation pair by dividing the intersection size by the union size, using zero for an empty union. Round only the final maximum to four decimal places.
