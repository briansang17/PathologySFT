# Why Direct Preference Optimization (DPO) Is Not Used in PathologySFT

**Status:** Archived (Removed from the primary training pipeline)  
**Archive Location:** `experiments/archived/dpo/`  
**Legacy Implementation (kept importable for unit tests only):** `src/training/train_dpo.py`, `src/training/dpo_loss.py`  
**Archived Configs:** `experiments/archived/dpo/dpo.yaml`, `experiments/archived/dpo/dpo_gemma3_ceoa.yaml`  
**Historical Results Preserved At:** `results/mac_ablation_suite/ablation_report.md`, `results/gemma3_1b_sft_dpo/`, `results/qwen25_15b_sft_dpo/`, `results/llama32_1b_sft_dpo/`

---

## 1. What DPO Was Intended to Accomplish

After v1 LoRA SFT (`e1_gemma3_ceoa`), summary fact coverage improved over base models, but two failure modes persisted:
1. **Unsupported numbers** (`unsupported_number_rate` rose from `0.007` base to `0.048`–`0.107` SFT).
2. **False `"Not documented"` omissions** (listing findings present in the report under `Not documented:`).

DPO was hypothesized to suppress both failure modes by optimizing the SFT policy against synthetic `(chosen, rejected)` preference pairs (`data/preferences_ceoa_summary/`, 1,700 train / 300 valid) using a cached-reference Bradley-Terry loss (`beta = 0.1`) so only one 4-bit model needed to be resident on a 16 GB Apple M1.

---

## 2. Experiments Performed & Training Configurations

Executed locally on Apple M1 (16 GB unified memory, MLX 0.32.5 / MLX-LM 0.32.2) in `results/mac_ablation_suite/`:

| Experiment | Base Model | SFT Init | Pref Dir | `max_seq_length` | Pairs Kept / Total | LR | `beta` | LoRA | Train Final Loss | Train Pref Acc | Peak Mem |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `gemma3_1b_sft_dpo` | `mlx-community/gemma-3-1b-it-qat-4bit` | `gemma3_1b/sft` | `data/preferences_ceoa_summary` | 512 | **361 / 1,700** (78.8% dropped) | `1e-5` | `0.1` | r=8, L=8, s=20 | `0.0115` | **`0.983`** | 9.14 GB |
| `qwen25_15b_sft_dpo` | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | `qwen25_15b/sft` | `data/preferences_ceoa_summary` | 512 | **336 / 1,700** (80.2% dropped) | `1e-5` | `0.1` | r=8, L=8, s=20 | `0.0022` | **`0.985`** | 8.45 GB |
| `llama32_1b_sft_dpo` | `mlx-community/Llama-3.2-1B-Instruct-4bit` | `llama32_1b/sft` | `data/preferences_ceoa_summary` | 512 | 334 / 1,700 cached (train halted) | `1e-5` | `0.1` | r=8, L=8, s=20 | — | — | 1.66 GB (ref) |

---

## 3. Evaluation Results & Measured Regressions

Evaluated on the same `n = 250` internal-test summary pool (`results/mac_ablation_suite/ablation_report.md`, repaired rule silver labels):

| Run | Silver Fact Cov | ROUGE-L | Clinical Fact Cov | Omission Rate ↓ | Unsupported # Rate ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemma3_1b_base` | 0.485 | 0.098 | 0.661 | 0.339 | 0.004 |
| `gemma3_1b_sft` | **0.630** | **0.651** | **0.683** | **0.317** | 0.078 |
| `gemma3_1b_sft_dpo` | **0.477** (-0.153) | **0.437** (-0.214) | **0.443** (-0.240) | **0.557** (+0.240) | **0.093** (+0.015) |
| `qwen25_15b_base` | 0.503 | 0.111 | 0.644 | 0.356 | 0.001 |
| `qwen25_15b_sft` | **0.686** | **0.666** | **0.771** | **0.229** | 0.065 |
| `qwen25_15b_sft_dpo` | **0.101** (-0.585) | **0.167** (-0.499) | **0.156** (-0.615) | **0.844** (+0.615) | **0.093** (+0.028) |

### Per-Field Silver Coverage Collapse

| Run | `histologic_grade` | `tumor_size` | `lymph_nodes_pos` | `margins` | `LVI` | `PNI` | `histology` | `laterality` | `stage` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma3_1b_sft` | 0.651 | 0.217 | 0.435 | 0.663 | 0.623 | 0.069 | 0.808 | 0.873 | 0.250 |
| `gemma3_1b_sft_dpo` | **0.023** | **0.084** | 0.891 | **0.000** | 0.812 | **0.034** | 0.775 | 0.786 | **0.050** |
| `qwen25_15b_sft` | 0.686 | 0.169 | 0.522 | 0.640 | 0.710 | 0.448 | 0.918 | 0.921 | 0.100 |
| `qwen25_15b_sft_dpo` | **0.035** | **0.012** | **0.087** | **0.034** | **0.072** | **0.103** | **0.258** | **0.032** | 0.200 |

---

## 4. Root-Cause Diagnosis: Why DPO Failed

1. **Classic Training-Loss vs. Task-Performance Divergence:** Both DPO runs achieved `98.3%–98.5%` preference accuracy and near-zero loss (`0.0022–0.0115`), yet **degraded every single primary evaluation metric** — including `unsupported_number_rate`, the exact metric DPO was supposed to improve.
2. **Severe Length Filtering Bias (`max_seq_length: 512`):** To fit in 16 GB unified memory, DPO dropped **79%–80%** of preference pairs (`1,339–1,366 / 1,700`), leaving only ~336–361 atypically short reports and causing severe distribution shift and overfitting.
3. **Synthetic Negative Shortcuts:** Synthetic negative edits (e.g., deleting a line or perturbing a single number) are trivially distinguishable from chosen outputs via surface length/formatting cues, allowing the policy to minimize Bradley-Terry loss by collapsing generation diversity rather than learning clinical faithfulness.
4. **Better, Simpler Alternatives Exist:** In v3, **CueTrim context + compact targets + quote masking + balanced states + deterministic verifier-weighted voting** improved verified extraction F1 from `0.222 → 0.480`, cut raw hallucinations 6× (`0.363 → 0.061`), and raised uncertainty macro-F1 from `0.224 → 0.604` — with zero preference-optimization instability.

---

## 5. What Evidence Would Justify Reconsidering DPO

DPO should **not** be reintroduced unless all of the following conditions are met simultaneously:
1. Preference pairs are constructed from **real on-policy model outputs** (e.g., verifier-accepted vs. verifier-rejected samples from v3 `self_consistency.py`), not synthetic string edits.
2. Full `max_seq_length >= 1024` (with CueTrim context) retains >90% of preference pairs without length-selection bias.
3. A controlled experiment on `TCGA-242 dev` demonstrates a statistically significant gain (95% patient-cluster bootstrap CI excluding 0) in **verified extraction F1, balanced accuracy, or macro-F1** over the best SFT + verifier baseline without regressing any category or increasing unsupported extractions.
