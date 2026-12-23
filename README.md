# PathologySFT

Reproducible, text-only Small Language Model (SLM) pipeline that converts unstructured surgical pathology reports into **structured, evidence-grounded, clinically meaningful JSON** for downstream research and statistical analysis. Designed and verified for an **Apple Mac M1 (16 GB unified memory)** using **MLX / MLX-LM** (with full CPU fallback for preprocessing, deterministic extraction, verification, evaluation, and testing).

Raw pathology reports are stored locally under `data/raw/` and ignored by git.

---

## Primary Workflow (v3 Active Pipeline)

Single documented entry point:

```bash
# Run data-quality/leakage audit + SFT dry-run + dev evaluation & error analysis
.venv/bin/python scripts/run_pipeline.py --config configs/pipeline.yaml

# Run individual stages
.venv/bin/python scripts/prepare_data.py --audit-only
.venv/bin/python scripts/train.py --config configs/v3/sft_v3_multitask_seed42.yaml            # dry-run
.venv/bin/python scripts/train.py --config configs/v3/sft_v3_multitask_seed42.yaml --execute  # Apple M1 MLX LoRA
.venv/bin/python scripts/evaluate.py --split dev                                              # internal validation
.venv/bin/python scripts/evaluate.py --split final --error-system v3_seed42_vote5             # locked final evaluation
```

Full end-to-end v3 round orchestrator (resumable across Metal checkpoints):

```bash
PYTHONPATH=src .venv/bin/python -m training.run_v3_round --execute
```

---

## Key Measured Results (`TCGA-242` Expert Gold, `final` split, `n = 119`)

| System | Verified Ext F1 | Parse Valid | QA Bal. Acc | Summary Fact F1 | Uncertainty Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemma_base` (Gemma-3-1B 4-bit) | 0.000 | 0.496 | 0.275 | 0.423 | 0.186 |
| `e1_gemma3_ceoa` (v1 LoRA SFT) | 0.222 | 0.899 | 0.508 | 0.464 | 0.224 |
| `v2_multitask_seed42` (v2, 240 iters) | 0.000 | 0.017 | 0.507 | 0.680 | 0.351 |
| **`v3_seed42_greedy`** (v3 LoRA SFT) | **0.388** | **1.000** | 0.539 | 0.566 | 0.598 |
| **`v3_seed2026_greedy`** (v3 LoRA SFT) | **0.417** | **1.000** | **0.612** | **0.586** | 0.601 |
| **`v3_seed42_vote5`** (v3 + Verifier Vote5 + Rules) | **0.480** | **1.000** | 0.567 | 0.490 | **0.604** |
| **`rules_v2_tool`** (Deterministic Rules v2, CPU) | **0.616** | **1.000** | — | — | — |

- **Cross-Dataset Generalization (`HANCOCK` External Test Set, `n = 742`):** While `rules_v2_tool` leads in-distribution on `TCGA-242`, original TCGA regex collapsed to **`0.013` (`1/79`)** on unseen German hospital surgical notes (`HANCOCK`), whereas zero-shot `gemma_base` reached **`0.759`**, `rules_v2` reached `0.823`, and line-choice fine-tuned **`gemma_choice`** reached **`1.000` (`79/79`)** with **`0.952`** abstention on silent notes (`results/metrics/hancock_external.json`).
- **Interactive Architecture & Training Guide:** Open [docs/repo-architecture-guide.html](docs/repo-architecture-guide.html) for a complete visual walkthrough of the repository, Mermaid diagrams, training details, design considerations, and all benchmark results.
- **Why DPO is NOT used:** Controlled Apple M1 ablations (`results/mac_ablation_suite/ablation_report.md`) showed that DPO achieved >98% training preference accuracy while **collapsing downstream task performance** on both Gemma-3-1B (`0.630 → 0.477` silver fact coverage) and Qwen2.5-1.5B (`0.686 → 0.101`). DPO is archived in [experiments/archived/dpo/WHY_NOT_USED.md](experiments/archived/dpo/WHY_NOT_USED.md).
- **Comprehensive per-category metrics & automated error analysis:** See [evaluation/internal_validation/comprehensive_eval_dev.md](evaluation/internal_validation/comprehensive_eval_dev.md), [evaluation/held_out_testing/comprehensive_eval_final.md](evaluation/held_out_testing/comprehensive_eval_final.md), [evaluation/error_analysis/error_analysis_final_v3_seed42_vote5.md](evaluation/error_analysis/error_analysis_final_v3_seed42_vote5.md), and [results/comparisons/unified_model_comparison.md](results/comparisons/unified_model_comparison.md).

---

## Repository Structure

```text
PathologySFT/
├── README.md
├── PROJECT_OBJECTIVE.md          # Mission, output contract, scientific rules
├── PROJECT_AUDIT.md              # Full repository audit & data-flow map
├── ROADMAP.md                    # Completed & next evidence-driven milestones
├── configs/
│   ├── pipeline.yaml             # Single primary pipeline config
│   ├── models/                   # SLM & rules registry
│   ├── training/                 # Active v3 LoRA SFT config (Mac M1)
│   ├── evaluation/               # Dev & locked final evaluation config
│   ├── data/                     # Active v3 CueTrim+compact data config
│   ├── v3/                       # Full v3 experiment configs
│   └── v2/                       # Preserved historical v2 configs
├── data/
│   ├── raw/                      # Gitignored source corpora (TCGA, TCGA-242, HANCOCK)
│   ├── processed/                # Manifests, splits, v1/v2/v3 datasets
│   ├── schemas/                  # pathology_extraction.schema.json
│   └── splits/                   # tcga242_split_v1.json (dev/final patient split)
├── src/
│   ├── data/                     # Ingestion, overlap, splits, extract v1/v2, audit
│   ├── preprocessing/            # CueTrim, sectioning, normalization facade
│   ├── models/                   # Model registry & Apple Silicon hardware profile
│   ├── training/                 # MLX LoRA SFT, v3 orchestrator, self-consistency
│   ├── inference/                # Structured inference & voting facade
│   ├── extraction/               # Compact targets & extraction facade
│   ├── validation/               # Schema validation, cm/mm normalization, verifier
│   ├── evaluation/               # eval_v3, comprehensive_eval, error_analysis, bootstrap
│   ├── retrieval/                # CueTrim (active) & BM25 (legacy)
│   ├── verification/             # Deterministic substring & value verifier
│   └── utils/                    # Config, IO, logging, CPU-safe seeding, metrics
├── scripts/
│   ├── run_pipeline.py           # Unified pipeline entry point
│   ├── prepare_data.py           # Data prep & leakage audit
│   ├── train.py                  # LoRA SFT training wrapper
│   └── evaluate.py               # Comprehensive evaluation & error analysis
├── experiments/
│   └── archived/
│       ├── dpo/                  # Archived DPO configs & WHY_NOT_USED.md
│       ├── unsuccessful_training/# Archived v2 failures & WHY_NOT_USED.md
│       └── deprecated_methods/   # Archived harness2_pathology, BM25, exact matcher
├── evaluation/
│   ├── internal_validation/      # TCGA-242 dev comprehensive metrics
│   ├── held_out_testing/         # TCGA-242 final comprehensive metrics
│   ├── error_analysis/           # Automated categorized error reports
│   └── reports/                  # Data quality & leakage audit report
├── results/
│   ├── comparisons/              # Unified cross-model comparison table
│   ├── metrics/                  # Historical & external metric JSONs
│   ├── mac_ablation_suite/       # 3-SLM SFT vs DPO comparison
│   └── v3/                       # Active v3 scorecards, order/latency tests, figures
├── adapters/                     # Preserved LoRA checkpoints (v1, v2, v3)
├── docs/                         # methodology, data_dictionary, experiment_history,
│                                 # model_selection, hardware_requirements, HTML stories
├── tests/                        # Unit tests (CPU-safe, 100% passing)
├── tts/                          # Companion active subproject: Test-Time Scaling
├── flagit_pathology/             # Companion baseline: TF-IDF/LogReg + hybrid queue
└── clinical-evidence-omission-auditor/ # Companion eval-only auditor (excluded from SFT)
```

---

## Setup & Testing

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

See [docs/hardware_requirements.md](docs/hardware_requirements.md) for Apple M1 16 GB settings and optional cloud GPU configs.
