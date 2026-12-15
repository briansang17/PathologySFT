# Clinical Evidence Omission Auditor (CEOA)

A lightweight, CPU-first multi-stage clinical NLP system that audits AI-generated oncology pathology summaries for **omitted clinically salient findings**, **partial evidence coverage**, and **polarity contradictions**, running completely locally on an **Apple M1 (16 GB RAM)** with zero generative hallucination.

> **Research Prototype Warning:** CEOA is an academic research prototype trained and evaluated on controlled synthetic omissions derived from public TCGA-Reports pathology reports. It is **not** a clinical decision-support tool, has **not** been validated by clinicians on prospective care, and severity categories represent rule-based CAP synoptic proxies rather than predictions of patient harm.

---

## Architecture Overview

Inspired by **OmitEHR**, CEOA separates **clinical salience prediction** from **semantic coverage detection**, and extends the paradigm with explicit positive/negative/uncertain polarity modeling, 4-class coverage (including partial coverage & contradictions), LightGBM omission prioritization, and deterministic 7-field evidence-grounded explanations.

![CEOA Technical Architecture](docs/architecture_diagram.png)

| Stage | Component | Model / Method | Params / Size | Output |
|---|---|---|---|---|
| **Stage 1** | Preprocessing & Tagging | OCR cleaner, 11-section header parser, sentence splitter, 14-type CAP finding & 4-polarity tagger | Deterministic | Structured Parquet sentences |
| **Stage 2** | **Model A** — Clinical Salience | Frozen / Top-2 fine-tuned `Bio_ClinicalBERT` (vs `PubMedBERT`) + metadata MLP | 108.5M / 414 MB | \(P(\text{salient} \mid \text{sentence, context})\) |
| **Stage 3** | **Model B** — Semantic Coverage | Fine-tuned `ms-marco-MiniLM-L-6-v2` cross-encoder with focused span alignment | 22.7M / 86.7 MB | 4-class probs: `Fully covered`, `Partially covered`, `Not covered`, `Contradicted` |
| **Stage 4** | **Model C** — Omission Prioritizer | Dual-head LightGBM (binary omission + 5-class proxy severity) | 250 trees / 0.99 MB | Omission probability, proxy severity (`None`–`Critical`), top-K ranking |
| **Stage 5** | Explainability & Dashboard | Deterministic 7-field evidence cards + interactive Streamlit UI | 0 generative params | Grounded audit report & UI |

---

## Key Benchmark Results (Untouched Patient-Disjoint Test Set)

All splits are strictly patient-disjoint (**0 patient overlap** across 9,522 TCGA reports / 477,508 sentences / 32 cancer types), with 6 cancer types (`ESCA`, `PAAD`, `PRAD`, `SARC`, `SKCM`, `TGCT`) held out completely for cross-cancer evaluation.

| System | AUROC | AUPRC | Macro F1 | P@5 | R@5 | NDCG@5 | Paraphrase FPR (↓) | Neg. Recall | ECE (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Exact Keyword | 0.5916 | 0.4848 | 0.6015 | 0.5200 | 0.7202 | 0.5721 | 24.54% | 0.8582 | 0.2635 |
| Baseline 2: TF-IDF Cosine | 0.5854 | 0.4800 | 0.5990 | 0.5150 | 0.7133 | 0.5716 | 28.22% | 0.9078 | 0.3255 |
| Baseline 3: `all-MiniLM-L6-v2` Cosine | 0.5489 | 0.4451 | 0.5819 | 0.4767 | 0.6737 | 0.4625 | 36.81% | 0.9645 | 0.1505 |
| Baseline 4: Pretrained MiniLM Cross-Encoder | 0.5665 | 0.4626 | 0.5879 | 0.4833 | 0.6870 | 0.4907 | 31.90% | 0.9433 | 0.3784 |
| **Proposed CEOA (In-Domain Untouched Test)** | **0.9789** | **0.9675** | **0.9627** | **0.7333** | **0.9463** | **0.9469** | **10.43%** | **0.9716** | **0.0427** |
| **Proposed CEOA (6 Unseen Cancer Types)** | **0.9818** | **0.9704** | **0.9638** | **0.8058** | **0.9171** | **0.9338** | **16.90%** | **0.9930** | **0.0419** |

- **Model B (4-Class Coverage on Untouched Test):** Macro F1 **`0.8187`** (`Fully covered` `0.9492`, `Partially covered` `0.7718`, `Not covered` `0.7870`, `Contradicted` `0.7667`), **100.0%** exact-match recall, **90.18%** paraphrase recall, **97.56%** negative-finding contradiction recall.
- **Apple M1 CPU Efficiency (`low_memory_mode=True`):** **131.26M** total neural parameters, **501.82 MB** total checkpoints, **1,553.2 MB** peak RSS RAM, **3.01 s/report** (~49.4 ms/sentence), **$0.00/report** API cost.

See the full **[Research Report](docs/research_report.md)** and **[Dataset Documentation](docs/dataset_documentation.md)** for complete Experiments A–H, ablation analyses, confusion matrices, and limitations.

---

## Repository Structure

```text
clinical-evidence-omission-auditor/
├── configs/
│   └── default_config.yaml           # Central configuration for all phases & seeds
├── data/
│   ├── raw/                          # TCGA-Reports raw archive & cancer-type mapping
│   ├── processed/                    # Cleaned reports & 477,508 tagged sentences (Parquet)
│   └── synthetic/                    # Patient-disjoint train/val/test/heldout & 250 inspectable pairs
├── docs/
│   ├── architecture_diagram.png      # Technical architecture diagram
│   ├── benchmark_comparison.png      # Experiment B & F comparison chart
│   ├── ablation_study.png            # Experiment G ablation chart
│   ├── dataset_documentation.md      # Full TCGA dataset & schema documentation
│   └── research_report.md            # Full scientific report answering the research question
├── notebooks/
│   └── 01_ceoa_exploration.ipynb     # Interactive dataset & results exploration notebook
├── src/
│   ├── config.py                     # Config loader & resolved-config snapshot saver
│   ├── utils.py                      # Seeding, logging, RSS tracking, arm64 weight safety
│   ├── ingestion/tcga_loader.py      # TCGA-Reports download / local import pipeline
│   ├── preprocessing/                # OCR cleaner, sectionizer, clinical sentence splitter
│   ├── annotation/finding_tagger.py  # 14 finding types, 4 polarities, transparent proxy salience
│   ├── synthetic_data/               # Controlled transformations, summarizer, leakage-safe builder
│   ├── models/                       # Baselines 1-5, Model A, Model B, Model C
│   ├── training/                     # Independent training scripts for Models A, B, C
│   ├── evaluation/                   # Metrics, Experiments A-H, architecture & plot generator
│   ├── inference/auditor.py          # Sequential low-memory CPU inference engine (CEOAuditor)
│   └── explainability/explainer.py   # Deterministic 7-field evidence-grounded explanations
├── app/
│   └── streamlit_app.py              # Lightweight Streamlit interactive audit dashboard
├── tests/                            # Pytest suite verifying every phase & leakage guard
├── checkpoints/                      # Saved checkpoints for Models A, B, and C
├── results/                          # CSV tables, JSON summaries, resolved_config.yaml, 250-pair audit CSV
├── requirements.txt
├── pyproject.toml
├── README.md
└── run_pipeline.py                   # Master CLI orchestrator with --phase & resume support
```

---

## Quickstart & Setup

### 1. Environment Setup (Python 3.11+)

```bash
cd clinical-evidence-omission-auditor
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configuration Snapshot

All experiment parameters, random seeds (`seed: 42`), model names, and paths are controlled via [`configs/default_config.yaml`](configs/default_config.yaml). Every pipeline run writes a resolved parameter snapshot to [`results/resolved_config.yaml`](results/resolved_config.yaml) for full reproducibility.

---

## Running the Pipeline

### Run Individual Phases or Full End-to-End Pipeline

```bash
# Run all phases sequentially (1 through 7)
python run_pipeline.py --config configs/default_config.yaml --phases 1 2 3 4 5 6 7

# Or run individual phases:
python -m src.ingestion.tcga_loader --config configs/default_config.yaml                 # Phase 1: Ingest & preprocess
python -m src.synthetic_data.dataset_builder --config configs/default_config.yaml        # Phase 2: Synthetic pairs
python -m src.models.baselines --config configs/default_config.yaml                      # Phase 3: Baselines 1-5
python -m src.training.train_salience --config configs/default_config.yaml               # Phase 4: Model A (Salience)
python -m src.training.train_coverage --config configs/default_config.yaml               # Phase 5: Model B (Coverage)
python -m src.training.train_prioritization --config configs/default_config.yaml         # Phase 6: Model C (Prioritizer)
python -m src.evaluation.experiments --config configs/default_config.yaml                # Phase 7: Experiments A-H
python -m src.evaluation.generate_architecture_diagram --config configs/default_config.yaml  # Phase 9: Diagrams & charts
```

> **Optional LLM API Hook:** Set `OPENAI_API_KEY` only if you want to enable optional LLM summarization in Phase 2 (`summarization.use_llm_if_available: true`) or Baseline 5 in Phase 3. By default, the entire pipeline runs **100% locally and offline** (`HF_HUB_OFFLINE=1` once HuggingFace models are cached).

### Run Python Inference Programmatically

```bash
python -c "
from src.inference.auditor import CEOAuditor
auditor = CEOAuditor('configs/default_config.yaml', low_memory_mode=True)
result = auditor.audit_report(
    original_report='FINAL DIAGNOSIS: Invasive ductal carcinoma, 2.4 cm. No lymphovascular invasion identified. Margins are free of tumor.',
    ai_summary='Invasive ductal carcinoma measuring 24 mm. Lymphovascular invasion is present.'
)
print(result['overview'])
for item in result['ranked_omissions']:
    print(item['severity_category'], item['predicted_coverage_category'], '->', item['original_source_sentence'])
"
```

### Launch the Streamlit Audit Dashboard (Phase 8)

```bash
streamlit run app/streamlit_app.py
```

Upload or paste an original pathology report and an AI-generated summary to inspect:
- **A.** Summary quality overview (salient findings, coverage rate, omissions, contradictions, CPU latency)
- **B.** Ranked omissions ordered by proxy severity and confidence
- **C.** Detected polarity contradictions with conflicting summary evidence
- **D.** Covered findings (including semantic paraphrases)
- **E/F.** Confidence scores, 4-class probability distributions, and expandable source-report evidence cards

### Run the Full Automated Test Suite

```bash
pytest -v
```

---

## Saved Evaluation Artifacts (`results/`)

- `results/resolved_config.yaml` — Exact saved parameter snapshot
- `results/phase1_summary.json` & `results/phase2_summary.json` — Corpus statistics & zero-leakage verification
- `results/phase3_baselines.csv` — Baselines 1–4 benchmark metrics
- `results/phase4_salience.csv` — Experiment A (BioClinicalBERT vs. PubMedBERT, frozen vs. partial fine-tuning)
- `results/phase5_coverage.csv` — Model B 4-class coverage, paraphrase, and contradiction metrics
- `results/phase6_prioritization.csv` — Model C omission ranking & 5-class proxy severity metrics
- `results/experiment_b_model_comparison.csv` — Full baseline vs. CEOA comparison
- `results/experiment_d_polarity_breakdown.csv` — Positive / Negative / Uncertain breakdown
- `results/experiment_f_cross_cancer_generalization.csv` — Per-cancer performance on 6 unseen cancers
- `results/experiment_g_ablation.csv` — 7-variant component & metadata ablation table
- `results/experiment_h_efficiency.csv` — Parameters, CPU latency, RSS RAM, storage & cost/report
- `results/inspectable_eval_250_predictions.csv` — 250 manually inspectable pairs with grounded 7-field explanations
