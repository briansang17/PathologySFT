# Dataset Documentation — Clinical Evidence Omission Auditor (CEOA)

## 1. Primary Data Source: TCGA-Reports

- **Source Repository**: [`compbiomed/TCGA-Reports`](https://github.com/compbiomed/TCGA-Reports)
- **Reference Paper**: Kefeli, J., & Tatonetti, N. (2023). *TCGA-Reports: A machine-readable pathology report resource for benchmarking text-based AI models*. [arXiv:2307.03330](https://arxiv.org/abs/2307.03330).
- **License / Availability**: Publicly accessible de-identified surgical pathology reports from The Cancer Genome Atlas (TCGA).
- **Files Ingested** (`data/raw/`):
  - `TCGA_Reports.csv.zip`: 9,523 raw OCR-extracted surgical pathology reports (`patient_filename`, `text`).
  - `tcga_patient_to_cancer_type.csv`: Patient-to-TCGA cancer type lookup covering 32 TCGA cohorts in the matched reports.

## 2. Phase 1 Preprocessing & Standardized Parquet Schema

Raw TCGA pathology reports originate from multi-institutional PDF OCR and exhibit heterogeneous templates, line-break periods mid-sentence (e.g., `"adenocarcinoma of the. stomach."`), legal attestation footers, page counters, and duplicated spans.

The Phase 1 pipeline (`src/ingestion/tcga_loader.py`, `src/preprocessing/`, `src/annotation/finding_tagger.py`) produces two Parquet datasets under `data/processed/`:

- **`tcga_reports.parquet`**: 9,522 non-empty cleaned reports across 9,522 unique patients and 32 cancer types.
- **`tcga_sentences.parquet`**: **477,508** cleaned, deduplicated clinical sentences (mean **50.15** sentences/report).

### Standardized Sentence Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `patient_id` | string | Unique TCGA patient barcode (e.g., `TCGA-BP-5195`). Used as the strict split boundary. |
| `report_id` | string | Full TCGA report identifier (`patient_filename`). |
| `cancer_type` | string | TCGA tumor cohort code (e.g., `BRCA`, `KIRC`, `LUAD`, `PAAD`). |
| `section` | string | Canonical detected section (`FINAL_DIAGNOSIS`, `SYNOPTIC_SUMMARY`, `MICROSCOPIC_DESCRIPTION`, `GROSS_DESCRIPTION`, `SPECIMEN`, `IMMUNOHISTOCHEMISTRY`, `CLINICAL_HISTORY`, `ADDENDUM`, `COMMENT`, `HEADER_PREAMBLE`, `UNSTRUCTURED`). |
| `sentence_id` | int | Zero-indexed sentence order within the report. |
| `sentence` | string | Cleaned clinical sentence string. |
| `finding_type` | string | Weak lexical category across the 14 canonical oncology categories. |
| `polarity` | string | Weak lexical polarity (`Positive`, `Negative`, `Uncertain`, `Not applicable`). |
| `source` | string | Origin tag (`TCGA-Reports`). |
| `relative_position` | float | Normalized sentence location `[0.0, 1.0]` within the report. |
| `proxy_salient` | int | Binary CAP-protocol-informed proxy salience indicator (31.54% positive rate). |
| `split` | string | Patient-stratified split (`train` 70%, `val` 15%, `test` 15%). |
| `generalization_split` | string | Cross-cancer generalization split holding out 6 unseen cohorts (`ESCA`, `PAAD`, `PRAD`, `SARC`, `SKCM`, `TGCT`). |

### Canonical Finding Categories (14) & Sentence Counts

| Finding Type | Sentences in TCGA Corpus |
| :--- | ---: |
| Lymph node involvement | 64,632 |
| Diagnosis | 21,417 |
| Margin status | 18,450 |
| Tumor size | 13,658 |
| Tumor grade | 11,872 |
| Biomarker status | 8,794 |
| Lymphovascular invasion | 6,905 |
| Tumor invasion | 5,852 |
| Tumor differentiation | 3,183 |
| Perineural invasion | 1,826 |
| Mitotic activity | 1,555 |
| Necrosis | 1,046 |
| Tumor-infiltrating lymphocytes | 137 |
| Other | 318,181 |

### Polarity Distribution

- `Positive`: 57,597 sentences
- `Negative`: 58,094 sentences
- `Uncertain`: 13,074 sentences
- `Not applicable`: 348,743 sentences

## 3. Patient-Level Leakage Prevention

All dataset splits are computed **strictly at the `patient_id` level**, stratified by `cancer_type`:

- `train_val_overlap`: **0 patients**
- `train_test_overlap`: **0 patients**
- `val_test_overlap`: **0 patients**
- Cross-cancer split (`Experiment F`): **0 overlapping patients** and **0 overlapping cancer types** between training cohorts (24–26 cancer types) and the 6 held-out cohorts (`ESCA`, `PAAD`, `PRAD`, `SARC`, `SKCM`, `TGCT`).

## 4. Phase 2 Synthetic Summary & Controlled Omission Benchmark

Because `TCGA-Reports` does not contain paired AI-generated summaries with clinician omission annotations, Phase 2 (`src/synthetic_data/dataset_builder.py`) constructs controlled source-summary pairs strictly within each patient-disjoint split:

1. **Distinct Finding Selection**: At most one representative salient sentence per `finding_type` is selected per report, preventing accidental leakage where an omitted finding of type $X$ remains covered by another sentence of type $X$ in the same summary. Two to four non-salient sentences per report are also retained to evaluate end-to-end salience filtering.
2. **Controlled Four-Class Coverage Perturbations**:
   - `Fully covered`: Exact/near-exact retention OR low-lexical-overlap oncology paraphrase (e.g., cm-to-mm unit conversion, synonym rewriting, semantic template preserving exact polarity).
   - `Partially covered`: Preserves the general clinical topic while stripping quantitative or qualifying specifics (e.g., dropping positive lymph node counts, tumor dimensions, margin distances, or biomarker percentages).
   - `Not covered`: Completely removes the salient finding (including both positive and explicit negative findings such as absence of LVI or clear margins).
   - `Contradicted`: Reverses clinical polarity, grade/differentiation tier, malignant vs. benign diagnosis, or numerical measurement.

### Synthetic Split Sizes

| Split | Unique Patients / Reports | Total Pairs | Salient Pairs | Non-Salient Pairs | Paraphrases | Negative Salient Findings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_pairs.parquet` | 365 | 3,303 | 2,265 | 1,038 | 460 | 713 |
| `val_pairs.parquet` | 94 | 831 | 570 | 261 | 118 | 176 |
| `test_pairs.parquet` (Untouched) | 120 | 1,051 | 721 | 330 | 163 | 220 |
| `heldout_cancer_test_pairs.parquet` | 104 | 1,023 | 701 | 322 | 142 | 217 |
| `inspectable_eval_250.csv` | Stratified from untouched test | 250 | 250 | 0 | Stratified | Stratified |

## 5. Scientific Integrity & Limitations

1. **Weak Lexical Tags vs. Clinician Labels**: `finding_type`, `polarity`, and `proxy_salient` are derived from transparent oncology lexical rules (CAP Cancer Protocol priorities), not board-certified pathologist adjudication. They do not fabricate facts absent from the text, but complex multi-clause pathology sentences can still produce imperfect weak tags.
2. **Synthetic Benchmark vs. Real-World Clinical Summarization**: Controlled perturbations isolate paraphrase robustness, partial coverage, negative-finding omission, and contradiction detection cleanly, yet real-world LLM clinical summaries exhibit subtler synthesis errors (e.g., conflating multiple surgical specimens or misattributing staging across sites).
3. **Proxy Severity Rubric**: Severity labels (`Critical`, `High`, `Moderate`, `Low`, `None`) reflect a clinically informed synoptic weighting rubric and **do not** measure or predict clinical patient harm.
