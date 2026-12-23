# Data Quality, Preprocessing, and Split-Leakage Audit

## 1. Corpus & Split Integrity

- **Total reports in splits:** `9504`
- **Unique patients:** `9504` (`0` patients with >1 report)
- **Exact duplicate text hashes remaining in manifest:** `0`
- **Median / P90 report length:** `2862` / `7901` chars
- **Zero patient-level leakage across all splits & TCGA-242:** **`True`**

| Split | Reports |
| --- | ---: |
| `cancer_heldout` | 486 |
| `external_reserved` | 237 |
| `test` | 1346 |
| `train` | 6132 |
| `validation` | 1303 |

### TCGA-242 Leakage Verification

| Check | Overlapping Patients |
| --- | ---: |
| `train_vs_tcga242_dev` | 0 |
| `train_vs_tcga242_final` | 0 |
| `validation_vs_tcga242_dev` | 0 |
| `validation_vs_tcga242_final` | 0 |
| `tcga242_dev_vs_final` | 0 |

> **Note on CEOA external tool overlap:** `tcga242_split_v1.json` documents overlap between TCGA-242 and the companion `clinical-evidence-omission-auditor` training/val parquet files (`{'train_pairs.parquet': 12, 'val_pairs.parquet': 4}`). CEOA is excluded from the primary PathologySFT training pipeline.

## 2. Active v3 Training Dataset (`v3_cuetrim_compact`)

- **Training rows:** `3947` (`{'qa': 1000, 'summarization': 1000, 'extraction': 1147, 'uncertainty': 800}`)
- **Compact extraction parse rate:** `1.0000` (`1147` rows)
- **Verbatim quote grounding in CueTrim prompt:** `1.0000` (`6165/6165`)
- **Median prompt / completion length:** `2067` / `246` chars

### Per-Field Status Distribution in v3 Extraction Targets (Class Imbalance Audit)

| Field | `present` | `absent` | `unknown` | `indeterminate` | `not_applicable` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cancer_type` | 798 | 0 | 349 | 0 | 0 |
| `histologic_grade` | 742 | 0 | 345 | 60 | 0 |
| `histologic_subtype` | 56 | 0 | 1091 | 0 | 0 |
| `histology` | 798 | 0 | 349 | 0 | 0 |
| `laterality` | 448 | 0 | 648 | 51 | 0 |
| `lymph_nodes_examined` | 243 | 0 | 692 | 212 | 0 |
| `lymph_nodes_positive` | 69 | 144 | 722 | 212 | 0 |
| `lymphovascular_invasion` | 142 | 184 | 801 | 20 | 0 |
| `margins` | 52 | 339 | 745 | 11 | 0 |
| `pathologic_stage` | 54 | 0 | 1084 | 9 | 0 |
| `perineural_invasion` | 77 | 45 | 1024 | 1 | 0 |
| `primary_site` | 637 | 0 | 286 | 224 | 0 |
| `tumor_size` | 422 | 0 | 610 | 115 | 0 |
