# PathologySFT Data Dictionary

## 1. Datasets & Splits

| Dataset | Local Path | Reports | Unique Patients | Label Provenance | Role |
| --- | --- | ---: | ---: | --- | --- |
| TCGA-Reports (raw) | `data/raw/TCGA_Reports.csv.zip` | 9,523 | 9,504 kept | Unlabeled clinical text | Source corpus (CC BY 4.0) |
| Manifest | `data/processed/manifest.jsonl` | 9,504 | 9,504 | Deduplicated (18 exact dups, 1 short dropped) | Normalized source reports |
| Train Split | `data/processed/splits.jsonl` | 6,132 | 6,132 | Rule-derived silver labels (`extract_v2.py`) | SFT training pool |
| Validation Split | `data/processed/splits.jsonl` | 1,303 | 1,303 | Rule-derived silver labels | Internal validation |
| Internal Test Split | `data/processed/splits.jsonl` | 1,346 | 1,346 | Rule-derived silver labels | Internal test summaries/choice |
| Cancer Holdout (`THCA`) | `data/processed/splits.jsonl` | 486 | 486 | Rule-derived silver labels | Cross-cancer generalization |
| External Reserve | `data/processed/splits.jsonl` | 237 | 237 | Excluded from all training/val/test | Patients overlapping TCGA-242 |
| TCGA-242 (`dev`) | `data/raw/tcga242.zip` + `data/splits/tcga242_split_v1.json` | 120 | 119 | **Expert human gold JSON** | Model selection & tuning |
| TCGA-242 (`final`) | `data/raw/tcga242.zip` + `data/splits/tcga242_split_v1.json` | 119 | 116 | **Expert human gold JSON** | Locked external evaluation |
| HANCOCK | `data/raw/hancock/` | 742 | — | External surgical notes (grade) | External grade check |

**Verified Leakage Status:** Zero patient overlap across all pairs of splits (`train`, `validation`, `test`, `cancer_heldout`, `external_reserved`, `TCGA-242 dev`, `TCGA-242 final`).

## 2. Target Extraction Schema (`data/schemas/pathology_extraction.schema.json`)

Every extracted record contains 13 clinical fields plus `evidence` and `missing_fields`:

| Field | Type | Canonical Format / Units | TCGA-242 Gold Scored? |
| --- | --- | --- | :---: |
| `cancer_type` | `CodedField` | Normalized organ/cancer entity | No (organ-level metadata) |
| `primary_site` | `CodedField` | Anatomic site phrase | No |
| `histology` | `CodedField` | WHO histology phrase (e.g., `invasive ductal carcinoma` / `invasive carcinoma no special type`) | **Yes** |
| `histologic_subtype` | `CodedField` | Subtype qualifier | No |
| `laterality` | `CodedField` | `left`, `right`, `bilateral` | **Yes** |
| `tumor_size` | `MeasuredField` | Numeric `value` in **`cm`** (`mm / 10`), `unit: "cm"`, `raw` span preserved | **Yes** |
| `histologic_grade` | `CodedField` | Numeric grade `1`–`4` (or explicit differentiation phrase mapped canonically at eval) | **Yes** |
| `lymphovascular_invasion` | `CodedField` | `status: present \| absent \| unknown \| indeterminate` | **Yes** |
| `perineural_invasion` | `CodedField` | `status: present \| absent \| unknown \| indeterminate` | **Yes** |
| `margins` | `CodedField` | `status: present` (involved/positive) \| `absent` (negative/uninvolved) \| `unknown` | **Yes** |
| `lymph_nodes_positive` | `CountField` | Integer count (`0` uses `status: absent, value: 0`) | **Yes** |
| `lymph_nodes_examined` | `CountField` | Integer count of examined lymph nodes | **Yes** |
| `pathologic_stage` | `CodedField` | Explicit AJCC stage group (`IA`–`IV`); never inferred from separate pT/pN | **Yes** |

## 3. Documentation Status Taxonomy (`FindingStatus`)

| Status | Clinical Meaning | Evidence Requirement |
| --- | --- | --- |
| `present` | Finding explicitly documented as present / positive / involved | Exact verbatim substring quote required |
| `absent` | Finding explicitly documented as absent / negative / uninvolved / `0` positive | Exact verbatim substring quote required |
| `unknown` | Finding **not reported / not mentioned** in the report (**never** treated as `absent`) | `null` |
| `indeterminate` | Report contains equivocal, ambiguous, or conflicting statements | Verbatim quote of conflicting span |
| `not_applicable` | Finding explicitly not applicable to specimen type | Optional quote |
