# Automated Error Analysis: `rules_v2_tool` (`TCGA-242 final`)

- **Total field-level errors:** `394`

## 1. Error Distribution by Type

| Error Type | Count | Share | Recommended Corrective Action |
| --- | ---: | ---: | --- |
| `missing_value_error` | 226 | 57.4% | Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing. |
| `hallucinated_information` | 86 | 21.8% | Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field. |
| `histological_confusion` | 28 | 7.1% | Standardize WHO histology terminology and expand rare subtype examples in training data. |
| `evidence_attribution_error` | 20 | 5.1% | Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing. |
| `incorrect_numerical_extraction` | 16 | 4.1% | Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2. |
| `negation_error` | 8 | 2.0% | Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim. |
| `multi_specimen_or_nodal_summation` | 5 | 1.3% | Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples. |
| `incorrect_categorical_value` | 5 | 1.3% | Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples. |

## 2. Error Distribution by Pathology Category

| Category | Total Errors | Top Error Types |
| --- | ---: | --- |
| `lymph_nodes_examined` | 62 | `missing_value_error` (54), `incorrect_numerical_extraction` (5), `multi_specimen_or_nodal_summation` (3) |
| `lymph_nodes_positive` | 60 | `missing_value_error` (54), `negation_error` (3), `multi_specimen_or_nodal_summation` (2) |
| `tumor_size` | 60 | `hallucinated_information` (31), `missing_value_error` (19), `incorrect_numerical_extraction` (10) |
| `margins` | 49 | `missing_value_error` (44), `negation_error` (5) |
| `histologic_grade` | 43 | `evidence_attribution_error` (20), `missing_value_error` (13), `hallucinated_information` (5) |
| `laterality` | 35 | `hallucinated_information` (31), `missing_value_error` (4) |
| `histology` | 34 | `histological_confusion` (28), `missing_value_error` (6) |
| `lymphovascular_invasion` | 34 | `missing_value_error` (23), `hallucinated_information` (11) |
| `pathologic_stage` | 10 | `hallucinated_information` (8), `missing_value_error` (2) |
| `perineural_invasion` | 7 | `missing_value_error` (7) |

## 3. Representative Error Examples

### `tcga1_14.txt` · `tumor_size` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 5.2}`
- **Prediction:** `{'status': 'present', 'value': 2.0, 'evidence': '2.0 cm in greatest dimension'}`
- **Explanation:** Numeric value mismatch: predicted 2.0 vs gold 5.2.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Specimen #: (Age. F. Race WHITE. Physician (s) : AMENDED. SPECIMEN: RIGHT BREAST AND AXILLARY CONTENTS Site: breast, NOS C50.9 1/24/11 to. FINAL DIAGNOSIS: BREAST AND AXILLARY CONTENTS, RIGHT, MASTECTOMY: - INFILTRATING LOBULAR CARCINOMA. FOCAL LOBULAR CARCINOMA IN SITU AND CANCERIZATION OF TERMINAL DUCTS. - FOCAL DUCTAL CARCINOMA IN SITU,SOLID AND...`

### `tcga1_16.txt` · `tumor_size` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 1.8}`
- **Prediction:** `{'status': 'present', 'value': 1.2, 'evidence': 'TUMOR SIZE: 1.2 CM'}`
- **Explanation:** Numeric value mismatch: predicted 1.2 vs gold 1.8.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : AMENDED. SPECIMEN: A: RIGHT SENTINEL LYMPH NODE #1. B: LEFT SENTINEL LYMPH NODE #1 C: LEFT BREAST LUMPECTOMY. D: LEFT BREAST FINAL SUPERIOR MARGIN. E: RIGHT BREAST LUMPECTOMY. FINAL DIAGNOSIS: A. LYMPH NODE, RIGHT SENTINEL #1, EXCISION: - NEGATIVE FOR MALIGNANCY BY H&E AND CYTOKERATIN IMMUNOHISTOCHEMISTRY. B...`

### `tcga1_16.txt` · `lymph_nodes_positive` · `missing_value_error`
- **Gold:** `{'status': 'absent', 'value': 0}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is absent=0.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : AMENDED. SPECIMEN: A: RIGHT SENTINEL LYMPH NODE #1. B: LEFT SENTINEL LYMPH NODE #1 C: LEFT BREAST LUMPECTOMY. D: LEFT BREAST FINAL SUPERIOR MARGIN. E: RIGHT BREAST LUMPECTOMY. FINAL DIAGNOSIS: A. LYMPH NODE, RIGHT SENTINEL #1, EXCISION: - NEGATIVE FOR MALIGNANCY BY H&E AND CYTOKERATIN IMMUNOHISTOCHEMISTRY. B...`

### `tcga1_16.txt` · `lymph_nodes_examined` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 2}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present=2.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : AMENDED. SPECIMEN: A: RIGHT SENTINEL LYMPH NODE #1. B: LEFT SENTINEL LYMPH NODE #1 C: LEFT BREAST LUMPECTOMY. D: LEFT BREAST FINAL SUPERIOR MARGIN. E: RIGHT BREAST LUMPECTOMY. FINAL DIAGNOSIS: A. LYMPH NODE, RIGHT SENTINEL #1, EXCISION: - NEGATIVE FOR MALIGNANCY BY H&E AND CYTOKERATIN IMMUNOHISTOCHEMISTRY. B...`

### `tcga1_16.txt` · `laterality` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 'right'}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': 'BREAST, LEFT'}`
- **Explanation:** False abstention: predicted unknown when expert gold is present='right'.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : AMENDED. SPECIMEN: A: RIGHT SENTINEL LYMPH NODE #1. B: LEFT SENTINEL LYMPH NODE #1 C: LEFT BREAST LUMPECTOMY. D: LEFT BREAST FINAL SUPERIOR MARGIN. E: RIGHT BREAST LUMPECTOMY. FINAL DIAGNOSIS: A. LYMPH NODE, RIGHT SENTINEL #1, EXCISION: - NEGATIVE FOR MALIGNANCY BY H&E AND CYTOKERATIN IMMUNOHISTOCHEMISTRY. B...`

### `tcga1_16.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : AMENDED. SPECIMEN: A: RIGHT SENTINEL LYMPH NODE #1. B: LEFT SENTINEL LYMPH NODE #1 C: LEFT BREAST LUMPECTOMY. D: LEFT BREAST FINAL SUPERIOR MARGIN. E: RIGHT BREAST LUMPECTOMY. FINAL DIAGNOSIS: A. LYMPH NODE, RIGHT SENTINEL #1, EXCISION: - NEGATIVE FOR MALIGNANCY BY H&E AND CYTOKERATIN IMMUNOHISTOCHEMISTRY. B...`

### `tcga1_18.txt` · `tumor_size` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 7.0}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present=7.0.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: F. Race: WHITE. Physician (s) : AMENDED. SPECIMEN: A: INTERPECTORAL NODE B: LEFT BREAST AND AXILLARY CONTENTS. FINAL DIAGNOSIS: A. LYMPH NODE, LEFT INTERPECTORAL, EXCISION: - METASTATIC DUCTAL CARCINOMA WITH EXTRACAPSULAR EXTENSION. SIZE OF DEPOSIT: 0.6 CM. EXTENT OF EXTRANODAL TUMOR: 4 MM (See comment;. ONE LYMPH NODE EXAMINED. B. BREA...`

### `tcga1_18.txt` · `lymph_nodes_positive` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 8}`
- **Prediction:** `{'status': 'present', 'value': 7, 'evidence': 'SEVEN OF ELEVEN EXAMINED LYMPH NODES WITH METASTATIC CARCINOMA;'}`
- **Explanation:** Predicted 7 vs gold 8 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Specimen #: F. Race: WHITE. Physician (s) : AMENDED. SPECIMEN: A: INTERPECTORAL NODE B: LEFT BREAST AND AXILLARY CONTENTS. FINAL DIAGNOSIS: A. LYMPH NODE, LEFT INTERPECTORAL, EXCISION: - METASTATIC DUCTAL CARCINOMA WITH EXTRACAPSULAR EXTENSION. SIZE OF DEPOSIT: 0.6 CM. EXTENT OF EXTRANODAL TUMOR: 4 MM (See comment;. ONE LYMPH NODE EXAMINED. B. BREA...`

### `tcga1_18.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 12}`
- **Prediction:** `{'status': 'present', 'value': 11, 'evidence': 'SEVEN OF ELEVEN EXAMINED LYMPH NODES WITH METASTATIC CARCINOMA;'}`
- **Explanation:** Predicted 11 vs gold 12 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Specimen #: F. Race: WHITE. Physician (s) : AMENDED. SPECIMEN: A: INTERPECTORAL NODE B: LEFT BREAST AND AXILLARY CONTENTS. FINAL DIAGNOSIS: A. LYMPH NODE, LEFT INTERPECTORAL, EXCISION: - METASTATIC DUCTAL CARCINOMA WITH EXTRACAPSULAR EXTENSION. SIZE OF DEPOSIT: 0.6 CM. EXTENT OF EXTRANODAL TUMOR: 4 MM (See comment;. ONE LYMPH NODE EXAMINED. B. BREA...`

### `tcga1_33.txt` · `tumor_size` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 1.5}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present=1.5.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: Race: WHITE. Physician (s) : I. SPECIMEN: A: SENTINAL LYMPH NODE #1. B: SENTINAL LYMPH NODE #2. C: LEFT BREAST TISSUE. FINAL DIAGNOSIS: A. LYMPH NODE, SENTINEL #1, EXCISIONAL BIOPSY: - TWO (2) LYMPH NODES NEGATIVE FOR MALIGNANCY BY ROUTINE AND. IMMUNOHISTOCHEMICAL STAINS. B. LYMPH NODE, SENTINEL #2, EXCISIONAL BIOPSY: - ONE (1) LYMPH NO...`

### `tcga1_4.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'NUCLEAR GRADE 2'}`
- **Explanation:** Predicted present='2' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Specimen # : F. Race: BLACK. AMENDED. SPECIMEN: A: LEFT SENTINEL LYMPH NODE B: LEFT BREAST TISSUE. FINAL DIAGNOSIS: A. LYMPH NODE, LEFT SENTINEL, EXCISION: - NEGATIVE FOR MALIGNANCY BY IMMUNOHISTOCHEMISTRY. B. BREAST, LEFT, LUMPECTOMY: - INFILTRATING DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED BY COMBINED. HISTOLOGIC CRITERIA. - MAXIMUM TUMOR DIMEN...`

### `tcga1_48.txt` · `pathologic_stage` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': 'I', 'evidence': 'AJCC Stage I'}`
- **Explanation:** Predicted present='I' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Specimen #: Race : WHITE. SPECIMEN: A: LEFT BREAST LUMPECTOMY B: LEFT AXILLARY CONTENTS. C: SENTINEL NODE #1. FINAL DIAGNOSIS: A. BREAST, LEFT, LUMPECTOMY: - TUMOR TYPE: INFILTRATING DUCTAL CARCINOMA. - NOTTINGHAM GRADE: POORLY DIFFERENTIATED (Grade 3). - NOTTINGHAM SCORE: 9 OF 9 (Tubules= 3, Nuclei= 3, Mitoses= 3 mitotic. count 24 per 10 high powe...`

### `tcga1_60.txt` · `histologic_grade` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': '3'}`
- **Prediction:** `{'status': 'present', 'value': '3', 'evidence': 'G3'}`
- **Explanation:** Value (present='3') matches gold, but cited quote 'G3' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `SURGICAL REPORT. Sex: F. Date Collected: Date Received: M.R. Number. Doctor: Account Number. PRE-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. POST-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. PROCEDURE. RIGHT BREAST LUMPECTOMY WITH SENTINEL LYMPH NODE BIOPSY, F.S., POSSIBLE AXILLARY DISSECTION, POSSIBLE. CED INSERTION. TISSUES. A. LYMPH NODE (S) - RIGHT SENTINEL...`

### `tcga1_60.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `SURGICAL REPORT. Sex: F. Date Collected: Date Received: M.R. Number. Doctor: Account Number. PRE-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. POST-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. PROCEDURE. RIGHT BREAST LUMPECTOMY WITH SENTINEL LYMPH NODE BIOPSY, F.S., POSSIBLE AXILLARY DISSECTION, POSSIBLE. CED INSERTION. TISSUES. A. LYMPH NODE (S) - RIGHT SENTINEL...`

### `tcga1_61.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'ductal carcinoma in situ', 'evidence': 'DCIS'}`
- **Explanation:** Histology mismatch: predicted 'ductal carcinoma in situ' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Chief of Pathology. specimen. Status SOUT. spec Type: SURGICAL P. TREOPERATIVA. BREAST CANCER IN SITU/NIPPLE DISCHARGE/LT BREAST MACROMASTIA. OPERATION PERFORSED. DOCTOR (S) : PROCEDURE: SENTINEL NODE DEEP AXILLARY. TISSUE REGIOVED. A. LT BREAST TISSUE. B. RT SIMPLE MASTECTOMY. C. RT AXILLA SENTINEL NODE #1. PART A RECEIVED FRESH LABELED. LEFT BREA...`

### `tcga1_66.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'NUCLEAR GRADE II'}`
- **Explanation:** Predicted present='2' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Chief of Pathology. Specimen: Req# 2. Spec Type: SURGICAL P. LEFT BREAST CANCER INVASIVE. OPERATION PERFORNED. DOCTOR (8) : PROCEDURE: STMPLE MASTRCTOMY/EX) EXCTSIONAL SENTINEL NODE. A. LT MASTECTOMY. B. RT MASTECTOMY. c. LT SENTINEL NODE #1. D. LT SENTINEL NODE #2. PART A RECEIVED LABELED. LEFT MASTECTOMY STITCH AT. 12 O'CLOCK, IS A SIMPLE MASTECT...`

### `tcga1_66.txt` · `lymphovascular_invasion` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'absent', 'value': None, 'evidence': 'LYMPHATIC INVASION IS NOT IDENTIFIED'}`
- **Explanation:** Predicted absent=None on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Chief of Pathology. Specimen: Req# 2. Spec Type: SURGICAL P. LEFT BREAST CANCER INVASIVE. OPERATION PERFORNED. DOCTOR (8) : PROCEDURE: STMPLE MASTRCTOMY/EX) EXCTSIONAL SENTINEL NODE. A. LT MASTECTOMY. B. RT MASTECTOMY. c. LT SENTINEL NODE #1. D. LT SENTINEL NODE #2. PART A RECEIVED LABELED. LEFT MASTECTOMY STITCH AT. 12 O'CLOCK, IS A SIMPLE MASTECT...`

### `tcga1_73.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'NUCLEAR GRADE II/III'}`
- **Explanation:** Predicted present='2' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Path- site : breast, central portion (50.1. Chief of. specimen: spec Type: SURGICAL P. RT BR CA - INVASIVE. DOCTOR(s) $. PROCEDURE: A.RT BR TISSUE. B.RT AX SENTINEL NODE #1. C.RT AX SENTINEL NODE #2. D.RT AX SENTINEL NODE #3. PART A RECEIVED LABELED. RIGHT BREAST, IS A SIMPLE. MASTECTOMY SPECIMEN MEASURING 28 x 27 x 5.7 CM. THE NIPPLE IS. UNREMARKA...`

### `tcga1_73.txt` · `tumor_size` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 2.2}`
- **Prediction:** `{'status': 'present', 'value': 1.6, 'evidence': '1.6 CM IN GREATEST DIMENSION'}`
- **Explanation:** Numeric value mismatch: predicted 1.6 vs gold 2.2.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Path- site : breast, central portion (50.1. Chief of. specimen: spec Type: SURGICAL P. RT BR CA - INVASIVE. DOCTOR(s) $. PROCEDURE: A.RT BR TISSUE. B.RT AX SENTINEL NODE #1. C.RT AX SENTINEL NODE #2. D.RT AX SENTINEL NODE #3. PART A RECEIVED LABELED. RIGHT BREAST, IS A SIMPLE. MASTECTOMY SPECIMEN MEASURING 28 x 27 x 5.7 CM. THE NIPPLE IS. UNREMARKA...`

### `tcga1_79.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'ductal carcinoma in situ', 'evidence': 'DCIS'}`
- **Explanation:** Histology mismatch: predicted 'ductal carcinoma in situ' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `This report contains corrections, additions or deletions. Any previous versions are stored internally and are available if necessary. Specimen: Spec Type: SURGICAL P. Suba Dr: LEFT BREAST CANCER INVASIVE. DOCTOR (S) 3. PROCEDURE: SENTINEL NODR BX/SIMPLE MASTECTOMY. A. LT SENTINEL NODE #1 - FS. B. LEFT BREAST. C. LEFT AXILLARY NODES. D. ADDITIONAL A...`

### `tcga1_82.txt` · `tumor_size` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 3.0}`
- **Prediction:** `{'status': 'present', 'value': 2.0, 'evidence': 'TUMOR SIZE: 2.0 CM'}`
- **Explanation:** Numeric value mismatch: predicted 2.0 vs gold 3.0.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Specimen #: (Age: F Race: Physician (s) : AMENDED. SPECIMEN: LEFT BREAST MASTECTOMY AND AXILLARY CONTENTS. FINAL DIAGNOSIS: A. BREAST, LEFT RADICAL MASTECTOMY: - RESIDUAL INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED BY. COMBINED HISTOLOGIC CRITERIA, PRESENT IN THE AREA OF BIOPSY CAVITY. AND LOWER OUTER QUADRANT. ESTIMATED TUMOR SIZE BASED O...`

### `tcga1_84.txt` · `tumor_size` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 3.5}`
- **Prediction:** `{'status': 'present', 'value': 0.5, 'evidence': '5 MM IN GREATEST DIMENSION'}`
- **Explanation:** Numeric value mismatch: predicted 0.5 vs gold 3.5.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Chief of Pathology. Specimen: !tatus: SOUT. Spec Type: SURGICAL P. GROSS DESCRIPTION. C RECEIVED LABELED. RIGHT NONSENTINEL NODE #1 IS A 3.4. x 2 x 1.5 CM PORTION OF YELLOW FATTY TISSUE WHICH IS A GROSSLY FAT. REPLACED LYMPH NODE SUBMITTED ENTIRELY LABELED C1 THROUGH C3. D RECEIVED LABELED. RIGHT BREAST SIMPLE MASTECTOMY. STITCH AT 12 O' CLOCK IS A...`

### `tcga1_84.txt` · `lymph_nodes_positive` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 3}`
- **Prediction:** `{'status': 'present', 'value': 1, 'evidence': '1 OF 16 LYMPH NODES EXAMINED'}`
- **Explanation:** Predicted 1 vs gold 3 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Chief of Pathology. Specimen: !tatus: SOUT. Spec Type: SURGICAL P. GROSS DESCRIPTION. C RECEIVED LABELED. RIGHT NONSENTINEL NODE #1 IS A 3.4. x 2 x 1.5 CM PORTION OF YELLOW FATTY TISSUE WHICH IS A GROSSLY FAT. REPLACED LYMPH NODE SUBMITTED ENTIRELY LABELED C1 THROUGH C3. D RECEIVED LABELED. RIGHT BREAST SIMPLE MASTECTOMY. STITCH AT 12 O' CLOCK IS A...`

### `tcga1_84.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 19}`
- **Prediction:** `{'status': 'present', 'value': 16, 'evidence': '1 OF 16 LYMPH NODES EXAMINED'}`
- **Explanation:** Predicted 16 vs gold 19 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Chief of Pathology. Specimen: !tatus: SOUT. Spec Type: SURGICAL P. GROSS DESCRIPTION. C RECEIVED LABELED. RIGHT NONSENTINEL NODE #1 IS A 3.4. x 2 x 1.5 CM PORTION OF YELLOW FATTY TISSUE WHICH IS A GROSSLY FAT. REPLACED LYMPH NODE SUBMITTED ENTIRELY LABELED C1 THROUGH C3. D RECEIVED LABELED. RIGHT BREAST SIMPLE MASTECTOMY. STITCH AT 12 O' CLOCK IS A...`

### `tcga1_89.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'ductal carcinoma in situ', 'evidence': 'DCIS'}`
- **Explanation:** Histology mismatch: predicted 'ductal carcinoma in situ' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Acct# : Unit# : Specimen. Spec Type: SURGICAL P. PREOPERATE IVE DIAGNOSIS. RIGHT BREAST CANCER - INVASIVE. OPERATION PERFORMED. DOCTOR (s) : PROCEDURE: MASTECTOMY, PARTIAL LUMPECTOMY, SENTINEL NODE BX. TISSUM REMOVED. A. RT AXILLARY SENTINEL NODE #1. B. RT AXILLARY SENTINEL NODE #2. C. RT BREAST. D. RT BREAST DEEP AND LATERAL MARGIN. GROSS DESCRIPT...`

### `tcga2_13.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': 'moderately to poorly differentiated', 'evidence': 'Moderately to poorly differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'moderately to poorly differentiated' vs gold '2'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SPECIMEN. A. Right colon. B. Liver biopsy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Ascending colon cancer. GROSS DESCRIPTION. A. Received fresh for tissue procurement, labeled "right. colon", is a previously unopened, 12 cm segment of. proximal. right colon with attached 6 cm of distal ileum surfaced by smooth. to. scabrous tan-pink serosa with a moderat...`

### `tcga2_24.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': 'poorly differentiated', 'evidence': 'poorly differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'poorly differentiated' vs gold '2'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SPECIMEN. A. Apical lymph node. B. Extended right nemi-colectomy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Colon cancer. GROSS DESCRIPTION. A. Received in formalin labeled "apical lymph node" is an. 0.6 cm. in greatest dimension soft tan lymph node. It is. bisected. AS-1. B. Received fresh in a container labeled "extended right. hemi-colectomy" is a previ...`

### `tcga2_37.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'present', 'value': 1}`
- **Prediction:** `{'status': 'absent', 'value': 0, 'evidence': 'lymph node, excisional biopsy: Single lymph node negative for metastatic tumor (0/1)'}`
- **Explanation:** Polarity inversion: predicted absent=0 when expert gold is present=1.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `SPECIMEN. A. Liver lesion. B. Paraaortic lymph node. C. Rectosigmoid colon. CLINICAL NOTES. CLINICAL HISTORY: Sigmoid colon cancer. FROZEN SECTION DIAGNOSIS. A. , left lobe, excision: Metastatic adenocarcinoma. 0. GROSS DESCRIPTION. A. The specimen is received fresh for frozen section. labeled "A. Left liver lesion" and consists of a tan 0.8 X. 0.3...`

### `tcga2_8.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': 'poorly differentiated', 'evidence': 'poorly differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'poorly differentiated' vs gold '2'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SPECIMEN. A. Transverse colon. B. Appendix. CLINICAL NOTES. PRE-OP DIAGNOSIS: Please check for microsatelite instability on. specimen A. GROSS DESCRIPTION. A. Received fresh, subsequently fixed in formalin labeled. "transverse colon" is a transverse colon with an abundant portion. of. omentum attached. The omentum is 70.0 x 15.0 X 1.2 cm. The oment...`

### `tcga3_17.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'present', 'value': 17}`
- **Prediction:** `{'status': 'absent', 'value': 0, 'evidence': 'THREE (3) LYMPH NODES, NEGATIVE'}`
- **Explanation:** Polarity inversion: predicted absent=0 when expert gold is present=17.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `ADDENDA: Addendum. HER2 FISH STUDIES PERFORMED ON THE ADENOCARCINOMA ARE NEGATIVE. # Cells Analyzed: 74. % Hyperdiploid: 9(12.2%). HER2 IMMUNOPEROXIDASE STUDIES PERFORMED ON THE ADENOCARCINOMA ARE NEGATIVE. IHC score; 0. This result should be Integrated with all clinical and pathologic data in the determination of a comprehensive diagnostic. and tr...`

### `tcga3_31.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 41}`
- **Prediction:** `{'status': 'present', 'value': 48, 'evidence': 'lymph nodes examined: 48'}`
- **Explanation:** Predicted 48 vs gold 41 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `M. Facility: Specimen(s) Received. 1. Lymph-Node: ST19 Splenic nodes. 2. Lymph node: Stn 20 celiac nodes. 3. Lymph node: Common hepatic nodes ST18. 4. Lymph node: Common hepatic nodes ST18. 5. Lymph node: Celiac nodes. 6. Lymph node: Lymph node station 4L. 7. Lymph node: Lymph node station 7. 8. Soft Tissue: Thoracic esophague proximal stomach. Put...`

### `tcga3_39.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'present', 'value': 3}`
- **Prediction:** `{'status': 'absent', 'value': 0, 'evidence': 'One lymph node negative'}`
- **Explanation:** Polarity inversion: predicted absent=0 when expert gold is present=3.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `PREVIOUS DIAGNOSIS INQUIRY. 2. SEX: M. PROCEDURE: SPHS. Dysphagia in. with endoscopy showing diagnosis of esophageal. adenocarcinoma - T3 N1 MX tumor. Biopsy of nodular tumor from 40-44 cm -. invasive moderately differentiated adenocarcinoma. Clinical Diagnosis: Esophageal cancer. Operative Procedure: Transhiatal esophagectomy. (paraesophageal lymp...`

### `tcga3_39.txt` · `margins` · `negation_error`
- **Gold:** `{'status': 'absent', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': 'involved', 'evidence': 'RESECTION MARGIN INVOLVED'}`
- **Explanation:** Polarity inversion: predicted present='involved' when expert gold is absent=None.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `PREVIOUS DIAGNOSIS INQUIRY. 2. SEX: M. PROCEDURE: SPHS. Dysphagia in. with endoscopy showing diagnosis of esophageal. adenocarcinoma - T3 N1 MX tumor. Biopsy of nodular tumor from 40-44 cm -. invasive moderately differentiated adenocarcinoma. Clinical Diagnosis: Esophageal cancer. Operative Procedure: Transhiatal esophagectomy. (paraesophageal lymp...`

### `tcga3_40.txt` · `margins` · `negation_error`
- **Gold:** `{'status': 'absent', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': 'involved', 'evidence': 'RESECTION MARGIN INVOLVED'}`
- **Explanation:** Polarity inversion: predicted present='involved' when expert gold is absent=None.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `PREVIOUS DIAGNOSIS INQUIRY. 1. SEX: F. PROCEDURE: SPHS. Source of Specimen: Esophagus. Incidentally discovered distal esophageal. adenocarcinoma which may well be arising in Barrett's mucosa. Operative. Procedure: Transhiatal esophagectomy. Specimen submitted: Distal esophagus. and proximal stomach. PROCEDURE: SPGD. "Distal esophagus, proximel stom...`

### `tcga4_1.txt` · `histologic_grade` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'G2'}`
- **Explanation:** Value (present='2') matches gold, but cited quote 'G2' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `Examination: Histopathological examination. collected on: Clinical diagnosis: Adenocarcinoma ventriculi G2, intestinal type, invasive tumour of the gastric body. Examination performed or. Macroscopic description: Sent material consisting of the stomach, having been cut out along the greater curvature, sized 15 x 15.5 cm. with the omentum sized 30 x...`

### `tcga4_12.txt` · `histologic_grade` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'G2'}`
- **Explanation:** Value (present='2') matches gold, but cited quote 'G2' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `page 1 / 1. Examination: Histopathological examination. Material: 1. Multiple organ resection - stomach. Expected time of examination: Clinical diagnosis: Cancer of the stomach. Macroscopic description: Sent material containing the stomach, incised along the greater curvature, sized 21.8 x 13.4 cm with the omentum sized 29 x 22. cm. Tumour sized 9....`

### `tcga4_16.txt` · `histologic_grade` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'G2'}`
- **Explanation:** Value (present='2') matches gold, but cited quote 'G2' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `page 1 / 1. copy No. 1. Examination: Histopathological examination. Material: 1. Multiple organ resection - stomach. Expected time of examination: Clinical diagnosis: Gastric cancer. Macroscopic description: The collected material consisting of the stomach, after being incised along the greater curvature, sized 19.8 X 10.8 cm with the. omentum size...`

### `tcga4_17.txt` · `histologic_grade` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'G2'}`
- **Explanation:** Value (present='2') matches gold, but cited quote 'G2' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `page 1 / 1. original. Examination: Histopathological examination. Material: 1. Total organ resection - stomach. Expected time of examination: Clinical diagnosis: Gastric cancer, partial resection. Macroscopic description: Specimen consisting of the stomach, after having been excised along the greater curvature, sized 14.5 X 10.5 cm with the. omentu...`

### `tcga5_117.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '3'}`
- **Prediction:** `{'status': 'present', 'value': '1', 'evidence': 'grade I'}`
- **Explanation:** Categorical mismatch: predicted '1' vs gold '3'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `CLINICAL DIAGNOSIS: R/O Carcinosarcoma. Specimen : liver. Gross Photo : 1. GROSS: 1. Specimen: Liver: 10.0 X 9.0 X 12.0 cm, fixed. 2. Tumor location: left. Tumor number: one. Tumor size: 5.5 X 3.5 X 5.0 cm. 3. Satellite nodule: no. 4. Gross type. HCC: expanding nodular. 5. Tumor necrosis: no. 6. Hemorrhage/peliosis: no. 7. Portal vein invasion: yes...`

### `tcga5_178.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '3'}`
- **Prediction:** `{'status': 'present', 'value': 'moderately differentiated', 'evidence': 'moderately differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'moderately differentiated' vs gold '3'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `CLINICAL DIAGNOSIS: Hepatocellular carcinoma suggested. Specimen : Liver ,LN. Gross Photo : GROSS: Specimen status: Fresh. Operation: Partial hepatectomy. Organ: Liver (18.0 x 9.5 X 7.0 cm, 617.0 gm). Gallbladder (7.3 cm in length, 3.1 cm in diameter, 0,3 cm in thickness). [Liver]. Lesion: A hepatic mass. Size: 8,5 x 7.8 X 10.5 cm. Cut surface: Wel...`

