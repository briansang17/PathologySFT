# Automated Error Analysis: `v3_seed42_vote5` (`TCGA-242 final`)

- **Total field-level errors:** `495`

## 1. Error Distribution by Type

| Error Type | Count | Share | Recommended Corrective Action |
| --- | ---: | ---: | --- |
| `missing_value_error` | 417 | 84.2% | Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing. |
| `hallucinated_information` | 28 | 5.7% | Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field. |
| `histological_confusion` | 25 | 5.1% | Standardize WHO histology terminology and expand rare subtype examples in training data. |
| `evidence_attribution_error` | 18 | 3.6% | Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing. |
| `incorrect_categorical_value` | 4 | 0.8% | Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples. |
| `incorrect_numerical_extraction` | 2 | 0.4% | Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2. |
| `negation_error` | 1 | 0.2% | Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim. |

## 2. Error Distribution by Pathology Category

| Category | Total Errors | Top Error Types |
| --- | ---: | --- |
| `lymph_nodes_examined` | 93 | `missing_value_error` (92), `incorrect_numerical_extraction` (1) |
| `lymph_nodes_positive` | 91 | `missing_value_error` (90), `negation_error` (1) |
| `margins` | 73 | `missing_value_error` (73) |
| `histologic_grade` | 57 | `missing_value_error` (32), `evidence_attribution_error` (18), `incorrect_categorical_value` (4) |
| `lymphovascular_invasion` | 53 | `missing_value_error` (48), `hallucinated_information` (5) |
| `tumor_size` | 50 | `missing_value_error` (40), `hallucinated_information` (9), `incorrect_numerical_extraction` (1) |
| `histology` | 36 | `histological_confusion` (25), `missing_value_error` (11) |
| `laterality` | 25 | `missing_value_error` (15), `hallucinated_information` (10) |
| `perineural_invasion` | 11 | `missing_value_error` (11) |
| `pathologic_stage` | 6 | `missing_value_error` (5), `hallucinated_information` (1) |

## 3. Representative Error Examples

### `tcga1_13.txt` · `laterality` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 'left'}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present='left'.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : AMENDED ICD-0-3. SPECIMEN: LEFT BREAST MASS. FINAL DIAGNOSIS: BREAST, LEFT, BIOPSY: POORLY DIFFERENTIATED INVASIVE DUCTAL CARCINOMA (GRADE III/III PER. MODIFIED BLOOM RICHARDSON GRADING) WITH EXTENSIVE NECROSIS. TUMOR SIZE = 3.0 CM (MEASURED GROSSLY). MINIMAL IN-SITU COMPONENT (HIGH GRADE). LYMPHVASCULAR SPA...`

### `tcga1_14.txt` · `tumor_size` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 5.2}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present=5.2.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age. F. Race WHITE. Physician (s) : AMENDED. SPECIMEN: RIGHT BREAST AND AXILLARY CONTENTS Site: breast, NOS C50.9 1/24/11 to. FINAL DIAGNOSIS: BREAST AND AXILLARY CONTENTS, RIGHT, MASTECTOMY: - INFILTRATING LOBULAR CARCINOMA. FOCAL LOBULAR CARCINOMA IN SITU AND CANCERIZATION OF TERMINAL DUCTS. - FOCAL DUCTAL CARCINOMA IN SITU,SOLID AND...`

### `tcga1_14.txt` · `lymph_nodes_positive` · `missing_value_error`
- **Gold:** `{'status': 'absent', 'value': 0}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is absent=0.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age. F. Race WHITE. Physician (s) : AMENDED. SPECIMEN: RIGHT BREAST AND AXILLARY CONTENTS Site: breast, NOS C50.9 1/24/11 to. FINAL DIAGNOSIS: BREAST AND AXILLARY CONTENTS, RIGHT, MASTECTOMY: - INFILTRATING LOBULAR CARCINOMA. FOCAL LOBULAR CARCINOMA IN SITU AND CANCERIZATION OF TERMINAL DUCTS. - FOCAL DUCTAL CARCINOMA IN SITU,SOLID AND...`

### `tcga1_14.txt` · `lymph_nodes_examined` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 11}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present=11.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age. F. Race WHITE. Physician (s) : AMENDED. SPECIMEN: RIGHT BREAST AND AXILLARY CONTENTS Site: breast, NOS C50.9 1/24/11 to. FINAL DIAGNOSIS: BREAST AND AXILLARY CONTENTS, RIGHT, MASTECTOMY: - INFILTRATING LOBULAR CARCINOMA. FOCAL LOBULAR CARCINOMA IN SITU AND CANCERIZATION OF TERMINAL DUCTS. - FOCAL DUCTAL CARCINOMA IN SITU,SOLID AND...`

### `tcga1_14.txt` · `margins` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 'involved'}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present='involved'.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age. F. Race WHITE. Physician (s) : AMENDED. SPECIMEN: RIGHT BREAST AND AXILLARY CONTENTS Site: breast, NOS C50.9 1/24/11 to. FINAL DIAGNOSIS: BREAST AND AXILLARY CONTENTS, RIGHT, MASTECTOMY: - INFILTRATING LOBULAR CARCINOMA. FOCAL LOBULAR CARCINOMA IN SITU AND CANCERIZATION OF TERMINAL DUCTS. - FOCAL DUCTAL CARCINOMA IN SITU,SOLID AND...`

### `tcga1_16.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : AMENDED. SPECIMEN: A: RIGHT SENTINEL LYMPH NODE #1. B: LEFT SENTINEL LYMPH NODE #1 C: LEFT BREAST LUMPECTOMY. D: LEFT BREAST FINAL SUPERIOR MARGIN. E: RIGHT BREAST LUMPECTOMY. FINAL DIAGNOSIS: A. LYMPH NODE, RIGHT SENTINEL #1, EXCISION: - NEGATIVE FOR MALIGNANCY BY H&E AND CYTOKERATIN IMMUNOHISTOCHEMISTRY. B...`

### `tcga1_60.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '3'}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': '2'}`
- **Explanation:** Categorical mismatch: predicted '2' vs gold '3'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SURGICAL REPORT. Sex: F. Date Collected: Date Received: M.R. Number. Doctor: Account Number. PRE-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. POST-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. PROCEDURE. RIGHT BREAST LUMPECTOMY WITH SENTINEL LYMPH NODE BIOPSY, F.S., POSSIBLE AXILLARY DISSECTION, POSSIBLE. CED INSERTION. TISSUES. A. LYMPH NODE (S) - RIGHT SENTINEL...`

### `tcga1_60.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `SURGICAL REPORT. Sex: F. Date Collected: Date Received: M.R. Number. Doctor: Account Number. PRE-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. POST-OPERATIVE DIAGNOSIS. RIGHT BREAST CA. PROCEDURE. RIGHT BREAST LUMPECTOMY WITH SENTINEL LYMPH NODE BIOPSY, F.S., POSSIBLE AXILLARY DISSECTION, POSSIBLE. CED INSERTION. TISSUES. A. LYMPH NODE (S) - RIGHT SENTINEL...`

### `tcga1_66.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'NUCLEAR GRADE II'}`
- **Explanation:** Predicted present='2' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Chief of Pathology. Specimen: Req# 2. Spec Type: SURGICAL P. LEFT BREAST CANCER INVASIVE. OPERATION PERFORNED. DOCTOR (8) : PROCEDURE: STMPLE MASTRCTOMY/EX) EXCTSIONAL SENTINEL NODE. A. LT MASTECTOMY. B. RT MASTECTOMY. c. LT SENTINEL NODE #1. D. LT SENTINEL NODE #2. PART A RECEIVED LABELED. LEFT MASTECTOMY STITCH AT. 12 O'CLOCK, IS A SIMPLE MASTECT...`

### `tcga1_73.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'nuclear GRADE II'}`
- **Explanation:** Predicted present='2' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Path- site : breast, central portion (50.1. Chief of. specimen: spec Type: SURGICAL P. RT BR CA - INVASIVE. DOCTOR(s) $. PROCEDURE: A.RT BR TISSUE. B.RT AX SENTINEL NODE #1. C.RT AX SENTINEL NODE #2. D.RT AX SENTINEL NODE #3. PART A RECEIVED LABELED. RIGHT BREAST, IS A SIMPLE. MASTECTOMY SPECIMEN MEASURING 28 x 27 x 5.7 CM. THE NIPPLE IS. UNREMARKA...`

### `tcga1_93.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '3', 'evidence': 'NUCLEAR GRADE III/III'}`
- **Explanation:** Predicted present='3' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `1. y. /F. Speciment. Spec Type: SURGICAL P. PREOPERATIVE DIAGNOSIS. LEFT BREAST CANCER INVASIVE. OPERATION PERFORMED. DOCTOR (s) : PROCEDURE: MASTECTOMY COMPLETR/SIMPLE w/ SENTINED NODE BX. TISSUE REMOVED. A. LT SIMPLE MASTECTOMY. B. LT AXILLA SENTINEL NODE #1. C. LT UPPER INNER CORE BX. D. LT BREAST SUPERFICIAL MARGIN. E. LT AXILLA SENTINEL NODE #...`

### `tcga1_95.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_lobular_carcinoma'}`
- **Prediction:** `{'status': 'present', 'value': 'invasive ductal carcinoma', 'evidence': 'INTRALOBULAR'}`
- **Explanation:** Histology mismatch: predicted 'invasive ductal carcinoma' vs gold 'invasive_lobular_carcinoma'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `34. Unit#: : Specimen: Spec Type: SURGICAL P. PREOPERATIVE DIAGNOSIS. RIGHT BREAST CANCER INVASIVE. OPERATION PERFORMED. DOCTOR. PROCEDURE: MASTECTOMY MODIFIED RADICAL. TISSUE REMOVED. A. RT BREAST MASTECTOMY. B. RT AXILLARY NODE DISSECTION. GROSS DESCRIPTION. RECEIVED IN 2 PARTS. A RECEIVED LABELED. RIGHT BREAST STITCH 12 O'CLOCK IS A. 650 GRAM SI...`

### `tcga2_13.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': 'moderately to poorly differentiated', 'evidence': 'moderately to poorly differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'moderately to poorly differentiated' vs gold '2'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SPECIMEN. A. Right colon. B. Liver biopsy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Ascending colon cancer. GROSS DESCRIPTION. A. Received fresh for tissue procurement, labeled "right. colon", is a previously unopened, 12 cm segment of. proximal. right colon with attached 6 cm of distal ileum surfaced by smooth. to. scabrous tan-pink serosa with a moderat...`

### `tcga2_15.txt` · `tumor_size` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': 3.5, 'evidence': 'Tumor size: 3.5 cm'}`
- **Explanation:** Predicted present=3.5 on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `[CGA-A6-2685 -. SPECIMEN. Left colon. CLINICAL NOTES. PRE-OP DIAGNOSIS: Sigmoid colon cancer. GROSS DESCRIPTION. The specimen is received unfixed labeled "left colon" and. consists of a colectomy specimen measuring 30 cm in length. and 3 cm in diameter. There is abundant pericolonic fat. The entire. specimen is 7 cm in diameter. The colon is opened...`

### `tcga2_15.txt` · `laterality` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': 'left', 'evidence': 'left colon'}`
- **Explanation:** Predicted present='left' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `[CGA-A6-2685 -. SPECIMEN. Left colon. CLINICAL NOTES. PRE-OP DIAGNOSIS: Sigmoid colon cancer. GROSS DESCRIPTION. The specimen is received unfixed labeled "left colon" and. consists of a colectomy specimen measuring 30 cm in length. and 3 cm in diameter. There is abundant pericolonic fat. The entire. specimen is 7 cm in diameter. The colon is opened...`

### `tcga2_24.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': 'moderately to focally poorly differentiated', 'evidence': 'Moderately to focally poorly differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'moderately to focally poorly differentiated' vs gold '2'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SPECIMEN. A. Apical lymph node. B. Extended right nemi-colectomy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Colon cancer. GROSS DESCRIPTION. A. Received in formalin labeled "apical lymph node" is an. 0.6 cm. in greatest dimension soft tan lymph node. It is. bisected. AS-1. B. Received fresh in a container labeled "extended right. hemi-colectomy" is a previ...`

### `tcga2_46.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'mucinous_adenocarcinoma'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'Adenocarcinoma'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'mucinous_adenocarcinoma'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Date Coll: SPECIMEN. A. Subtotal colectomy. B. Appendix. CLINICAL NOTES. PRE-OP DIAGNOSIS: Carcinoma splenic flexure. POST-OP DIAGNOSIS: Same, hepatic flexure to sigmoid-descending. colon junction. GROSS DESCRIPTION. A. Received fresh labeled "subtotal colectomy" is a. previously unopened and unoriented 35 cm. segment of colon. surfaced by smooth t...`

### `tcga2_49.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'mucinous_adenocarcinoma'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'adenocarcinoma'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'mucinous_adenocarcinoma'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `SPECIMEN. A. Apical lymph node. B. Left hemicolectomy, left nephrectomy, distal pancreas, spleen,. proximal jejunum. C. Appendix. CLINICAL NOTES. CLINICAL HISTORY: Carcinoma descending colon invading hilum left. kidney, distal pancreas, segment of jejunum. GROSS DESCRIPTION. A. The specimen is Received in formalin, labeled "apical. lymph node" and ...`

### `tcga2_52.txt` · `lymph_nodes_examined` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 60}`
- **Prediction:** `{'status': 'present', 'value': 1, 'evidence': 'One 60 lymph nodes is positive'}`
- **Explanation:** Numeric value mismatch: predicted 1 vs gold 60.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Final Surgical Pathology Report. Procedure : Diagnosis. Colon, ileocolectomy: Moderately differentiated adenocarcinoma of the transverse colon. invasive through muscular wall into attached greater omentum (pT3). Metastatic adenocarcinoma in 1 of 60 lymph nodes (pN1). Extranodal tumor present. Serosal adhesions. Appendix with serosal adhesions. Rese...`

### `tcga3_39.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'present', 'value': 3}`
- **Prediction:** `{'status': 'absent', 'value': 0, 'evidence': 'One lymph node negative'}`
- **Explanation:** Polarity inversion: predicted absent=0 when expert gold is present=3.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `PREVIOUS DIAGNOSIS INQUIRY. 2. SEX: M. PROCEDURE: SPHS. Dysphagia in. with endoscopy showing diagnosis of esophageal. adenocarcinoma - T3 N1 MX tumor. Biopsy of nodular tumor from 40-44 cm -. invasive moderately differentiated adenocarcinoma. Clinical Diagnosis: Esophageal cancer. Operative Procedure: Transhiatal esophagectomy. (paraesophageal lymp...`

### `tcga3_4.txt` · `histologic_grade` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': '1'}`
- **Prediction:** `{'status': 'present', 'value': '1', 'evidence': 'G1'}`
- **Explanation:** Value (present='1') matches gold, but cited quote 'G1' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `FINAL DIAGNOSIS: PART 1: DISTAL LEFT MAINSTEM, BIOPSY: A. SUBOPTIMAL, MINUTE FRAGMENT CONSISTS OF BRONCHIAL MUCOSA. B. NO TUMOR SEEN. PART 2: BRONCHUS INTERMEDIUS BIOPSY: A. MINUTE FRAGMENT OF BRONCHIAL MUCOSA WITH MINIMAL INFLAMMATION. B. NO TUMOR SEEN. PART 3: LEFT GASTRIC TISSUE, BIOPSY: FRAGMENT OF FIBROUS-ADIPOSE TISSUE WITH SINGLE LYMPH NODE ...`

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

### `tcga5_264.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '1'}`
- **Prediction:** `{'status': 'present', 'value': '3', 'evidence': 'Grade 3'}`
- **Explanation:** Categorical mismatch: predicted '3' vs gold '1'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `CONFIDENTIAL. Demographics (for. verification purposes). Date of Birth: Sex: F. Collected Date/Time. Received Date/Time. Specimen Description. A. Gallbladder at. B. Right hepatectomy at. Clinical Information. Hepatitis B-HCC. Infectious patient: No. Immunocompromised: No. History of neoplasm: No. Diagnosis. A. Gallbladder, cholecystectomy: Gallblad...`

### `tcga5_41.txt` · `tumor_size` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 1.0}`
- **Prediction:** `{'status': 'present', 'value': 10.0, 'evidence': 'Tumor size: 10 cm'}`
- **Explanation:** Numeric value mismatch: predicted 10.0 vs gold 1.0.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Diagnosis: A: Liver, capsule at lesser curve of stomach, excision. - Dense fibrous tissue with chronic inflammation and necrotic. debris with. numerous hemosiderin laden macrophages. - Negative for malignancy. B: Liver, segments 2 and 3, left hepatic resection. Histologic tumor type/subtype: hepatocellular carcinoma (see. comment). Histologic grade...`

