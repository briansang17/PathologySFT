# Automated Error Analysis: `v3_seed42_greedy` (`TCGA-242 dev`)

- **Total field-level errors:** `535`

## 1. Error Distribution by Type

| Error Type | Count | Share | Recommended Corrective Action |
| --- | ---: | ---: | --- |
| `missing_value_error` | 313 | 58.5% | Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing. |
| `evidence_attribution_error` | 106 | 19.8% | Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing. |
| `hallucinated_information` | 47 | 8.8% | Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field. |
| `histological_confusion` | 33 | 6.2% | Standardize WHO histology terminology and expand rare subtype examples in training data. |
| `incorrect_categorical_value` | 11 | 2.1% | Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples. |
| `incorrect_numerical_extraction` | 10 | 1.9% | Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2. |
| `negation_error` | 10 | 1.9% | Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim. |
| `multi_specimen_or_nodal_summation` | 5 | 0.9% | Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples. |

## 2. Error Distribution by Pathology Category

| Category | Total Errors | Top Error Types |
| --- | ---: | --- |
| `margins` | 95 | `missing_value_error` (60), `evidence_attribution_error` (31), `negation_error` (3) |
| `lymph_nodes_examined` | 93 | `missing_value_error` (73), `evidence_attribution_error` (7), `incorrect_numerical_extraction` (7) |
| `lymph_nodes_positive` | 88 | `missing_value_error` (75), `negation_error` (7), `evidence_attribution_error` (5) |
| `histologic_grade` | 61 | `evidence_attribution_error` (28), `missing_value_error` (20), `incorrect_categorical_value` (9) |
| `lymphovascular_invasion` | 57 | `missing_value_error` (28), `evidence_attribution_error` (22), `hallucinated_information` (6) |
| `tumor_size` | 52 | `missing_value_error` (22), `hallucinated_information` (16), `evidence_attribution_error` (11) |
| `histology` | 47 | `histological_confusion` (33), `missing_value_error` (13), `evidence_attribution_error` (1) |
| `laterality` | 26 | `hallucinated_information` (17), `missing_value_error` (7), `evidence_attribution_error` (1) |
| `pathologic_stage` | 8 | `missing_value_error` (8) |
| `perineural_invasion` | 8 | `missing_value_error` (7), `hallucinated_information` (1) |

## 3. Representative Error Examples

### `tcga1_1.txt` · `histologic_grade` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present='2'.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age: )F Race: WHITE. FAMENDED. SPECIMEN: A: WIDE LOCAL EXCISION RIGHT BREAST B: SENT LN #1. C: SENT LN #2 D: SENT LN #1 (. E: SENT LN #2 (. F: NONSENT LN #3. FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,....`

### `tcga1_1.txt` · `tumor_size` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 1.7}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present=1.7.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age: )F Race: WHITE. FAMENDED. SPECIMEN: A: WIDE LOCAL EXCISION RIGHT BREAST B: SENT LN #1. C: SENT LN #2 D: SENT LN #1 (. E: SENT LN #2 (. F: NONSENT LN #3. FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,....`

### `tcga1_1.txt` · `lymph_nodes_positive` · `missing_value_error`
- **Gold:** `{'status': 'absent', 'value': 0}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': 'LYMPH NODE, NON-SENTINEL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2)'}`
- **Explanation:** False abstention: predicted unknown when expert gold is absent=0.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age: )F Race: WHITE. FAMENDED. SPECIMEN: A: WIDE LOCAL EXCISION RIGHT BREAST B: SENT LN #1. C: SENT LN #2 D: SENT LN #1 (. E: SENT LN #2 (. F: NONSENT LN #3. FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,....`

### `tcga1_1.txt` · `lymph_nodes_examined` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 6}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': 'LYMPH NODE, NON-SENTINEL #2'}`
- **Explanation:** False abstention: predicted unknown when expert gold is present=6.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age: )F Race: WHITE. FAMENDED. SPECIMEN: A: WIDE LOCAL EXCISION RIGHT BREAST B: SENT LN #1. C: SENT LN #2 D: SENT LN #1 (. E: SENT LN #2 (. F: NONSENT LN #3. FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,....`

### `tcga1_1.txt` · `pathologic_stage` · `missing_value_error`
- **Gold:** `{'status': 'present', 'value': 'IA'}`
- **Prediction:** `{'status': 'unknown', 'value': None, 'evidence': None}`
- **Explanation:** False abstention: predicted unknown when expert gold is present='IA'.
- **Corrective Action:** Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.
- **Report Excerpt:** `Specimen #: (Age: )F Race: WHITE. FAMENDED. SPECIMEN: A: WIDE LOCAL EXCISION RIGHT BREAST B: SENT LN #1. C: SENT LN #2 D: SENT LN #1 (. E: SENT LN #2 (. F: NONSENT LN #3. FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,....`

### `tcga1_100.txt` · `tumor_size` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': 5.8}`
- **Prediction:** `{'status': 'present', 'value': 5.8, 'evidence': 'GREATEST DIMENSION: 5.8 CM'}`
- **Explanation:** Value (present=5.8) matches gold, but cited quote 'GREATEST DIMENSION: 5.8 CM' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `/F. Acct# : M.D. Specimen: Sp type: SURGICAL P. A.D. PREOPERATIVE DIAGNOSIS. CANCER OF THE RIGHT BREAST AND AXILLARY NODES. A. OPERATION PERFORMED. DOCTOR (S) : PROCEDURE: MASTECTOMY MODIFIED RADICAL. TISSUE REMOVED. A. RIGHT BREAST. B. RIGHT AXILLARY CONTENTS. GROSS DESCRIPTION. RECEIVED IN 2 PARTS. PART A RECEIVED LABELED. RIGHT BREAST DOUBLE BLA...`

### `tcga1_21.txt` · `tumor_size` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 4.1}`
- **Prediction:** `{'status': 'present', 'value': 2.5, 'evidence': 'GREATEST 2.5 MM'}`
- **Explanation:** Numeric value mismatch: predicted 2.5 vs gold 4.1.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `Specimen #: F. Race: ASIAN - PACIFIC ISLANDERTaken: Physician (s) : SPECIMEN: A: SENTINEL LYMPH NODE #1 LEFT. B: NON SENTINEL LYMPH NODE LEFT. C: LEFT BREAST AND AXILLARY CONTENT. FINAL DIAGNOSIS: A-C. TUMOR BREAST, TYPE: LEFT, MASTECTOMY WITH AXILLARY AND SENTINEL LYMPH NODES. INVASIVE (70-80% intraductal DUCTAL CARCINOMA WITH AN EXTENSIVE INTRADU...`

### `tcga1_21.txt` · `perineural_invasion` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': 'present', 'evidence': 'PERINEURAL INVASION: PRESENT'}`
- **Explanation:** Predicted present='present' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Specimen #: F. Race: ASIAN - PACIFIC ISLANDERTaken: Physician (s) : SPECIMEN: A: SENTINEL LYMPH NODE #1 LEFT. B: NON SENTINEL LYMPH NODE LEFT. C: LEFT BREAST AND AXILLARY CONTENT. FINAL DIAGNOSIS: A-C. TUMOR BREAST, TYPE: LEFT, MASTECTOMY WITH AXILLARY AND SENTINEL LYMPH NODES. INVASIVE (70-80% intraductal DUCTAL CARCINOMA WITH AN EXTENSIVE INTRADU...`

### `tcga1_21.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'invasive', 'evidence': 'INVASIVE'}`
- **Explanation:** Histology mismatch: predicted 'invasive' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Specimen #: F. Race: ASIAN - PACIFIC ISLANDERTaken: Physician (s) : SPECIMEN: A: SENTINEL LYMPH NODE #1 LEFT. B: NON SENTINEL LYMPH NODE LEFT. C: LEFT BREAST AND AXILLARY CONTENT. FINAL DIAGNOSIS: A-C. TUMOR BREAST, TYPE: LEFT, MASTECTOMY WITH AXILLARY AND SENTINEL LYMPH NODES. INVASIVE (70-80% intraductal DUCTAL CARCINOMA WITH AN EXTENSIVE INTRADU...`

### `tcga1_24.txt` · `margins` · `evidence_attribution_error`
- **Gold:** `{'status': 'absent', 'value': None}`
- **Prediction:** `{'status': 'absent', 'value': None, 'evidence': 'MARGINS ARE - DISTANCE OF TUMOR FROM NEAREST MARGIN IS 0.4 CM'}`
- **Explanation:** Value (absent=None) matches gold, but cited quote 'MARGINS ARE - DISTANCE OF TUMOR FROM NEAREST MARGIN IS 0.4 CM' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `Specimen #: Race: WHITE. Physician (s) : SPECIMEN: A: RIGHT BREAST B: LEFT BREAST C: SENTINEL LYMPH NODE #1. D: LEFT AXILLARY CONTENTS E: NON SENTINAL , ,LT AXILLARY L.N. FINAL DIAGNOSIS: A. BREAST, RIGHT, MASTECTOMY: - BENIGN BREAST TISSUE WITH FIBROCYSTIC CHANGES INCLUDING SCLEROSIS,. MICROCYST FORMATION, USUAL DUCTAL HYPERPLASIA, DUCT ECTASIA, A...`

### `tcga1_24.txt` · `lymphovascular_invasion` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': 'present'}`
- **Prediction:** `{'status': 'present', 'value': 'present', 'evidence': 'VASCULAR ANATOMY IS PRESENT'}`
- **Explanation:** Value (present='present') matches gold, but cited quote 'VASCULAR ANATOMY IS PRESENT' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `Specimen #: Race: WHITE. Physician (s) : SPECIMEN: A: RIGHT BREAST B: LEFT BREAST C: SENTINEL LYMPH NODE #1. D: LEFT AXILLARY CONTENTS E: NON SENTINAL , ,LT AXILLARY L.N. FINAL DIAGNOSIS: A. BREAST, RIGHT, MASTECTOMY: - BENIGN BREAST TISSUE WITH FIBROCYSTIC CHANGES INCLUDING SCLEROSIS,. MICROCYST FORMATION, USUAL DUCTAL HYPERPLASIA, DUCT ECTASIA, A...`

### `tcga1_26.txt` · `tumor_size` · `evidence_attribution_error`
- **Gold:** `{'status': 'present', 'value': 3.5}`
- **Prediction:** `{'status': 'present', 'value': 3.5, 'evidence': 'GREATEST DIMENSION: 3.5 CM'}`
- **Explanation:** Value (present=3.5) matches gold, but cited quote 'GREATEST DIMENSION: 3.5 CM' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician( (s) : SPECIMEN: A: LEFT BREAST B: SKIN FLAP. FINAL DIAGNOSIS: A. BREAST, LEFT, MASTECTOMY WITH AXILLARY TAIL: TUMOR TYPE: INFILTRATING DUCTAL CARCINOMA, NO SPECIAL TYPE. NOTTINGHAM GRADE: POORLY DIFFERENTIATED (G3). NOTTINGHAM SCORE: 9 (Tubules= 3, Nuclei= 3, Mitoses= 3 mitotic count. > 12 per 10 HPF at 40x power...`

### `tcga1_26.txt` · `margins` · `evidence_attribution_error`
- **Gold:** `{'status': 'absent', 'value': None}`
- **Prediction:** `{'status': 'absent', 'value': None, 'evidence': 'MARGINS: NEGATIVE'}`
- **Explanation:** Value (absent=None) matches gold, but cited quote 'MARGINS: NEGATIVE' is not a verbatim substring of the report.
- **Corrective Action:** Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician( (s) : SPECIMEN: A: LEFT BREAST B: SKIN FLAP. FINAL DIAGNOSIS: A. BREAST, LEFT, MASTECTOMY WITH AXILLARY TAIL: TUMOR TYPE: INFILTRATING DUCTAL CARCINOMA, NO SPECIAL TYPE. NOTTINGHAM GRADE: POORLY DIFFERENTIATED (G3). NOTTINGHAM SCORE: 9 (Tubules= 3, Nuclei= 3, Mitoses= 3 mitotic count. > 12 per 10 HPF at 40x power...`

### `tcga1_30.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'present', 'value': 1}`
- **Prediction:** `{'status': 'absent', 'value': 0, 'evidence': 'LYMPH NODES, ZERO OF TWENTY-THREE - LYMPH NODES POSITIVE FOR METASTATIC CARCINOMA'}`
- **Explanation:** Polarity inversion: predicted absent=0 when expert gold is present=1.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : SPECIMEN: A: LEFT BREAST QUADRANTECTOMY. B: LEVEL #1 & #2 AXILLARY LYMPH NODES. FINAL DIAGNOSIS: A. BREAST, LEFT, QUADRANTECTOMY: - MODERATELY DIFFERENTIATED (GRADE II) INFILTRATING DUCTAL CARCINOMA. NOTTINGHAM SCORE: 7 OUT OF 9 (TUBULES=3, NUCLEI=2, MITOSES=2) . MAXIMUM TUMOR SIZE: 3.0 CM (MEASURED GROSSLY)...`

### `tcga1_30.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 23}`
- **Prediction:** `{'status': 'present', 'value': 1, 'evidence': 'LYMPH NODES, LEFT AXILLA LEVELS 1 AND 2, AXILLARY DISSECTION: - ONE OF TWENTY-THREE - LYMPH NODES POSITIVE FOR METASTATIC CARCINOMA'}`
- **Explanation:** Predicted 1 vs gold 23 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : SPECIMEN: A: LEFT BREAST QUADRANTECTOMY. B: LEVEL #1 & #2 AXILLARY LYMPH NODES. FINAL DIAGNOSIS: A. BREAST, LEFT, QUADRANTECTOMY: - MODERATELY DIFFERENTIATED (GRADE II) INFILTRATING DUCTAL CARCINOMA. NOTTINGHAM SCORE: 7 OUT OF 9 (TUBULES=3, NUCLEI=2, MITOSES=2) . MAXIMUM TUMOR SIZE: 3.0 CM (MEASURED GROSSLY)...`

### `tcga1_30.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Specimen #: Race: BLACK. Physician (s) : SPECIMEN: A: LEFT BREAST QUADRANTECTOMY. B: LEVEL #1 & #2 AXILLARY LYMPH NODES. FINAL DIAGNOSIS: A. BREAST, LEFT, QUADRANTECTOMY: - MODERATELY DIFFERENTIATED (GRADE II) INFILTRATING DUCTAL CARCINOMA. NOTTINGHAM SCORE: 7 OUT OF 9 (TUBULES=3, NUCLEI=2, MITOSES=2) . MAXIMUM TUMOR SIZE: 3.0 CM (MEASURED GROSSLY)...`

### `tcga1_38.txt` · `margins` · `negation_error`
- **Gold:** `{'status': 'absent', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': 'involved', 'evidence': 'MARGINS: - INVASIVE CARCINOMA PRESENT 1.2 CM FROM ANTERIOR MARGIN'}`
- **Explanation:** Polarity inversion: predicted present='involved' when expert gold is absent=None.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `Specimen #: Race: WHITE. Physician (s) : SPECIMEN: A: RIGHT BREAST LUMPECTOMY. B: RIGHT AXILLARY NODE DISSECTION. FINAL DIAGNOSIS: A. BREAST, RIGHT, LUMPECTOMY: TUMOR TYPE: INVASIVE DUCTAL CARCINOMA. NOTTINGHAM GRADE: MODERATELY DIFFERENTIATED (G2). NOTTINGHAM SCORE: 6/9. (Tubules= 2, Nuclei=2, Mitoses= 2; mitotic count 10 per 10 HPF at. 20x power-...`

### `tcga1_44.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Patient: : Specimen # : Race: WHITE. AMENDED. SPECIMEN: A: RIGHT BREAST BIOPSY B: SENTINEL LYMPH NODE#1. C: SENTINEL LYMPH NODE#2. FINAL DIAGNOSIS: A. BREAST, RIGHT; EXCISION: - INFILTRATING DUCTAL CARCINOMA, POORLY DIFFERENTIATED (MODIFIED. BLOOM-RICHARDSON GRADE 9: MITOSES=3, NUCLEAR PLEOMORPHISM=3, TUBULE. FORMATION=3). -TUMOR SIZE 2.0 CM. - -TU...`

### `tcga1_46.txt` · `lymph_nodes_positive` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': None, 'evidence': 'LYMPH NODES, RIGHT AXILLA, DISSECTION: EIGHT LYMPH NODES POSITIVE'}`
- **Explanation:** Predicted present=None on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Specimen #: Race: WHITE. Physician (s) : SPECIMEN: WUID:161E2817-7082-46F8-BFEB-256DBBEFE633. A: RIGHT BREAST B: RIGHT AXILLARY CONTENTS. FINAL DIAGNOSIS: A. RIGHT BREAST, MASTECTOMY: TUMOR TYPE: INFILTRATING DUCTAL CARCINOMA, NO SPECIAL TYPE. NOTTINGHAM GRADE: POORLY DIFFERENTIATED (G3). NOTTINGHAM SCORE: 9/9. (Tubules= 3, Nuclei= 3, Mitoses= 3 mi...`

### `tcga1_46.txt` · `lymph_nodes_examined` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': None, 'evidence': 'LYMPH NODES, RIGHT AXILLA, DISSECTION: EIGHT LYMPH NODES'}`
- **Explanation:** Predicted present=None on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Specimen #: Race: WHITE. Physician (s) : SPECIMEN: WUID:161E2817-7082-46F8-BFEB-256DBBEFE633. A: RIGHT BREAST B: RIGHT AXILLARY CONTENTS. FINAL DIAGNOSIS: A. RIGHT BREAST, MASTECTOMY: TUMOR TYPE: INFILTRATING DUCTAL CARCINOMA, NO SPECIAL TYPE. NOTTINGHAM GRADE: POORLY DIFFERENTIATED (G3). NOTTINGHAM SCORE: 9/9. (Tubules= 3, Nuclei= 3, Mitoses= 3 mi...`

### `tcga1_50.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `SURGICAL REPORT. Sex: F. Date Collected: Date Received: M.R. Number: Account Number. Doctor: PRE-OPERATIVE DIAGNOSIS. LEFT BREAST CANCER. POST-OPERATIVE DIAGNOSIS. LEFT BREAST CANCER. PROCEDURE. LEFT BREAST LUMPECTOMY WITH AXILLARY LYMPH NODE DISSECTION. TISSUES. A. BREAST EXCISION NEEDLE LOC, SIMPLE, MARGINS,ETC - LEFT. B. AXILLARY - CONTENTS LEFT...`

### `tcga1_53.txt` · `histology` · `histological_confusion`
- **Gold:** `{'status': 'present', 'value': 'invasive_carcinoma_no_special_type'}`
- **Prediction:** `{'status': 'present', 'value': 'adenocarcinoma', 'evidence': 'ADENOCARCINOMA'}`
- **Explanation:** Histology mismatch: predicted 'adenocarcinoma' vs gold 'invasive_carcinoma_no_special_type'.
- **Corrective Action:** Standardize WHO histology terminology and expand rare subtype examples in training data.
- **Report Excerpt:** `Specimen: Req# : Spec Type: RIGHT BREAST CANCER INVASIVE. DOCTOR (s) : PROCEDURE: RIGHT PARTIAL MASTECTOMY-SENTINEL NODE BX. A. RT BREAST PARTIAL MASTECTOMY. B. RT BREAST MEDIAL RE-EXCISION. C. RT BREAST SENTINEL NODE #1. D. RT BREAST SENTINEL NODE #2. PART A RECEIVED FRESH LABELED. RIGHT BREAST PARTIAL. MASTECTOMY LONG STITCH EQUALS LATERAL SHORT ...`

### `tcga1_55.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '2', 'evidence': 'NUCLEAR GRADE II'}`
- **Explanation:** Predicted present='2' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Specimen: Spec Type: SURGICAL P. BREAST CANCER. DOCTOR (s) : A. LEFT BREAST SUPERFICIAL MARGIN RE-EXCISION. B. RIGHT BREAST. C. LEFT BREAST. PART A RECEIVED LABELED. LEFT BREAST UPPER OUTER QUADRANT. SUPERFICIAL MARGIN REEXCISION STITCH NEW MARGIN, IS AN IRREGULAR PORTION. OF YELLOW-PINK FATTY TISSUE MEASURING 12.5 x 7.5 x 1.0 CM IN GREATEST. DIMEN...`

### `tcga1_57.txt` · `histologic_grade` · `hallucinated_information`
- **Gold:** `{'status': 'unknown', 'value': None}`
- **Prediction:** `{'status': 'present', 'value': '3', 'evidence': 'HISTOLOGIC GRADE 3'}`
- **Explanation:** Predicted present='3' on a field marked unknown (not reported) by expert gold.
- **Corrective Action:** Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.
- **Report Excerpt:** `Specimen: (. spec Type: SURGICAL P. RIGHT BREAST CANCER INVASIVE. DATE: 1. DOCTOR (s) : BITATERAL SIMPLE MASTECTOMY - SENTINEL NODE BX. A. LT BREAST MASTECTOMY. B. RT BREAST SENTINEL NODE #1. C. RT BREAST SENTINEL NODE #2. D. RT BREAST MASTECTOMY. RECEIVED IN FOUR PARTS. PART A: RECEIVED FRESH LABELED LEFT BREAST MASTECTOMY, STITCH AT 1200 IS A. SI...`

### `tcga1_8.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'present', 'value': 1}`
- **Prediction:** `{'status': 'absent', 'value': 0, 'evidence': 'LYMPH NODES: ONE OF 18 NEGATIVE FOR TUMOR'}`
- **Explanation:** Polarity inversion: predicted absent=0 when expert gold is present=1.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `LOGY REPORT. Specimen # : (Age. F. Race: WHITE. AMENDED ICD-0-3. SPECIMEN: A: RIGHT BREAST AND AXILLARY CONTENTS. B: ADDITIONAL RIGHT BREAST TISSUE. FINAL DIAGNOSIS: A & B. BREAST, RIGHT, MODIFIED RADICAL MASTECTOMY WITH AXILLARY LYMPH. NODES, EXCISION: TUMOR TYPE: APOCRINE CARCINOMA, INFILTRATING (A2,A3,A14, A15). (HISTIOCYTOID SUBTYPE) (SEE COMME...`

### `tcga1_88.txt` · `lymphovascular_invasion` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': 'present'}`
- **Prediction:** `{'status': 'present', 'value': None, 'evidence': 'ANGIOLYMPHATIC INVASION PRESENT'}`
- **Explanation:** Categorical mismatch: predicted None vs gold 'present'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `Lab No.: M.R. No.: Doctor: Hosp No.: Room No: CLINICAL HISTORY: PREOPERATIVE DIAGNOSIS: Left Breast Cancer. POSTOPERATIVE DIAGNOSIS: OPERATION: Left Brcast. SPECIMEN: (A) Left Breast Lumpectomy (Gross Margins) 2 Short Anterior, 1 Long. Lateral, 1 Short Superior, (B) Frozen Section Left Axillary Sentinel Node #1. (C) Frozen Section Sentinel Node #2,...`

### `tcga1_9.txt` · `laterality` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': 'left'}`
- **Prediction:** `{'status': 'present', 'value': 'right', 'evidence': 'BREAST, MASTECTOMY: -RIGHT BREAST'}`
- **Explanation:** Categorical mismatch: predicted 'right' vs gold 'left'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `Specimen #: Race: WHITE. Physician (s) : SPECIMEN: A: LEFT BREAST B: SENTINEL LYMPH NODE #1. C: SENTINEL LYMPH NODE #2 AND #3 D: RIGHT BREAST. FINAL DIAGNOSIS: A. BREAST, LEFT, MASTECTOMY: -INFILTRATING DUCTAL CARCINOMA, MODERATELY-DIFFERENTIATED. -NOTTINGHAM SCORE IS 7 (3 TUBULES, 2 NUCLEI, 2 MITOSIS). -TUMOR SIZE 3.5 CM (GROSS MEASUREMENT). -DCIS...`

### `tcga1_90.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'present', 'value': 2}`
- **Prediction:** `{'status': 'absent', 'value': 0, 'evidence': 'LYMPH NODE, RIGHT AXILLA, #1, -SENTINEL BIOPSY: -ONE LYMPH NODE, NEGATIVE'}`
- **Explanation:** Polarity inversion: predicted absent=0 when expert gold is present=2.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `Specimen #: (Age: Racer. SPECIMEN: A: RIGHT BREAST B: SENTINEL NODE #1 RIGHT AXILLA. C: NON SENTINEL LYMPH NODE RIGHT AXILLA. D: SENTINEL NODE #2 RIGHT AXILLA. E: NON-SENTINEL NODE #2 RIGHT AXILLA. FINAL DIAGNOSIS: A. BREAST, RIGHT, MASTECTOMY: - -TUMOR TYPE: INFILTRATING DUCTAL CARCINOMA, NO SPECIAL TYPE. - NOTTINGHAM GRADE: MODERATELY DIFFERENTIA...`

### `tcga1_90.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 6}`
- **Prediction:** `{'status': 'present', 'value': 1, 'evidence': 'LYMPH NODE, RIGHT AXILLA, #1'}`
- **Explanation:** Predicted 1 vs gold 6 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Specimen #: (Age: Racer. SPECIMEN: A: RIGHT BREAST B: SENTINEL NODE #1 RIGHT AXILLA. C: NON SENTINEL LYMPH NODE RIGHT AXILLA. D: SENTINEL NODE #2 RIGHT AXILLA. E: NON-SENTINEL NODE #2 RIGHT AXILLA. FINAL DIAGNOSIS: A. BREAST, RIGHT, MASTECTOMY: - -TUMOR TYPE: INFILTRATING DUCTAL CARCINOMA, NO SPECIAL TYPE. - NOTTINGHAM GRADE: MODERATELY DIFFERENTIA...`

### `tcga1_96.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 3}`
- **Prediction:** `{'status': 'present', 'value': 1, 'evidence': 'LYMPH NODE, RIGHT AXILLARY SENTINEL NODE #3'}`
- **Explanation:** Predicted 1 vs gold 3 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Specimen #: SPECIMEN: A: right axillary sent. node #1 and #2. B: right axillary sent. node #3 C: rt breast. FINAL DIAGNOSIS: A. LYMPH NODES, RIGHT AXILLARY SENTINEL NODES #1 AND #2, EXCISION : - TWO LYMPH NODES, NEGATIVE FOR MALIGNANCY ON ROUTINE AND. IMMUNOHISTOCHEMICAL STAINS. B. LYMPH NODE, RIGHT AXILLARY SENTINEL NODE #3, EXCISION: - ONE LYMPH ...`

### `tcga2_11.txt` · `lymph_nodes_positive` · `negation_error`
- **Gold:** `{'status': 'absent', 'value': 0}`
- **Prediction:** `{'status': 'present', 'value': 23, 'evidence': 'lymph nodes: 23 negative lymph nodes'}`
- **Explanation:** Polarity inversion: predicted present=23 when expert gold is absent=0.
- **Corrective Action:** Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.
- **Report Excerpt:** `SPECIMEN. Right colon. CLINICAL NOTES. PRE-OP DIAGNOSIS: Cancerous cecum. GROSS DESCRIPTION. Received fresh labeled "right colon" is a previously. unopened 31 cm. segment of proximal right colon with. attached 28 cm. of distal ileum surfaced by smooth tan-pink serosa. with a copious amount of attached mesentery, mesocolon, and. unremarkable omentum...`

### `tcga2_14.txt` · `lymph_nodes_examined` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 32}`
- **Prediction:** `{'status': 'present', 'value': 0, 'evidence': 'Lymph nodes: 0/32'}`
- **Explanation:** Numeric value mismatch: predicted 0 vs gold 32.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `SPECIMEN. A. Apical node. B. Right hemicolectomy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Adenocarcinoma of cecum. GROSS DESCRIPTION. A. Received fresh labeled "apical node" is an ovoid, 1.0. x. 0. 6 x 0.5 cm. soft tan pink tissue which is bisected and. entirely submitted in one block. AS-1. B. Received fresh labeled "right hemicolectomy" is. a. previous...`

### `tcga2_26.txt` · `lymph_nodes_examined` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 23}`
- **Prediction:** `{'status': 'present', 'value': 11, 'evidence': 'lymph nodes (pN2b) are positive'}`
- **Explanation:** Numeric value mismatch: predicted 11 vs gold 23.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `PECIMEN. Right colectomy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Cecal cancer. GROSS DESCRIPTION. Received fresh, for tissue procurement labeled "right. colectomy" is a previously unopened, 13 cm. segment of. proximal right colon with attached 10.5 cm. of distal ileum. surfaced. by smooth to scabrous serosa with a moderate amount of mesocolon. and. mese...`

### `tcga2_28.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '3'}`
- **Prediction:** `{'status': 'present', 'value': 'moderately differentiated', 'evidence': 'Moderately differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'moderately differentiated' vs gold '3'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SPECIMEN. Splenic flexure please send for K-ras -. CLINICAL NOTES. PRE-OP DIAGNOSIS: Left colon cancer. GROSS DESCRIPTION. Received fresh labeled "splenic flexure" is a previously. unopened, 15 cm. segment of colon surfaced by smooth,. glistening tan-pink serosa with a moderate amount of attached. mesocolon. The undesignated margins average 4.6 cm....`

### `tcga2_48.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '3'}`
- **Prediction:** `{'status': 'present', 'value': '4', 'evidence': 'Gently differentiated'}`
- **Explanation:** Categorical mismatch: predicted '4' vs gold '3'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `SPECIMEN. Transverse colon segment - silk tie at splenic flexure node. CLINICAL NOTES. PRE-OP DIAGNOSIS: Transverse colon cancer. HISTORY: Same. GROSS DESCRIPTION. Received fresh labeled "transverse colon segment" is a. previously unopened 50 cm. segment of colon with attached. 2.5 cm. of distal ileum surfaced by smooth to focally retracted. gliste...`

### `tcga3_29.txt` · `histologic_grade` · `incorrect_categorical_value`
- **Gold:** `{'status': 'present', 'value': '2'}`
- **Prediction:** `{'status': 'present', 'value': 'poorly differentiated', 'evidence': 'poorly differentiated'}`
- **Explanation:** Categorical mismatch: predicted 'poorly differentiated' vs gold '2'.
- **Corrective Action:** Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.
- **Report Excerpt:** `M. Facility: Specimen(s) Received. 1. Stom-Resection: stomach and distal esophagus stitch marks proximal margin. 2. Lymph node: common hepatic nodes. 3. Lymph node: common hepatic nodes. Diagnosis. 1. Stomach and distal esophagus, total gastrectomy and distal esophagectomy: - squamous cell carcinoma, well to moderately differentiated, involving GE ...`

### `tcga3_29.txt` · `lymph_nodes_examined` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 20}`
- **Prediction:** `{'status': 'present', 'value': 18, 'evidence': 'Number of lymph nodes examined: 18'}`
- **Explanation:** Numeric value mismatch: predicted 18 vs gold 20.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `M. Facility: Specimen(s) Received. 1. Stom-Resection: stomach and distal esophagus stitch marks proximal margin. 2. Lymph node: common hepatic nodes. 3. Lymph node: common hepatic nodes. Diagnosis. 1. Stomach and distal esophagus, total gastrectomy and distal esophagectomy: - squamous cell carcinoma, well to moderately differentiated, involving GE ...`

### `tcga3_34.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 11}`
- **Prediction:** `{'status': 'present', 'value': 32, 'evidence': 'Number of lymph nodes examined: 32'}`
- **Explanation:** Predicted 32 vs gold 11 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `M. Facility: Specimen(s) Received. 1. Lung: station 8. 2. Esophagus: proximal esophageal margin. 3. Esophagus: thoracic esophagus and proximal stomach and quick section of gastric margin. 4. lymph node: RT TB angle ST10R. 5. lymph node: subcarinal ST7. 6. Surgical Waste. 7. Esophagus: Final esophageal margin. 8. Stomach Resection: proximal stomach....`

### `tcga3_47.txt` · `lymph_nodes_examined` · `incorrect_numerical_extraction`
- **Gold:** `{'status': 'present', 'value': 18}`
- **Prediction:** `{'status': 'present', 'value': 1, 'evidence': 'Lymph nodes negative'}`
- **Explanation:** Numeric value mismatch: predicted 1 vs gold 18.
- **Corrective Action:** Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.
- **Report Excerpt:** `OPER DATE: REQ DOC: PROCEDURE: year-old female with distal esophageal Barrett's adenocarcinoma, long. history of GERD, S/P. Laparoscopic NISSEN fundoplication. Hiatal. hernia 4 to 5 cm. Mistory of smoking, stopped. prior to the surgery. Barium swallow 3 cm sliding hiatal hernia. Clinical diagnosis: Esophageal CA. Operative procedure: Transhiatal es...`

### `tcga3_59.txt` · `lymph_nodes_examined` · `multi_specimen_or_nodal_summation`
- **Gold:** `{'status': 'present', 'value': 17}`
- **Prediction:** `{'status': 'present', 'value': 22, 'evidence': 'Number examined: 22'}`
- **Explanation:** Predicted 22 vs gold 17 in a multi-station/multi-specimen report.
- **Corrective Action:** Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.
- **Report Excerpt:** `Clinical Information: year male with history of dysphagia and PET positive mass. Operative Procedure: Ivor Lewis esophagectomy. A: Stomach margin (FS). B: Esophagus. C: Esophageal margin (FS). D: Subcarinal lymph node. E: Portal lymph node. Final Pathologic Diagnosis: A. Stomach, margin, excision: Negative for malignancy. Fifteen benign lymph nodes...`

