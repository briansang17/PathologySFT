# Phase 2 Hand-Check: 20 TCGA-242 `dev` Reports

**Purpose:** Verify our deterministic normalization, status separation (`present` / `absent` / `unknown` / `indeterminate`), unit conversion (`mm -> cm`), and matching rules against the actual report text.
*Note: `dev` split only (`final` test set untouched). No real model predictions yet.*

## 1. `tcga1_1.txt` (patient `TCGA-A2-A04N`)
> Specimen #: (Age: )F Race: WHITE. FAMENDED. SPECIMEN: A: WIDE LOCAL EXCISION RIGHT BREAST B: SENT LN #1. C: SENT LN #2 D: SENT LN #1 (. E: SENT LN #2 (. F: NONSENT LN #3. FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,. 1. CM, NEGATIVE FOR LYMPHVASCULAR INVASION, MARGINS NEGATIVE. - FIBROCYSTIC CHANGES TO INCLUDE CYSTS, FIBROSIS, APOCRINE METAPLASIA,. AND DUCT ECTASIA. - MULTIFOCAL FAT NECROSIS. - ER/PR IMMUNOSTAINS ARE STRONGLY POSITIVE. - HER2-NEU OVEREXPRESSION BY FISH: NOT AMPLIFIED (1.2). B. LYMPH NODE, NON-S ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "invasive_carcinoma_no_special_type"}` | `present` | `invasive carcinoma no special type` | `` |
| `laterality` | `{"status": "present", "value": "right"}` | `present` | `right` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 6}` | `present` | `6` | `` |
| `lymph_nodes_positive` | `{"status": "absent", "value": 0}` | `absent` | `0` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "present", "value": "IA"}` | `present` | `IA` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 1.7}` | `present` | `1.7` | `cm` |

## 2. `tcga2_1.txt` (patient `TCGA-A6-2670`)
> SPECIMEN. A. Sigmoid colon. B. Appendix. CLINICAL NOTES. PRE-OP DIAGNOSIS: Diverticulitis, carcinoma sigmoid colon, small. walled-off perforation. GROSS DESCRIPTION. A. Received fresh, subsequently fixed in formalin. labeled "sigmoid colon" is a 21 cm. long portion of colon. which is stapled at one end (inked blue) and opened at the opposite. end (inked black) The serosa of the specimen is pink-tan smooth. glistening and predominantly covered with abundant yellow lobular. fat. The specimen shows a 4.5 x 3.5 x 0.7 cm. portion of fibrous. tissue which is slightly hemorrhagic and shows multiple adhesions. This is located 6.5 cm. from the inked l ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "adenocarcinoma"}` | `present` | `adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 22}` | `present` | `22` | `` |
| `lymph_nodes_positive` | `{"status": "absent", "value": 0}` | `absent` | `0` | `` |
| `lymphovascular_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 3. `tcga3_15.txt` (patient `TCGA-IG-A97H`)
> Gross Description: Tumor is located in lower esophagus, far from Z line 3cm. It is ulcerated and invasive,. with 8x6x6cm in size, soft and white-gray surface. Microscopic Description: Mucosa is ulcerated. Tumor tissue arranges in the form of group or trabecular. of tumor cells connecting each other. The malignant cells have moderate, light eosinophilic keratinized. cytoplasm. The nuclei are enlarged, variability in size and shape, containing coarse clumped chromatin. with prominent nucleoli. Mitotic figures are present. Tumor invades in fat tissue. Stroma is fibrous and. invasion of lymphocytes. Diagnosis Details: Squamous cell carcinoma, Gra ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "3"}` | `present` | `3` | `` |
| `histology` | `{"status": "present", "value": "squamous_cell_carcinoma"}` | `present` | `squamous cell carcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_positive` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 4. `tcga4_10.txt` (patient `TCGA-D7-6526`)
> Examination: Histopathological examination. Material: Multiple organ resection - stomach. PROGRAM HER-2/stomach. Expected time of examination: Clinical diagnosis: Cancer of the stomach. Total gastroctomy. Macroscopic description: Sent material consisting of the stomach, cut out along the greater curvature, sized 18 x 19 cm with the omentum sized 32 x 17 cm. Tumour. sized 8 x 6.5 x2 cm in the pyloric region. Macroscopically, the Invasion covering the perigastric fat tissue. Distance from the proximal end 5. cm, from distal end 0.8 cm. Microscopic description: Adenocarcinoma tubulare G2. Tumour penetrating the full thickness of the stomach wall ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "tubular_adenocarcinoma"}` | `present` | `tubular adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 21}` | `present` | `21` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 3}` | `present` | `3` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 5. `tcga5_107.txt` (patient `TCGA-DD-AAC8`)
> CLINICAL DIAGNOSIS: HCC. Specimen : Liver. Gross Photo : 1. GROSS: 1. Specimen: Liver: 26.0 x 19.0 x 10.0 cm, 1264.0 gm, unfixed. Gallbladder: 8.0 cm in length ,3.5 cm in width, and 2.0 mm in thickness, unfixed. 2. Tumor location: right lobe. Tumor number: one. Tumor size: 12.5 X 9.0 X 15.0 cm. 3. Satellite nodule: no. 4. Gross type. HCC: vaguely nodular. 5. Tumor necrosis: no. 6. Hemorrhage/peliosis: no. 7. Portal vein invasion: no. 8. Bile duct invasion: no. Gross photo present. Blocks. tumor mass X 9. resection margin X 1. non-tumorous liver parenchyme x 1. gallbladder x 2. MICROSCOPIC: 1. Hepatocellular carcinoma: yes. 1-1. Differentiatio ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "3"}` | `present` | `3` | `` |
| `histology` | `{"status": "present", "value": "hepatocellular_carcinoma"}` | `present` | `hepatocellular carcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_positive` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 15.0}` | `present` | `15.0` | `cm` |

## 6. `tcga1_100.txt` (patient `TCGA-A2-A4S2`)
> /F. Acct# : M.D. Specimen: Sp type: SURGICAL P. A.D. PREOPERATIVE DIAGNOSIS. CANCER OF THE RIGHT BREAST AND AXILLARY NODES. A. OPERATION PERFORMED. DOCTOR (S) : PROCEDURE: MASTECTOMY MODIFIED RADICAL. TISSUE REMOVED. A. RIGHT BREAST. B. RIGHT AXILLARY CONTENTS. GROSS DESCRIPTION. RECEIVED IN 2 PARTS. PART A RECEIVED LABELED. RIGHT BREAST DOUBLE BLACK. STITCH 12 O'CLOCK AT NIPPLE IS A 1, 416 GRAM MASTECTOMY MEASURING 28.5 CM. FROM MEDIAL TO LATERAL, 26.5 CM FROM SUPERIOR TO INFERIOR, AND UP TO 6. CM FROM ANTERIOR TO POSTERIOR. A SUTURE DENOTES 12 O'CLOCK. THE NIPPLE. IS FLAT WITH THE SURROUNDING AREOLA MEASURING 6 CM IN DIAMETER. IN THE. UPPER ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "invasive_lobular_carcinoma"}` | `present` | `invasive lobular carcinoma` | `` |
| `laterality` | `{"status": "present", "value": "right"}` | `present` | `right` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 6}` | `present` | `6` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 4}` | `present` | `4` | `` |
| `lymphovascular_invasion` | `{"status": "present", "value": "present"}` | `present` | `present` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 5.8}` | `present` | `5.8` | `cm` |

## 7. `tcga2_10.txt` (patient `TCGA-A6-2680`)
> SPECIMEN. Extended right hemicolectomy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Hepatic flexure cancer. POST-OP DIAGNOSIS: Same. GROSS DESCRIPTION. Received unfixed for tissue procurement, labeled "extended. right hemicolectomy" is a portion of the ileum that is 9.5. cm in length, and 3 cm in circumference. There is an attached. portion of colon that is 22 cm, which includes the cecum and. ileocecal valve. The average circumference of the colonic portion. of the specimen is 7.3 cm. Wall thickness is, on average, 0.4 cm. In the distal end of the colonic segment is a tumor that is. circumferential, with raised, rolled edges and central ulceration,. 9 ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "adenocarcinoma"}` | `present` | `adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 34}` | `present` | `34` | `` |
| `lymph_nodes_positive` | `{"status": "absent", "value": 0}` | `absent` | `0` | `` |
| `lymphovascular_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 8. `tcga3_2.txt` (patient `TCGA-EL-A3H5`)
> Sex: r. Case type: Surgical Case. DIAGNOSIS. (A) NODULE UPPER POLE OF THYROID, LEFT: PAPILLARY THYROID CARCINOMA. (B) LEFT NECK DISSECTION, LEVEL Il "A": Nineteen lymph nodes, no tumor present (0/19). (C) LEFT NECK DISSECTION, LEVEL II "B": Five lymph nodes, no tumor present (0/5). (D) LEFT NECK DISSECTION, LEVEL III: METASTATIC PAPILLARY THYROID CARCINOMA IN THREE OF THIRTEEN LYMPH NODES (3/13). LARGEST FOCUS MEASURES 1.3 CM. EXTRACAPSULAR EXTENSION IS IDENTIFIED. (E) LEFT NECK DISSECTION, LEVEL IV: METASTATIC PAPILLARY THYROID CARCINOMA IN ONE OUT FIVE LYMPH NODES (1/5). LARGEST FOCUS MEASURES 2.1 CM. EXTRACAPSULAR EXTENSION IS IDENTFIED. ( ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `histology` | `{"status": "present", "value": "papillary_thyroid_carcinoma"}` | `present` | `papillary thyroid carcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 48}` | `present` | `48` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 6}` | `present` | `6` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "present", "value": "involved"}` | `present` | `present` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 9. `tcga4_11.txt` (patient `TCGA-D7-6527`)
> page 1 / 1. Examination: Histopathological examination. Material: 1. Total organ resection - stomach. Expected time of examination. Clinical diagnosis: Cancer of the cardia. Macroscopic description: Sent material containing the stomach, incised along the greater curvature, sized 19.6 x 12.7 cm with the omentum sized 29 x 10. cm. Tumour sized 5.2 x 4.1 x 0.4 cm with an ulceration sized 4.6 x 3.8 found in the cardiac region on the lesser curvature. Distance from the proximal end 0.5 cm, from distal end 11.8 cm. Microscopic description: Adenocarcinoma tubulare (G2). Infiltratio carcinomatosa profunda tunicae muscularis propriae ventriculi et par ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "tubular_adenocarcinoma"}` | `present` | `tubular adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 14}` | `present` | `14` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 1}` | `present` | `1` | `` |
| `lymphovascular_invasion` | `{"status": "present", "value": "present"}` | `present` | `present` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 10. `tcga5_108.txt` (patient `TCGA-DD-AAC9`)
> you 0/19/14. CLINICAL DIAGNOSIS: HCC. Specimen : liver. Gross Photo : GROSS: 1. Specimen: Liver: 7.0 X 8.5 X 5.0 cm, 93.5 g, unfixed. 2. Tumor location: segment 8. Tumor number: one. Tumor size: 2.9 X 2.2 X 2.8 cm. 3. Satellite nodule: no. 4. Gross type. HCC: vaguely nodular. 5. Tumor necrosis: no. 6. Hemorrhage/peliosis: no. 7. Portal vein invasion: no. 8. Bile duct invasion: no. Gross photo present. Blocks. T1-4, tumor mass x 4. RM, resection margin x 1. MICROSCOPIC: 1. Hepatocellular carcinoma: yes. 1-1. Differentiation. The worst differentiation II. The major differentiation II. 1-2. Histologic type: trabecular, pseudoglandular. 1-3. Cell ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "hepatocellular_carcinoma"}` | `present` | `hepatocellular carcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_positive` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 2.9}` | `present` | `2.9` | `cm` |

## 11. `tcga1_21.txt` (patient `TCGA-A2-A0CV`)
> Specimen #: F. Race: ASIAN - PACIFIC ISLANDERTaken: Physician (s) : SPECIMEN: A: SENTINEL LYMPH NODE #1 LEFT. B: NON SENTINEL LYMPH NODE LEFT. C: LEFT BREAST AND AXILLARY CONTENT. FINAL DIAGNOSIS: A-C. TUMOR BREAST, TYPE: LEFT, MASTECTOMY WITH AXILLARY AND SENTINEL LYMPH NODES. INVASIVE (70-80% intraductal DUCTAL CARCINOMA WITH AN EXTENSIVE INTRADUCTAL COMPONENT. NOTTINGHAM SCORE: 6. NOTTINGHAM GRADE: GRADE tumor II (MODERATELY largely intermixed DIFFERENTIATED) with invasive). TUMOR TUMOR (Tubules= NECROSIS: SIZE (GREATEST 2, Nuclei= NOT IDENTIFIED. DIMENSION) 3, Mitoses= : 4.1 1; CM mitotic (MEASURED count GROSSLY) <1 per 10 HPF). MICROCALC ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "invasive_carcinoma_no_special_type"}` | `present` | `invasive carcinoma no special type` | `` |
| `laterality` | `{"status": "present", "value": "left"}` | `present` | `left` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 19}` | `present` | `19` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 3}` | `present` | `3` | `` |
| `lymphovascular_invasion` | `{"status": "present", "value": "present"}` | `present` | `present` | `` |
| `margins` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 4.1}` | `present` | `4.1` | `cm` |

## 12. `tcga2_11.txt` (patient `TCGA-A6-2681`)
> SPECIMEN. Right colon. CLINICAL NOTES. PRE-OP DIAGNOSIS: Cancerous cecum. GROSS DESCRIPTION. Received fresh labeled "right colon" is a previously. unopened 31 cm. segment of proximal right colon with. attached 28 cm. of distal ileum surfaced by smooth tan-pink serosa. with a copious amount of attached mesentery, mesocolon, and. unremarkable omentum. An unremarkable, 3.2 cm. appendix averaging. 0.6 cm. in diameter is present. The proximal and distal margins. measure 4.2 and 7.0 cm. in circumference respectively. On opening. there is a well-circumscribed, 2.8 X 2.5 cm. rubbery tan pink-red. tumor mass within the cecal pouch, 2 cm. distal to the ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "adenocarcinoma"}` | `present` | `adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 23}` | `present` | `23` | `` |
| `lymph_nodes_positive` | `{"status": "absent", "value": 0}` | `absent` | `0` | `` |
| `lymphovascular_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 13. `tcga3_21.txt` (patient `TCGA-IN-A6RO`)
> FINAL DIAGNOSIS: PART 1: ESOPHAGUS, ESOPHAGECTOMY -. A. ADENOCARCINOMA, MODERATELY DIFFERENTIATED, SCM, INVASIVE INTO THE SUBMUCOSA (pT1b). B. NEGATIVE FOR ANGIOLYMPHATIC AND PERINEURAL INVASION. C. SURGICAL RESECTION MARGINS (PROXIMAL ESOPHAGUS, DISTAL STOMACH AND ADVENTITIAL MARGIN). ARE NEGATIVE FOR NEOPLASTIC INVOLVEMENT. D. THE TUMOR COMES WITHIN 0.2CM OF THE RADIAL/ADVENTITIAL SURGICAL RESECTION MARGIN. E. 1.6CM DISTALLY FROM THE MAIN TUMOR IS A 0.9CM FOCUS OF HIGH GRADE DYSPLASIA. F. BACKGROUND GASTROESOPHAGEAL MUCOSA WITH BARRETT'S MUCOSA. G. THERE IS NO EVIDENCE OF MALIGNANCY IN NINE LYMPH NODES (0/9). H. AJCC STAGING: pT1b NO. PART  ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "adenocarcinoma"}` | `present` | `adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 12}` | `present` | `12` | `` |
| `lymph_nodes_positive` | `{"status": "absent", "value": 0}` | `absent` | `0` | `` |
| `lymphovascular_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 14. `tcga4_13.txt` (patient `TCGA-D7-6815`)
> page 1 / 1. copy No. 1. Examination: Histopathological examination. Cost of diagnostic procedure. Gender: F. Material: Total organ resection - stomach. Expected time of examination: Clinical diagnosis: Gastric cancer. Macroscopic description: The tested material consisting of the stomach, having been cut out along the greater curvature sized 18 x 13 cm with. the omentum sized 23 X 7 x 2 cm. Tumour sized 5.3 X 3.9 X 1.8 cm found on the front wall. Distance from the proximal boundary: 5.4 cm, from distal boundary: 9.2 cm. Microscopic description: Adenocarcinoma tubulare necroticans venticuli (G2, intestinal type) - in tilt ratio parietis totae  ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "tubular_adenocarcinoma"}` | `present` | `tubular adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 19}` | `present` | `19` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 5}` | `present` | `5` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "present", "value": "IIB"}` | `present` | `IIB` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 15. `tcga5_124.txt` (patient `TCGA-DD-AACP`)
> CLINICAL DIAGNOSIS: HCC. Specimen : HCC--liver. Gross Photo : GROSS: Specimen: Liver: 4.5 X 4.5 x 3.5 and 45.5 gm, unfixed. Gallbladder: 8.5 cm in length and 4.0 cm in diameter, unfixed. Tumor location: segment 5. Tumor number: one. Tumor size: 3.3 X 3.1 X 3.0 cm. Satellite nodule: no. Gross type. HCC: pedunculated type. Tumor necrosis: no. Hemorrhage/peliosis: yes (10%). Portal vein invasion: no. Bile duct invasion: Other organ: Gallbladder: Unremarkable (0.2 cm in wall thickness). Gross photo present. Blocks. T1- mass with liver parenchyma x 4. RM, resection margin x 1. GB, gallbladder X 1. MICROSCOPIC: Hepatocellular carcinoma: yes. Differ ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "3"}` | `present` | `3` | `` |
| `histology` | `{"status": "present", "value": "hepatocellular_carcinoma"}` | `present` | `hepatocellular carcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_positive` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 3.3}` | `present` | `3.3` | `cm` |

## 16. `tcga1_24.txt` (patient `TCGA-A2-A0CY`)
> Specimen #: Race: WHITE. Physician (s) : SPECIMEN: A: RIGHT BREAST B: LEFT BREAST C: SENTINEL LYMPH NODE #1. D: LEFT AXILLARY CONTENTS E: NON SENTINAL , ,LT AXILLARY L.N. FINAL DIAGNOSIS: A. BREAST, RIGHT, MASTECTOMY: - BENIGN BREAST TISSUE WITH FIBROCYSTIC CHANGES INCLUDING SCLEROSIS,. MICROCYST FORMATION, USUAL DUCTAL HYPERPLASIA, DUCT ECTASIA, AND. FOCAL MICROCALCIFICATION . B. BREAST, LEFT, MASTECTOMY: TUMOR TYPE: INVASIVE DUCTAL CARCINOMA. NOTTINGHAM GRADE: III/III. NOTTINGHAM SCORE: 9/9. (Tubules= 3, Nuclei= 3, Mitoses= 3). TUMOR SIZE (GREATEST DIMENSION OF INVASIVE COMPONENT) : 3.5 CM. (MEASURED GROSSLY). TUMOR NECROSIS: PRESENT. VENOU ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "3"}` | `present` | `3` | `` |
| `histology` | `{"status": "present", "value": "invasive_carcinoma_no_special_type"}` | `present` | `invasive carcinoma no special type` | `` |
| `laterality` | `{"status": "present", "value": "left"}` | `present` | `left` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 22}` | `present` | `22` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 1}` | `present` | `1` | `` |
| `lymphovascular_invasion` | `{"status": "present", "value": "present"}` | `present` | `present` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 3.5}` | `present` | `3.5` | `cm` |

## 17. `tcga2_14.txt` (patient `TCGA-A6-2684`)
> SPECIMEN. A. Apical node. B. Right hemicolectomy. CLINICAL NOTES. PRE-OP DIAGNOSIS: Adenocarcinoma of cecum. GROSS DESCRIPTION. A. Received fresh labeled "apical node" is an ovoid, 1.0. x. 0. 6 x 0.5 cm. soft tan pink tissue which is bisected and. entirely submitted in one block. AS-1. B. Received fresh labeled "right hemicolectomy" is. a. previously unopened 28 cm. segment of proximal right colon. with. attached 17 cm. of distal ileum surfaced by smooth to scabrous. tan-pink serosa with a moderate amount of attached mesocolon and. mesentery. An unremarkable 3.7 cm. appendix averaging 0.5 cm. in. diameter is present. The proximal and distal m ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "adenocarcinoma"}` | `present` | `adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 32}` | `present` | `32` | `` |
| `lymph_nodes_positive` | `{"status": "absent", "value": 0}` | `absent` | `0` | `` |
| `lymphovascular_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 18. `tcga3_23.txt` (patient `TCGA-IN-A6RS`)
> FINAL DIAGNOSIS: PART 1: TISSUE AT BASE OF LEFT GASTRIC, EXCISION -. ADIPOSE TISSUE-WITH FAT NECROSIS, NEGATIVE FOR TUMOR. PART 2: TISSUE NEAR RIGHT CRUS, EXCISION -. TWO BENIGN LYMPH NODES (0/2). PART 3: OMENTUM, EXCISION -. FIBROADIPOSE TISSUE, NEGATIVE FOR TUMOR. PART 4: LEVEL 7 LYMPH NODE NEAR CARINA, EXCISION -. ONE BENIGN LYMPH NODE (0/1). PART 5: ESOPHAGUS, ESOPHAGECTOMY -. A. WELL TO MODERATELY DIFFERENTIATED ADENOCARCINOMA OF THE GASTROESOPHAGEAL JUNCTION,. 2.5 CM, PREDOMINANTLY EXOPHYTIC. B. THE ADENOCARCINOMA FOCALLY INVADES INTO THE SUPERFICIAL SUBMUCOSA. C. BACKGROUND OF HIGH GRADE COLUMNAR DYSPLASIA AND FOCAL INTESTINAL METAPLAS ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "adenocarcinoma"}` | `present` | `adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 24}` | `present` | `24` | `` |
| `lymph_nodes_positive` | `{"status": "absent", "value": 0}` | `absent` | `0` | `` |
| `lymphovascular_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 19. `tcga4_14.txt` (patient `TCGA-D7-6817`)
> page 1 / 2. copy No. 3. Examination: Histopathological examination. Cost of diagnostic procedure. Material: 1. Total organ resection - stomach. Expected time of examination: Clinical diagnosis: suspected gastric cancer. Macroscopic description: The collected material consisting of the stomach, after being incised along the greater curvature, sized 18 x 19.5 cm with the. omentum sized 35 X 16 X 4.5 cm, without macroscopic focal lesions. Ulcerations sized 2.5 X 2.6 X I.5 cm found in the mucous membrane. Distance from the proximal end 11 cm, from distal end, 6.5. cm. Microscopic description: Adenocarcinom tubulare partim mate differentiatum G3.  ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "3"}` | `present` | `3` | `` |
| `histology` | `{"status": "present", "value": "tubular_adenocarcinoma"}` | `present` | `tubular adenocarcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "present", "value": 23}` | `present` | `23` | `` |
| `lymph_nodes_positive` | `{"status": "present", "value": 12}` | `present` | `12` | `` |
| `lymphovascular_invasion` | `{"status": "present", "value": "present"}` | `present` | `present` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |

## 20. `tcga5_138.txt` (patient `TCGA-DD-AAD2`)
> CLINICAL DIAGNOSIS: HCC. In 0/19/14. Specimen : liver. Gross Photo : GROSS: Specimen: Liver: 11.0 X 9.0 X 4.8 cm, 170.5 gm, fresh. Tumor location: Segment 2. Tumor number: One. Tumor size: 3.0 X 2.8 X 2.2 cm. Gross type: HCC: Nodular. Tumor necrosis: No. Hemorrhage/peliosis: No. Portal vein invasion: No. Bile duct invasion: No. External surface: Grossly not involved. Gross photo: Present. Blocks. T1-4, - tumor mass x 4. RM, resection margin x 1. L, non-tumorous liver parenchyme X 1. MICROSCOPIC: Hepatocellular carcinoma: Yes. Differentiation. The worst differentiation II. The major differentiation II. Histologic type: Trabecular. Cell type: H ... [truncated; full text in handcheck_20_dev_reports.jsonl]

| Field | Gold Raw | Normalized Status | Normalized Value | Unit |
|---|---|---|---|---|
| `histologic_grade` | `{"status": "present", "value": "2"}` | `present` | `2` | `` |
| `histology` | `{"status": "present", "value": "hepatocellular_carcinoma"}` | `present` | `hepatocellular carcinoma` | `` |
| `laterality` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_examined` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymph_nodes_positive` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `lymphovascular_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `margins` | `{"status": "absent", "value": null}` | `absent` | `None` | `` |
| `pathologic_stage` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `perineural_invasion` | `{"status": "unknown", "value": null}` | `unknown` | `None` | `` |
| `tumor_size` | `{"status": "present", "value": 3.0}` | `present` | `3.0` | `cm` |

