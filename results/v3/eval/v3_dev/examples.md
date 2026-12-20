# Input / output examples (dev split)

## extraction

### tcga1_1.txt

**Input context (first 600 chars):**

```
[final_diagnosis]
FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,. CM, NEGATIVE FOR LYMPHVASCULAR INVASION, MARGINS NEGATIVE. [...] LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, NON-SENTINAL #2, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, SENTINAL #1. [...] LYMPH NODE, SENTINAL #2. [...] LYMPH NODE, NON-SENTINAL #3, BIOPSY: BENIGN ADIPOSE TISSUE, NO LYMPHOID TISSUE PRESENT.
[pathologic_stagi
```

**Expert gold:**

```json
{"histologic_grade": {"status": "present", "value": "2"}, "tumor_size": {"status": "present", "value": 1.7}, "lymph_nodes_positive": {"status": "absent", "value": 0}, "lymph_nodes_examined": {"status": "present", "value": 6}, "margins": {"status": "absent", "value": null}, "lymphovascular_invasion": {"status": "unknown", "value": null}, "perineural_invasion": {"status": "unknown", "value": null}, "pathologic_stage": {"status": "present", "value": "IA"}, "laterality": {"status": "present", "value": "right"}, "histology": {"status": "present", "value": "invasive_carcinoma_no_special_type"}}
```

**v3_seed42_greedy output:**

```
cancer_type: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
primary_site: present=breast | "BREAST"
histology: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
histologic_subtype: unknown
laterality: present=right | "BREAST"
tumor_size: unknown
histologic_grade: unknown
lymphovascular_invasion: unknown
perineural_invasion: unknown
margins: absent | "MARGINS NEGATIVE"
lymph_nodes_positive: indeterminate | "LYMPH NODE, NON-SENTINEL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2)"
lymph_nodes_examined: indeterminate | "LYMPH NODE, NON-SENTINEL #2"
pathologic_stage: unknown
END
```

**v3_seed137_greedy output:**

```
cancer_type: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
primary_site: present=breast | "BREAST"
histology: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
histologic_subtype: unknown
laterality: present=right | "BREAST, RIGHT"
tumor_size: present=2.5 cm | "2.5 cm in greatest dimension in the"
histologic_grade: present=moderately differentiated | "MODERATELY DIFFERENTIATED"
lymphovascular_invasion: absent | "NO LYMPHOID INVASION"
perineural_invasion: unknown
margins: absent | "MARGIN NEGATIVE"
lymph_nodes_positive: present=two | "LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2)"
lymph_nodes_examined: present=two | "LYMPH N
```

**v3_seed2026_greedy output:**

```
cancer_type: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
primary_site: present=breast | "BREAST"
histology: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
histologic_subtype: unknown
laterality: present=right | "RIGHT BREAST"
tumor_size: unknown
histologic_grade: present=moderately differentiated | "MODERATELY DIFFERENTIATED"
lymphovascular_invasion: absent | "LYMPHVASCULAR INVASION, NEGATIVE"
perineural_invasion: unknown
margins: absent | "MARGINS NEGATIVE"
lymph_nodes_positive: indeterminate | "LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE"
lymph_nodes_examined: indeterminate | "LYMPH NODE, NON-SENTINAL #2"
pathologic_stage: unknown
END
```

**rules_v2_tool output:**

```
cancer_type: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
primary_site: present=breast | "BREAST"
histology: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
histologic_subtype: unknown
laterality: present=right | "BREAST, RIGHT"
tumor_size: indeterminate | "1.7 cm in greatest dimension"
histologic_grade: present=moderately differentiated | "MODERATELY DIFFERENTIATED"
lymphovascular_invasion: absent | "NEGATIVE FOR LYMPHVASCULAR INVASION"
perineural_invasion: unknown
margins: absent | "MARGINS NEGATIVE"
lymph_nodes_positive: absent=0 | "LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2)"
lymph_nodes_examined: present=2 | "LYMP
```

### tcga1_100.txt

**Input context (first 600 chars):**

```
[gross_description]
STITCH 12 O'CLOCK AT NIPPLE IS A 1, 416 GRAM MASTECTOMY MEASURING 28.5 CM. [...] IS FLAT WITH THE SURROUNDING AREOLA MEASURING 6 CM IN DIAMETER. [...] 0.5 CM IN GREATEST DIMENSION. THIS IS 16 CM FROM THE NIPPLE. [...] ELLIPSE MEASURES 25.6 x 11.5 CM. [...] FIRM GRAY-TAN MASS WHICH IS GREATER THAN 1 CM FROM THE DEEP MARGIN. MEASURING 5.8 CM FROM SUPERIOR TO INFERIOR, 2.5 CM FROM ANTERIOR TO. [...] LESION. [...] LESION, A4--ANTERIOR MARGIN TO CENTRAL LESION, A5 THROUGH A7--A SUPERIOR. [...] 11--ADDITIONAL SECTIONS OF MASS, A12--UPPER INNER QUADRANT 4 CM FROM. LESION, A13--UPP
```

**Expert gold:**

```json
{"histologic_grade": {"status": "present", "value": "2"}, "tumor_size": {"status": "present", "value": 5.8}, "lymph_nodes_positive": {"status": "present", "value": 4}, "lymph_nodes_examined": {"status": "present", "value": 6}, "margins": {"status": "absent", "value": null}, "lymphovascular_invasion": {"status": "present", "value": "present"}, "perineural_invasion": {"status": "unknown", "value": null}, "pathologic_stage": {"status": "unknown", "value": null}, "laterality": {"status": "present", "value": "right"}, "histology": {"status": "present", "value": "invasive_lobular_carcinoma"}}
```

**v3_seed42_greedy output:**

```
cancer_type: unknown
primary_site: present=breast | "BREAST"
histology: unknown
histologic_subtype: unknown
laterality: present=right | "RIGHT BREAST"
tumor_size: present=5.8 cm | "GREATEST DIMENSION: 5.8 CM"
histologic_grade: present=2 | "NUCLEAR GRADE 2/3"
lymphovascular_invasion: unknown
perineural_invasion: unknown
margins: unknown
lymph_nodes_positive: unknown
lymph_nodes_examined: unknown
pathologic_stage: unknown
END
```

**v3_seed137_greedy output:**

```
cancer_type: present=invasive lobular carcinoma | "INVASIVE COMPONENT"
primary_site: present=breast | "BREAST"
histology: present=invasive lobular carcinoma | "INVASIVE COMPONENT"
histologic_subtype: unknown
laterality: present=right | "BREAST, RIGHT"
tumor_size: present=5.8 cm | "TUMOR, 5.8 CM"
histologic_grade: present=2 | "GRADE II"
lymphovascular_invasion: present=present | "LYMPHOVASCULAR INVASION IS IDENTIFIED"
perineural_invasion: present=present | "PERINEURAL INVASION IS IDENTIFIED"
margins: unknown
lymph_nodes_positive: present=1 | "LYMPHOVASCULAR INVASION IS IDENTIFIED"
lymph_nodes_examined: present=1 | "LYMPHOVASCULAR INVASION IS IDENTIFIED"
pathologic_stage: unknown
END
```

**v3_seed2026_greedy output:**

```
cancer_type: present=invasive lobular carcinoma | "INVASIVE COMPONENT IS GREATER THAN 0.5 CM"
primary_site: present=breast | "BREAST"
histology: present=invasive lobular carcinoma | "INVASIVE COMPONENT IS GRESSLY POSITIVE"
laterality: present=right | "BREAST, RIGHT"
tumor_size: present=5.8 cm | "GRESSLY POSITIVE"
histologic_subtype: present=2 grade | "NUCLEAR GRADE 2/3"
lymphovascular_invasion: present=present | "LYMPHOVASCULAR INVASION IS IDENTIFIED"
perineural_invasion: present=present | "PERINODAL INVASION IS IDENTIFIED"
margins: absent | "RESECTION MARGINS ARE FREE OF TUMOR"
lymph_nodes_positive: present=4 | "ONE-HALF IS PRESENT"
lymph_nodes_examined: present=0 | "NO LYMPH NODE IS PRESEN
```

**rules_v2_tool output:**

```
cancer_type: present=invasive lobular carcinoma | "INFILTRATING LOBULAR CARCINOMA"
primary_site: indeterminate | "BREAST"
histology: present=invasive lobular carcinoma | "INFILTRATING LOBULAR CARCINOMA"
histologic_subtype: unknown
laterality: present=right | "RIGHT BREAST"
tumor_size: present=0.6 cm | "0.6 CM IN DIAMETER"
histologic_grade: present=2 | "GRADE II"
lymphovascular_invasion: present=present | "LYMPHOVASCULAR INVASION IS IDENTIFIED"
perineural_invasion: unknown
margins: unknown
lymph_nodes_positive: present=4 | "4 OF 6 AXILLARY LYMPH NODES EXAMINED (4/6)"
lymph_nodes_examined: present=6 | "4 OF 6 AXILLARY LYMPH NODES EXAMINED (4/6)"
pathologic_stage: unknown
END
```

## qa

### tcga1_1.txt::histologic_grade

**Input context (first 600 chars):**

```
[final_diagnosis]
FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,. CM, NEGATIVE FOR LYMPHVASCULAR INVASION, MARGINS NEGATIVE. [...] LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, NON-SENTINAL #2, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, SENTINAL #1. [...] LYMPH NODE, SENTINAL #2. [...] LYMPH NODE, NON-SENTINAL #3, BIOPSY: BENIGN ADIPOSE TISSUE, NO LYMPHOID TISSUE PRESENT.
[pathologic_stagi
```

**Expert gold:**

```json
{"status": "present", "value": "2"}
```

**v3_seed42_greedy output:**

```
{"answer": "adenocarcinoma", "status": "explicit", "quotation": "adenocarcinoma"}
```

**v3_seed137_greedy output:**

```
{"answer": "Not documented in the report.", "status": "not_mentioned", "quotation": ""}
```

**v3_seed2026_greedy output:**

```
{"answer": "Not documented in the report.", "status": "not_mentioned", "quotation": ""}
```

### tcga1_100.txt::tumor_size

**Input context (first 600 chars):**

```
[preamble]
RIGHT BREAST.
[gross_description]
STITCH 12 O'CLOCK AT NIPPLE IS A 1, 416 GRAM MASTECTOMY MEASURING 28.5 CM. FROM MEDIAL TO LATERAL, 26.5 CM FROM SUPERIOR TO INFERIOR, AND UP TO 6. [...] IS FLAT WITH THE SURROUNDING AREOLA MEASURING 6 CM IN DIAMETER. [...] UPPER OUTER QUADRANT 6 CM FROM THE NIPPLE THERE IS A 0.3 CM ULCERATION. [...] 0.5 CM IN GREATEST DIMENSION. [...] ELLIPSE MEASURES 25.6 x 11.5 CM. [...] FIRM GRAY-TAN MASS WHICH IS GREATER THAN 1 CM FROM THE DEEP MARGIN. MEASURING 5.8 CM FROM SUPERIOR TO INFERIOR, 2.5 CM FROM ANTERIOR TO. [...] LESION. [...] LESION, A4--ANTERIOR M
```

**Expert gold:**

```json
{"status": "present", "value": 5.8}
```

**v3_seed42_greedy output:**

```
{"answer": "invasive ductal carcinoma", "status": "explicit", "quotation": "INVASIVE COMPONENT HAS A MAXIMUM GROSS DIMENSION OF 5.8 CM"}
```

**v3_seed137_greedy output:**

```
{"answer": "invasive", "status": "explicit", "quotation": "BREAST"}
```

**v3_seed2026_greedy output:**

```
{"answer": "invasive_component", "status": "explicit", "quotation": "INVASIVE COMPONENT"}
```

## summarization

### tcga1_1.txt

**Input context (first 600 chars):**

```
[final_diagnosis]
FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,. CM, NEGATIVE FOR LYMPHVASCULAR INVASION, MARGINS NEGATIVE. [...] LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, NON-SENTINAL #2, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, SENTINAL #1. [...] LYMPH NODE, SENTINAL #2. [...] LYMPH NODE, NON-SENTINAL #3, BIOPSY: BENIGN ADIPOSE TISSUE, NO LYMPHOID TISSUE PRESENT.
[pathologic_stagi
```

**Expert gold:**

```json
{"histologic_grade": {"status": "present", "value": "2"}, "tumor_size": {"status": "present", "value": 1.7}, "lymph_nodes_positive": {"status": "absent", "value": 0}, "lymph_nodes_examined": {"status": "present", "value": 6}, "margins": {"status": "absent", "value": null}, "lymphovascular_invasion": {"status": "unknown", "value": null}, "perineural_invasion": {"status": "unknown", "value": null}, "pathologic_stage": {"status": "present", "value": "IA"}, "laterality": {"status": "present", "value": "right"}, "histology": {"status": "present", "value": "invasive_carcinoma_no_special_type"}}
```

**v3_seed42_greedy output:**

```
Diagnosis/histology: invasive ductal carcinoma.
Histologic grade: moderately differentiated.
Tumor size: conflicting or ambiguous statements are present.
Lymphovascular invasion: explicitly absent.
Margins: explicitly uninvolved.
Lymph nodes: 0 positive out of 2 examined.
Not documented: histologic_subtype, perineural_invasion, pathologic_stage, laterality.
```

**v3_seed137_greedy output:**

```
Diagnosis/histology: invasive ductal carcinoma.
Histologic grade: moderately differentiated.
Lymphovascular invasion: explicitly absent.
Margins: explicitly uninvolved.
Not documented: histologic_subtype, tumor_size, perineural_invasion, pathologic_stage, laterality, lymph_nodes_positive, lymph_nodes_examined, pathologic_stage.
```

**v3_seed2026_greedy output:**

```
Diagnosis/histology: invasive ductal carcinoma.
Primary site: breast.
Laterality: right.
Histologic grade: moderately differentiated.
Tumor size: conflicting or ambiguous statements are present.
Lymphovascular invasion: explicitly absent.
Margins: explicitly uninvolved.
Lymph nodes: counts are conflicting or ambiguous.
Not documented: histologic_subtype, perineural_invasion, pathologic_stage.
```

### tcga1_100.txt

**Input context (first 600 chars):**

```
[gross_description]
STITCH 12 O'CLOCK AT NIPPLE IS A 1, 416 GRAM MASTECTOMY MEASURING 28.5 CM. [...] IS FLAT WITH THE SURROUNDING AREOLA MEASURING 6 CM IN DIAMETER. [...] 0.5 CM IN GREATEST DIMENSION. THIS IS 16 CM FROM THE NIPPLE. [...] ELLIPSE MEASURES 25.6 x 11.5 CM. [...] FIRM GRAY-TAN MASS WHICH IS GREATER THAN 1 CM FROM THE DEEP MARGIN. MEASURING 5.8 CM FROM SUPERIOR TO INFERIOR, 2.5 CM FROM ANTERIOR TO. [...] LESION. [...] LESION, A4--ANTERIOR MARGIN TO CENTRAL LESION, A5 THROUGH A7--A SUPERIOR. [...] 11--ADDITIONAL SECTIONS OF MASS, A12--UPPER INNER QUADRANT 4 CM FROM. LESION, A13--UPP
```

**Expert gold:**

```json
{"histologic_grade": {"status": "present", "value": "2"}, "tumor_size": {"status": "present", "value": 5.8}, "lymph_nodes_positive": {"status": "present", "value": 4}, "lymph_nodes_examined": {"status": "present", "value": 6}, "margins": {"status": "absent", "value": null}, "lymphovascular_invasion": {"status": "present", "value": "present"}, "perineural_invasion": {"status": "unknown", "value": null}, "pathologic_stage": {"status": "unknown", "value": null}, "laterality": {"status": "present", "value": "right"}, "histology": {"status": "present", "value": "invasive_lobular_carcinoma"}}
```

**v3_seed42_greedy output:**

```
Diagnosis/histology: invasive lobular carcinoma.
Primary site: breast.
Laterality: right.
Histologic grade: 2.
Tumor size: conflicting or ambiguous statements are present.
Lymphovascular invasion: present.
Perineural invasion: present.
Margins: involved.
Not documented: histologic_subtype, perineural_invasion, pathologic_stage.
```

**v3_seed137_greedy output:**

```
Diagnosis/histology: invasive lobular carcinoma.
Primary site: breast.
Laterality: right.
Histologic grade: 2.
Tumor size: 5.8 cm.
Lymphovascular invasion: present.
Not documented: histologic_subtype, perineural_invasion, margins, lymph_nodes_positive, lymph_nodes_examined, pathologic_stage.
```

**v3_seed2026_greedy output:**

```
Diagnosis/histology: invasive lobular carcinoma.
Primary site: breast.
Laterality: right.
Histologic grade: 2.
Tumor size: conflicting or ambiguous statements are present.
Lymphovascular invasion: present.
Margins: involved.
Lymph nodes: counts are conflicting or ambiguous.
Not documented: histologic_subtype, perineural_invasion, pathologic_stage.
```

## uncertainty

### tcga1_1.txt::lymphovascular_invasion

**Input context (first 600 chars):**

```
[final_diagnosis]
FINAL DIAGNOSIS: A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED. (BLOOM-RICHARDSON: TUBULAR FORMATION-2, NUCLEI- - MITOSES-2 = 6) ,. CM, NEGATIVE FOR LYMPHVASCULAR INVASION, MARGINS NEGATIVE. [...] LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, NON-SENTINAL #2, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) . LYMPH NODE, SENTINAL #1. [...] LYMPH NODE, SENTINAL #2. [...] LYMPH NODE, NON-SENTINAL #3, BIOPSY: BENIGN ADIPOSE TISSUE, NO LYMPHOID TISSUE PRESENT.
[pathologic_stagi
```

**Expert gold:**

```json
{"status": "unknown", "value": null}
```

**v3_seed42_greedy output:**

```
{"finding": "lymphovascular_invasion", "documentation_state": "not_mentioned", "quotation": ""}
```

**v3_seed137_greedy output:**

```
{"finding": "lymphovascular_invasion", "documentation_state": "not_mentioned", "quotation": ""}
```

**v3_seed2026_greedy output:**

```
{"finding": "lymphovascular_invasion", "documentation_state": "not_mentioned", "quotation": ""}
```

### tcga1_100.txt::lymphovascular_invasion

**Input context (first 600 chars):**

```
[gross_description]
STITCH 12 O'CLOCK AT NIPPLE IS A 1, 416 GRAM MASTECTOMY MEASURING 28.5 CM. [...] IS FLAT WITH THE SURROUNDING AREOLA MEASURING 6 CM IN DIAMETER. [...] 0.5 CM IN GREATEST DIMENSION. THIS IS 16 CM FROM THE NIPPLE. [...] ELLIPSE MEASURES 25.6 x 11.5 CM. [...] FIRM GRAY-TAN MASS WHICH IS GREATER THAN 1 CM FROM THE DEEP MARGIN. MEASURING 5.8 CM FROM SUPERIOR TO INFERIOR, 2.5 CM FROM ANTERIOR TO. [...] LESION. [...] LESION, A4--ANTERIOR MARGIN TO CENTRAL LESION, A5 THROUGH A7--A SUPERIOR. [...] 11--ADDITIONAL SECTIONS OF MASS, A12--UPPER INNER QUADRANT 4 CM FROM. LESION, A13--UPP
```

**Expert gold:**

```json
{"status": "present", "value": "present"}
```

**v3_seed42_greedy output:**

```
{"finding": "lymphovascular_invasion", "documentation_state": "explicit", "quotation": "LYMPHATIC INVASION"}
```

**v3_seed137_greedy output:**

```
{"finding": "lymphovascular_invasion", "documentation_state": "not_mentioned", "quotation": ""}
```

**v3_seed2026_greedy output:**

```
{"finding": "lymphovascular_invasion", "documentation_state": "explicit", "quotation": "LYMPH NODES"}
```

