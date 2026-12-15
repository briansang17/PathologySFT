"""Tests for the schema, extractor, and evidence checks."""

from data.extract import extract_report
from data.schema import blank_extraction, finalize_extraction

RENAL = """
Clinical Diagnosis & History: Incidental left upper pole renal mass.
Specimens Submitted: Kidney, Left Upper Pole; Partial Nephrectomy.
FINAL DIAGNOSIS:
Kidney, Left Upper Pole; Partial Nephrectomy:
Tumor Type: Renal cell carcinoma - Conventional (clear cell) type.
Fuhrman Nuclear Grade: Nuclear grade II/IV.
Tumor Size: Greatest diameter is 2.4 cm.
Lymphovascular invasion: Not identified.
Perineural invasion: Not identified.
Surgical Margins: Free of tumor.
Lymph nodes: 0 of 5 lymph nodes positive.
Pathologic stage: Stage I.
"""

BREAST = """
FINAL DIAGNOSIS: Breast, right, wide local excision:
Invasive ductal carcinoma, moderately differentiated.
Negative for lymphovascular invasion.
Margins negative.
Tumor size: 1.7 cm.
"""

CONFLICT = """
FINAL DIAGNOSIS: Lung, left upper lobe:
Adenocarcinoma.
Lymphovascular invasion is identified.
No lymphovascular invasion is seen.
"""

MM_SIZE = """
FINAL DIAGNOSIS: Thyroid, right lobe:
Papillary thyroid carcinoma.
Maximum tumor size: 17 mm.
"""

MULTI_NODE = """
FINAL DIAGNOSIS: Breast, left:
Invasive ductal carcinoma.
0 of 2 lymph nodes positive.
1 of 10 lymph nodes positive.
"""


def test_unknown_is_not_coded_as_absent():
    extraction, _rules = extract_report(BREAST)
    payload = extraction.model_dump(mode="json")
    assert payload["perineural_invasion"]["status"] == "unknown"
    assert payload["perineural_invasion"]["value"] is None
    assert "perineural_invasion" in payload["missing_fields"]
    assert payload["histologic_grade"]["status"] == "unknown"


def test_renal_explicit_fields():
    extraction, rules = extract_report(RENAL)
    payload = extraction.model_dump(mode="json")
    assert payload["cancer_type"]["value"] == "renal cell carcinoma"
    assert payload["histologic_subtype"]["value"] == "clear cell"
    assert payload["primary_site"]["value"] == "kidney"
    assert payload["laterality"]["value"] == "left"
    assert payload["histologic_grade"]["value"] == "2"
    assert payload["tumor_size"]["value"] == 2.4
    assert payload["tumor_size"]["unit"] == "cm"
    assert payload["lymphovascular_invasion"]["status"] == "absent"
    assert payload["perineural_invasion"]["status"] == "absent"
    assert payload["margins"]["status"] == "absent"
    assert payload["lymph_nodes_positive"]["status"] == "absent"
    assert payload["lymph_nodes_positive"]["value"] == 0
    assert payload["lymph_nodes_examined"]["value"] == 5
    assert payload["pathologic_stage"]["value"] == "I"
    from data.extract import normalize_report_text

    text = normalize_report_text(RENAL)
    for quote in payload["evidence"].values():
        assert quote in text
    assert "histologic_grade.explicit" in rules


def test_conflicting_invasion_is_indeterminate():
    payload = extract_report(CONFLICT)[0].model_dump(mode="json")
    assert payload["lymphovascular_invasion"]["status"] == "indeterminate"
    assert payload["primary_site"]["value"] == "lung"
    assert payload["laterality"]["value"] == "left"


def test_millimeter_size_is_stored_in_centimeters():
    payload = extract_report(MM_SIZE)[0].model_dump(mode="json")
    assert payload["tumor_size"]["value"] == 1.7
    assert payload["tumor_size"]["unit"] == "cm"
    assert "17 mm" in payload["tumor_size"]["raw"].lower() or "17 mm" in payload["tumor_size"]["evidence"].lower()


def test_multiple_node_counts_are_not_summed():
    payload = extract_report(MULTI_NODE)[0].model_dump(mode="json")
    assert payload["lymph_nodes_positive"]["status"] == "indeterminate"
    assert payload["lymph_nodes_examined"]["status"] == "indeterminate"


DIMENSIONS = """
FINAL DIAGNOSIS: Breast, left, lumpectomy:
Invasive ductal carcinoma forming a multilobulated mass (1.5 x 1.2 x 1.0 cm).
"""

PERIOD_SIZE = """
FINAL DIAGNOSIS: Kidney, right:
Clear cell renal cell carcinoma.
THE TUMOR MEASURES 6.8. cm IN GREATEST DIMENSION.
Fuhrman's nuclear grade is II of IV.
NO DEFINITE ANGIOLYMPHATIC INVASION IS IDENTIFIED.
"""

AGGREGATE = """
FINAL DIAGNOSIS: Bladder tumor, transurethral resection.
Fragments of tissue (4.0 x 4.0 x 2.5 cm in aggregate).
"""


def test_three_dimension_mass_is_the_greatest_size():
    extraction, _rules = extract_report(DIMENSIONS)
    payload = extraction.model_dump(mode="json")
    assert payload["tumor_size"]["status"] == "present"
    assert payload["tumor_size"]["value"] == 1.5
    assert payload["tumor_size"]["unit"] == "cm"


def test_period_before_unit_and_angiolymphatic_denial():
    extraction, _rules = extract_report(PERIOD_SIZE)
    payload = extraction.model_dump(mode="json")
    assert payload["tumor_size"]["value"] == 6.8
    assert payload["histologic_grade"]["value"] == "2"
    assert payload["lymphovascular_invasion"]["status"] == "absent"
    assert "angiolymphatic" in payload["lymphovascular_invasion"]["evidence"].lower()


GROSS_SIZE = """
FINAL DIAGNOSIS: Breast, left:
Invasive ductal carcinoma.
Gross tumor size: 2.3 x 2.3 x 2 cm. Grossly evident lesion: Yes.
Margins negative.
"""

MARGIN_DISTANCE = """
FINAL DIAGNOSIS: Lung, left upper lobe:
Adenocarcinoma.
The tracheal margin measures 1.5 cm in diameter.
"""


def test_gross_tumor_size_survives_a_later_margin_sentence():
    extraction, _rules = extract_report(GROSS_SIZE)
    payload = extraction.model_dump(mode="json")
    assert payload["tumor_size"]["status"] == "present"
    assert payload["tumor_size"]["value"] == 2.3


def test_margin_distance_is_not_tumor_size():
    extraction, _rules = extract_report(MARGIN_DISTANCE)
    payload = extraction.model_dump(mode="json")
    assert payload["tumor_size"]["status"] == "unknown"


def test_specimen_aggregate_is_not_tumor_size():
    extraction, _rules = extract_report(AGGREGATE)
    payload = extraction.model_dump(mode="json")
    assert payload["tumor_size"]["status"] == "unknown"
    assert payload["tumor_size"]["value"] is None


def test_schema_rejects_unknown_with_a_value():
    payload = blank_extraction()
    payload["histologic_grade"] = {"status": "unknown", "value": "2", "evidence": None}
    try:
        finalize_extraction(payload)
    except Exception:
        return
    raise AssertionError("unknown grade with a value was accepted")
