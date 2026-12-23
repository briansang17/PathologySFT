"""Automated tests for the restructured PathologySFT modules:
preprocessing, validation, models, comprehensive evaluation, and error analysis.
"""

from __future__ import annotations

from evaluation.comprehensive_eval import _prf_from_cm, _values_match
from evaluation.error_analysis import classify_error
from models import detect_hardware_profile, get_model_spec, load_model_registry
from preprocessing import cue_trim, locate_sections, normalize_report_text
from validation import measurements_equivalent, normalize_measurement_cm


def test_unit_normalized_measurements():
    assert normalize_measurement_cm("2.4 cm") == 2.4
    assert normalize_measurement_cm("24 mm") == 2.4
    assert normalize_measurement_cm("24 millimeters") == 2.4
    assert measurements_equivalent("2.4 cm", "24 mm") is True
    assert measurements_equivalent("2.4 cm", "2.42 cm", tol_cm=0.05) is True
    assert measurements_equivalent("2.4 cm", "3.5 cm", tol_cm=0.15) is False
    assert _values_match("tumor_size", 2.4, "24 mm") is True
    assert _values_match("histology", "invasive_carcinoma_no_special_type", "invasive ductal carcinoma") is True
    assert _values_match("histologic_grade", "2", "moderately differentiated") is True


def test_model_registry_and_hardware_profile():
    reg = load_model_registry()
    assert "models" in reg
    spec = get_model_spec("gemma3_1b")
    assert spec["hf_id"] == "mlx-community/gemma-3-1b-it-qat-4bit"
    hw = detect_hardware_profile()
    assert hw["recommended_batch_size"] == 1
    assert hw["recommended_max_seq_length"] == 1024


def test_preprocessing_facade():
    raw = "FINAL DIAGNOSIS:  Invasive ductal carcinoma, 2.4 cm.  No lymphovascular invasion."
    norm = normalize_report_text(raw)
    sections = locate_sections(norm)
    assert len(sections) >= 1
    trimmed = cue_trim(norm, ("histology", "tumor_size", "lymphovascular_invasion"), max_chars=500)
    assert "Invasive ductal carcinoma" in trimmed.context


def test_error_analysis_taxonomy():
    report = "FINAL DIAGNOSIS: Left breast, invasive ductal carcinoma, grade 2, 2.4 cm. Negative for LVI."
    assert classify_error("tumor_size", "present", 2.4, "present", 2.4, "2.4 cm", report, False)[0] == "parse_failure"
    assert classify_error("perineural_invasion", "unknown", None, "present", "present", "LVI", report, True)[0] == "hallucinated_information"
    assert classify_error("tumor_size", "present", 2.4, "unknown", None, None, report, True)[0] == "missing_value_error"
    assert classify_error("lymphovascular_invasion", "absent", None, "present", "present", "LVI", report, True)[0] == "negation_error"
    assert classify_error("tumor_size", "present", 2.4, "present", 5.0, "2.4 cm", report, True)[0] == "incorrect_numerical_extraction"
    assert classify_error("histology", "present", "invasive ductal carcinoma", "present", "lobular carcinoma", "invasive ductal carcinoma", report, True)[0] == "histological_confusion"
    assert classify_error("tumor_size", "present", 2.4, "present", 2.4, "paraphrased quote not in text", report, True)[0] == "evidence_attribution_error"
    assert classify_error("tumor_size", "present", 2.4, "present", 2.4, "2.4 cm", report, True)[0] is None


def test_prf_from_confusion_matrix():
    from collections import Counter

    cm = {
        "present": Counter({"present": 8, "absent": 1, "unknown": 1}),
        "absent": Counter({"present": 0, "absent": 5, "unknown": 0}),
        "unknown": Counter({"present": 1, "absent": 0, "unknown": 9}),
    }
    res = _prf_from_cm(cm, ("present", "absent", "unknown"))
    assert 0.85 <= res["balanced_accuracy"] <= 0.95
    assert 0.85 <= res["macro_f1"] <= 0.95
    assert res["micro_f1"] == round(22 / 25, 4)
