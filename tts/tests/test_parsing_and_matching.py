"""Tests for JSON parsing, malformed/truncated recovery, unit conversion, and NOT_REPORTED != ABSENT.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m pytest tts/tests/test_parsing_and_matching.py -q
"""

from __future__ import annotations

from tts.schemas import ExtractedField, ExtractionStatus
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.matching import (
    fields_compatible,
    fields_match_gold,
    locate_evidence_span,
    parse_extraction_response,
)
from conftest import SYNTHETIC_REPORT_BREAST, make_clean_json_payload


def test_parse_valid_and_fenced_json_and_mm_to_cm_conversion(schema_spec: SchemaSpec) -> None:
    """Clean JSON and markdown-fenced JSON parse cleanly and convert 24 mm -> 2.4 cm."""
    raw = make_clean_json_payload()
    rec, err = parse_extraction_response(raw, report_text=SYNTHETIC_REPORT_BREAST, schema=schema_spec)
    assert err is None
    assert rec.schema_valid is True
    assert rec.fields["tumor_size"].normalized_value == 2.4
    assert rec.fields["tumor_size"].unit == "cm"
    assert rec.fields["pathologic_stage"].normalized_value == "IIB"

    fenced = f"Here is the extracted JSON:\n```json\n{raw}\n```"
    rec_f, _ = parse_extraction_response(fenced, report_text=SYNTHETIC_REPORT_BREAST, schema=schema_spec)
    assert rec_f.parse_recovered is True
    assert rec_f.fields["laterality"].normalized_value == "left"


def test_truncated_and_duplicate_key_handling(schema_spec: SchemaSpec) -> None:
    """Truncated JSON salvages completed fields while marking schema_valid=False."""
    truncated_raw = (
        '{"laterality": {"status": "present", "value": "left", "evidence": "Left breast"}, '
        '"tumor_size": {"status": "present", "value": 2.4, "unit": "cm", "evi'
    )
    rec, err = parse_extraction_response(
        truncated_raw,
        report_text=SYNTHETIC_REPORT_BREAST,
        schema=schema_spec,
        truncated=True,
    )
    assert err == "truncated"
    assert rec.schema_valid is False
    assert rec.parse_recovered is True
    assert rec.fields["laterality"].status == ExtractionStatus.PRESENT
    assert rec.fields["tumor_size"].status == ExtractionStatus.NOT_REPORTED

    dup_raw = (
        '{"laterality": {"status": "unknown", "value": null, "evidence": null}, '
        '"laterality": {"status": "present", "value": "left", "evidence": "Left breast"}}'
    )
    rec_d, _ = parse_extraction_response(dup_raw, report_text=SYNTHETIC_REPORT_BREAST, schema=schema_spec)
    assert "laterality" in rec_d.duplicate_keys
    assert rec_d.schema_valid is False


def test_not_reported_and_not_applicable_never_collapse_into_absent(schema_spec: SchemaSpec) -> None:
    """NOT_REPORTED (`unknown`, `not_applicable`) must never match or become ABSENT."""
    raw = (
        '{"margins": {"status": "not_applicable", "value": null, "evidence": null}, '
        '"perineural_invasion": {"status": "absent", "value": null, "evidence": "Perineural invasion: Not identified."}, '
        '"laterality": {"status": "unknown", "value": null, "evidence": null}}'
    )
    rec, _ = parse_extraction_response(raw, report_text=SYNTHETIC_REPORT_BREAST, schema=schema_spec)
    assert rec.fields["margins"].status == ExtractionStatus.NOT_REPORTED
    assert rec.fields["margins"].raw_status == "not_applicable"
    assert rec.fields["perineural_invasion"].status == ExtractionStatus.ABSENT
    assert rec.fields["laterality"].status == ExtractionStatus.NOT_REPORTED

    gold_nr = ExtractedField("margins", status=ExtractionStatus.NOT_REPORTED)
    gold_abs = ExtractedField("margins", status=ExtractionStatus.ABSENT)
    pred_abs = ExtractedField("margins", status=ExtractionStatus.ABSENT)
    pred_nr = ExtractedField("margins", status=ExtractionStatus.NOT_REPORTED)

    assert fields_match_gold("margins", pred_abs, gold_nr) == (False, False)
    assert fields_match_gold("margins", pred_nr, gold_abs) == (False, False)
    assert fields_match_gold("margins", pred_nr, gold_nr) == (True, True)
    assert fields_match_gold("margins", pred_abs, gold_abs) == (True, True)


def test_canonical_histology_grade_and_numeric_tolerance_matching() -> None:
    """WHO IDC/NST synonyms, differentiation words, and 0.15 cm tolerance match cleanly."""
    pred_h = ExtractedField(
        "histology", status=ExtractionStatus.PRESENT, normalized_value="invasive ductal carcinoma"
    )
    gold_h = ExtractedField(
        "histology", status=ExtractionStatus.PRESENT, normalized_value="invasive_carcinoma_no_special_type"
    )
    assert fields_compatible("histology", pred_h, gold_h) is True

    pred_spec = ExtractedField("histology", status=ExtractionStatus.PRESENT, normalized_value="adenocarcinoma")
    gold_spec = ExtractedField("histology", status=ExtractionStatus.PRESENT, normalized_value="tubular_adenocarcinoma")
    assert fields_compatible("histology", pred_spec, gold_spec) is False

    pred_sz = ExtractedField("tumor_size", status=ExtractionStatus.PRESENT, normalized_value=2.5)
    gold_sz = ExtractedField("tumor_size", status=ExtractionStatus.PRESENT, normalized_value=2.4)
    assert fields_compatible("tumor_size", pred_sz, gold_sz, size_tolerance_cm=0.15) is True


def test_evidence_span_offsets_distinguish_exact_vs_normalized() -> None:
    """Exact quotes return exact_substring=True; case/whitespace-altered quotes return normalized_substring=True."""
    offs_exact, is_ex, is_norm = locate_evidence_span(
        SYNTHETIC_REPORT_BREAST, "Tumor size: 24 mm in greatest dimension."
    )
    assert is_ex is True and is_norm is True
    assert offs_exact is not None
    assert SYNTHETIC_REPORT_BREAST[offs_exact[0] : offs_exact[1]] == "Tumor size: 24 mm in greatest dimension."

    offs_ci, is_ex_ci, is_norm_ci = locate_evidence_span(
        SYNTHETIC_REPORT_BREAST, "tumor size:   24 mm in greatest dimension."
    )
    assert is_ex_ci is False and is_norm_ci is True
    assert offs_ci is not None

    offs_bad, is_ex_b, is_norm_b = locate_evidence_span(
        SYNTHETIC_REPORT_BREAST, "Fabricated quote not in report"
    )
    assert offs_bad is None and is_ex_b is False and is_norm_b is False
