"""Unit tests for Stage 3 deterministic claim checker, unified quality scorer, and audit CSV."""

from __future__ import annotations

import csv

from filtering.claim_checker import check_summary_claims
from filtering.quality_scorer import score_summary_quality, summarize_quality_records, write_audit_csv
from interfaces.contracts import AUDIT_CSV_COLUMNS

SAMPLE_REPORT = (
    "FINAL DIAGNOSIS: Breast, left:\n"
    "Invasive ductal carcinoma, histologic grade 2.\n"
    "Tumor size: 1.8 cm in greatest dimension.\n"
    "Lymphovascular invasion: not identified.\n"
    "Margins: negative for tumor.\n"
    "Lymph nodes: 0 positive out of 4 examined."
)

GOOD_SUMMARY = (
    "Diagnosis/histology: invasive ductal carcinoma.\n"
    "Primary site: breast.\n"
    "Laterality: left.\n"
    "Histologic grade: 2.\n"
    "Tumor size: 1.8 cm.\n"
    "Lymphovascular invasion: explicitly absent.\n"
    "Margins: explicitly uninvolved.\n"
    "Lymph nodes: 0 positive out of 4 examined.\n"
    "Not documented: pathologic_stage, perineural_invasion."
)


def test_claim_checker_passes_consistent_summary_and_flags_errors():
    ok = check_summary_claims(SAMPLE_REPORT, GOOD_SUMMARY)
    assert ok["error_categories"] == []
    assert ok["abstention_count"] == 2
    assert ok["cannot_check"]

    # Unsupported number
    bad_num = GOOD_SUMMARY.replace("1.8 cm", "7.9 cm")
    res_num = check_summary_claims(SAMPLE_REPORT, bad_num)
    assert "unsupported_number" in res_num["error_categories"]
    assert "critical_contradiction" in res_num["error_categories"]

    # Wrong polarity
    bad_pol = GOOD_SUMMARY.replace("Lymphovascular invasion: explicitly absent.", "Lymphovascular invasion: present.")
    res_pol = check_summary_claims(SAMPLE_REPORT, bad_pol)
    assert "wrong_polarity" in res_pol["error_categories"]

    # Wrong laterality
    bad_lat = GOOD_SUMMARY.replace("Laterality: left.", "Laterality: right.")
    res_lat = check_summary_claims(SAMPLE_REPORT, bad_lat)
    assert "critical_contradiction" in res_lat["error_categories"]

    # Unverifiable free-text clinical sentence
    prose = GOOD_SUMMARY + "\nKi-67 proliferation index is elevated at high power."
    res_prose = check_summary_claims(SAMPLE_REPORT, prose)
    assert len(res_prose["unverifiable_claims"]) == 1


def test_quality_scorer_hard_rejects_and_writes_audit_csv(tmp_path):
    rec_good = score_summary_quality(
        report_id="R1",
        patient_id="P1",
        report_text=SAMPLE_REPORT,
        summary=GOOD_SUMMARY,
        target_kind="training_target",
    )
    assert rec_good.decision == "keep"
    assert rec_good.score == 0.0

    # Critical contradiction / unsupported number always hard-rejects regardless of threshold
    rec_bad = score_summary_quality(
        report_id="R2",
        patient_id="P2",
        report_text=SAMPLE_REPORT,
        summary=GOOD_SUMMARY.replace("1.8 cm", "9.5 cm"),
        target_kind="generated_summary",
        min_score=-100.0,
    )
    assert rec_bad.decision == "reject"
    assert rec_bad.reason.startswith("hard_reject:")

    # Abstention earns 0 points (reported separately, never boosts score)
    assert rec_good.abstention_count == 2
    assert rec_good.score == 0.0

    csv_path = tmp_path / "audit.csv"
    write_audit_csv([rec_good, rec_bad], csv_path)
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert list(rows[0].keys()) == AUDIT_CSV_COLUMNS
    agg = summarize_quality_records([rec_good, rec_bad])
    assert agg["retention_rate"] == 0.5
    assert agg["unsupported_number_case_rate"] == 0.5
