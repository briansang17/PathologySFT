"""Parser and aggregation tests for the evaluation-only CEOA audit path.

These tests do not load CEOA models or score clinical validity.
"""

from evaluation.ceoa_audit import (
    aggregate_system_metrics,
    extract_report_from_prompt,
    gold_field_alignment,
    load_summary_outputs,
)


def test_extract_report_from_prompt_keeps_source_text():
    prompt = (
        "Write a concise structured summary.\n"
        "List important missing information separately.\n\n"
        "Report:\nFINAL DIAGNOSIS: invasive ductal carcinoma.\nMargins negative."
    )
    assert extract_report_from_prompt(prompt) == "FINAL DIAGNOSIS: invasive ductal carcinoma.\nMargins negative."


def test_extract_report_from_prompt_requires_marker():
    try:
        extract_report_from_prompt("summary only")
    except ValueError as exc:
        assert "Report:" in str(exc)
    else:
        raise AssertionError("Expected a missing Report: marker to fail")


def test_load_summary_outputs_blanks_failed_rows(tmp_path):
    path = tmp_path / "summaries.jsonl"
    path.write_text(
        '{"report_id": "a.txt", "output": "Margins uninvolved.", "error": null}\n'
        '{"report_id": "b.txt", "output": "should ignore", "error": "timeout"}\n',
        encoding="utf-8",
    )
    loaded = load_summary_outputs(path)
    assert loaded["a.txt"] == "Margins uninvolved."
    assert loaded["b.txt"] == ""


def test_gold_field_alignment_uses_matching_finding_type():
    case = {
        "gold": {
            "lymphovascular_invasion": {"status": "absent"},
            "margins": {"status": "absent"},
            "histology": {"status": "present", "value": "invasive ductal carcinoma"},
            "laterality": {"status": "present", "value": "left"},
        }
    }
    findings = [
        {
            "is_salient": True,
            "finding_category": "Lymphovascular invasion",
            "predicted_coverage_category": "Not covered",
        },
        {
            "is_salient": True,
            "finding_category": "Margin status",
            "predicted_coverage_category": "Fully covered",
        },
        {
            "is_salient": False,
            "finding_category": "Diagnosis",
            "predicted_coverage_category": "Fully covered",
        },
    ]
    alignment = gold_field_alignment(case, findings)
    assert alignment["gold_known_fields"] == 3
    assert alignment["ceoa_tagged_fields"] == 2
    assert alignment["fully_covered_fields"] == 1
    assert alignment["fields"]["lymphovascular_invasion"]["fully_covered"] is False
    assert alignment["fields"]["margins"]["fully_covered"] is True
    assert alignment["fields"]["histology"]["ceoa_tagged"] is False


def test_aggregate_system_metrics_reports_omission_and_contradiction_rates():
    audits = [
        {
            "overview": {
                "salient_findings": 4,
                "fully_covered": 1,
                "partially_covered": 1,
                "omissions": 1,
                "contradictions": 1,
                "coverage_rate": 0.25,
            },
            "ranked_omissions": [
                {"severity_category": "Critical"},
                {"severity_category": "Low"},
            ],
            "gold_alignment": {
                "gold_known_fields": 3,
                "ceoa_tagged_fields": 2,
                "fully_covered_fields": 1,
                "contradicted_fields": 1,
            },
        },
        {
            "overview": {
                "salient_findings": 2,
                "fully_covered": 2,
                "partially_covered": 0,
                "omissions": 0,
                "contradictions": 0,
                "coverage_rate": 1.0,
            },
            "ranked_omissions": [],
            "gold_alignment": {
                "gold_known_fields": 2,
                "ceoa_tagged_fields": 1,
                "fully_covered_fields": 1,
                "contradicted_fields": 0,
            },
        },
    ]
    metrics = aggregate_system_metrics("gemma_sft", audits, {"fact_coverage": 0.29})
    assert metrics["n_reports"] == 2
    assert metrics["mean_sentence_coverage_rate"] == 0.625
    assert metrics["micro_coverage_rate"] == 0.5
    assert metrics["omission_or_partial_rate"] == 0.3333
    assert metrics["contradiction_rate"] == 0.1667
    assert metrics["report_omission_rate"] == 0.5
    assert metrics["report_contradiction_rate"] == 0.5
    assert metrics["high_severity_ranked_omissions"] == 1
    assert metrics["gold_aligned"]["tagged_coverage"] == 0.6667
    assert metrics["substring_gold_fact_coverage"]["fact_coverage"] == 0.29
