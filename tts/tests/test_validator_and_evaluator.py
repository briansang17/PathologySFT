"""Tests for DeterministicValidator, redesigned Evaluator evidence metrics, and stats.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m pytest tts/tests/test_validator_and_evaluator.py -q
"""

from __future__ import annotations

import json

from tts.evaluation.evaluator import Evaluator
from tts.evaluation.stats import benjamini_hochberg, exact_mcnemar_test, paired_patient_bootstrap_diff
from tts.models.fake_llm import ScriptedLLM
from tts.schemas import ExtractionStatus, PathologyExample, VerificationStatus
from tts.strategies.greedy import GreedyStrategy
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.deterministic_validator import DeterministicValidator
from tts.verifiers.matching import parse_extraction_response
from conftest import SYNTHETIC_REPORT_BREAST, make_clean_json_payload


def test_deterministic_validator_accepts_grounded_and_rejects_violations(schema_spec: SchemaSpec) -> None:
    """Validator verifies clean extractions and flags missing quotes, polarity inversions, and node count errors."""
    validator = DeterministicValidator(schema_spec)

    clean_rec, _ = parse_extraction_response(
        make_clean_json_payload(), report_text=SYNTHETIC_REPORT_BREAST, schema=schema_spec
    )
    clean_v = validator.verify(clean_rec, SYNTHETIC_REPORT_BREAST)
    assert clean_v.valid is True
    assert clean_v.overall_score > 0.85

    bad_payload = json.loads(make_clean_json_payload())
    bad_payload["perineural_invasion"] = {
        "status": "present",
        "value": "present",
        "evidence": "Perineural invasion: Not identified.",
    }
    bad_payload["lymph_nodes_positive"] = {
        "status": "present",
        "value": 20,
        "evidence": "2 of 14 axillary lymph nodes positive",
    }
    bad_payload["margins"] = {
        "status": "present",
        "value": "involved",
        "evidence": "Margin involved at anterior ink",
    }
    bad_rec, _ = parse_extraction_response(
        json.dumps(bad_payload), report_text=SYNTHETIC_REPORT_BREAST, schema=schema_spec
    )
    bad_v = validator.verify(bad_rec, SYNTHETIC_REPORT_BREAST)
    assert bad_v.valid is False
    assert bad_v.field_results["perineural_invasion"].verification_status == VerificationStatus.REJECTED
    assert "polarity_mismatch" in bad_v.field_results["perineural_invasion"].reasons
    assert "positive_exceeds_examined" in bad_v.field_results["lymph_nodes_positive"].reasons
    assert "quote_missing" in bad_v.field_results["margins"].reasons


def test_cross_section_conflict_flags_conflicting_status(schema_spec: SchemaSpec) -> None:
    """Gross vs Final Diagnosis discrepancy suggests ExtractionStatus.CONFLICTING."""
    conflict_report = (
        "GROSS DESCRIPTION:\n"
        "Margins appear grossly involved by tumor.\n\n"
        "FINAL DIAGNOSIS:\n"
        "Surgical resection margins are free of tumor (uninvolved).\n"
    )
    cand_json = json.dumps(
        {
            "margins": {
                "status": "present",
                "value": "involved",
                "evidence": "Margins appear grossly involved by tumor.",
            }
        }
    )
    rec, _ = parse_extraction_response(cand_json, report_text=conflict_report, schema=schema_spec)
    vres = DeterministicValidator(schema_spec).verify(rec, conflict_report)
    mf = vres.field_results["margins"]
    assert mf.verification_status == VerificationStatus.REJECTED
    assert "cross_section_conflict" in mf.reasons
    assert mf.suggested_status == ExtractionStatus.CONFLICTING


def test_evaluator_redesigned_evidence_metrics_and_stratifications(
    schema_spec: SchemaSpec,
    synthetic_example: PathologyExample,
) -> None:
    """Evaluator omits gold-span P/R and reports exact_substring_rate, support_rate, and length strata."""
    llm = ScriptedLLM([make_clean_json_payload()])
    strat = GreedyStrategy(llm, schema_spec)
    res = strat.run(synthetic_example.without_gold(), lambda ex: ex.report_text)

    evaluator = Evaluator(schema_spec)
    summary, audit_rows = evaluator.evaluate([res], [synthetic_example])

    hl = summary["overall"]["headline"]
    ev = summary["overall"]["evidence_grounding"]
    assert hl["canonical_field_accuracy"] == 1.0
    assert hl["macro_claim_f1"] == 1.0
    assert ev["gold_evidence_spans_available"] is False
    assert "span_precision" not in ev and "span_recall" not in ev
    assert ev["exact_substring_rate"] == 1.0
    assert ev["unsupported_extraction_rate"] == 0.0
    assert "prompt_le_1024_tokens" in summary["stratified"]["by_sft_1024_token_window"]
    assert len(audit_rows) > 0


def test_paired_stats_mcnemar_and_bh_fdr() -> None:
    """Statistical helpers return valid paired CIs, exact McNemar p-values, and monotone BH q-values."""
    rows_a = [(f"P{i}", 5.0, 10.0) for i in range(20)]
    rows_b = [(f"P{i}", 8.0, 10.0) for i in range(20)]
    boot = paired_patient_bootstrap_diff(rows_a, rows_b, n_boot=500, seed=7)
    assert boot["diff_b_minus_a"] == 0.3
    assert boot["ci95_low"] > 0.0

    mc = exact_mcnemar_test([False] * 10 + [True] * 10, [True] * 10 + [True] * 10)
    assert mc["b_only_correct"] == 10 and mc["a_only_correct"] == 0
    assert mc["p_mcnemar_exact"] < 0.01

    q = benjamini_hochberg({"f1": 0.005, "f2": 0.02, "f3": 0.50})
    assert q["f1"] <= q["f2"] <= q["f3"]
