"""Offline unit tests for Phase 3 Verifiers (`V2`, `V3`, `CompositeVerifier`) and Strategies (`S2`–`S8`).

Uses `ScriptedLLM` and synthetic pathology reports so every verifier and TTS
strategy executes deterministically in <2s without GPU or network access.

Example:
    PYTHONPATH=tts/src:src:tts/tests .venv/bin/python -m pytest tts/tests/test_phase3_verifiers_and_strategies.py -v
"""

from __future__ import annotations

import json

from conftest import SYNTHETIC_REPORT_BREAST, make_clean_json_payload
from tts.evaluation.evaluator import Evaluator
from tts.models.fake_llm import ScriptedLLM
from tts.schemas import ExtractionStatus, PathologyExample, VerificationStatus
from tts.strategies import (
    AdaptiveBudgetStrategy,
    BestOfNStrategy,
    ChunkedHierarchicalStrategy,
    EvidenceWeightedSCStrategy,
    IterativeRefinementStrategy,
    SchemaRetryAndGateStrategy,
    SelfConsistencyStrategy,
)
from tts.tasks.pathology import SchemaSpec
from tts.verifiers import CompositeVerifier, ConsistencyChecker, EvidenceGrounder, LLMCritic
from tts.verifiers.matching import parse_extraction_response


def test_evidence_grounder_catches_context_negation_unpaired_organ_tnm_and_grade(
    schema_spec: SchemaSpec,
) -> None:
    """V2 catches trailing sentence negation, unpaired-organ laterality, bare pT stage, and grade mismatch."""
    gi_report = (
        "FINAL DIAGNOSIS:\n"
        "Right hemicolectomy: Adenocarcinoma, moderately differentiated.\n"
        "Tumor size: 6 x 3 x 0.7 cm.\n"
        "Surgical resection margins (proximal and distal) are negative for neoplastic involvement.\n"
        "Pathologic staging: pT2 pN0.\n"
    )
    flawed = {
        "laterality": {"status": "present", "value": "right", "evidence": "Right hemicolectomy"},
        "histologic_grade": {"status": "present", "value": "3", "evidence": "Adenocarcinoma, moderately differentiated."},
        "tumor_size": {"status": "present", "value": 0.7, "unit": "cm", "evidence": "Tumor size: 6 x 3 x 0.7 cm."},
        "margins": {"status": "present", "value": "involved", "evidence": "Surgical resection margins (proximal and distal)"},
        "pathologic_stage": {"status": "present", "value": "pT2", "evidence": "Pathologic staging: pT2 pN0."},
    }
    rec, _ = parse_extraction_response(json.dumps(flawed), report_text=gi_report, schema=schema_spec)
    res = EvidenceGrounder(schema_spec).verify(rec, gi_report)

    assert res.valid is False
    assert res.field_results["laterality"].suggested_status == ExtractionStatus.NOT_REPORTED
    assert res.field_results["margins"].suggested_status == ExtractionStatus.ABSENT
    assert res.field_results["pathologic_stage"].suggested_status == ExtractionStatus.NOT_REPORTED
    assert any("minor_dimension" in r for r in res.field_results["tumor_size"].reasons)
    assert any("differentiation_grade_mismatch" in r for r in res.field_results["histologic_grade"].reasons)


def test_consistency_checker_catches_stage_vs_node_and_unpaired_site(schema_spec: SchemaSpec) -> None:
    """ConsistencyChecker flags Stage I + 6 positive nodes and unpaired colon site + laterality."""
    payload = {
        "primary_site": {"status": "present", "value": "colon", "evidence": "colon"},
        "laterality": {"status": "present", "value": "right", "evidence": "right"},
        "lymph_nodes_positive": {"status": "present", "value": 6, "evidence": "6/12"},
        "lymph_nodes_examined": {"status": "present", "value": 12, "evidence": "6/12"},
        "pathologic_stage": {"status": "present", "value": "Stage IA", "evidence": "Stage IA"},
    }
    rec, _ = parse_extraction_response(json.dumps(payload), report_text="colon right 6/12 Stage IA", schema=schema_spec)
    vres = ConsistencyChecker(schema_spec).verify(rec, "colon right 6/12 Stage IA")
    assert vres.valid is False
    assert "laterality_claimed_for_unpaired_primary_site" in vres.record_flags
    assert "stage_i_incompatible_with_4plus_positive_nodes" in vres.record_flags


def test_llm_critic_parses_verdicts_and_tracks_compute(schema_spec: SchemaSpec) -> None:
    """LLMCritic (V3) flags contradicted fields and logs critic Generation compute."""
    critic_reply = json.dumps(
        {
            "laterality": {
                "verdict": "unsupported",
                "suggested_status": "unknown",
                "suggested_value": None,
                "reason": "Liver lobe is not paired organ laterality",
            },
            "histology": {
                "verdict": "supported",
                "suggested_status": "present",
                "suggested_value": "invasive ductal carcinoma",
                "reason": "Exact match in Final Diagnosis",
            },
        }
    )
    llm = ScriptedLLM([critic_reply])
    critic = LLMCritic(llm, schema_spec)
    rec, _ = parse_extraction_response(
        make_clean_json_payload(), report_text=SYNTHETIC_REPORT_BREAST, schema=schema_spec
    )
    vres, c_gens = critic.verify_with_compute(rec, SYNTHETIC_REPORT_BREAST, report_id="r1")
    assert len(c_gens) == 1
    assert vres.field_results["laterality"].verification_status == VerificationStatus.REJECTED
    assert vres.field_results["histology"].verification_status == VerificationStatus.VERIFIED


def test_s2_schema_retry_repairs_and_gates_hallucinations(
    schema_spec: SchemaSpec,
    synthetic_example: PathologyExample,
) -> None:
    """S2 retries on invalid draft and gates any remaining ungrounded claim to NOT_REPORTED."""
    bad_draft = json.loads(make_clean_json_payload())
    bad_draft["pathologic_stage"] = {"status": "present", "value": "pT2", "evidence": "pT2"}
    repaired = json.loads(make_clean_json_payload())
    repaired["histologic_subtype"] = {
        "status": "present",
        "value": "cribriform",
        "evidence": "Nonexistent quote",
    }

    llm = ScriptedLLM([json.dumps(bad_draft), json.dumps(repaired)])
    s2 = SchemaRetryAndGateStrategy(llm, schema_spec, max_retries=1)
    res = s2.run(synthetic_example.without_gold(), lambda ex: ex.report_text)

    assert res.compute.generation_calls == 1
    assert res.compute.refinement_calls == 1
    assert res.compute.total_calls == 2
    assert res.final_prediction.fields["pathologic_stage"].normalized_value == "IIB"
    # Remaining ungrounded histologic_subtype was gated to NOT_REPORTED
    assert res.final_prediction.fields["histologic_subtype"].status == ExtractionStatus.NOT_REPORTED


def test_s3_and_s4_ewsc_outvotes_ungrounded_majority(
    schema_spec: SchemaSpec,
    synthetic_example: PathologyExample,
) -> None:
    """When 2/3 samples hallucinate an ungrounded claim and 1/3 is grounded, S4 beats S3."""
    clean = json.loads(make_clean_json_payload())
    clean["tumor_size"]["value"] = 24
    clean["tumor_size"]["unit"] = "mm"

    halluc1 = json.loads(make_clean_json_payload())
    halluc1["margins"] = {"status": "present", "value": "involved", "evidence": "Fabricated margin positive quote"}
    halluc1["tumor_size"] = {"status": "present", "value": 25, "unit": "mm", "evidence": "Tumor size: 24 mm in greatest dimension."}

    halluc2 = json.loads(make_clean_json_payload())
    halluc2["margins"] = {"status": "present", "value": "involved", "evidence": "Another fabricated margin quote"}
    halluc2["tumor_size"] = {"status": "present", "value": 23, "unit": "mm", "evidence": "Tumor size: 24 mm in greatest dimension."}

    # Unweighted S3 picks hallucinated PRESENT margins (2 vs 1)
    s3 = SelfConsistencyStrategy(
        ScriptedLLM([json.dumps(clean), json.dumps(halluc1), json.dumps(halluc2)]),
        schema_spec,
        num_samples=3,
    )
    r3 = s3.run(synthetic_example.without_gold(), lambda ex: ex.report_text)
    assert r3.final_prediction.fields["margins"].status == ExtractionStatus.PRESENT

    # Verifier-weighted S4 down-weights the 2 REJECTED hallucinations (~0.05 each) so VERIFIED ABSENT (~1.05) wins!
    s4 = EvidenceWeightedSCStrategy(
        ScriptedLLM([json.dumps(clean), json.dumps(halluc1), json.dumps(halluc2)]),
        schema_spec,
        num_samples=3,
    )
    r4 = s4.run(synthetic_example.without_gold(), lambda ex: ex.report_text)
    assert r4.final_prediction.fields["margins"].status == ExtractionStatus.ABSENT
    assert r4.compute.total_calls == 3


def test_s5_best_of_n_and_s6_iterative_refinement(
    schema_spec: SchemaSpec,
    synthetic_example: PathologyExample,
) -> None:
    """S5 selects highest-scoring whole candidate; S6 accounts draft + critic + revision calls."""
    broken = "{invalid json"
    clean_str = make_clean_json_payload()

    s5 = BestOfNStrategy(ScriptedLLM([broken, clean_str]), schema_spec, num_samples=2)
    r5 = s5.run(synthetic_example.without_gold(), lambda ex: ex.report_text)
    assert r5.verifier_decisions["selected_candidate_index"] == 1
    assert r5.final_prediction.fields["tumor_size"].normalized_value == 2.4

    critic_json = json.dumps(
        {
            "margins": {
                "verdict": "contradicted",
                "suggested_status": "absent",
                "suggested_value": None,
                "reason": "Report says margins free of tumor",
            }
        }
    )
    bad_draft = json.loads(clean_str)
    bad_draft["margins"] = {"status": "present", "value": "involved", "evidence": "Fake quote"}
    critic_clean = json.dumps(
        {k: {"verdict": "supported", "suggested_status": v["status"], "reason": "ok"} for k, v in json.loads(clean_str).items() if v["status"] != "unknown"}
    )
    s6 = IterativeRefinementStrategy(
        ScriptedLLM([json.dumps(bad_draft), critic_json, clean_str, critic_clean]),
        schema_spec,
        max_rounds=1,
        use_llm_critic=True,
    )
    r6 = s6.run(synthetic_example.without_gold(), lambda ex: ex.report_text)
    assert r6.compute.generation_calls == 1
    assert r6.compute.refinement_calls == 1
    assert r6.compute.verifier_calls >= 1
    assert r6.final_prediction.fields["margins"].status == ExtractionStatus.ABSENT


def test_s7_chunked_hierarchical_authority_override_and_conflicting_synthesis(
    schema_spec: SchemaSpec,
    synthetic_example: PathologyExample,
) -> None:
    """S7 overrides Gross with Addendum and emits CONFLICTING when equal-authority chunks disagree."""
    multi_sec_report = (
        "CLINICAL HISTORY:\nRule out carcinoma.\n\n"
        "GROSS DESCRIPTION:\n"
        + (" Tissue section description." * 120)
        + "\nMargins appear close/involved grossly.\n\n"
        "FINAL DIAGNOSIS:\n"
        "Part A: Invasive ductal carcinoma, Grade 1.\n\n"
        "SYNOPTIC REPORT:\n"
        "Histologic grade: Grade 3 (poorly differentiated).\n"
        "Surgical margins are free of tumor.\n"
    )
    ex = PathologyExample(
        **{
            **synthetic_example.__dict__,
            "report_text": multi_sec_report,
            "char_length": len(multi_sec_report),
        }
    )
    # Chunks sorted by authority descending: FINAL DIAGNOSIS + SYNOPTIC (auth=3) vs GROSS (auth=1)
    # Give 2 auth=3 chunks by making chunk max_chunk_chars small
    c1 = {"histologic_grade": {"status": "present", "value": "1", "evidence": "Invasive ductal carcinoma, Grade 1."}}
    c2 = {
        "histologic_grade": {"status": "present", "value": "3", "evidence": "Histologic grade: Grade 3"},
        "margins": {"status": "absent", "value": None, "evidence": "Surgical margins are free of tumor."},
    }
    c3 = {"margins": {"status": "present", "value": "involved", "evidence": "Margins appear close/involved grossly."}}

    s7 = ChunkedHierarchicalStrategy(
        ScriptedLLM([json.dumps(c1), json.dumps(c2), json.dumps(c3)]),
        schema_spec,
        chunk_trigger_chars=100,
        max_chunk_chars=220,
        max_chunks=3,
        apply_verifier_gate=False,
    )
    r7 = s7.run(ex.without_gold(), lambda e: e.report_text)
    # Equal-authority (auth=3) Grade 1 vs Grade 3 -> CONFLICTING!
    assert r7.final_prediction.fields["histologic_grade"].status == ExtractionStatus.CONFLICTING
    # Higher-authority Synoptic (auth=3, ABSENT) overrides Gross (auth=1, PRESENT)!
    assert r7.final_prediction.fields["margins"].status == ExtractionStatus.ABSENT


def test_s8_adaptive_budget_stops_early_on_clean_and_escalates_on_uncertain(
    schema_spec: SchemaSpec,
    synthetic_example: PathologyExample,
) -> None:
    """S8 uses 1 call on verified clean report and 1+K calls when greedy fails verification."""
    clean_str = make_clean_json_payload()
    s8_clean = AdaptiveBudgetStrategy(
        ScriptedLLM([clean_str]),
        schema_spec,
        min_accept_score=0.80,
        escalation_samples=3,
    )
    r_fast = s8_clean.run(synthetic_example.without_gold(), lambda ex: ex.report_text)
    assert r_fast.verifier_decisions["escalated"] is False
    assert r_fast.compute.total_calls == 1

    s8_esc = AdaptiveBudgetStrategy(
        ScriptedLLM(["{broken", clean_str, clean_str, clean_str]),
        schema_spec,
        min_accept_score=0.80,
        escalation_samples=3,
    )
    r_esc = s8_esc.run(synthetic_example.without_gold(), lambda ex: ex.report_text)
    assert r_esc.verifier_decisions["escalated"] is True
    assert r_esc.compute.total_calls == 4

    summary, _ = Evaluator(schema_spec).evaluate([r_esc], [synthetic_example])
    assert summary["overall"]["headline"]["canonical_field_accuracy"] == 1.0
