"""Unit tests for harness2_pathology (no GPU / network required)."""

from __future__ import annotations

import json
from pathlib import Path

from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.preprocessing.normalize import preprocess_report
from harness2_pathology.harness_ops import (
    apply_harness_patch,
    diff_harnesses,
    load_harness,
    parse_json_object,
    render_report_context,
)
from harness2_pathology.improver import load_library, run_propose_probe_compose
from harness2_pathology.slm_backend import MockSLMBackend


def _sample_report():
    return preprocess_report(
        report_id="rep-001",
        text=(
            "Clinical History: Mass.\n"
            "Final Diagnosis:\n"
            "Invasive carcinoma measures 2.4 cm in greatest dimension. "
            "No lymphovascular invasion is identified. Deep margin is positive."
        ),
        detect_sections=True,
    )


def test_harness_hash_and_patch_diff():
    seed = load_harness()
    cand, err = apply_harness_patch(
        seed,
        {"json_repair_retry": True, "max_report_chars": 4096},
        name="cand_1",
    )
    assert err is None
    assert cand is not None
    assert cand.harness_id != seed.harness_id
    assert cand.parent_id == seed.harness_id
    diff = diff_harnesses(seed, cand)
    assert "json_repair_retry" in diff
    assert "max_report_chars" in diff


def test_noop_and_invalid_patch_rejected():
    seed = load_harness()
    cand, err = apply_harness_patch(seed, {"json_repair_retry": seed.json_repair_retry}, name="noop")
    assert cand is None
    assert err == "noop_patch"

    cand2, err2 = apply_harness_patch(seed, {"unknown_field": 123}, name="bad")
    assert cand2 is None
    assert err2 == "no_valid_editable_fields"


def test_parse_json_object_handles_fences():
    raw = 'Here is the result:\n```json\n{"tumor_size": {"value": 2.4}}\n```'
    parsed, err = parse_json_object(raw)
    assert err is None
    assert parsed == {"tumor_size": {"value": 2.4}}


def test_section_prioritization_respects_budget():
    seed = load_harness()
    rep = _sample_report()
    rendered = render_report_context(rep, seed.model_copy(update={"max_report_chars": 400}))
    assert "2.4 cm" in rendered
    assert len(rendered) <= 420


def test_propose_probe_compose_accepts_repair_improvement(tmp_path: Path):
    schema = load_ontology("common")
    seed = load_harness()
    reports = [_sample_report()]

    good_json = json.dumps(
        {
            "tumor_size": {
                "value": 2.4,
                "unit": "cm",
                "status": "reported",
                "evidence": "Invasive carcinoma measures 2.4 cm",
            },
            "margin_status": {
                "value": "positive",
                "unit": None,
                "status": "reported",
                "evidence": "Deep margin is positive",
            },
            "lymphovascular_invasion": {
                "value": "absent",
                "unit": None,
                "status": "explicitly_negative",
                "evidence": "No lymphovascular invasion is identified",
            },
            "tumor_grade": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
            "perineural_invasion": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
            "lymph_node_status": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
            "lymph_nodes_examined": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
            "lymph_nodes_positive": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
            "t_stage": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
            "n_stage": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
            "m_stage": {"value": None, "unit": None, "status": "not_reported", "evidence": None},
        }
    )

    def executor_fn(prompt: str, max_tokens: int, temp: float) -> str:
        if "BROKEN OUTPUT:" in prompt:
            return good_json
        return "not valid json {{"

    def editor_fn(prompt: str, max_tokens: int, temp: float) -> str:
        return json.dumps(
            {
                "rationale": "Enable json_repair_retry to recover malformed SLM outputs.",
                "patch": {"json_repair_retry": True},
            }
        )

    summary = run_propose_probe_compose(
        seed,
        reports,
        schema,
        MockSLMBackend("mock-exec", executor_fn),
        MockSLMBackend("mock-editor", editor_fn),
        output_dir=tmp_path / "run",
        k_steps=1,
        n_candidates=1,
    )
    assert summary["improved"] is True
    assert summary["seed_metrics"]["json_parse_rate"] == 0.0
    assert summary["best_metrics"]["json_parse_rate"] == 1.0
    assert summary["best_metrics"]["evidence_exact_precision"] == 1.0
    assert summary["composite_delta"] > 0.0

    lib = load_library(tmp_path / "run" / "library.jsonl")
    assert len(lib) == 1
    assert lib[0].accepted is True
    assert (tmp_path / "run" / "best_harness.yaml").exists()


def test_propose_probe_compose_records_invalid_editor_json(tmp_path: Path):
    schema = load_ontology("common")
    seed = load_harness()
    reports = [_sample_report()]

    summary = run_propose_probe_compose(
        seed,
        reports,
        schema,
        MockSLMBackend("mock-exec", lambda p, m, t: "bad"),
        MockSLMBackend("mock-editor", lambda p, m, t: "sorry I cannot output json"),
        output_dir=tmp_path / "run_invalid",
        k_steps=1,
        n_candidates=2,
    )
    assert summary["improved"] is False
    assert summary["proposal_stats"]["invalid_json"] == 2
    assert summary["proposal_stats"]["valid"] == 0
