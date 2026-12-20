"""Stage 0 tests: .gitignore, shared interfaces, bootstrap, TCGA-242 split, preferences, and SFT resume."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from data.generate_summary_preferences import preference_records, rejected_summary
from data.schema import FIELD_NAMES, FindingStatus
from evaluation.bootstrap import paired_bootstrap_mean_diff, paired_bootstrap_ratio_diff
from evaluation.tcga242_split import build_tcga242_split, filter_cases_by_split, load_tcga242_split
from interfaces.contracts import (
    AUDIT_CSV_COLUMNS,
    EvidenceRecord,
    ExtractionV2Result,
    FieldExtractionV2,
    MetricReport,
    QualityScoreRecord,
    RetrievedChunk,
    VerifiedFieldResult,
)
from interfaces.manifest import create_run_manifest, write_run_manifest
from training.mac_mlx_ablation_suite import resolve_sft_resume_state
from utils.config import ROOT


def test_gitignore_allows_ceoa_src_models():
    result = subprocess.run(
        ["git", "check-ignore", "clinical-evidence-omission-auditor/src/models/salience_model.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert (ROOT / "clinical-evidence-omission-auditor/src/models/salience_model.py").exists()


def test_interface_contracts_and_no_model_confidence():
    assert "confidence" not in VerifiedFieldResult.model_fields

    ev = EvidenceRecord(
        quote="Tumor size: 2.3 cm",
        char_start=10,
        char_end=27,
        source_section="final_diagnosis",
        rule_id="tumor_size.explicit",
    )
    fields = {}
    for name in FIELD_NAMES:
        if name == "tumor_size":
            fields[name] = FieldExtractionV2(
                field=name,
                status=FindingStatus.present,
                original_value="2.3 cm",
                normalized_value=2.3,
                unit="cm",
                normalized_unit="cm",
                qualifier={"measurement_type": "invasive_tumor"},
                evidence=[ev],
            )
        else:
            fields[name] = FieldExtractionV2(field=name, status=FindingStatus.unknown)

    result = ExtractionV2Result(
        report_id="R1",
        fields=fields,
        missing_fields=[name for name in FIELD_NAMES if name != "tumor_size"],
        rules_fired=["tumor_size.explicit"],
    )
    assert result.fields["tumor_size"].normalized_value == 2.3

    with pytest.raises(ValueError):
        FieldExtractionV2(field="histologic_grade", status=FindingStatus.present, original_value="2")

    chunk = RetrievedChunk(chunk_id="c0", source_section="body", text="Tumor size: 2.3 cm", char_start=0, char_end=18)
    verified = VerifiedFieldResult(
        field="tumor_size",
        status=FindingStatus.present,
        value=2.3,
        unit="cm",
        evidence="Tumor size: 2.3 cm",
        source_section="final_diagnosis",
        retrieved_chunk_ids=[chunk.chunk_id],
        verifier_status="verified",
    )
    assert verified.verifier_status == "verified"

    row = QualityScoreRecord(
        report_id="R1",
        patient_id="P1",
        target_kind="generated_summary",
        summary="Tumor size: 2.3 cm.",
        score=0.0,
        decision="keep",
        reason="ok",
    ).to_csv_row()
    assert list(row.keys()) == AUDIT_CSV_COLUMNS

    metric_rep = MetricReport(
        dataset="tcga242",
        split="dev",
        label_kind="expert_human",
        n_reports=10,
        n_patients=10,
        metrics={"fact_coverage": 0.5},
    )
    assert metric_rep.label_kind == "expert_human"


def test_run_manifest_uses_repo_relative_paths(tmp_path):
    manifest = create_run_manifest(
        run_id="unit_manifest",
        stage="stage0",
        data_version="v2",
        split="dev",
        output_dir=ROOT / "results/v2/stage0",
        config_path=ROOT / "configs/eval.yaml",
        adapter_path=ROOT / "adapters/e1_gemma3_ceoa",
        seed=42,
    )
    assert manifest.output_dir == "results/v2/stage0"
    assert manifest.config_path == "configs/eval.yaml"
    assert manifest.adapter_path == "adapters/e1_gemma3_ceoa"
    out = tmp_path / "run_manifest.json"
    write_run_manifest(manifest, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["run_id"] == "unit_manifest"


def test_paired_bootstrap_deterministic_and_low_n_warning():
    rows = [(f"P{i}", 1.0 if i % 2 == 0 else 0.0, 1.0, 1.0, 1.0) for i in range(10)]
    res1 = paired_bootstrap_ratio_diff(
        rows, metric_name="cov", system_a="a", system_b="b", n_resamples=500, seed=42
    )
    res2 = paired_bootstrap_ratio_diff(
        rows, metric_name="cov", system_a="a", system_b="b", n_resamples=500, seed=42
    )
    assert res1 == res2
    assert res1.delta == pytest.approx(0.5)
    assert res1.ci_low > 0.0
    assert res1.low_n_warning is True

    mean_res = paired_bootstrap_mean_diff(
        [(f"P{i}", 0.0, 1.0) for i in range(25)],
        metric_name="acc",
        system_a="a",
        system_b="b",
        n_resamples=300,
        seed=42,
    )
    assert mean_res.low_n_warning is False
    assert mean_res.delta == pytest.approx(1.0)


def test_tcga242_split_is_patient_disjoint_and_deterministic():
    split_v1 = load_tcga242_split("data/splits/tcga242_split_v1.json")
    rebuilt = build_tcga242_split(
        benchmark_zip=ROOT / "data/raw/tcga242.zip",
        splits_path=ROOT / "data/processed/splits.jsonl",
        ceoa_synthetic_dir=ROOT / "clinical-evidence-omission-auditor/data/synthetic",
        seed=42,
    )
    assert split_v1["dev_patient_ids"] == rebuilt["dev_patient_ids"]
    assert split_v1["final_patient_ids"] == rebuilt["final_patient_ids"]
    assert set(split_v1["dev_patient_ids"]).isdisjoint(set(split_v1["final_patient_ids"]))
    assert set(split_v1["dev_report_ids"]).isdisjoint(set(split_v1["final_report_ids"]))
    assert split_v1["counts"]["total_scored_reports"] == 239
    assert split_v1["counts"]["total_unique_patients"] == 235

    # Multi-report patients stay in one half
    for pid in ("TCGA-IG-A625", "TCGA-IG-A6QS", "TCGA-L5-A8NR", "TCGA-DD-A4NE"):
        in_dev = pid in split_v1["dev_patient_ids"]
        in_final = pid in split_v1["final_patient_ids"]
        assert in_dev ^ in_final

    # Filter helper works cleanly
    fake_cases = [{"report_id": rid} for rid in split_v1["dev_report_ids"][:2] + split_v1["final_report_ids"][:2]]
    assert len(filter_cases_by_split(fake_cases, split_v1, "dev")) == 2
    assert len(filter_cases_by_split(fake_cases, split_v1, "final")) == 2


def test_rejected_summary_preserves_existing_missing_and_varies_field():
    chosen = (
        "Diagnosis/histology: invasive ductal carcinoma.\n"
        "Laterality: right.\n"
        "Histologic grade: 2.\n"
        "Tumor size: 2.3 cm.\n"
        "Lymphovascular invasion: explicitly absent.\n"
        "Margins: explicitly uninvolved.\n"
        "Not documented: pathologic_stage, perineural_invasion."
    )
    out = rejected_summary(chosen, "margins")
    assert out is not None
    assert "Margins:" not in out
    missing_tail = out.split("Not documented:", 1)[1]
    assert "pathologic_stage" in missing_tail
    assert "perineural_invasion" in missing_tail
    assert "margins" in missing_tail

    # Verify field selection varies across report_ids
    report_template = (
        "FINAL DIAGNOSIS: Breast, right: Invasive ductal carcinoma, histologic grade 2. "
        "Tumor size: 2.3 cm. Negative for lymphovascular invasion. Margins negative. "
        "0 of 4 lymph nodes positive."
    )
    chosen_fields = set()
    for idx in range(20):
        recs, reject = preference_records(
            {
                "report_id": f"TCGA-XX-{idx:04d}",
                "patient_id": f"TCGA-XX-{idx:04d}",
                "text_sha256": f"h{idx}",
                "text_normalized": report_template,
            },
            seed=42,
        )
        assert reject is None
        for r in recs:
            if r["perturbation"].startswith("false_not_documented:"):
                chosen_fields.add(r["perturbation"].split(":", 1)[1])
    assert len(chosen_fields) > 1


def test_resolve_sft_resume_state_recovers_before_first_new_checkpoint(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "0000100_adapters.safetensors").write_text("ckpt100", encoding="utf-8")

    # First resume at step 100 out of 400
    r1 = resolve_sft_resume_state(adapter_dir, target_iters=400)
    assert r1["status"] == "resume"
    assert r1["cumulative"] == 100
    assert r1["remaining_iters"] == 300
    assert (adapter_dir / "resume_init.safetensors").exists()
    assert not (adapter_dir / "0000100_adapters.safetensors").exists()

    # Interrupted BEFORE saving 0000050_adapters.safetensors: must resume from 100, NOT 0!
    r2 = resolve_sft_resume_state(adapter_dir, target_iters=400)
    assert r2["status"] == "resume"
    assert r2["cumulative"] == 100
    assert r2["remaining_iters"] == 300
    assert Path(r2["resume_file"]).name == "resume_init.safetensors"

    # After saving 300 more steps -> complete
    (adapter_dir / "0000300_adapters.safetensors").write_text("ckpt300", encoding="utf-8")
    r3 = resolve_sft_resume_state(adapter_dir, target_iters=400)
    assert r3["status"] == "complete"
    assert r3["cumulative"] == 400
    assert (adapter_dir / "TRAINING_COMPLETE").exists()
    assert (adapter_dir / "adapters.safetensors").read_text(encoding="utf-8") == "ckpt300"
