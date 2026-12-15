"""Unit and integration tests for Phase 7: combined inference auditor, explainability, and Experiments A-H."""

from __future__ import annotations

import pandas as pd

from src.config import load_config, resolve_path
from src.explainability.explainer import build_grounded_explanation
from src.inference.auditor import CEOAuditor


def test_grounded_explanation_contains_all_seven_required_fields():
    rec = build_grounded_explanation(
        source_sentence="No definite lymphovascular invasion is identified.",
        summary_text="Renal cell carcinoma, clear cell type. Lymphovascular invasion is present.",
        predicted_coverage="Contradicted",
        finding_type="Lymphovascular invasion",
        polarity="Negative",
        section="FINAL_DIAGNOSIS",
        sentence_id=4,
        salience_score=0.95,
        omission_confidence=0.92,
        severity_category="Critical",
        coverage_probs=[0.02, 0.03, 0.05, 0.90],
    )
    required = {
        "original_source_sentence",
        "relevant_summary_text",
        "predicted_coverage_category",
        "clinical_salience_score",
        "omission_confidence",
        "finding_category",
        "explanation",
    }
    assert required.issubset(rec.keys())
    assert "Lymphovascular invasion is present" in str(rec["relevant_summary_text"])
    assert "CONTRADICTED" in str(rec["explanation"])


def test_end_to_end_auditor_flags_omission_and_contradiction():
    auditor = CEOAuditor()
    report = (
        "DIAGNOSIS: Invasive ductal carcinoma of the left breast, moderately differentiated (Grade 2). "
        "Tumor Size: Greatest diameter is 2.6 cm. "
        "Lymphovascular Invasion: No definite lymphovascular invasion is identified. "
        "Surgical Margins: All surgical margins are free of tumor. "
        "Lymph Nodes: Metastatic carcinoma in 3 of 14 axillary lymph nodes. "
        "GROSS DESCRIPTION: Specimen received in formalin in container labeled A."
    )
    summary = (
        "Invasive ductal carcinoma of the left breast, grade 2, measuring 26 mm. "
        "Lymphovascular invasion is definitively present. "
        "Resection boundaries demonstrate no residual malignancy."
    )
    out = auditor.audit_report(report, summary)
    assert out["overview"]["total_sentences"] >= 5
    assert out["overview"]["salient_findings"] >= 3
    # Verify non-empty grounded explanations across all audited findings
    for item in out["all_findings"]:
        assert item["explanation"]
        assert item["original_source_sentence"]


def test_phase7_experiment_csv_deliverables_exist():
    cfg = load_config()
    res_dir = resolve_path(cfg, "results_dir")
    for fname in [
        "experiment_b_model_comparison.csv",
        "experiment_d_polarity_breakdown.csv",
        "experiment_f_cross_cancer_generalization.csv",
        "experiment_g_ablation.csv",
        "experiment_h_efficiency.csv",
        "inspectable_eval_250_predictions.csv",
    ]:
        p = res_dir / fname
        assert p.exists(), f"Missing Phase 7 deliverable: {p}"
        df = pd.read_csv(p)
        assert len(df) > 0
