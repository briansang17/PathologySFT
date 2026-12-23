from pathlib import Path

from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.contracts import CheckSeverity, MissingnessStatus, ReviewOutcome, Route, VariablePrediction
from flagit_pathology.pipelines.run_pipeline import run_report_pipeline
from flagit_pathology.preprocessing.normalize import preprocess_report
from flagit_pathology.review.review_queue import ReviewQueueStore
from flagit_pathology.validation.clinical_validator import validate_clinical_rules
from flagit_pathology.validation.schema_validator import validate_against_schema


def test_positive_ln_exceeding_examined_flagged():
    report = preprocess_report("v1", "Final Diagnosis: 5 positive lymph nodes, 3 examined.")
    preds = {
        "lymph_nodes_positive": VariablePrediction(
            variable="lymph_nodes_positive",
            value=5,
            unit="count",
            status=MissingnessStatus.REPORTED,
            evidence="5 positive lymph nodes",
        ),
        "lymph_nodes_examined": VariablePrediction(
            variable="lymph_nodes_examined",
            value=3,
            unit="count",
            status=MissingnessStatus.REPORTED,
            evidence="3 examined",
        ),
        "lymph_node_status": VariablePrediction(
            variable="lymph_node_status",
            value="positive",
            status=MissingnessStatus.REPORTED,
            evidence="5 positive lymph nodes",
        ),
    }
    flags = validate_clinical_rules(preds, report, run_id="rv1")
    assert any(f.check_id == "ln_positive_exceeds_examined" and f.severity == CheckSeverity.HARD for f in flags)


def test_contradictory_margin_across_sections_triggers_review():
    text = (
        "Final Diagnosis:\nSurgical margins: free of tumor.\n"
        "Comment:\nAdditional deeper levels show tumor present at the deep margin."
    )
    _, rec = run_report_pipeline("v2", text)
    assert rec.predictions["margin_status"].status == MissingnessStatus.CONFLICTING_EVIDENCE
    assert rec.route in (Route.HUMAN_REVIEW, Route.ABSTAIN)


def test_numeric_missing_unit_rejected_by_schema_validator():
    schema = load_ontology("common")
    preds = {
        name: VariablePrediction(variable=name, status=MissingnessStatus.NOT_REPORTED)
        for name in schema.variables
    }
    preds["tumor_size"] = VariablePrediction(
        variable="tumor_size",
        value=2.4,
        unit=None,
        status=MissingnessStatus.REPORTED,
        evidence="2.4",
    )
    flags = validate_against_schema(preds, schema, run_id="rv3")
    assert any(f.check_id == "unit_required" and f.severity == CheckSeverity.HARD for f in flags)


def test_review_queue_separates_predictions_and_verified_sft_export(tmp_path: Path):
    store = ReviewQueueStore(tmp_path / "review")
    text = (
        "Final Diagnosis:\nSurgical margins: free of tumor.\n"
        "Comment:\nDeep margin is positive for tumor."
    )
    _, rec = run_report_pipeline("v4", text, review_store=store)
    pending = store.pending_items()
    assert len(pending) >= 1
    assert not store.outcomes_path.exists()

    item = pending[0]
    store.record_outcome(
        ReviewOutcome(
            outcome_id="out1",
            review_id=item.review_id,
            run_id=rec.run_id,
            report_id=rec.report_id,
            variable=item.variable,
            reviewer_id="pathologist_1",
            corrected_value="positive",
            corrected_status=MissingnessStatus.REPORTED,
            corrected_evidence="Deep margin is positive for tumor",
            verified_for_training=True,
        )
    )
    export_file = tmp_path / "verified_sft.jsonl"
    n = store.export_verified_for_sft(export_file)
    assert n == 1
    assert export_file.exists()
