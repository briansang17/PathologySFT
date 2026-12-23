from flagit_pathology.contracts import (
    CheckSeverity,
    CitationKind,
    EvidenceSpan,
    MissingnessStatus,
    Route,
    VariablePrediction,
)
from flagit_pathology.extraction.classifier_extractor import TraditionalMLExtractor
from flagit_pathology.preprocessing.normalize import preprocess_report
from flagit_pathology.uncertainty.abstention import assess_confidence_and_route
from flagit_pathology.validation.evidence_validator import verify_evidence_span


def test_exact_substring_passes_and_records_offsets():
    text = "Final Diagnosis:\nNo lymphovascular invasion is identified. Tumor measures 2.4 cm."
    report = preprocess_report("e1", text)
    pred = VariablePrediction(
        variable="lymphovascular_invasion",
        value="absent",
        status=MissingnessStatus.EXPLICITLY_NEGATIVE,
        evidence="No lymphovascular invasion is identified",
        confidence=0.9,
        method="test",
    )
    updated, flags = verify_evidence_span(pred, report, run_id="t1")
    assert updated.evidence_span is not None
    assert updated.evidence_span.verified is True
    assert text[updated.evidence_span.start : updated.evidence_span.end] == pred.evidence
    assert flags == []


def test_paraphrased_evidence_marked_unsupported():
    text = "Final Diagnosis:\nNo lymphovascular invasion is identified."
    report = preprocess_report("e2", text)
    pred = VariablePrediction(
        variable="lymphovascular_invasion",
        value="absent",
        status=MissingnessStatus.EXPLICITLY_NEGATIVE,
        evidence="LVI was not seen in the specimen",  # paraphrased!
        confidence=0.95,
        method="llm",
    )
    updated, flags = verify_evidence_span(pred, report, run_id="t2")
    assert updated.status == MissingnessStatus.UNSUPPORTED
    assert updated.evidence_span is None
    assert any(f.check_id == "evidence_not_substring" and f.severity == CheckSeverity.HARD for f in flags)


def test_missing_evidence_for_reported_finding_flagged():
    report = preprocess_report("e3", "Final Diagnosis: Adenocarcinoma.")
    pred = VariablePrediction(
        variable="margin_status",
        value="positive",
        status=MissingnessStatus.REPORTED,
        evidence=None,
        confidence=0.9,
        method="llm",
    )
    updated, flags = verify_evidence_span(pred, report, run_id="t3")
    assert updated.status == MissingnessStatus.UNSUPPORTED
    assert any(f.check_id == "evidence_missing" for f in flags)


def test_multi_citation_bundle_verifies_every_span():
    text = "Station #1: 1/4 lymph nodes positive. Station #2: 2/8 lymph nodes positive."
    report = preprocess_report("e4", text)
    s1 = EvidenceSpan(text="Station #1: 1/4 lymph nodes positive", start=0, end=36, kind=CitationKind.DERIVED_AGGREGATION)
    s2 = EvidenceSpan(text="Station #2: 2/8 lymph nodes positive", start=38, end=74, kind=CitationKind.DERIVED_AGGREGATION)
    pred = VariablePrediction(
        variable="lymph_nodes_positive",
        value=3,
        unit="count",
        status=MissingnessStatus.REPORTED,
        citations=[s1, s2],
        confidence=0.9,
        method="regex",
    )
    updated, flags = verify_evidence_span(pred, report, run_id="t4")
    assert len(updated.citations) == 2
    assert all(c.verified for c in updated.citations)
    assert flags == []

    # One bad span in the bundle downgrades the entire claim to UNSUPPORTED
    bad = EvidenceSpan(text="Station #3: 9/9 fabricated", start=0, end=26, kind=CitationKind.DERIVED_AGGREGATION)
    pred_bad = pred.model_copy(update={"citations": [s1, bad]})
    updated_bad, flags_bad = verify_evidence_span(pred_bad, report, run_id="t4b")
    assert updated_bad.status == MissingnessStatus.UNSUPPORTED
    assert any(f.check_id == "citation_not_substring" and f.severity == CheckSeverity.HARD for f in flags_bad)


def test_attribution_only_citation_blocks_auto_accept():
    text = "Final Diagnosis:\nMargins are free of tumor. No lymphovascular invasion."
    report = preprocess_report("e5", text)
    span = EvidenceSpan(
        text="Margins are free of tumor.",
        start=17,
        end=43,
        kind=CitationKind.ATTRIBUTION,
        rule_id="tfidf_logreg:margin_status",
    )
    pred = VariablePrediction(
        variable="margin_status",
        value="negative",
        status=MissingnessStatus.EXPLICITLY_NEGATIVE,
        evidence=span.text,
        evidence_span=span,
        citations=[span],
        confidence=0.95,
        method="tfidf_logreg",
    )
    updated, flags = verify_evidence_span(pred, report, run_id="t5")
    assert any(f.check_id == "citation_attribution_only" and f.severity == CheckSeverity.REVIEW for f in flags)
    _, route, reasons = assess_confidence_and_route({"margin_status": updated}, flags)
    assert route == Route.HUMAN_REVIEW


def test_tfidf_logreg_emits_verbatim_attribution_sentence():
    from flagit_pathology.categorization.ontology import load_ontology

    texts = [
        "Final Diagnosis: Lymphovascular invasion is present in multiple sections.",
        "Final Diagnosis: Lymphovascular invasion present and extensive.",
        "Final Diagnosis: No lymphovascular invasion identified.",
        "Final Diagnosis: Negative for lymphovascular invasion.",
    ]
    labels = {"lymphovascular_invasion": ["present", "present", "absent", "absent"]}
    clf = TraditionalMLExtractor("tfidf_logreg", target_variables=["lymphovascular_invasion"], seed=42).fit(texts, labels)
    schema = load_ontology("common")
    report = preprocess_report("e6", "Final Diagnosis: Tumor shows carcinoma. Lymphovascular invasion is present.")
    pred = clf.extract(report, schema)["lymphovascular_invasion"]
    assert pred.citations
    assert pred.citations[0].kind == CitationKind.ATTRIBUTION
    assert pred.citations[0].text in report.original_text
