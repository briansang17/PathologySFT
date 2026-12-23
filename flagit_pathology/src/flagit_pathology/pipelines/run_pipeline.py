"""End-to-end modular text-to-structured-data extraction pipeline.

RAW REPORT -> PREPROCESSING -> SECTION DETECTION -> EXTRACTION
-> EVIDENCE VALIDATION -> SCHEMA VALIDATION -> CLINICAL VALIDATION
-> CONFIDENCE / ABSTENTION -> FINAL STRUCTURED RECORD (+ optional REVIEW QUEUE)
"""

from __future__ import annotations

import time
from typing import Optional

from flagit_pathology.categorization.ontology import OntologySchema, load_ontology
from flagit_pathology.contracts import ExtractionRecord, PreprocessedReport, stable_id
from flagit_pathology.extraction.base import BaseExtractor
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.preprocessing.normalize import preprocess_report
from flagit_pathology.review.review_queue import ReviewQueueStore, enqueue_record_issues
from flagit_pathology.uncertainty.abstention import assess_confidence_and_route
from flagit_pathology.validation.clinical_validator import CLINICAL_RULE_VERSION, validate_clinical_rules
from flagit_pathology.validation.evidence_validator import verify_all_evidence
from flagit_pathology.validation.schema_validator import validate_against_schema


def run_report_pipeline(
    report_id: str,
    text: str,
    *,
    schema: OntologySchema | str = "common",
    extractor: Optional[BaseExtractor] = None,
    patient_id: Optional[str] = None,
    cancer_type: Optional[str] = None,
    institution: Optional[str] = None,
    abstention_threshold: float = 0.65,
    review_store: Optional[ReviewQueueStore] = None,
    prompt_version: str = "none",
) -> tuple[PreprocessedReport, ExtractionRecord]:
    """Execute the full Flag-It-adapted pathology extraction pipeline on one report."""
    t0 = time.perf_counter()
    resolved_schema = load_ontology(schema) if isinstance(schema, str) else schema
    active_extractor = extractor or RegexExtractor()

    report = preprocess_report(
        report_id=report_id,
        text=text,
        patient_id=patient_id,
        cancer_type=cancer_type,
        institution=institution,
        detect_sections=True,
    )

    run_id = stable_id(
        report_id,
        resolved_schema.schema_id,
        resolved_schema.schema_hash,
        active_extractor.model_name,
        active_extractor.model_version,
    )

    raw_preds = active_extractor.extract(report, resolved_schema)
    verified_preds, ev_flags = verify_all_evidence(raw_preds, report, run_id=run_id)
    schema_flags = validate_against_schema(verified_preds, resolved_schema, run_id=run_id)
    clinical_flags = validate_clinical_rules(verified_preds, report, run_id=run_id)
    all_flags = ev_flags + schema_flags + clinical_flags

    overall_conf, route, review_reasons = assess_confidence_and_route(
        verified_preds,
        all_flags,
        abstention_threshold=abstention_threshold,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    record = ExtractionRecord(
        run_id=run_id,
        report_id=report_id,
        patient_id=patient_id,
        cancer_type=cancer_type,
        schema_id=resolved_schema.schema_id,
        schema_version=f"{resolved_schema.version}+{resolved_schema.schema_hash}",
        model_name=active_extractor.model_name,
        prompt_version=prompt_version,
        rule_version=CLINICAL_RULE_VERSION,
        predictions=verified_preds,
        flags=all_flags,
        route=route,
        overall_confidence=overall_conf,
        review_reasons=review_reasons,
        latency_ms=latency_ms,
    )

    if review_store is not None:
        items = enqueue_record_issues(record, low_conf_threshold=abstention_threshold)
        if items:
            review_store.add_items(items)

    return report, record
