"""Module E: Deterministic exact-substring evidence verification.

Evidence MUST be an exact substring of the original report text.
Supports multi-citation bundles (`citations: list[EvidenceSpan]`) for derived
aggregations (e.g., summing lymph nodes across multiple stations) and statistical
feature attributions (clearly tagged CitationKind.ATTRIBUTION so correlation is
never silently auto-accepted as clinical proof).
"""

from __future__ import annotations

import re

from flagit_pathology.contracts import (
    CheckResult,
    CheckSeverity,
    CitationKind,
    EvidenceSpan,
    MissingnessStatus,
    PreprocessedReport,
    ValidationFlag,
    VariablePrediction,
    stable_id,
)

_NEGATION_CUE_RE = re.compile(
    r"\b(no|not|negative|absent|free\s+of|uninvolved|none|without|benign|clear|0\s*(?:of|/)|neither)\b",
    re.IGNORECASE,
)


def _find_section(report: PreprocessedReport, start: int) -> str | None:
    for sec in report.sections:
        if sec.start <= start < sec.end:
            return sec.name
    return None


def _verify_single_span(span: EvidenceSpan, report: PreprocessedReport) -> EvidenceSpan:
    """Re-verify a single EvidenceSpan against original_text verbatim."""
    if not span.text or not span.text.strip():
        return span.model_copy(update={"verified": False})
    # Fast path: check recorded offsets first
    if 0 <= span.start < span.end <= len(report.original_text):
        if report.original_text[span.start : span.end] == span.text:
            sec = span.section or _find_section(report, span.start)
            return span.model_copy(update={"section": sec, "verified": True})
    idx = report.original_text.find(span.text)
    if idx == -1:
        return span.model_copy(update={"verified": False})
    sec = span.section or _find_section(report, idx)
    return span.model_copy(
        update={
            "start": idx,
            "end": idx + len(span.text),
            "section": sec,
            "verified": True,
        }
    )


def verify_evidence_span(
    pred: VariablePrediction,
    report: PreprocessedReport,
    run_id: str = "default",
) -> tuple[VariablePrediction, list[ValidationFlag]]:
    """Verify exact substring existence, multi-citations, and negation consistency."""
    flags: list[ValidationFlag] = []

    if pred.status in (MissingnessStatus.NOT_REPORTED, MissingnessStatus.NOT_APPLICABLE):
        if pred.status == MissingnessStatus.NOT_REPORTED and pred.value is not None:
            flags.append(
                ValidationFlag(
                    flag_id=stable_id(run_id, "missing_has_value", pred.variable),
                    check_id="missing_has_value",
                    variable=pred.variable,
                    result=CheckResult.FAIL,
                    severity=CheckSeverity.HARD,
                    message=f"{pred.variable}: not_reported must not carry a value ({pred.value!r})",
                )
            )
        return pred, flags

    evidence = pred.evidence
    if (not evidence or not evidence.strip()) and not pred.citations:
        updated = pred.model_copy(
            update={
                "status": MissingnessStatus.UNSUPPORTED,
                "confidence": min(pred.confidence or 0.0, 0.15),
                "citations": [],
                "notes": [*pred.notes, "missing_evidence_quote"],
            }
        )
        flags.append(
            ValidationFlag(
                flag_id=stable_id(run_id, "evidence_missing", pred.variable),
                check_id="evidence_missing",
                variable=pred.variable,
                result=CheckResult.FAIL,
                severity=CheckSeverity.HARD,
                message=f"{pred.variable}: status={pred.status.value} requires exact supporting evidence",
            )
        )
        return updated, flags

    # Verify primary evidence string if present
    primary_span: EvidenceSpan | None = None
    if evidence and evidence.strip():
        idx = report.original_text.find(evidence)
        if idx == -1:
            updated_citations = [_verify_single_span(c, report) for c in pred.citations]
            updated = pred.model_copy(
                update={
                    "status": MissingnessStatus.UNSUPPORTED,
                    "evidence_span": None,
                    "citations": updated_citations,
                    "confidence": min(pred.confidence or 0.0, 0.15),
                    "notes": [*pred.notes, "evidence_not_exact_substring"],
                }
            )
            flags.append(
                ValidationFlag(
                    flag_id=stable_id(run_id, "evidence_not_substring", pred.variable),
                    check_id="evidence_not_substring",
                    variable=pred.variable,
                    result=CheckResult.FAIL,
                    severity=CheckSeverity.HARD,
                    message=f"{pred.variable}: evidence quote is not an exact substring of the original report",
                    evidence=evidence,
                )
            )
            return updated, flags
        section_name = pred.source_section or _find_section(report, idx)
        kind = pred.evidence_span.kind if pred.evidence_span else CitationKind.EXACT_EXTRACTION
        rule_id = pred.evidence_span.rule_id if pred.evidence_span else None
        primary_span = EvidenceSpan(
            text=evidence,
            start=idx,
            end=idx + len(evidence),
            section=section_name,
            verified=True,
            kind=kind,
            rule_id=rule_id,
        )

    # Verify every span inside citations (or initialize from primary_span)
    raw_citations = list(pred.citations) if pred.citations else ([primary_span] if primary_span else [])
    verified_citations = [_verify_single_span(c, report) for c in raw_citations]
    bad_citations = [c for c in verified_citations if not c.verified]

    if bad_citations:
        flags.append(
            ValidationFlag(
                flag_id=stable_id(run_id, "citation_not_substring", pred.variable),
                check_id="citation_not_substring",
                variable=pred.variable,
                result=CheckResult.FAIL,
                severity=CheckSeverity.HARD,
                message=f"{pred.variable}: {len(bad_citations)} citation span(s) not found verbatim in original report",
                evidence=bad_citations[0].text,
            )
        )
        updated = pred.model_copy(
            update={
                "status": MissingnessStatus.UNSUPPORTED,
                "evidence_span": primary_span,
                "citations": verified_citations,
                "confidence": min(pred.confidence or 0.0, 0.15),
                "notes": [*pred.notes, "unverified_citation_in_bundle"],
            }
        )
        return updated, flags

    if primary_span is None and verified_citations:
        primary_span = verified_citations[0]
        evidence = primary_span.text

    # Attribution-only citations (e.g. TF-IDF n-grams) cannot auto-accept as clinical proof
    has_authoritative = any(
        c.verified and c.kind in (CitationKind.EXACT_EXTRACTION, CitationKind.DERIVED_AGGREGATION)
        for c in verified_citations
    )
    if verified_citations and not has_authoritative:
        flags.append(
            ValidationFlag(
                flag_id=stable_id(run_id, "citation_attribution_only", pred.variable),
                check_id="citation_attribution_only",
                variable=pred.variable,
                result=CheckResult.UNCLEAR,
                severity=CheckSeverity.REVIEW,
                message=f"{pred.variable}: supported only by statistical attribution citation, not direct clinical extraction",
                evidence=evidence,
            )
        )

    section_name = primary_span.section if primary_span else pred.source_section
    updated = pred.model_copy(
        update={
            "evidence": evidence,
            "evidence_span": primary_span,
            "citations": verified_citations,
            "source_section": section_name,
        }
    )

    # Negation consistency check: explicitly_negative must have negative cue in evidence
    if pred.status == MissingnessStatus.EXPLICITLY_NEGATIVE and evidence:
        if not _NEGATION_CUE_RE.search(evidence):
            flags.append(
                ValidationFlag(
                    flag_id=stable_id(run_id, "negation_consistency", pred.variable),
                    check_id="negation_consistency",
                    variable=pred.variable,
                    result=CheckResult.UNCLEAR,
                    severity=CheckSeverity.REVIEW,
                    message=f"{pred.variable}: marked explicitly_negative without explicit negation cue in evidence",
                    evidence=evidence,
                )
            )

    return updated, flags


def verify_all_evidence(
    predictions: dict[str, VariablePrediction],
    report: PreprocessedReport,
    run_id: str = "default",
) -> tuple[dict[str, VariablePrediction], list[ValidationFlag]]:
    verified: dict[str, VariablePrediction] = {}
    all_flags: list[ValidationFlag] = []
    for name, pred in predictions.items():
        new_pred, flags = verify_evidence_span(pred, report, run_id=run_id)
        verified[name] = new_pred
        all_flags.extend(flags)
    return verified, all_flags
