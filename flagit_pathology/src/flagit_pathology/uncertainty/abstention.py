"""Multi-signal confidence assessment and abstention routing (Module I).

Never treats LLM self-reported confidence as calibrated probability.
Combines:
- Evidence validity (exact substring check)
- Validation flags (HARD / REVIEW severities)
- Cross-section conflicts / model disagreement
- Classifier probability when available
"""

from __future__ import annotations

from flagit_pathology.contracts import (
    CheckSeverity,
    CitationKind,
    MissingnessStatus,
    ReviewReason,
    Route,
    ValidationFlag,
    VariablePrediction,
)


def _has_verified_authoritative_citation(pred: VariablePrediction) -> bool:
    if pred.citations:
        return any(
            c.verified and c.kind in (CitationKind.EXACT_EXTRACTION, CitationKind.DERIVED_AGGREGATION)
            for c in pred.citations
        )
    return bool(pred.evidence_span and pred.evidence_span.verified and pred.evidence_span.kind in (CitationKind.EXACT_EXTRACTION, CitationKind.DERIVED_AGGREGATION))


def assess_confidence_and_route(
    predictions: dict[str, VariablePrediction],
    flags: list[ValidationFlag],
    *,
    abstention_threshold: float = 0.65,
    require_verified_citation: bool = True,
) -> tuple[float, Route, list[ReviewReason]]:
    """Compute aggregate report confidence, routing decision, and review reasons."""
    reasons: set[ReviewReason] = set()
    hard_flags = [f for f in flags if f.severity == CheckSeverity.HARD]
    review_flags = [f for f in flags if f.severity == CheckSeverity.REVIEW]
    missing_citation_gate = False

    for pred in predictions.values():
        if pred.status == MissingnessStatus.UNSUPPORTED:
            reasons.add(ReviewReason.UNSUPPORTED)
        elif pred.status == MissingnessStatus.CONFLICTING_EVIDENCE:
            reasons.add(ReviewReason.CONFLICTING_EVIDENCE)
        elif pred.status == MissingnessStatus.INDETERMINATE:
            reasons.add(ReviewReason.AMBIGUOUS_CATEGORY)
        if pred.alternative_values:
            reasons.add(ReviewReason.CONFLICTING_EVIDENCE)
        if (
            require_verified_citation
            and pred.status not in (MissingnessStatus.NOT_REPORTED, MissingnessStatus.NOT_APPLICABLE)
            and not _has_verified_authoritative_citation(pred)
        ):
            reasons.add(ReviewReason.UNSUPPORTED)
            missing_citation_gate = True

    for f in hard_flags:
        if "evidence" in f.check_id:
            reasons.add(ReviewReason.UNSUPPORTED)
        elif "unit" in f.check_id or "value" in f.check_id or "numeric" in f.check_id or "integer" in f.check_id:
            reasons.add(ReviewReason.INVALID_MEASUREMENT)
        else:
            reasons.add(ReviewReason.CONFLICTING_EVIDENCE)

    for f in review_flags:
        if "allowed_value" in f.check_id:
            reasons.add(ReviewReason.UNRECOGNIZED_TERMINOLOGY)
        elif "conflict" in f.check_id or "alternative" in f.check_id:
            reasons.add(ReviewReason.CONFLICTING_EVIDENCE)
        else:
            reasons.add(ReviewReason.AMBIGUOUS_CATEGORY)

    # Confidence aggregates over actively extracted (non-missing) variables
    active_confs = [
        p.confidence
        for p in predictions.values()
        if p.status not in (MissingnessStatus.NOT_REPORTED, MissingnessStatus.NOT_APPLICABLE)
        and p.confidence is not None
    ]
    base_conf = sum(active_confs) / len(active_confs) if active_confs else 0.75

    # Penalize deterministically for validation failures
    penalty = 0.25 * len(hard_flags) + 0.10 * len(review_flags)
    overall_conf = round(max(0.0, min(1.0, base_conf - penalty)), 4)

    if overall_conf < abstention_threshold:
        reasons.add(ReviewReason.LOW_CONFIDENCE)

    if hard_flags:
        route = Route.ABSTAIN if overall_conf < 0.4 else Route.HUMAN_REVIEW
    elif review_flags or missing_citation_gate or overall_conf < abstention_threshold:
        route = Route.HUMAN_REVIEW
    else:
        route = Route.AUTO_ACCEPT

    return overall_conf, route, sorted(reasons, key=lambda r: r.value)
