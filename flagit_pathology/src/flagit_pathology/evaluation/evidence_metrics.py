"""Evidence grounding, multi-citation bundle & unsupported-extraction metrics (Module E)."""

from __future__ import annotations

from typing import Any

from flagit_pathology.contracts import CitationKind, MissingnessStatus, VariablePrediction


def compute_evidence_metrics(
    reports_text: list[str],
    pred_records: list[dict[str, VariablePrediction]],
    variables: list[str],
) -> dict[str, Any]:
    """Measure exact-substring verification rate, citation bundle coverage & provenance type."""
    total_claimed = 0
    verified_substring = 0
    missing_evidence = 0
    unsupported_status = 0
    total_citations = 0
    verified_citations = 0
    authoritative_claims = 0
    attribution_only_claims = 0

    for text, preds in zip(reports_text, pred_records):
        for var in variables:
            pred = preds.get(var)
            if pred is None:
                continue
            if pred.status in (MissingnessStatus.NOT_REPORTED, MissingnessStatus.NOT_APPLICABLE):
                continue
            total_claimed += 1
            if pred.status == MissingnessStatus.UNSUPPORTED:
                unsupported_status += 1
            if not pred.evidence or not pred.evidence.strip():
                missing_evidence += 1
            elif pred.evidence in text:
                verified_substring += 1

            cites = pred.citations
            if cites:
                total_citations += len(cites)
                v_cites = [c for c in cites if c.text and c.text in text and c.verified]
                verified_citations += len(v_cites)
                if any(c.kind in (CitationKind.EXACT_EXTRACTION, CitationKind.DERIVED_AGGREGATION) for c in v_cites):
                    authoritative_claims += 1
                elif v_cites:
                    attribution_only_claims += 1

    return {
        "total_claimed": total_claimed,
        "verified_substring": verified_substring,
        "missing_evidence": missing_evidence,
        "unsupported_status": unsupported_status,
        "evidence_precision": round(verified_substring / total_claimed, 4) if total_claimed else float("nan"),
        "unsupported_rate": round((total_claimed - verified_substring) / total_claimed, 4) if total_claimed else 0.0,
        "total_citations": total_citations,
        "verified_citations": verified_citations,
        "authoritative_claims": authoritative_claims,
        "attribution_only_claims": attribution_only_claims,
        "citation_coverage": round((authoritative_claims + attribution_only_claims) / total_claimed, 4) if total_claimed else 0.0,
    }
