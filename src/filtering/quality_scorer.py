"""Unified quality scorer and audit CSV writer for Stage 3.

Applies one configurable penalty rubric to two distinct targets (reported separately):
1. Training targets (`target_kind="training_target"`) prior to SFT
2. Generated summaries (`target_kind="generated_summary"`) during evaluation

Penalties are configurable and NOT clinically validated. Critical contradictions,
unsupported numbers, and wrong polarity cause hard rejection regardless of score.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal, Optional

from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2
from data.schema import FindingStatus
from filtering.claim_checker import check_summary_claims
from interfaces.contracts import (
    AUDIT_CSV_COLUMNS,
    CRITICAL_FINDINGS,
    DEFAULT_QUALITY_PENALTIES,
    ExtractionV2Result,
    NONCRITICAL_FINDINGS,
    QualityScoreRecord,
)

CEOA_CATEGORY_TO_FIELD = {
    "Diagnosis": "histology",
    "Tumor grade": "histologic_grade",
    "Tumor size": "tumor_size",
    "Margin status": "margins",
    "Lymph node involvement": "lymph_nodes_positive",
    "Lymphovascular invasion": "lymphovascular_invasion",
    "Perineural invasion": "perineural_invasion",
}

HARD_REJECT_CATEGORIES = {"critical_contradiction", "unsupported_number", "wrong_polarity"}


def _ceoa_omissions_from_audit(
    ceoa_audit: Optional[dict[str, Any]],
    v2: ExtractionV2Result,
    summary: str,
) -> tuple[list[str], dict[str, Any]]:
    """Extract scoped critical/noncritical CEOA omission flags without double-counting."""
    if not ceoa_audit:
        return [], {}
    summary_low = (summary or "").lower()
    errors: list[str] = []
    mapped_flags: list[dict[str, str]] = []

    for finding in ceoa_audit.get("all_findings") or []:
        if not finding.get("is_salient"):
            continue
        cat = str(finding.get("finding_category") or "")
        cov = str(finding.get("predicted_coverage_category") or "")
        if cov not in {"Not covered", "Partially covered", "Contradicted"}:
            continue
        mapped_field = CEOA_CATEGORY_TO_FIELD.get(cat)
        if mapped_field is None:
            continue
        # Only credit CEOA contradiction/omission on mapped field if v2 doesn't mark it unknown,
        # OR if summary genuinely omits the v2-documented line.
        f_v2 = v2.fields.get(mapped_field)
        if f_v2 is None or f_v2.status == FindingStatus.unknown:
            continue
        # Check if summary already explicitly states the v2 value/line
        if mapped_field == "margins" and f_v2.status == FindingStatus.absent and "margins: explicitly uninvolved" in summary_low:
            continue
        if mapped_field == "lymphovascular_invasion" and f_v2.status == FindingStatus.absent and "lymphovascular invasion: explicitly absent" in summary_low:
            continue
        if mapped_field == "perineural_invasion" and f_v2.status == FindingStatus.absent and "perineural invasion: explicitly absent" in summary_low:
            continue

        mapped_flags.append({"category": cat, "field": mapped_field, "coverage": cov})
        if cov in {"Not covered", "Partially covered"}:
            if mapped_field in CRITICAL_FINDINGS:
                errors.append("critical_omission")
            elif mapped_field in NONCRITICAL_FINDINGS:
                errors.append("noncritical_omission")

    compact_ceoa = {
        "overview": ceoa_audit.get("overview"),
        "scoped_mapped_flags": mapped_flags,
    }
    return errors, compact_ceoa


def score_summary_quality(
    *,
    report_id: str,
    patient_id: Optional[str],
    report_text: str,
    summary: str,
    target_kind: Literal["training_target", "generated_summary"],
    ceoa_audit: Optional[dict[str, Any]] = None,
    extraction_v2: Optional[ExtractionV2Result] = None,
    penalties_config: Optional[dict[str, float]] = None,
    min_score: float = -6.0,
) -> QualityScoreRecord:
    """Apply the unified weighted quality rubric and return a QualityScoreRecord."""
    norm_report = normalize_report_text(report_text)
    v2 = extraction_v2 or extract_report_v2(norm_report, report_id=report_id)
    pen_map = dict(DEFAULT_QUALITY_PENALTIES)
    if penalties_config:
        pen_map.update({k: float(v) for k, v in penalties_config.items()})

    claim_res = check_summary_claims(norm_report, summary, extraction_v2=v2)
    ceoa_errors, ceoa_compact = _ceoa_omissions_from_audit(ceoa_audit, v2, summary)

    # Combine deterministic errors + scoped CEOA omissions (avoid duplicate omissions for same report)
    error_categories = list(claim_res["error_categories"])
    for err in ceoa_errors:
        if err not in error_categories:
            error_categories.append(err)

    applied_penalties: dict[str, float] = {}
    total_score = 0.0
    for cat in error_categories:
        weight = float(pen_map.get(cat, -1.0))
        applied_penalties[cat] = round(applied_penalties.get(cat, 0.0) + weight, 4)
        total_score += weight
    total_score = round(total_score, 4)

    hard_hits = [cat for cat in error_categories if cat in HARD_REJECT_CATEGORIES]
    if hard_hits:
        decision: Literal["keep", "reject"] = "reject"
        reason = f"hard_reject:{','.join(sorted(set(hard_hits)))}"
    elif total_score < float(min_score):
        decision = "reject"
        reason = f"score_below_threshold:{total_score}<{min_score}"
    else:
        decision = "keep"
        reason = "passed" if not error_categories else f"kept_with_penalties:{','.join(sorted(set(error_categories)))}"

    source_evidence = {
        fname: [ev.quote for ev in v2.fields[fname].evidence]
        for fname in v2.fields
        if v2.fields[fname].evidence
    }

    return QualityScoreRecord(
        report_id=str(report_id),
        patient_id=patient_id,
        target_kind=target_kind,
        summary=summary,
        source_evidence=source_evidence,
        ceoa_result=ceoa_compact,
        error_categories=error_categories,
        penalties=applied_penalties,
        score=total_score,
        decision=decision,
        reason=reason,
        unverifiable_claims=list(claim_res["unverifiable_claims"]),
        abstention_count=int(claim_res["abstention_count"]),
    )


def write_audit_csv(records: list[QualityScoreRecord], path: Path) -> Path:
    """Write QualityScoreRecords to the canonical Stage 3 audit CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_csv_row())
    return path


def summarize_quality_records(records: list[QualityScoreRecord]) -> dict[str, Any]:
    """Compute aggregate retention, error rates, mean score, and abstention metrics."""
    n = len(records)
    if n == 0:
        return {"n": 0, "kept": 0, "rejected": 0, "retention_rate": 0.0}
    kept = sum(1 for r in records if r.decision == "keep")
    rejected = n - kept
    hard_rejects = sum(1 for r in records if any(c in HARD_REJECT_CATEGORIES for c in r.error_categories))
    unsupported_num_cases = sum(1 for r in records if "unsupported_number" in r.error_categories)
    contradiction_cases = sum(
        1 for r in records if "critical_contradiction" in r.error_categories or "wrong_polarity" in r.error_categories
    )
    omission_cases = sum(
        1 for r in records if "critical_omission" in r.error_categories or "noncritical_omission" in r.error_categories
    )
    unverifiable_cases = sum(1 for r in records if r.unverifiable_claims)
    mean_score = round(sum(r.score for r in records) / n, 4)
    mean_abstentions = round(sum(r.abstention_count for r in records) / n, 4)
    return {
        "n": n,
        "kept": kept,
        "rejected": rejected,
        "retention_rate": round(kept / n, 4),
        "hard_reject_rate": round(hard_rejects / n, 4),
        "unsupported_number_case_rate": round(unsupported_num_cases / n, 4),
        "contradiction_or_wrong_polarity_rate": round(contradiction_cases / n, 4),
        "omission_case_rate": round(omission_cases / n, 4),
        "unverifiable_claim_case_rate": round(unverifiable_cases / n, 4),
        "mean_quality_score": mean_score,
        "mean_abstention_count": mean_abstentions,
    }
