"""Module J: Immutable human-in-the-loop review queue (Flag-It pattern).

Design guarantees:
1. Model predictions (`ExtractionRecord`) and human corrections (`ReviewOutcome`)
   are stored in separate append-only JSONL files.
2. Unverified model predictions are NEVER automatically exported to training data.
3. Only explicitly verified `ReviewOutcome` entries can be exported for SFT.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from flagit_pathology.contracts import (
    CheckSeverity,
    ExtractionRecord,
    MissingnessStatus,
    ReviewItem,
    ReviewOutcome,
    ReviewReason,
    stable_id,
)


def enqueue_record_issues(
    record: ExtractionRecord,
    *,
    low_conf_threshold: float = 0.65,
) -> list[ReviewItem]:
    """Build ReviewItems for every variable needing human inspection."""
    items: list[ReviewItem] = []
    flags_by_var: dict[str, list[str]] = {}
    hard_or_review_vars: set[str] = set()
    for f in record.flags:
        if f.variable and f.severity in (CheckSeverity.HARD, CheckSeverity.REVIEW):
            flags_by_var.setdefault(f.variable, []).append(f"{f.check_id}: {f.message}")
            hard_or_review_vars.add(f.variable)

    for var_name, pred in record.predictions.items():
        reasons: set[ReviewReason] = set()
        if pred.status == MissingnessStatus.UNSUPPORTED:
            reasons.add(ReviewReason.UNSUPPORTED)
        elif pred.status == MissingnessStatus.CONFLICTING_EVIDENCE:
            reasons.add(ReviewReason.CONFLICTING_EVIDENCE)
        elif pred.status == MissingnessStatus.INDETERMINATE:
            reasons.add(ReviewReason.AMBIGUOUS_CATEGORY)
        if pred.alternative_values:
            reasons.add(ReviewReason.CONFLICTING_EVIDENCE)
        if var_name in hard_or_review_vars:
            for msg in flags_by_var.get(var_name, []):
                if "evidence" in msg:
                    reasons.add(ReviewReason.UNSUPPORTED)
                elif "unit" in msg or "value" in msg or "numeric" in msg or "integer" in msg:
                    reasons.add(ReviewReason.INVALID_MEASUREMENT)
                elif "allowed_value" in msg:
                    reasons.add(ReviewReason.UNRECOGNIZED_TERMINOLOGY)
                else:
                    reasons.add(ReviewReason.CONFLICTING_EVIDENCE)
        if (
            pred.status not in (MissingnessStatus.NOT_REPORTED, MissingnessStatus.NOT_APPLICABLE)
            and pred.confidence is not None
            and pred.confidence < low_conf_threshold
        ):
            reasons.add(ReviewReason.LOW_CONFIDENCE)

        if reasons:
            items.append(
                ReviewItem(
                    review_id=stable_id(record.run_id, record.report_id, var_name),
                    run_id=record.run_id,
                    report_id=record.report_id,
                    variable=var_name,
                    reasons=sorted(reasons, key=lambda r: r.value),
                    predicted_value=pred.value,
                    predicted_status=pred.status,
                    evidence=pred.evidence,
                    confidence=pred.confidence,
                    flag_messages=flags_by_var.get(var_name, []),
                )
            )
    return items


class ReviewQueueStore:
    """Append-only file-backed review queue separating predictions from human outcomes."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.queue_path = self.root / "queue.jsonl"
        self.outcomes_path = self.root / "outcomes.jsonl"

    def add_items(self, items: Iterable[ReviewItem]) -> int:
        count = 0
        with self.queue_path.open("a", encoding="utf-8") as f:
            for item in items:
                f.write(item.model_dump_json() + "\n")
                count += 1
        return count

    def record_outcome(self, outcome: ReviewOutcome) -> None:
        with self.outcomes_path.open("a", encoding="utf-8") as f:
            f.write(outcome.model_dump_json() + "\n")

    def load_queue(self) -> list[ReviewItem]:
        if not self.queue_path.exists():
            return []
        return [
            ReviewItem.model_validate_json(line)
            for line in self.queue_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def load_outcomes(self) -> list[ReviewOutcome]:
        if not self.outcomes_path.exists():
            return []
        return [
            ReviewOutcome.model_validate_json(line)
            for line in self.outcomes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def pending_items(self) -> list[ReviewItem]:
        reviewed_ids = {o.review_id for o in self.load_outcomes()}
        return [item for item in self.load_queue() if item.review_id not in reviewed_ids]

    def export_verified_for_sft(self, output_path: str | Path) -> int:
        """Export ONLY human-verified ReviewOutcomes to a JSONL file for fine-tuning."""
        verified = [o for o in self.load_outcomes() if o.verified_for_training]
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for o in verified:
                f.write(
                    json.dumps(
                        {
                            "report_id": o.report_id,
                            "variable": o.variable,
                            "value": o.corrected_value,
                            "unit": o.corrected_unit,
                            "status": o.corrected_status.value,
                            "evidence": o.corrected_evidence,
                            "reviewer_id": o.reviewer_id,
                            "reviewed_at": o.reviewed_at,
                        }
                    )
                    + "\n"
                )
        return len(verified)
