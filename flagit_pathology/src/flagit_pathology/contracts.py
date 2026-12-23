"""Immutable Pydantic v2 contracts adapted from Flag-It's contract layer.

All pipeline stages communicate via versioned, JSON-serializable records so
evidence, missingness status, validation flags, and human review outcomes
remain strictly separated and auditable.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field

NAMESPACE = UUID("6f3f6c3a-5f24-4a38-9c6e-0b1f8c4a1e20")


def stable_id(*parts: str) -> str:
    """Deterministic UUID5 identifier (Flag-It pattern)."""
    return str(uuid5(NAMESPACE, "|".join(parts)))


def content_hash(payload: Any) -> str:
    """Short SHA-256 content hash for versioning schemas, rules, prompts."""
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


class MissingnessStatus(str, Enum):
    """Explicit 7-state missingness & uncertainty taxonomy (Module F)."""

    REPORTED = "reported"
    EXPLICITLY_NEGATIVE = "explicitly_negative"
    NOT_REPORTED = "not_reported"
    INDETERMINATE = "indeterminate"
    NOT_APPLICABLE = "not_applicable"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    UNSUPPORTED = "unsupported"


class CheckResult(str, Enum):
    """Flag-It check outcome taxonomy."""

    NO_FINDING = "no_finding"
    FAIL = "fail"
    UNCLEAR = "unclear"
    NOT_EVALUATED = "not_evaluated"


class CheckSeverity(str, Enum):
    """Severity levels for deterministic validation flags."""

    HARD = "hard"          # Invalidates extraction / blocks auto-accept
    REVIEW = "review"      # Routes to human review queue
    GUIDANCE = "guidance"  # Informational warning


class ReviewReason(str, Enum):
    UNSUPPORTED = "unsupported"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    AMBIGUOUS_CATEGORY = "ambiguous_category"
    LOW_CONFIDENCE = "low_confidence"
    INVALID_MEASUREMENT = "invalid_measurement"
    UNRECOGNIZED_TERMINOLOGY = "unrecognized_terminology"


class CitationKind(str, Enum):
    """Provenance type distinguishing clinical quotes from statistical attributions."""

    EXACT_EXTRACTION = "exact_extraction"
    DERIVED_AGGREGATION = "derived_aggregation"
    ATTRIBUTION = "attribution"
    RULE_PROVENANCE = "rule_provenance"


class Route(str, Enum):
    AUTO_ACCEPT = "auto_accept"
    HUMAN_REVIEW = "human_review"
    ABSTAIN = "abstain"


class SectionSpan(BaseModel):
    """A detected pathology report section preserving exact original offsets."""

    model_config = ConfigDict(frozen=True)

    name: str
    heading: Optional[str] = None
    start: int
    end: int
    text: str
    priority: int = 10


class PreprocessedReport(BaseModel):
    """Offset-preserving normalized report keeping original text verbatim."""

    model_config = ConfigDict(frozen=True)

    report_id: str
    patient_id: Optional[str] = None
    cancer_type: Optional[str] = None
    institution: Optional[str] = None
    original_text: str
    normalized_text: str
    char_map: list[int] = Field(default_factory=list)
    text_sha256: str
    is_truncated: bool = False
    has_duplicates: bool = False
    duplicate_sentences: list[str] = Field(default_factory=list)
    sections: list[SectionSpan] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EvidenceSpan(BaseModel):
    """Exact substring citation anchored into the original report text."""

    model_config = ConfigDict(frozen=True)

    text: str
    start: int
    end: int
    section: Optional[str] = None
    verified: bool = True
    kind: CitationKind = CitationKind.EXACT_EXTRACTION
    rule_id: Optional[str] = None


class VariablePrediction(BaseModel):
    """Structured prediction for one ontology variable with provenance."""

    model_config = ConfigDict(frozen=True)

    variable: str
    value: Any = None
    unit: Optional[str] = None
    raw_value: Optional[str] = None
    status: MissingnessStatus
    evidence: Optional[str] = None
    evidence_span: Optional[EvidenceSpan] = None
    citations: list[EvidenceSpan] = Field(default_factory=list)
    source_section: Optional[str] = None
    confidence: Optional[float] = None
    method: str = "unknown"
    model_version: str = "0.0.0"
    alternative_values: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ValidationFlag(BaseModel):
    """Deterministic validation finding modeled after Flag-It's Flag contract."""

    model_config = ConfigDict(frozen=True)

    flag_id: str
    check_id: str
    variable: Optional[str] = None
    result: CheckResult
    severity: CheckSeverity
    message: str
    evidence: Optional[str] = None
    rule_version: str = "1.0.0"


class ExtractionRecord(BaseModel):
    """Immutable snapshot of a complete extraction run for one report."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    report_id: str
    patient_id: Optional[str] = None
    cancer_type: Optional[str] = None
    schema_id: str
    schema_version: str
    model_name: str
    prompt_version: str = "none"
    rule_version: str = "1.0.0"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    predictions: dict[str, VariablePrediction]
    flags: list[ValidationFlag] = Field(default_factory=list)
    route: Route = Route.AUTO_ACCEPT
    overall_confidence: float = 0.0
    review_reasons: list[ReviewReason] = Field(default_factory=list)
    latency_ms: float = 0.0

    def to_flat_dict(self) -> dict[str, Any]:
        """Convert to downstream analysis-friendly flat dictionary."""
        out: dict[str, Any] = {
            "report_id": self.report_id,
            "patient_id": self.patient_id,
            "cancer_type": self.cancer_type,
            "route": self.route.value,
            "overall_confidence": self.overall_confidence,
        }
        for name, pred in self.predictions.items():
            out[name] = pred.value
            out[f"{name}_status"] = pred.status.value
            if pred.unit:
                out[f"{name}_unit"] = pred.unit
            out[f"{name}_evidence"] = pred.evidence
            out[f"{name}_confidence"] = pred.confidence
        return out


class ReviewItem(BaseModel):
    """Item queued for human-in-the-loop review (stored separately from outcomes)."""

    model_config = ConfigDict(frozen=True)

    review_id: str
    run_id: str
    report_id: str
    variable: str
    reasons: list[ReviewReason]
    predicted_value: Any = None
    predicted_status: MissingnessStatus
    evidence: Optional[str] = None
    confidence: Optional[float] = None
    flag_messages: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ReviewOutcome(BaseModel):
    """Immutable human correction stored separately from model predictions."""

    model_config = ConfigDict(frozen=True)

    outcome_id: str
    review_id: str
    run_id: str
    report_id: str
    variable: str
    reviewer_id: str
    corrected_value: Any = None
    corrected_unit: Optional[str] = None
    corrected_status: MissingnessStatus
    corrected_evidence: Optional[str] = None
    verified_for_training: bool = False
    notes: str = ""
    reviewed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
