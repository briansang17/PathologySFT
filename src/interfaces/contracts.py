"""Shared Pydantic contracts for extraction, retrieval/verification, filtering, and metrics.

All multi-stage v2 modules import their schemas and constants from this module so
downstream workers never duplicate or drift on field definitions.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from data.schema import FIELD_NAMES, FindingStatus

CRITICAL_FINDINGS: tuple[str, ...] = (
    "histology",
    "tumor_size",
    "histologic_grade",
    "margins",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
    "lymphovascular_invasion",
    "pathologic_stage",
    "laterality",
)

NONCRITICAL_FINDINGS: tuple[str, ...] = (
    "histologic_subtype",
    "primary_site",
    "perineural_invasion",
)

DEFAULT_QUALITY_PENALTIES: dict[str, float] = {
    "critical_contradiction": -5.0,
    "unsupported_number": -5.0,
    "wrong_polarity": -5.0,
    "critical_omission": -3.0,
    "noncritical_omission": -1.0,
    "formatting_issue": -0.5,
}

AUDIT_CSV_COLUMNS: list[str] = [
    "report_id",
    "patient_id",
    "target_kind",
    "summary",
    "source_evidence",
    "ceoa_result",
    "error_categories",
    "penalties",
    "score",
    "decision",
    "reason",
    "unverifiable_claims",
    "abstention_count",
]


class EvidenceRecord(BaseModel):
    """Exact source span backing one extracted or verified finding."""

    quote: str
    char_start: int
    char_end: int
    source_section: str
    rule_id: str

    @model_validator(mode="after")
    def _check_span(self) -> "EvidenceRecord":
        if not self.quote or not self.quote.strip():
            raise ValueError("evidence quote must be non-empty")
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError("evidence span must satisfy 0 <= char_start <= char_end")
        if not self.source_section.strip():
            raise ValueError("source_section must be non-empty")
        if not self.rule_id.strip():
            raise ValueError("rule_id must be non-empty")
        return self


class FieldExtractionV2(BaseModel):
    """Versioned field extraction output preserving original values, units, and evidence."""

    field: str
    status: FindingStatus
    original_value: Optional[str] = None
    normalized_value: Optional[Any] = None
    unit: Optional[str] = None
    normalized_unit: Optional[str] = None
    qualifier: Optional[dict[str, Any]] = None
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    validation_status: Literal["valid", "unverifiable", "conflict", "invalid"] = "valid"
    reason_code: Optional[str] = None

    @model_validator(mode="after")
    def _check_consistency(self) -> "FieldExtractionV2":
        if self.status == FindingStatus.unknown:
            if self.original_value is not None or self.normalized_value is not None or self.evidence:
                raise ValueError("unknown field cannot carry original_value, normalized_value, or evidence")
        elif self.status in {FindingStatus.present, FindingStatus.absent, FindingStatus.indeterminate}:
            if not self.evidence:
                raise ValueError(f"{self.status.value} field requires at least one EvidenceRecord")
        return self


class ExtractionV2Result(BaseModel):
    """Full 13-field structured extraction output for PathologySFT v2."""

    report_id: Optional[str] = None
    extractor_version: str = "v2.0"
    fields: dict[str, FieldExtractionV2]
    missing_fields: list[str]
    rules_fired: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_fields_and_missing(self) -> "ExtractionV2Result":
        missing_keys = [name for name in FIELD_NAMES if name not in self.fields]
        if missing_keys:
            raise ValueError(f"ExtractionV2Result missing schema fields: {missing_keys}")
        expected_missing = [
            name for name in FIELD_NAMES if self.fields[name].status == FindingStatus.unknown
        ]
        if self.missing_fields != expected_missing:
            raise ValueError("missing_fields must match unknown fields in schema order")
        return self


class RetrievedChunk(BaseModel):
    """Section-aware report passage returned by chunker or BM25 retrieval."""

    chunk_id: str
    source_section: str
    text: str
    char_start: int
    char_end: int
    score: float = 0.0


class VerifiedFieldResult(BaseModel):
    """Output of retrieval + extraction + deterministic verification (no model confidence)."""

    field: str
    status: FindingStatus
    value: Optional[Any] = None
    unit: Optional[str] = None
    evidence: Optional[str] = None
    source_section: Optional[str] = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    verifier_status: Literal["verified", "rejected", "unverifiable", "abstained"]
    verifier_reasons: list[str] = Field(default_factory=list)


class QualityScoreRecord(BaseModel):
    """Single row of the Stage 3 quality audit CSV for either training targets or predictions."""

    report_id: str
    patient_id: Optional[str] = None
    target_kind: Literal["training_target", "generated_summary"]
    summary: str
    source_evidence: dict[str, Any] = Field(default_factory=dict)
    ceoa_result: dict[str, Any] = Field(default_factory=dict)
    error_categories: list[str] = Field(default_factory=list)
    penalties: dict[str, float] = Field(default_factory=dict)
    score: float
    decision: Literal["keep", "reject"]
    reason: str
    unverifiable_claims: list[str] = Field(default_factory=list)
    abstention_count: int = 0

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize nested structures cleanly into the canonical AUDIT_CSV_COLUMNS schema."""
        import json

        return {
            "report_id": self.report_id,
            "patient_id": self.patient_id or "",
            "target_kind": self.target_kind,
            "summary": self.summary,
            "source_evidence": json.dumps(self.source_evidence, ensure_ascii=False, sort_keys=True),
            "ceoa_result": json.dumps(self.ceoa_result, ensure_ascii=False, sort_keys=True),
            "error_categories": json.dumps(self.error_categories, ensure_ascii=False),
            "penalties": json.dumps(self.penalties, ensure_ascii=False, sort_keys=True),
            "score": round(float(self.score), 4),
            "decision": self.decision,
            "reason": self.reason,
            "unverifiable_claims": json.dumps(self.unverifiable_claims, ensure_ascii=False),
            "abstention_count": int(self.abstention_count),
        }


class PairedBootstrapResult(BaseModel):
    """Patient-clustered paired bootstrap comparison between two systems."""

    metric_name: str
    system_a: str
    system_b: str
    point_a: float
    point_b: float
    delta: float
    ci_low: float
    ci_high: float
    n_clusters: int
    n_items: int
    bootstrap_resamples: int
    seed: int
    low_n_warning: bool
    low_n_threshold: int = 20


class MetricReport(BaseModel):
    """Standardized evaluation report separating label provenance and exposure caveats."""

    dataset: str
    split: str
    label_kind: Literal["expert_human", "hospital_table", "machine_silver", "synthetic_test"]
    prior_exposure_note: Optional[str] = None
    n_reports: int
    n_patients: int
    metrics: dict[str, Any]
    comparisons: list[PairedBootstrapResult] = Field(default_factory=list)
