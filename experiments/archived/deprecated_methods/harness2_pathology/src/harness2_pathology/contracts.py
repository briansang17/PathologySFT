"""Immutable contracts for harness2_pathology."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


def stable_hash(obj: Any, length: int = 12) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


class HarnessArtifact(BaseModel):
    """Plain-text/structured editable execution harness (model weights stay frozen)."""

    model_config = ConfigDict(frozen=True)

    name: str = "seed_v0"
    parent_id: Optional[str] = None
    instructions: str
    section_priorities: list[str] = Field(
        default_factory=lambda: [
            "final_diagnosis",
            "diagnosis",
            "synoptic",
            "microscopic",
            "gross",
            "specimen",
            "clinical_history",
            "comment",
            "addendum",
        ]
    )
    max_report_chars: int = Field(default=3200, ge=400, le=16000)
    target_variables: list[str] = Field(
        default_factory=lambda: [
            "tumor_size",
            "tumor_grade",
            "margin_status",
            "lymphovascular_invasion",
            "perineural_invasion",
            "lymph_node_status",
            "lymph_nodes_examined",
            "lymph_nodes_positive",
            "t_stage",
            "n_stage",
            "m_stage",
        ]
    )
    json_repair_retry: bool = False
    downgrade_unverified_evidence: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=128, le=2048)

    @property
    def harness_id(self) -> str:
        return stable_hash(self.model_dump(exclude={"name", "parent_id"}))


class ProbeMetrics(BaseModel):
    """Behavioral & validation metrics from probing a harness on a report batch."""

    model_config = ConfigDict(frozen=True)

    n_reports: int
    n_claims: int
    json_parse_rate: float
    schema_valid_rate: float
    evidence_checked: int
    evidence_exact_precision: float
    unsupported_evidence_count: int
    clinical_hard_flags: int
    clinical_review_flags: int
    reported_rate: float
    explicit_negative_rate: float
    not_reported_rate: float
    avg_latency_ms: float
    # Optional comparison metrics (only populated when labels are provided)
    label_source: Optional[Literal["internal_silver", "tcga242_gold"]] = None
    exact_match_rate: Optional[float] = None
    status_accuracy: Optional[float] = None
    composite_score: float


class ProbeResult(BaseModel):
    """Full probe output for one harness on one split."""

    model_config = ConfigDict(frozen=True)

    harness_id: str
    harness_name: str
    split_name: str
    metrics: ProbeMetrics
    failure_samples: list[dict[str, Any]] = Field(default_factory=list)
    per_variable_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ProposalRecord(BaseModel):
    """Record of one editor SLM proposal (including parse/validation failures)."""

    model_config = ConfigDict(frozen=True)

    step: int
    candidate_index: int
    status: Literal["valid", "invalid_json", "invalid_schema", "noop"]
    error: Optional[str] = None
    rationale: str = ""
    raw_editor_output: str = ""
    diff_summary: dict[str, Any] = Field(default_factory=dict)
    candidate_harness: Optional[HarnessArtifact] = None


class ComposeDecision(BaseModel):
    """Decision comparing reference vs candidate probes."""

    model_config = ConfigDict(frozen=True)

    step: int
    reference_id: str
    chosen_id: str
    accepted_improvement: bool
    score_delta: float
    reason: str
    candidate_ids: list[str] = Field(default_factory=list)


class LibraryEntry(BaseModel):
    """Persistent lesson stored across recursion steps (harnessing-level recursion)."""

    model_config = ConfigDict(frozen=True)

    entry_id: str
    step: int
    source_harness_id: str
    target_harness_id: str
    lesson: str
    diff_summary: dict[str, Any]
    score_delta: float
    evidence_precision_delta: float
    json_parse_delta: float
    accepted: bool
