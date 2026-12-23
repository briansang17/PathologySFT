"""Canonical schemas and cross-layer data contracts for Pathology-TTS.

All model backends, tasks, verifiers, strategies, and evaluators exchange only
the dataclasses and enums defined here so components remain independently replaceable.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.schemas import ExtractionStatus, GenConfig; print(list(ExtractionStatus))"
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class ExtractionStatus(str, Enum):
    """Canonical clinical documentation status per Section 7.

    CRITICAL INVARIANT: NOT_REPORTED must never be merged with or treated as ABSENT.
    """

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    NOT_REPORTED = "NOT_REPORTED"
    INDETERMINATE = "INDETERMINATE"
    CONFLICTING = "CONFLICTING"


class VerificationStatus(str, Enum):
    """Per-field verification outcome."""

    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    UNVERIFIABLE = "UNVERIFIABLE"
    ABSTAINED = "ABSTAINED"
    UNCHECKED = "UNCHECKED"


ErrorSource = Literal["model", "harness", "label"]


@dataclass(frozen=True)
class GenConfig:
    """Explicit sampling configuration enforcing strict cross-backend parity (Section 5)."""

    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    max_new_tokens: int
    seed: int
    sample_index: int = 0

    def __post_init__(self) -> None:
        """Validate that every sampling parameter is explicitly set (never None)."""
        for name in ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "seed"):
            if getattr(self, name) is None:
                raise ValueError(f"GenConfig.{name} must be set explicitly (got None)")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if self.repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")

    def effective_seed(self) -> int:
        """Deterministic per-sample seed offset from the base run seed."""
        return int(self.seed) + int(self.sample_index) * 1009


@dataclass
class Generation:
    """Single LLM call output and measured compute record."""

    text: str
    input_tokens: int
    output_tokens: int
    latency: float
    truncated: bool = False
    cached: bool = False
    wall_clock_sec: float = 0.0
    output_tokens_per_sec: float = 0.0
    total_tokens_per_sec: float = 0.0

    def __post_init__(self) -> None:
        """Compute throughput rates from token counts and generation latency."""
        if self.wall_clock_sec <= 0.0 and not self.cached:
            self.wall_clock_sec = self.latency
        denom = self.latency if self.latency > 0 else 0.0
        if denom > 0:
            self.output_tokens_per_sec = round(self.output_tokens / denom, 3)
            self.total_tokens_per_sec = round((self.input_tokens + self.output_tokens) / denom, 3)


@dataclass
class ExtractedField:
    """Single extracted pathology field with value, unit, quote, offsets, and verification."""

    field_name: str
    status: ExtractionStatus = ExtractionStatus.NOT_REPORTED
    raw_status: str | None = None
    raw_value: Any = None
    normalized_value: Any = None
    unit: str | None = None
    evidence_text: str | None = None
    evidence_offsets: tuple[int, int] | None = None
    exact_substring: bool = False
    normalized_substring: bool = False
    confidence: float | None = None
    calibrated: bool = False
    verification_status: VerificationStatus = VerificationStatus.UNCHECKED
    verification_reasons: list[str] = field(default_factory=list)
    verifier_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class ExtractionRecord:
    """Structured extraction across all configured schema fields for one report."""

    fields: dict[str, ExtractedField]
    schema_valid: bool = True
    parse_recovered: bool = False
    missing_keys: list[str] = field(default_factory=list)
    duplicate_keys: list[str] = field(default_factory=list)
    validation_flags: list[str] = field(default_factory=list)


@dataclass
class FieldVerification:
    """Verification outcome and dimensional scores for a single field."""

    field_name: str
    verification_status: VerificationStatus
    reasons: list[str] = field(default_factory=list)
    evidence_offsets: tuple[int, int] | None = None
    exact_substring: bool = False
    normalized_substring: bool = False
    source_section: str | None = None
    dimension_scores: dict[str, float] = field(default_factory=dict)
    suggested_status: ExtractionStatus | None = None


@dataclass
class VerificationResult:
    """Complete verifier output over one ExtractionRecord (never uses ground truth)."""

    valid: bool
    overall_score: float
    dimension_scores: dict[str, float] = field(default_factory=dict)
    field_results: dict[str, FieldVerification] = field(default_factory=dict)
    record_flags: list[str] = field(default_factory=list)
    error_type: str | None = None
    error_source: ErrorSource | None = None


@dataclass
class CandidateTrace:
    """One candidate generation, parse, and verification trace stored on InferenceResult."""

    candidate_index: int
    stage: str
    raw_response: str
    extraction: ExtractionRecord | None
    verification: VerificationResult | None
    generation: Generation
    error_type: str | None = None
    error_source: ErrorSource | None = None


@dataclass
class ComputeRecord:
    """Complete per-example compute accounting across generation, verification, and refinement."""

    generation_calls: int = 0
    verifier_calls: int = 0
    refinement_calls: int = 0
    total_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    wall_clock_sec: float = 0.0
    output_tokens_per_sec: float = 0.0
    total_tokens_per_sec: float = 0.0
    cache_hits: int = 0
    peak_memory_gb: float = 0.0

    @classmethod
    def from_generations(
        cls,
        *,
        gen_list: list[Generation],
        ver_list: list[Generation] | None = None,
        ref_list: list[Generation] | None = None,
        peak_memory_gb: float = 0.0,
    ) -> "ComputeRecord":
        """Aggregate token counts, call counts, latency, and tok/s across all stages."""
        ver_list = ver_list or []
        ref_list = ref_list or []
        all_calls = list(gen_list) + list(ver_list) + list(ref_list)
        in_tok = sum(g.input_tokens for g in all_calls)
        out_tok = sum(g.output_tokens for g in all_calls)
        tot_tok = in_tok + out_tok
        lat = sum(g.latency for g in all_calls)
        wall = sum(g.wall_clock_sec for g in all_calls)
        hits = sum(1 for g in all_calls if g.cached)
        return cls(
            generation_calls=len(gen_list),
            verifier_calls=len(ver_list),
            refinement_calls=len(ref_list),
            total_calls=len(all_calls),
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            latency_sec=round(lat, 6),
            wall_clock_sec=round(wall, 6),
            output_tokens_per_sec=round(out_tok / lat, 3) if lat > 0 else 0.0,
            total_tokens_per_sec=round(tot_tok / lat, 3) if lat > 0 else 0.0,
            cache_hits=hits,
            peak_memory_gb=round(peak_memory_gb, 4),
        )


@dataclass
class PathologyExample:
    """One pathology report task instance with stratification metadata and optional gold."""

    id: str
    patient_id: str
    report_text: str
    report_sha256: str
    cancer_category: str = "unknown"
    institution_tss: str = "unknown"
    report_format: str = "unknown"
    char_length: int = 0
    prompt_tokens_est: int = 0
    prompt_version: str = "v1"
    label_kind: str = "expert_human"
    gold_fields: dict[str, ExtractedField] | None = None

    def without_gold(self) -> "PathologyExample":
        """Return a shallow copy with gold_fields stripped so strategies cannot see labels."""
        return dataclasses.replace(self, gold_fields=None)


@dataclass
class InferenceResult:
    """Strategy-agnostic inference output consumed exclusively by Evaluator."""

    example_id: str
    patient_id: str
    final_prediction: ExtractionRecord
    candidates: list[CandidateTrace] = field(default_factory=list)
    verifier_decisions: dict[str, Any] = field(default_factory=dict)
    compute: ComputeRecord = field(default_factory=ComputeRecord)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize InferenceResult cleanly to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)
