"""Pydantic schema for structured pathology extraction.

Undocumented findings use status `unknown`. They are not coded as absent.
Non-unknown findings must carry a quotation copied from the report.
"""

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, model_validator

from utils.errors import SchemaValidationError


class FindingStatus(str, Enum):
    """Allowed documentation states. Unknown means the report does not say."""

    present = "present"
    absent = "absent"
    unknown = "unknown"
    not_applicable = "not_applicable"
    indeterminate = "indeterminate"


class CodedField(BaseModel):
    """A categorical finding such as grade, site, or margin involvement."""

    status: FindingStatus
    value: Optional[str] = None
    evidence: Optional[str] = None

    @model_validator(mode="after")
    def check_status_value(self) -> "CodedField":
        if self.status == FindingStatus.unknown:
            if self.value is not None or self.evidence:
                raise ValueError("unknown coded findings cannot carry a value or evidence")
        elif self.status == FindingStatus.absent:
            if self.value is not None:
                raise ValueError("absent coded findings store the negation in status, not value")
            if not self.evidence:
                raise ValueError("absent coded findings require an evidence quotation")
        elif self.status == FindingStatus.present:
            if not self.value or not str(self.value).strip():
                raise ValueError("present coded findings require a value")
            if not self.evidence:
                raise ValueError("present coded findings require an evidence quotation")
        elif not self.evidence:
            raise ValueError(f"{self.status.value} coded findings require an evidence quotation")
        return self


class MeasuredField(BaseModel):
    """A numeric measurement. Canonical tumor size is stored in centimeters."""

    status: FindingStatus
    value: Optional[float] = None
    unit: Optional[str] = None
    raw: Optional[str] = None
    evidence: Optional[str] = None

    @model_validator(mode="after")
    def check_measurement(self) -> "MeasuredField":
        if self.status == FindingStatus.unknown:
            if self.value is not None or self.evidence or self.unit or self.raw:
                raise ValueError("unknown measurements must be empty")
        elif self.status == FindingStatus.present:
            if self.value is None or not self.unit or not self.evidence:
                raise ValueError("present measurements require value, unit, and evidence")
        elif not self.evidence:
            raise ValueError("non-unknown measurements require evidence")
        return self


class CountField(BaseModel):
    """An integer count. Explicit zero uses status absent and value 0."""

    status: FindingStatus
    value: Optional[int] = None
    evidence: Optional[str] = None

    @model_validator(mode="after")
    def check_count(self) -> "CountField":
        if self.status == FindingStatus.unknown:
            if self.value is not None or self.evidence:
                raise ValueError("unknown counts must be empty")
        elif self.status == FindingStatus.present:
            if self.value is None or self.value < 0 or not self.evidence:
                raise ValueError("present counts require a non-negative value and evidence")
        elif self.status == FindingStatus.absent:
            if not self.evidence:
                raise ValueError("absent counts require evidence")
            if self.value not in (None, 0):
                raise ValueError("absent counts may only store an explicit zero")
        elif not self.evidence:
            raise ValueError("non-unknown counts require evidence")
        return self


FIELD_NAMES = [
    "cancer_type",
    "primary_site",
    "histology",
    "histologic_subtype",
    "laterality",
    "tumor_size",
    "histologic_grade",
    "lymphovascular_invasion",
    "perineural_invasion",
    "margins",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
    "pathologic_stage",
]


class PathologyExtraction(BaseModel):
    """Standard extraction object written as the Task A completion."""

    cancer_type: CodedField
    primary_site: CodedField
    histology: CodedField
    histologic_subtype: CodedField
    laterality: CodedField
    tumor_size: MeasuredField
    histologic_grade: CodedField
    lymphovascular_invasion: CodedField
    perineural_invasion: CodedField
    margins: CodedField
    lymph_nodes_positive: CountField
    lymph_nodes_examined: CountField
    pathologic_stage: CodedField
    evidence: dict[str, str] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_evidence_index(self) -> "PathologyExtraction":
        expected_missing = []
        expected_evidence = {}
        for name in FIELD_NAMES:
            field = getattr(self, name)
            if field.status == FindingStatus.unknown:
                expected_missing.append(name)
            elif field.evidence:
                expected_evidence[name] = field.evidence
        if self.missing_fields != expected_missing:
            raise ValueError("missing_fields must list unknown fields in schema order")
        if self.evidence != expected_evidence:
            raise ValueError("evidence must map each non-unknown field to its quotation")
        return self


def empty_coded() -> dict:
    """Return an unknown coded field."""
    return {"status": "unknown", "value": None, "evidence": None}


def empty_measured() -> dict:
    """Return an unknown measurement."""
    return {"status": "unknown", "value": None, "unit": None, "raw": None, "evidence": None}


def empty_count() -> dict:
    """Return an unknown count."""
    return {"status": "unknown", "value": None, "evidence": None}


def blank_extraction() -> dict:
    """Return a fully unknown extraction payload before rules fill it."""
    payload = {name: empty_coded() for name in FIELD_NAMES}
    payload["tumor_size"] = empty_measured()
    payload["lymph_nodes_positive"] = empty_count()
    payload["lymph_nodes_examined"] = empty_count()
    payload["evidence"] = {}
    payload["missing_fields"] = list(FIELD_NAMES)
    return payload


def finalize_extraction(payload: dict) -> PathologyExtraction:
    """Rebuild the evidence index and missing-field list, then validate.

    Example:
        python -c "from data.schema import blank_extraction, finalize_extraction; print(finalize_extraction(blank_extraction()).missing_fields)"
    """
    evidence = {}
    missing = []
    for name in FIELD_NAMES:
        field = payload[name]
        status = field.get("status")
        if status == "unknown":
            missing.append(name)
        elif field.get("evidence"):
            evidence[name] = field["evidence"]
    payload = dict(payload)
    payload["evidence"] = evidence
    payload["missing_fields"] = missing
    try:
        return PathologyExtraction.model_validate(payload)
    except Exception as exc:
        raise SchemaValidationError(str(exc)) from exc


def evidence_supported(extraction: PathologyExtraction, report_text: str) -> list[str]:
    """Return field names whose quotations are not exact substrings of the report."""
    missing = []
    for name, quote in extraction.evidence.items():
        if quote not in report_text:
            missing.append(name)
    return missing


def export_json_schema(path: Path) -> None:
    """Write the JSON Schema generated by the Pydantic model."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(PathologyExtraction.model_json_schema(), indent=2) + "\n",
        encoding="utf-8",
    )
