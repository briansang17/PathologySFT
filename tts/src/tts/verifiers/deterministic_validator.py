"""Deterministic clinical schema, quote, polarity, and cross-field validator (`V1`).

Combines structural JSON/schema checks, exact & normalized quote span checks,
cross-field physiological invariants (`lymph_nodes_positive <= lymph_nodes_examined`,
non-negative counts, plausible tumor size), and PathologySFT's deterministic
section/polarity/unit/anatomy verifier (`src/verification/verifier.py`).

NEVER accesses gold labels.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.tasks.pathology import load_schema_spec
    from tts.verifiers.deterministic_validator import DeterministicValidator
    from tts.verifiers.matching import parse_extraction_response
    schema = load_schema_spec()
    rec, _ = parse_extraction_response('{\"margins\": {\"status\": \"absent\", \"value\": null, \"evidence\": \"margins free of tumor\"}}', report_text='FINAL DIAGNOSIS: Surgical margins free of tumor.', schema=schema)
    print(DeterministicValidator(schema).verify(rec, 'FINAL DIAGNOSIS: Surgical margins free of tumor.').overall_score)
    "
"""

from __future__ import annotations

from typing import Any

from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2
from tts.schemas import (
    ExtractionRecord,
    ExtractionStatus,
    FieldVerification,
    VerificationResult,
    VerificationStatus,
)
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.base import Verifier
from tts.verifiers.matching import locate_evidence_span
from verification.verifier import verify_field_extraction

_STATUS_TO_PARENT = {
    ExtractionStatus.PRESENT: "present",
    ExtractionStatus.ABSENT: "absent",
    ExtractionStatus.NOT_REPORTED: "unknown",
    ExtractionStatus.INDETERMINATE: "indeterminate",
    ExtractionStatus.CONFLICTING: "indeterminate",
}


class DeterministicValidator(Verifier):
    """Rule-based clinical and structural verifier (`V1`, zero LLM compute overhead)."""

    name = "deterministic_validator"

    def __init__(self, schema: SchemaSpec) -> None:
        """Bind validator to a configurable extraction SchemaSpec."""
        self.schema = schema

    def verify(self, extraction: ExtractionRecord, report_text: str) -> VerificationResult:
        """Validate all fields and cross-field constraints against `report_text` only."""
        norm_report = normalize_report_text(report_text)
        v2_res = extract_report_v2(norm_report)

        record_flags = list(extraction.validation_flags)
        field_results: dict[str, FieldVerification] = {}

        # Cross-field physiological constraint checks
        pos_f = extraction.fields.get("lymph_nodes_positive")
        exam_f = extraction.fields.get("lymph_nodes_examined")
        node_order_violation = False
        if (
            pos_f is not None
            and exam_f is not None
            and pos_f.status in {ExtractionStatus.PRESENT, ExtractionStatus.ABSENT}
            and exam_f.status == ExtractionStatus.PRESENT
            and isinstance(pos_f.normalized_value, int)
            and isinstance(exam_f.normalized_value, int)
        ):
            if pos_f.normalized_value > exam_f.normalized_value:
                node_order_violation = True
                record_flags.append("cross_field:lymph_nodes_positive_exceeds_examined")

        grounding_scores: list[float] = []
        consistency_scores: list[float] = []
        active_claims = 0

        for fname, fspec in self.schema.fields.items():
            ef = extraction.fields.get(fname)
            if ef is None:
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.ABSTAINED,
                    reasons=["missing_field_key"],
                    dimension_scores={"grounding": 0.0, "consistency": 0.0},
                )
                continue

            if ef.status == ExtractionStatus.NOT_REPORTED:
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.ABSTAINED,
                    reasons=[],
                    dimension_scores={"grounding": 1.0, "consistency": 1.0},
                )
                continue

            active_claims += 1
            reasons: list[str] = []
            offsets, exact_sub, norm_sub = locate_evidence_span(report_text, ef.evidence_text)

            # Domain range checks
            if fname == "tumor_size" and ef.status == ExtractionStatus.PRESENT:
                val = ef.normalized_value
                if not isinstance(val, (int, float)) or val <= 0.0 or val > 50.0:
                    reasons.append("implausible_tumor_size")
            if fname in {"lymph_nodes_positive", "lymph_nodes_examined"} and ef.status == ExtractionStatus.PRESENT:
                val = ef.normalized_value
                if not isinstance(val, int) or val < 0 or val > 300:
                    reasons.append("implausible_node_count")
            if node_order_violation and fname in {"lymph_nodes_positive", "lymph_nodes_examined"}:
                reasons.append("positive_exceeds_examined")

            if fspec.allowed_values and ef.status == ExtractionStatus.PRESENT:
                allowed_low = {str(v).lower() for v in fspec.allowed_values}
                if str(ef.normalized_value or "").lower() not in allowed_low:
                    reasons.append("disallowed_categorical_value")

            # Delegate quote/polarity/unit/section/conflict checks to PathologySFT's verifier
            cand_dict: dict[str, Any] = {
                "status": _STATUS_TO_PARENT[ef.status],
                "value": ef.normalized_value if ef.normalized_value is not None else ef.raw_value,
                "unit": ef.unit,
                "evidence": ef.evidence_text,
            }
            parent_v = verify_field_extraction(
                fname,
                cand_dict,
                norm_report,
                v2_result=v2_res,
            )
            reasons.extend(parent_v.verifier_reasons)
            reasons = sorted(set(reasons))

            suggested_status: ExtractionStatus | None = None
            if "cross_section_conflict" in reasons:
                suggested_status = ExtractionStatus.CONFLICTING

            hard_fail_reasons = {
                "quote_missing",
                "polarity_mismatch",
                "number_unit_mismatch",
                "measurement_type_mismatch",
                "laterality_mismatch",
                "anatomy_mismatch",
                "specimen_mismatch",
                "cross_section_conflict",
                "positive_exceeds_examined",
                "implausible_tumor_size",
                "implausible_node_count",
                "disallowed_categorical_value",
            }
            if any(r in hard_fail_reasons for r in reasons):
                v_status = VerificationStatus.REJECTED
            elif parent_v.verifier_status == "unverifiable" or not norm_sub:
                v_status = VerificationStatus.UNVERIFIABLE
            else:
                v_status = VerificationStatus.VERIFIED

            g_score = 1.0 if exact_sub else (0.85 if norm_sub else 0.0)
            c_score = (
                1.0
                if v_status == VerificationStatus.VERIFIED
                else (0.5 if v_status == VerificationStatus.UNVERIFIABLE else 0.0)
            )
            grounding_scores.append(g_score)
            consistency_scores.append(c_score)

            field_results[fname] = FieldVerification(
                field_name=fname,
                verification_status=v_status,
                reasons=reasons,
                evidence_offsets=offsets,
                exact_substring=exact_sub,
                normalized_substring=norm_sub,
                source_section=parent_v.source_section,
                dimension_scores={"grounding": g_score, "consistency": c_score},
                suggested_status=suggested_status,
            )

        total_fields = max(1, len(self.schema.fields))
        missing_frac = len(extraction.missing_keys) / total_fields
        schema_score = max(0.0, 1.0 - missing_frac - (0.25 if extraction.duplicate_keys else 0.0))
        if any(f.startswith("parse_failed:") for f in extraction.validation_flags):
            schema_score = 0.0

        mean_grounding = sum(grounding_scores) / len(grounding_scores) if grounding_scores else 1.0
        mean_consistency = sum(consistency_scores) / len(consistency_scores) if consistency_scores else 1.0
        # Slight completeness bonus when verified claims exist vs vacuous all-unknown output
        verified_claims = sum(
            1 for fv in field_results.values() if fv.verification_status == VerificationStatus.VERIFIED
        )
        rejected_claims = sum(
            1 for fv in field_results.values() if fv.verification_status == VerificationStatus.REJECTED
        )
        completeness_score = min(1.0, verified_claims / max(1.0, 4.0))

        overall = (
            0.25 * schema_score
            + 0.30 * mean_grounding
            + 0.35 * mean_consistency
            + 0.10 * completeness_score
        )
        valid = (schema_score >= 0.99) and (rejected_claims == 0) and (not node_order_violation)

        err_type: str | None = None
        if any(f == "parse_failed:truncated" for f in extraction.validation_flags):
            err_type = "truncated"
        elif any(f.startswith("parse_failed:") for f in extraction.validation_flags):
            err_type = "invalid_json"
        elif not extraction.schema_valid:
            err_type = "schema_error"
        elif rejected_claims > 0:
            err_type = "unsupported_or_inconsistent_claim"

        return VerificationResult(
            valid=valid,
            overall_score=round(overall, 4),
            dimension_scores={
                "schema": round(schema_score, 4),
                "grounding": round(mean_grounding, 4),
                "consistency": round(mean_consistency, 4),
                "completeness": round(completeness_score, 4),
                "active_claims": float(active_claims),
                "verified_claims": float(verified_claims),
                "rejected_claims": float(rejected_claims),
            },
            field_results=field_results,
            record_flags=record_flags,
            error_type=err_type,
            error_source="model" if err_type else None,
        )

    def annotate_record(self, extraction: ExtractionRecord, verification: VerificationResult) -> ExtractionRecord:
        """Attach per-field verification statuses, reasons, offsets, and scores non-destructively."""
        for fname, fv in verification.field_results.items():
            if fname in extraction.fields:
                ef = extraction.fields[fname]
                ef.verification_status = fv.verification_status
                ef.verification_reasons = list(fv.reasons)
                ef.verifier_scores = dict(fv.dimension_scores)
                if fv.evidence_offsets is not None:
                    ef.evidence_offsets = fv.evidence_offsets
                ef.exact_substring = fv.exact_substring
                ef.normalized_substring = fv.normalized_substring
        return extraction
