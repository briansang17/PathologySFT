"""Cross-field clinical & physiological ConsistencyChecker and CompositeVerifier.

Checks inter-field invariants across an `ExtractionRecord` (without gold access):
  * `lymph_nodes_positive <= lymph_nodes_examined` and `0 <-> ABSENT` consistency
  * Paired-organ consistency between `primary_site`/`cancer_type` and `laterality`
  * Stage I vs positive lymph nodes (`lymph_nodes_positive >= 4` cannot be `Stage I`/`IA`)
  * `CompositeVerifier`: merges `DeterministicValidator` (`V1`), `EvidenceGrounder` (`V2`),
    and `ConsistencyChecker` into a unified `VerificationResult` for `S2`–`S8`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.tasks.pathology import load_schema_spec
    from tts.verifiers.consistency_checker import CompositeVerifier
    print(CompositeVerifier(load_schema_spec()))
    "
"""

from __future__ import annotations

import re

from tts.schemas import (
    ExtractionRecord,
    ExtractionStatus,
    FieldVerification,
    VerificationResult,
    VerificationStatus,
)
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.base import Verifier
from tts.verifiers.deterministic_validator import DeterministicValidator
from tts.verifiers.evidence_grounder import EvidenceGrounder

_UNPAIRED_SITE_RE = re.compile(
    r"\b(?:colon|colorectal|rectum|rectal|cecum|sigmoid|stomach|gastric|esophagus|esophageal|"
    r"liver|hepatic|hepatocellular|gallbladder|pancreas|pancreatic|duodenum|prostate|uterus|cervix|bladder|thyroid)\b",
    re.I,
)
_PAIRED_SITE_RE = re.compile(
    r"\b(?:breast|lung|pulmonary|kidney|renal|ovary|ovarian|testis|adrenal|parotid|tonsil|ureter)\b",
    re.I,
)


class ConsistencyChecker(Verifier):
    """Cross-field physiological and oncologic consistency checker (zero LLM calls)."""

    name = "consistency_checker"

    def __init__(self, schema: SchemaSpec) -> None:
        """Bind checker to extraction SchemaSpec."""
        self.schema = schema

    def verify(self, extraction: ExtractionRecord, report_text: str) -> VerificationResult:
        """Check multi-field clinical invariants across `extraction.fields`."""
        flags: list[str] = []
        field_penalties: dict[str, list[str]] = {f: [] for f in self.schema.field_names}

        pos = extraction.fields.get("lymph_nodes_positive")
        exam = extraction.fields.get("lymph_nodes_examined")
        stage = extraction.fields.get("pathologic_stage")
        lat = extraction.fields.get("laterality")
        site = extraction.fields.get("primary_site")
        ctype = extraction.fields.get("cancer_type")
        hist = extraction.fields.get("histology")

        # 1. Node count ordering: positive <= examined
        if (
            pos
            and exam
            and pos.status in {ExtractionStatus.PRESENT, ExtractionStatus.ABSENT}
            and exam.status == ExtractionStatus.PRESENT
            and isinstance(pos.normalized_value, int)
            and isinstance(exam.normalized_value, int)
        ):
            if exam.normalized_value == 0 and pos.normalized_value > 0:
                flags.append("nodes_positive_with_zero_examined")
                field_penalties["lymph_nodes_positive"].append("nodes_positive_with_zero_examined")
            elif pos.normalized_value > exam.normalized_value:
                flags.append("lymph_nodes_positive_exceeds_examined")
                field_penalties["lymph_nodes_positive"].append("positive_exceeds_examined")
                field_penalties["lymph_nodes_examined"].append("positive_exceeds_examined")

        # 2. Unpaired primary site / hepatocellular histology vs laterality
        site_blob = " ".join(
            str(x.normalized_value or x.raw_value or "")
            for x in (site, ctype, hist)
            if x is not None and x.status == ExtractionStatus.PRESENT
        )
        if (
            lat is not None
            and lat.status == ExtractionStatus.PRESENT
            and _UNPAIRED_SITE_RE.search(site_blob)
            and not _PAIRED_SITE_RE.search(site_blob)
        ):
            flags.append("laterality_claimed_for_unpaired_primary_site")
            field_penalties["laterality"].append("laterality_claimed_for_unpaired_primary_site")

        # 3. Stage I vs N2+ heavy nodal metastasis inconsistency
        if (
            stage is not None
            and stage.status == ExtractionStatus.PRESENT
            and pos is not None
            and pos.status == ExtractionStatus.PRESENT
            and isinstance(pos.normalized_value, int)
        ):
            st_val = str(stage.normalized_value or "").upper()
            if st_val in {"0", "I", "IA", "IB"} and pos.normalized_value >= 4:
                flags.append("stage_i_incompatible_with_4plus_positive_nodes")
                field_penalties["pathologic_stage"].append("stage_node_inconsistency")

        field_results: dict[str, FieldVerification] = {}
        rejected = 0
        for fname in self.schema.field_names:
            ef = extraction.fields.get(fname)
            if ef is None or ef.status == ExtractionStatus.NOT_REPORTED:
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.ABSTAINED,
                    dimension_scores={"cross_field_consistency": 1.0},
                )
                continue
            reasons = field_penalties[fname]
            if reasons:
                rejected += 1
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.REJECTED,
                    reasons=reasons,
                    dimension_scores={"cross_field_consistency": 0.0},
                    suggested_status=ExtractionStatus.NOT_REPORTED,
                )
            else:
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.VERIFIED,
                    dimension_scores={"cross_field_consistency": 1.0},
                )

        score = max(0.0, 1.0 - 0.25 * len(flags))
        return VerificationResult(
            valid=(rejected == 0),
            overall_score=round(score, 4),
            dimension_scores={"cross_field_consistency": round(score, 4)},
            field_results=field_results,
            record_flags=flags,
            error_type="cross_field_inconsistency" if rejected > 0 else None,
            error_source="model" if rejected > 0 else None,
        )


class CompositeVerifier(Verifier):
    """Combines `DeterministicValidator` (`V1`), `EvidenceGrounder` (`V2`), and `ConsistencyChecker`."""

    name = "composite_v1_v2"

    def __init__(self, schema: SchemaSpec) -> None:
        """Initialize constituent deterministic + grounding + consistency verifiers."""
        self.schema = schema
        self.v1 = DeterministicValidator(schema)
        self.v2 = EvidenceGrounder(schema)
        self.cc = ConsistencyChecker(schema)

    def verify(self, extraction: ExtractionRecord, report_text: str) -> VerificationResult:
        """Merge per-field statuses, reasons, suggested statuses, and dimensional scores."""
        r1 = self.v1.verify(extraction, report_text)
        r2 = self.v2.verify(extraction, report_text)
        rc = self.cc.verify(extraction, report_text)

        merged_fields: dict[str, FieldVerification] = {}
        rejected_n = 0
        verified_n = 0

        for fname in self.schema.field_names:
            f1 = r1.field_results[fname]
            f2 = r2.field_results[fname]
            fc = rc.field_results[fname]

            if f1.verification_status == VerificationStatus.ABSTAINED:
                merged_fields[fname] = f1
                continue

            reasons = sorted(set(f1.reasons + f2.reasons + fc.reasons))
            statuses = {f1.verification_status, f2.verification_status, fc.verification_status}
            if VerificationStatus.REJECTED in statuses:
                vst = VerificationStatus.REJECTED
                rejected_n += 1
            elif VerificationStatus.UNVERIFIABLE in statuses:
                vst = VerificationStatus.UNVERIFIABLE
            else:
                vst = VerificationStatus.VERIFIED
                verified_n += 1

            suggested = f2.suggested_status or f1.suggested_status or fc.suggested_status
            dim = {**f1.dimension_scores, **f2.dimension_scores, **fc.dimension_scores}
            merged_fields[fname] = FieldVerification(
                field_name=fname,
                verification_status=vst,
                reasons=reasons,
                evidence_offsets=f2.evidence_offsets or f1.evidence_offsets,
                exact_substring=f1.exact_substring or f2.exact_substring,
                normalized_substring=f1.normalized_substring or f2.normalized_substring,
                source_section=f1.source_section,
                dimension_scores=dim,
                suggested_status=suggested,
            )

        overall = round(0.45 * r1.overall_score + 0.40 * r2.overall_score + 0.15 * rc.overall_score, 4)
        all_flags = list(dict.fromkeys(r1.record_flags + r2.record_flags + rc.record_flags))
        valid = r1.valid and r2.valid and rc.valid
        err = r1.error_type or r2.error_type or rc.error_type

        return VerificationResult(
            valid=valid,
            overall_score=overall,
            dimension_scores={
                **r1.dimension_scores,
                **r2.dimension_scores,
                **rc.dimension_scores,
                "composite_verified_claims": float(verified_n),
                "composite_rejected_claims": float(rejected_n),
            },
            field_results=merged_fields,
            record_flags=all_flags,
            error_type=err,
            error_source="model" if err else None,
        )

    def annotate_record(self, extraction: ExtractionRecord, verification: VerificationResult) -> ExtractionRecord:
        """Attach merged verification metadata onto `extraction.fields`."""
        return self.v1.annotate_record(extraction, verification)
