"""Evidence Grounding Verifier (`V2`): full-sentence context, numeric dimensions, and paired-organ grounding.

Inspects the source `report_text` around each extracted quote's `(char_start, char_end)`
offsets to catch subtle grounding failures missed by isolated substring checks:
  1. Truncated-quote negation inversions (e.g., quoting `'SURGICAL RESECTION MARGINS'`
     while omitting `'ARE NEGATIVE'` immediately following in the same sentence).
  2. Multi-dimensional tumor measurements where a minor axis (`0.7` in `6 x 3 x 0.7 cm`)
     was extracted instead of the greatest dimension (`6.0 cm`).
  3. Differentiation-word vs numeric grade contradictions (`'Moderately differentiated'`
     paired with `grade='3'` instead of `'2'`).
  4. Non-paired GI/hepatobiliary sub-region quotes (`'Right lobe liver'`,
     `'right hemicolectomy'`, `'left gastric'`) mis-claimed as paired-organ `laterality`.
  5. Bare TNM descriptors (`'pT2'`, `'pT1b'`) mis-claimed as AJCC `pathologic_stage`.

NEVER accesses gold labels.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.tasks.pathology import load_schema_spec
    from tts.verifiers.evidence_grounder import EvidenceGrounder
    print(EvidenceGrounder(load_schema_spec()))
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
from tts.verifiers.matching import locate_evidence_span

_UNPAIRED_LATERALITY_CONTEXT_RE = re.compile(
    r"\b(?:hemicolectomy|colectomy|colon|cecum|rectum|sigmoid|esophag\w*|gastric|stomach|"
    r"liver|hepatectomy|hepatic|lobe\s+of\s+(?:the\s+)?liver|gallbladder|pancrea\w*|duoden\w*)\b",
    re.I,
)
_PAIRED_ORGAN_RE = re.compile(
    r"\b(?:breast|mastectomy|lumpectomy|lung|lobectomy\s+of\s+lung|kidney|renal|nephrectomy|"
    r"ovary|ovarian|salpingo-oophorectomy|testis|testicular|orchiectomy|adrenal|parotid|tonsil|ureter)\b",
    re.I,
)
_VALID_STAGE_GROUP_RE = re.compile(
    r"^(?:0|I|IA|IA1|IA2|IB|IB1|IB2|IC|II|IIA|IIA1|IIA2|IIB|IIC|III|IIIA|IIIB|IIIC|IIIC1|IIIC2|IV|IVA|IVB|IVC)$",
    re.I,
)
_BARE_TNM_RE = re.compile(r"^[CPYRM]?T[0-4ISX][A-D]?(?:\s*[CPYRM]?N[0-3X][A-C]?)?(?:\s*[CPYRM]?M[0-1X][A-C]?)?$", re.I)
_MULTI_DIM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)(?:\s*[x×]\s*(\d+(?:\.\d+)?))?\s*(cm|mm)\b",
    re.I,
)
_SENTENCE_NEGATION_AFTER_QUOTE_RE = re.compile(
    r"^\s*(?:\([^)]{0,80}\)\s*)?[.\s]*(?:are|is|were|was)?\s*(?:all\s+)?"
    r"(?:negative|uninvolved|free\s+of\s+(?:tumor|neoplastic|carcinoma|malignancy)|not\s+(?:identified|involved|seen|present)|clear)\b",
    re.I,
)
_NOT_SPECIFIED_QUOTE_RE = re.compile(
    r"\b(?:not\s+specified|not\s+stated|not\s+reported|cannot\s+be\s+assessed|unknown|n/?a)\b",
    re.I,
)
_DIFF_GRADE_MAP = {
    "well differentiated": "1",
    "well-differentiated": "1",
    "moderately differentiated": "2",
    "moderately-differentiated": "2",
    "poorly differentiated": "3",
    "poorly-differentiated": "3",
    "undifferentiated": "4",
}


def _token_jaccard_best_window(report_text: str, quote: str) -> float:
    """Compute maximum word-token overlap ratio of `quote` against sliding windows in `report_text`."""
    q_toks = [t for t in re.findall(r"[a-z0-9]+", (quote or "").lower()) if t]
    if not q_toks:
        return 0.0
    r_toks = [t for t in re.findall(r"[a-z0-9]+", report_text.lower()) if t]
    if not r_toks:
        return 0.0
    q_set = set(q_toks)
    w = min(len(r_toks), max(len(q_toks) + 4, 6))
    best = 0.0
    step = max(1, len(q_toks) // 2)
    for i in range(0, max(1, len(r_toks) - w + 1), step):
        win_set = set(r_toks[i : i + w])
        overlap = len(q_set & win_set) / len(q_set)
        if overlap > best:
            best = overlap
            if best >= 0.99:
                break
    return round(best, 4)


class EvidenceGrounder(Verifier):
    """Contextual evidence grounding verifier (`V2`, zero LLM calls, zero gold access)."""

    name = "evidence_grounder"

    def __init__(self, schema: SchemaSpec, *, fuzzy_min_overlap: float = 0.75) -> None:
        """Initialize with schema specification and fuzzy token-overlap threshold."""
        self.schema = schema
        self.fuzzy_min_overlap = float(fuzzy_min_overlap)

    def verify(self, extraction: ExtractionRecord, report_text: str) -> VerificationResult:
        """Verify contextual grounding of every extracted claim in `report_text`."""
        field_results: dict[str, FieldVerification] = {}
        record_flags: list[str] = []
        scores: list[float] = []
        rejected_n = 0
        verified_n = 0

        report_has_paired_organ = bool(_PAIRED_ORGAN_RE.search(report_text))

        for fname in self.schema.field_names:
            ef = extraction.fields.get(fname)
            if ef is None or ef.status == ExtractionStatus.NOT_REPORTED:
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.ABSTAINED,
                    dimension_scores={"span_match": 1.0, "context_support": 1.0},
                )
                continue

            reasons: list[str] = []
            suggested: ExtractionStatus | None = None
            quote = ef.evidence_text or ""
            offsets, exact_sub, norm_sub = locate_evidence_span(report_text, quote)
            fuzzy_ov = 1.0 if norm_sub else _token_jaccard_best_window(report_text, quote)

            if not quote.strip():
                reasons.append("quote_missing")
            elif not norm_sub and fuzzy_ov < self.fuzzy_min_overlap:
                reasons.append("quote_not_grounded_in_report")

            # Surrounding sentence context when span is found
            before_ctx = ""
            after_ctx = ""
            full_window = quote
            if offsets is not None:
                s, e = offsets
                before_ctx = report_text[max(0, s - 80) : s]
                after_ctx = report_text[e : min(len(report_text), e + 90)]
                full_window = report_text[max(0, s - 60) : min(len(report_text), e + 80)]

            # 1. Explicit "Not specified" / "Unknown" quote claimed as PRESENT or ABSENT
            if quote and _NOT_SPECIFIED_QUOTE_RE.search(quote):
                reasons.append("quote_states_not_specified")
                suggested = ExtractionStatus.NOT_REPORTED

            # 2. Truncated-quote trailing negation (e.g., "MARGINS (PROXIMAL...)" + "ARE NEGATIVE")
            if (
                fname in {"margins", "lymphovascular_invasion", "perineural_invasion"}
                and ef.status == ExtractionStatus.PRESENT
                and after_ctx
                and _SENTENCE_NEGATION_AFTER_QUOTE_RE.search(after_ctx)
            ):
                reasons.append("context_trailing_negation_contradicts_present")
                suggested = ExtractionStatus.ABSENT

            # 3. Paired-organ laterality rule (SEER/AJCC clinical standard)
            if fname == "laterality" and ef.status == ExtractionStatus.PRESENT:
                if _UNPAIRED_LATERALITY_CONTEXT_RE.search(full_window) and not _PAIRED_ORGAN_RE.search(full_window):
                    reasons.append("unpaired_organ_subregion_not_cancer_laterality")
                    suggested = ExtractionStatus.NOT_REPORTED
                elif not report_has_paired_organ and _UNPAIRED_LATERALITY_CONTEXT_RE.search(report_text):
                    reasons.append("report_is_unpaired_organ_site")
                    suggested = ExtractionStatus.NOT_REPORTED

            # 4. Pathologic stage must be AJCC stage group, not bare pT/pN
            if fname == "pathologic_stage" and ef.status == ExtractionStatus.PRESENT:
                sval = str(ef.normalized_value or ef.raw_value or "").strip().upper()
                if _BARE_TNM_RE.match(sval) or not _VALID_STAGE_GROUP_RE.match(sval):
                    reasons.append("bare_tnm_not_stage_group")
                    suggested = ExtractionStatus.NOT_REPORTED

            # 5. Multi-dimensional tumor size must match greatest dimension, not minor axis
            if fname == "tumor_size" and ef.status == ExtractionStatus.PRESENT and isinstance(ef.normalized_value, (int, float)):
                m_dim = _MULTI_DIM_RE.search(full_window)
                if m_dim:
                    dims = [float(m_dim.group(1)), float(m_dim.group(2))]
                    if m_dim.group(3):
                        dims.append(float(m_dim.group(3)))
                    unit_m = m_dim.group(4).lower()
                    max_cm = max(d / 10.0 if unit_m == "mm" else d for d in dims)
                    if abs(float(ef.normalized_value) - max_cm) > 0.2 and any(
                        abs(float(ef.normalized_value) - (d / 10.0 if unit_m == "mm" else d)) <= 0.05
                        for d in dims
                    ):
                        reasons.append("minor_dimension_extracted_instead_of_greatest")

            # 6. Grade vs differentiation phrase consistency
            if fname == "histologic_grade" and ef.status == ExtractionStatus.PRESENT:
                q_low = quote.lower()
                for phrase, expected_g in _DIFF_GRADE_MAP.items():
                    if phrase in q_low and str(ef.normalized_value) != expected_g:
                        # Only flag if the explicit expected/other numeric grade isn't overriding it
                        if not re.search(rf"\b(?:grade|g)\s*{re.escape(str(ef.normalized_value))}\b", q_low):
                            reasons.append(f"differentiation_grade_mismatch:expected_{expected_g}")

            span_score = 1.0 if exact_sub else (0.9 if norm_sub else round(0.6 * fuzzy_ov, 4))
            if reasons:
                v_status = VerificationStatus.REJECTED
                ctx_score = 0.0
                rejected_n += 1
                record_flags.extend(f"{fname}:{r}" for r in reasons)
            elif not norm_sub:
                v_status = VerificationStatus.UNVERIFIABLE
                ctx_score = 0.5
            else:
                v_status = VerificationStatus.VERIFIED
                ctx_score = 1.0
                verified_n += 1

            comb = round(0.45 * span_score + 0.55 * ctx_score, 4)
            scores.append(comb)
            field_results[fname] = FieldVerification(
                field_name=fname,
                verification_status=v_status,
                reasons=reasons,
                evidence_offsets=offsets,
                exact_substring=exact_sub,
                normalized_substring=norm_sub,
                dimension_scores={
                    "span_match": span_score,
                    "fuzzy_token_overlap": fuzzy_ov,
                    "context_support": ctx_score,
                    "combined_grounding": comb,
                },
                suggested_status=suggested,
            )

        mean_score = sum(scores) / len(scores) if scores else 1.0
        return VerificationResult(
            valid=(rejected_n == 0),
            overall_score=round(mean_score, 4),
            dimension_scores={
                "grounding_mean": round(mean_score, 4),
                "verified_claims": float(verified_n),
                "rejected_claims": float(rejected_n),
            },
            field_results=field_results,
            record_flags=record_flags,
            error_type="grounding_violation" if rejected_n > 0 else None,
            error_source="model" if rejected_n > 0 else None,
        )
