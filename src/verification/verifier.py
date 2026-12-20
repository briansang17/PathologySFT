"""Deterministic verifier for evidence-first pathology extraction.

Checks that every non-unknown claim's quotation exists in the source report and
supports the claimed value across: polarity, number and unit, measurement type,
anatomy, laterality, tumor/specimen association, and cross-section conflicts.
Returns `unverifiable` when support cannot be deterministically established.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from data.extract import normalize_report_text
from data.extract_v2 import (
    GRADE_DIFF_RE,
    SITE_PATTERNS,
    _classify_measurement,
    _section_for_offset,
    extract_report_v2,
    locate_sections,
)
from data.schema import FindingStatus
from interfaces.contracts import ExtractionV2Result, RetrievedChunk, VerifiedFieldResult

POLARITY_FIELDS = {"lymphovascular_invasion", "perineural_invasion", "margins", "lymph_nodes_positive"}

NEG_EVIDENCE_RE = re.compile(
    r"\b(?:negative|absent|not\s+identified|not\s+seen|uninvolved|free\s+of|clear|no\s+|without|none|benign)\b",
    re.I,
)
POS_EVIDENCE_RE = re.compile(
    r"\b(?:present|identified|positive|involved|metastatic|extends?\s+to|carcinoma\s+at)\b",
    re.I,
)
INDET_EVIDENCE_RE = re.compile(
    r"\b(?:equivocal|indeterminate|suspicious|cannot\s+be\s+(?:assessed|determined)|close)\b",
    re.I,
)
LATERALITY_TOKEN_RE = re.compile(r"\b(left|right|bilateral)\b", re.I)


def _find_quote_span(normalized: str, quote: str) -> Optional[tuple[int, int]]:
    """Locate `quote` inside `normalized` (exact first, then whitespace-collapsed)."""
    q = normalize_report_text(quote)
    if not q:
        return None
    idx = normalized.find(q)
    if idx >= 0:
        return idx, idx + len(q)
    # Case-insensitive exact fallback
    m = re.search(re.escape(q), normalized, re.I)
    if m:
        return m.span()
    # Whitespace-flexible match
    parts = [re.escape(tok) for tok in q.split()]
    if not parts:
        return None
    flex = re.compile(r"\s+".join(parts), re.I)
    m2 = flex.search(normalized)
    return m2.span() if m2 else None


def _nums_in_quote(quote: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", quote)]


def _check_polarity(field: str, status: FindingStatus, quote: str, value: Any) -> Optional[str]:
    low = quote.lower()
    if field == "lymph_nodes_positive":
        if status == FindingStatus.absent:
            # Must support 0 positive / negative / 0/N
            if re.search(r"\b0\s*(?:of|/)\s*\d+|\bzero\b", low) or NEG_EVIDENCE_RE.search(low):
                return None
            return "polarity_mismatch"
        if status == FindingStatus.present:
            if NEG_EVIDENCE_RE.search(low) and not POS_EVIDENCE_RE.search(low) and not re.search(r"\b[1-9]\d*\s*(?:of|/)\s*\d+", low):
                return "polarity_mismatch"
        return None

    has_indet = bool(INDET_EVIDENCE_RE.search(low))
    has_neg = bool(NEG_EVIDENCE_RE.search(low))
    has_pos = bool(POS_EVIDENCE_RE.search(low)) and not re.search(
        r"\b(?:no|not|negative\s+for|without|free\s+of)\b[^.]{0,24}\b(?:present|identified|positive)\b",
        low,
    )
    if status == FindingStatus.present:
        if has_indet and not has_pos:
            return "polarity_mismatch"
        if has_neg and not has_pos:
            return "polarity_mismatch"
        if not has_pos:
            return "insufficient_deterministic_support"
    elif status == FindingStatus.absent:
        if has_pos and not has_neg:
            return "polarity_mismatch"
        if not has_neg:
            return "insufficient_deterministic_support"
    elif status == FindingStatus.indeterminate:
        if not has_indet and not (has_pos and has_neg):
            return "insufficient_deterministic_support"
    return None


def _check_number_and_unit(
    field: str, status: FindingStatus, value: Any, unit: Optional[str], quote: str
) -> Optional[str]:
    if status not in {FindingStatus.present, FindingStatus.absent}:
        return None
    if field == "tumor_size":
        try:
            target = float(value)
        except (TypeError, ValueError):
            return "number_unit_mismatch"
        target_cm = target / 10.0 if (unit or "").lower() == "mm" else target
        candidate_cms: list[float] = []
        for m in re.finditer(
            r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)(?:\s*[x×]\s*(\d+(?:\.\d+)?))?\s*(cm|mm)\b",
            quote,
            re.I,
        ):
            dims = [float(m.group(1)), float(m.group(2))]
            if m.group(3):
                dims.append(float(m.group(3)))
            u = m.group(4).lower()
            for d in dims:
                candidate_cms.append(d / 10.0 if u == "mm" else d)
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(cm|mm)\b", quote, re.I):
            num = float(m.group(1))
            candidate_cms.append(num / 10.0 if m.group(2).lower() == "mm" else num)
        if not candidate_cms:
            nums = _nums_in_quote(quote)
            if any(abs(n - target) <= 0.05 for n in nums):
                return "insufficient_deterministic_support"
            return "number_unit_mismatch"
        if any(abs(q_cm - target_cm) <= 0.05 for q_cm in candidate_cms):
            return None
        return "number_unit_mismatch"

    if field in {"lymph_nodes_positive", "lymph_nodes_examined"}:
        if status == FindingStatus.absent and field == "lymph_nodes_positive":
            target_int = 0
        else:
            try:
                target_int = int(float(value))
            except (TypeError, ValueError):
                return "number_unit_mismatch"
        nums = [int(n) for n in _nums_in_quote(quote) if n.is_integer()]
        # Check word counts too
        from data.extract import WORD_COUNTS

        word_nums = [WORD_COUNTS[w] for w in re.findall(r"[a-z\-]+", quote.lower()) if w in WORD_COUNTS]
        all_ints = nums + word_nums
        if target_int == 0 and field == "lymph_nodes_positive" and NEG_EVIDENCE_RE.search(quote):
            if not all_ints or 0 in all_ints:
                return None
            # e.g. "11 lymph nodes negative" -> examined=11, pos=0
            if len(all_ints) == 1 and re.search(r"negative|benign|free", quote, re.I):
                return None
        # For slash/of pairs like "2/18" or "2 of 18": verify position matches field
        pair_m = re.search(r"(\d+)\s*(?:/|of)\s*(\d+)", quote, re.I)
        if pair_m:
            pos_q, exam_q = int(pair_m.group(1)), int(pair_m.group(2))
            if field == "lymph_nodes_positive" and target_int == pos_q:
                return None
            if field == "lymph_nodes_examined" and target_int == exam_q:
                return None
            return "number_unit_mismatch"
        if target_int in all_ints:
            return None
        return "number_unit_mismatch"

    if field == "histologic_grade":
        val_str = str(value or "").strip().lower()
        if val_str in {"1", "2", "3", "4"}:
            roman_map = {"1": "i", "2": "ii", "3": "iii", "4": "iv"}
            rom = roman_map[val_str]
            pat = re.compile(
                rf"(?:\bgrade\s*[:\-]?\s*(?:g)?(?:{val_str}|{rom})\b|\bG{val_str}\b|"
                rf"\b(?:{val_str}|{rom})\s*/\s*(?:3|4|iii|iv)\b)",
                re.I,
            )
            if pat.search(quote):
                return None
            # Check if quote mentions a DIFFERENT grade explicitly
            if re.search(r"\bgrade\s*[:\-]?\s*(?:[1-4]|i{1,3}|iv)\b|\bG[1-4]\b", quote, re.I):
                return "number_unit_mismatch"
            return "insufficient_deterministic_support"
        # Differentiation terminology (e.g. "moderately differentiated")
        if val_str and val_str in re.sub(r"[\s\-]+", " ", quote.lower()):
            return None
        if GRADE_DIFF_RE.search(quote):
            return "number_unit_mismatch"
        return "insufficient_deterministic_support"
    return None


def verify_field_extraction(
    field: str,
    candidate: dict[str, Any],
    report_text: str,
    retrieved_chunks: list[RetrievedChunk] | None = None,
    *,
    v2_result: Optional[ExtractionV2Result] = None,
) -> VerifiedFieldResult:
    """Verify one candidate field extraction against the normalized source report."""
    normalized = normalize_report_text(report_text)
    raw_status = str(candidate.get("status") or "unknown").lower()
    try:
        status = FindingStatus(raw_status)
    except ValueError:
        status = FindingStatus.unknown
    value = candidate.get("value")
    unit = candidate.get("unit")
    evidence = candidate.get("evidence")
    source_section = candidate.get("source_section")
    chunk_ids = [c.chunk_id for c in (retrieved_chunks or [])]

    if status == FindingStatus.unknown:
        return VerifiedFieldResult(
            field=field,
            status=FindingStatus.unknown,
            retrieved_chunk_ids=chunk_ids,
            verifier_status="abstained",
        )

    span = _find_quote_span(normalized, str(evidence or ""))
    if span is None:
        return VerifiedFieldResult(
            field=field,
            status=status,
            value=value,
            unit=unit,
            evidence=evidence,
            source_section=source_section,
            retrieved_chunk_ids=chunk_ids,
            verifier_status="rejected",
            verifier_reasons=["quote_missing"],
        )

    s_idx, e_idx = span
    exact_quote = normalized[s_idx:e_idx]
    spans = locate_sections(normalized)
    actual_sec = _section_for_offset(spans, s_idx)
    reasons: list[str] = []

    # 1. Cross-section / authoritative rule conflict check
    v2 = v2_result or extract_report_v2(normalized)
    v2_field = v2.fields.get(field)
    if v2_field is not None:
        if v2_field.status == FindingStatus.indeterminate and status != FindingStatus.indeterminate:
            reasons.append("cross_section_conflict")
        elif v2_field.evidence:
            v2_max_auth = max(
                _section_for_offset(spans, ev.char_start).authority for ev in v2_field.evidence
            )
            if actual_sec.authority < v2_max_auth and v2_field.status in {FindingStatus.present, FindingStatus.absent}:
                # Lower-authority quote contradicted by addendum / final diagnosis
                if v2_field.status != status or (
                    value is not None
                    and v2_field.normalized_value is not None
                    and str(value).lower() != str(v2_field.normalized_value).lower()
                ):
                    reasons.append("cross_section_conflict")

    # 2. Tumor size measurement-type check (reject specimen, DCIS, margin distance, tumor bed)
    if field == "tumor_size" and status == FindingStatus.present:
        explicit_lbl = bool(
            re.search(r"tumor\s+size|tumour\s+size|greatest\s+(?:tumor\s+)?(?:diameter|dimension)", exact_quote, re.I)
        )
        mtype = _classify_measurement(normalized, s_idx, e_idx, actual_sec, explicit_lbl)
        if mtype != "invasive_tumor":
            reasons.append("measurement_type_mismatch")

    # 3. Laterality & anatomy checks
    if field == "laterality" and status == FindingStatus.present:
        sides_in_quote = {m.group(1).lower() for m in LATERALITY_TOKEN_RE.finditer(exact_quote)}
        val_low = str(value or "").strip().lower()
        if not sides_in_quote:
            reasons.append("laterality_mismatch")
        elif val_low not in sides_in_quote:
            reasons.append("laterality_mismatch")
        elif len(sides_in_quote) > 1 and val_low != "bilateral":
            reasons.append("specimen_mismatch")

    if field == "primary_site" and status == FindingStatus.present:
        val_low = str(value or "").strip().lower()
        matched_sites = {
            canon
            for canon, pat, _aliases in SITE_PATTERNS
            if re.search(pat, exact_quote, re.I)
        }
        if matched_sites and val_low not in matched_sites:
            reasons.append("anatomy_mismatch")

    # 4. Polarity check
    if field in POLARITY_FIELDS:
        pol_err = _check_polarity(field, status, exact_quote, value)
        if pol_err:
            reasons.append(pol_err)

    # 5. Number & unit check
    if field in {"tumor_size", "lymph_nodes_positive", "lymph_nodes_examined", "histologic_grade"}:
        num_err = _check_number_and_unit(field, status, value, unit, exact_quote)
        if num_err:
            reasons.append(num_err)

    # 6. Pathologic stage check (must contain stage group, not bare T/N)
    if field == "pathologic_stage" and status == FindingStatus.present:
        if not re.search(r"\bstage\b", exact_quote, re.I):
            reasons.append("insufficient_deterministic_support")
        elif str(value or "").strip().upper() not in exact_quote.upper():
            reasons.append("number_unit_mismatch")

    hard_rejects = {
        "quote_missing",
        "polarity_mismatch",
        "number_unit_mismatch",
        "measurement_type_mismatch",
        "laterality_mismatch",
        "anatomy_mismatch",
        "specimen_mismatch",
        "cross_section_conflict",
    }
    if any(r in hard_rejects for r in reasons):
        return VerifiedFieldResult(
            field=field,
            status=status,
            value=value,
            unit=unit,
            evidence=exact_quote,
            source_section=actual_sec.name,
            retrieved_chunk_ids=chunk_ids,
            verifier_status="rejected",
            verifier_reasons=sorted(set(reasons)),
        )

    if "insufficient_deterministic_support" in reasons:
        return VerifiedFieldResult(
            field=field,
            status=status,
            value=value,
            unit=unit,
            evidence=exact_quote,
            source_section=actual_sec.name,
            retrieved_chunk_ids=chunk_ids,
            verifier_status="unverifiable",
            verifier_reasons=["insufficient_deterministic_support"],
        )

    return VerifiedFieldResult(
        field=field,
        status=status,
        value=value,
        unit=unit,
        evidence=exact_quote,
        source_section=actual_sec.name,
        retrieved_chunk_ids=chunk_ids,
        verifier_status="verified",
        verifier_reasons=[],
    )


def verify_extraction_bundle(
    candidates: dict[str, dict[str, Any]],
    report_text: str,
    chunks_by_field: dict[str, list[RetrievedChunk]] | None = None,
) -> dict[str, VerifiedFieldResult]:
    """Verify all candidate fields in a single extraction output."""
    normalized = normalize_report_text(report_text)
    v2 = extract_report_v2(normalized)
    out: dict[str, VerifiedFieldResult] = {}
    for field, cand in candidates.items():
        if not isinstance(cand, dict):
            cand = {"status": "unknown"}
        out[field] = verify_field_extraction(
            field,
            cand,
            normalized,
            (chunks_by_field or {}).get(field),
            v2_result=v2,
        )
    return out
