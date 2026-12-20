"""Versioned deterministic pathology extractor v2 with lossless sections, qualifiers, and evidence spans.

Preserves `src/data/extract.py` untouched for baseline reproducibility.
Never maps differentiation words ("moderately differentiated") to numeric grades,
never infers stage groups from separate T/N statements, and attaches exact
character-indexed `EvidenceRecord` spans to every non-unknown field.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from data.extract import (
    HISTOLOGY_PATTERNS,
    LVI_INDETERMINATE,
    LVI_INVASION,
    LVI_NAME,
    LVI_NEGATIVE,
    LVI_POSITIVE,
    PNI_INDETERMINATE,
    PNI_NEGATIVE,
    PNI_POSITIVE,
    ROMAN,
    SITE_PATTERNS,
    WORD_COUNTS,
    normalize_report_text,
)
from data.schema import FIELD_NAMES, FindingStatus
from interfaces.contracts import EvidenceRecord, ExtractionV2Result, FieldExtractionV2

# ---------------------------------------------------------------------------
# Lossless Section Locator
# ---------------------------------------------------------------------------

SECTION_HEADER_RE = re.compile(
    r"(?im)(?:^|(?<=\n)|(?<=\.\s)|(?<=;\s))"
    r"(?P<header>"
    r"addendum(?:\s+(?:report|diagnosis|note|\d+))?|"
    r"amended(?:\s+(?:report|diagnosis))?|"
    r"synoptic(?:\s+(?:report|summary|comment))?|"
    r"pathologic(?:al)?\s+stag(?:ing|e)|"
    r"final(?:\s+pathologic)?\s+diagnosis|"
    r"microscopic(?:\s+(?:description|diagnosis|examination))?|"
    r"gross(?:\s+(?:description|examination))?|"
    r"frozen\s+section(?:\s+diagnosis)?|"
    r"specimens?\s+(?:submitted|received)|"
    r"clinical\s+(?:diagnosis(?:\s*(?:&|and)\s*history)?|history|information)|"
    r"comment|"
    r"diagnosis"
    r")\s*(?::|(?<=ADDENDUM)\.(?=\s)|(?<=FINAL DIAGNOSIS)\.(?=\s)|(?<=GROSS DESCRIPTION)\.(?=\s)|(?<=MICROSCOPIC DESCRIPTION)\.(?=\s)|(?<=MICROSCOPIC EXAMINATION)\.(?=\s)|(?<=PATHOLOGIC STAGE)\.(?=\s)|(?<=SYNOPTIC REPORT)\.(?=\s)|(?<=CLINICAL HISTORY)\.(?=\s)|(?<=SPECIMENS SUBMITTED)\.(?=\s))"
)

STANDALONE_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?P<header>"
    r"addendum(?:\s+(?:report|diagnosis|note|\d+))?|"
    r"amended(?:\s+(?:report|diagnosis))?|"
    r"synoptic(?:\s+(?:report|summary|comment))?|"
    r"pathologic(?:al)?\s+stag(?:ing|e)|"
    r"final(?:\s+pathologic)?\s+diagnosis|"
    r"microscopic(?:\s+(?:description|diagnosis|examination))?|"
    r"gross(?:\s+(?:description|examination))?|"
    r"frozen\s+section(?:\s+diagnosis)?|"
    r"specimens?\s*(?:submitted|received)?|"
    r"clinical\s+(?:diagnosis(?:\s*(?:&|and)\s*history)?|history|information)|"
    r"comment|"
    r"diagnosis"
    r")[ \t]*:?[ \t]*$"
)

SECTION_AUTHORITY: dict[str, int] = {
    "addendum": 4,
    "amended": 4,
    "synoptic": 3,
    "final_diagnosis": 3,
    "pathologic_staging": 3,
    "diagnosis": 3,
    "microscopic": 2,
    "gross_description": 1,
    "body": 1,
    "comment": 1,
    "preamble": 1,
    "frozen_section": 0,
    "specimens_submitted": 0,
    "clinical_history": 0,
}


@dataclass(frozen=True)
class SectionSpan:
    """Contiguous slice of the normalized report with canonical section name."""

    name: str
    char_start: int
    char_end: int
    text: str

    @property
    def authority(self) -> int:
        return SECTION_AUTHORITY.get(self.name, 1)


def _canonical_section_name(raw_header: str) -> str:
    low = re.sub(r"[^a-z0-9]+", " ", raw_header.lower()).strip()
    if low.startswith("addendum"):
        return "addendum"
    if low.startswith("amended"):
        return "amended"
    if low.startswith("synoptic"):
        return "synoptic"
    if low.startswith("pathologic"):
        return "pathologic_staging"
    if low.startswith("final"):
        return "final_diagnosis"
    if low.startswith("microscopic"):
        return "microscopic"
    if low.startswith("gross"):
        return "gross_description"
    if low.startswith("frozen"):
        return "frozen_section"
    if low.startswith("specimen"):
        return "specimens_submitted"
    if low.startswith("clinical"):
        return "clinical_history"
    if low.startswith("comment"):
        return "comment"
    if low == "diagnosis":
        return "diagnosis"
    return re.sub(r"[^a-z0-9]+", "_", low).strip("_") or "body"


def locate_sections(normalized: str) -> list[SectionSpan]:
    """Split normalized report text into contiguous lossless SectionSpans."""
    if not normalized:
        return []
    matches_by_start: dict[int, re.Match[str]] = {}
    for pattern in (STANDALONE_HEADER_RE, SECTION_HEADER_RE):
        for match in pattern.finditer(normalized):
            pos = match.start()
            existing = matches_by_start.get(pos)
            if existing is None or match.end() > existing.end():
                matches_by_start[pos] = match
    ordered = [matches_by_start[pos] for pos in sorted(matches_by_start)]
    # Remove overlapping header matches (e.g. "FINAL DIAGNOSIS:" vs inner "DIAGNOSIS:")
    filtered: list[re.Match[str]] = []
    last_end = -1
    for match in ordered:
        if match.start() < last_end:
            continue
        filtered.append(match)
        last_end = match.end()

    if not filtered:
        return [SectionSpan(name="body", char_start=0, char_end=len(normalized), text=normalized)]

    spans: list[SectionSpan] = []
    if filtered[0].start() > 0:
        spans.append(
            SectionSpan(
                name="preamble",
                char_start=0,
                char_end=filtered[0].start(),
                text=normalized[: filtered[0].start()],
            )
        )
    for idx, match in enumerate(filtered):
        end = filtered[idx + 1].start() if idx + 1 < len(filtered) else len(normalized)
        sec_name = _canonical_section_name(match.group("header"))
        spans.append(
            SectionSpan(
                name=sec_name,
                char_start=match.start(),
                char_end=end,
                text=normalized[match.start() : end],
            )
        )
    return spans


def _section_for_offset(spans: list[SectionSpan], offset: int) -> SectionSpan:
    for span in spans:
        if span.char_start <= offset < span.char_end:
            return span
    return spans[-1]


def _make_evidence(
    normalized: str, spans: list[SectionSpan], start: int, end: int, rule_id: str
) -> EvidenceRecord:
    quote = normalized[start:end]
    sec = _section_for_offset(spans, start)
    return EvidenceRecord(
        quote=quote,
        char_start=start,
        char_end=end,
        source_section=sec.name,
        rule_id=rule_id,
    )


def _rank_candidates_by_section(
    candidates: list[tuple[Any, SectionSpan]],
) -> tuple[list[tuple[Any, SectionSpan]], int]:
    """Keep the highest-authority tier present (excluding clinical_history when higher tiers exist)."""
    if not candidates:
        return [], 0
    max_auth = max(sec.authority for _item, sec in candidates)
    # Only tier 4 (addendum/amended) automatically overrides tier 3 (final_diagnosis/synoptic)
    # if the addendum explicitly mentions the field; otherwise group >=2 together if max_auth >=2
    if max_auth == 4:
        return [(item, sec) for item, sec in candidates if sec.authority == 4], 4
    if max_auth >= 3:
        return [(item, sec) for item, sec in candidates if sec.authority >= 3], 3
    if max_auth >= 1:
        return [(item, sec) for item, sec in candidates if sec.authority >= 1], max_auth
    return candidates, 0


# ---------------------------------------------------------------------------
# Grade Extraction (Explicit Only, Preserving Differentiation Terminology)
# ---------------------------------------------------------------------------

GRADE_EXPLICIT_PATTERNS = [
    re.compile(
        r"\bnottingham(?:\s+(?:histologic|combined))?\s+grade\s*[:\-]?\s*"
        r"(?:(?:well|moderately|poorly)\s+differentiated\s*\(?\s*)?"
        r"(?:grade\s*|g)?([1-4]|iv|iii|ii|i)\b(?:\s*(?:of|/)\s*(?:iv|4|iii|3))?\)?",
        re.I,
    ),
    re.compile(
        r"(?:fuhrman(?:'s|’s)?\s+|who\s+|edmondson(?:[\s\-]+steiner)?\s+|figo\s+|"
        r"histologic(?:al)?\s+|nuclear\s+)?"
        r"grade\s*[:\-]?\s*(?:is\s+)?(?:tumor\s+)?(?:nuclear\s+)?(?:grade\s*)?"
        r"(?:g)?([1-4]|iv|iii|ii|i)\b(?:\s*(?:of|/)\s*(?:iv|4|iii|3))?",
        re.I,
    ),
    re.compile(r"\bG([1-4])\b"),
]

GRADE_DIFF_RE = re.compile(
    r"\b(well[\s\-]+to[\s\-]+moderately\s+differentiated|"
    r"moderately[\s\-]+to[\s\-]+poorly\s+differentiated|"
    r"well[\s\-]+differentiated|"
    r"moderately\s+differentiated|"
    r"poorly\s+differentiated|"
    r"undifferentiated|"
    r"high[\s\-]+grade|"
    r"low[\s\-]+grade|"
    r"intermediate[\s\-]+grade)\b",
    re.I,
)

GRADE_EXCLUDE_BEFORE_RE = re.compile(
    r"(?:section\s+code|block|cassette|slide|part|specimen|jar|container|pqri\s+category)\s*[:\-]?\s*$",
    re.I,
)
GRADE_INSITU_CONTEXT_RE = re.compile(
    r"\b(?:dcis|lcis|ductal\s+carcinoma\s+in[\s\-]*situ|lobular\s+carcinoma\s+in[\s\-]*situ|"
    r"intraductal(?:\s+component)?|in[\s\-]*situ)\b",
    re.I,
)
GRADE_SCORE_CONTEXT_RE = re.compile(
    r"(?:nottingham|bloom[\s\-]*richardson|gleason)\s+score", re.I
)


def _norm_grade_token(token: str) -> Optional[str]:
    low = (token or "").strip().lower()
    if low in ROMAN:
        return ROMAN[low]
    if low in {"1", "2", "3", "4"}:
        return low
    return None


def _extract_grade(
    normalized: str, spans: list[SectionSpan], rules_fired: list[str]
) -> FieldExtractionV2:
    explicit_hits: list[tuple[dict[str, Any], SectionSpan]] = []
    seen_spans: set[tuple[int, int]] = set()

    for idx, pattern in enumerate(GRADE_EXPLICIT_PATTERNS):
        for match in pattern.finditer(normalized):
            span = match.span()
            if any(not (span[1] <= s or span[0] >= e) for s, e in seen_spans):
                continue
            before = normalized[max(0, match.start() - 35) : match.start()]
            if GRADE_EXCLUDE_BEFORE_RE.search(before):
                continue
            # Avoid Nottingham score: 6 or Bloom-Richardson grade 9 (sum of scores 3..9)
            if idx == 1 and re.search(r"(?:modified\s+)?bloom[\s\-]*richardson", before, re.I):
                # Only allow 1-3 for Bloom-Richardson grade if score isn't > 4; digit group already [1-4]
                pass
            if GRADE_SCORE_CONTEXT_RE.search(before[-25:]):
                continue
            # For standalone G1-G4, reject if preceded by stage/TNM/category/letter-code or in slide labels
            if idx == 2:
                prev_char = normalized[match.start() - 1] if match.start() > 0 else " "
                if prev_char.isalnum():
                    continue
                if re.search(r"(?:stage|category|slide|block|cassette|code)\s*[:\-]?\s*$", before, re.I):
                    continue
            norm_val = _norm_grade_token(match.group(1))
            if norm_val is None:
                continue
            sec = _section_for_offset(spans, match.start())
            ctx = normalized[max(0, match.start() - 60) : min(len(normalized), match.end() + 45)]
            is_insitu = bool(GRADE_INSITU_CONTEXT_RE.search(ctx)) and not re.search(
                r"\binvasive\b|\binfiltrating\b", ctx, re.I
            )
            seen_spans.add(span)
            explicit_hits.append(
                (
                    {
                        "norm": norm_val,
                        "orig": match.group(0),
                        "start": span[0],
                        "end": span[1],
                        "is_insitu": is_insitu,
                        "is_nuclear_only": "nuclear grade" in match.group(0).lower()
                        and "nottingham" not in match.group(0).lower()
                        and "fuhrman" not in match.group(0).lower(),
                        "rule": "histologic_grade.explicit",
                    },
                    sec,
                )
            )

    # Filter out in-situ-only grades if non-in-situ grades exist
    invasive_explicit = [(h, s) for h, s in explicit_hits if not h["is_insitu"]]
    if invasive_explicit:
        explicit_hits = invasive_explicit

    # Prefer non-nuclear-only histologic/Nottingham grade when both exist
    non_nuc = [(h, s) for h, s in explicit_hits if not h["is_nuclear_only"]]
    if non_nuc:
        explicit_hits = non_nuc

    # Ignore prior biopsy / history mentions when a definitive resection/Nottingham grade exists
    def _is_prior_biopsy(h: dict[str, Any]) -> bool:
        before = normalized[max(0, h["start"] - 70) : h["start"]]
        return bool(re.search(r"\b(?:prior|previous|outside|core|needle|guided)\s+biops", before, re.I))

    non_biopsy = [(h, s) for h, s in explicit_hits if not _is_prior_biopsy(h)]
    if non_biopsy:
        explicit_hits = non_biopsy

    nottingham_hits = [
        (h, s) for h, s in explicit_hits if re.search(r"nottingham|histologic", h["orig"], re.I)
    ]
    if nottingham_hits:
        explicit_hits = nottingham_hits

    # Exclude clinical_history / frozen_section if authoritative sections exist
    ranked_explicit, tier = _rank_candidates_by_section(explicit_hits)
    # Ignore frozen_section / clinical_history for primary grade unless nothing else
    non_hist_explicit = [
        (h, s) for h, s in ranked_explicit if s.name not in {"clinical_history", "frozen_section"}
    ]
    if non_hist_explicit:
        ranked_explicit = non_hist_explicit

    # Collect differentiation terminology hits (NEVER mapped to numbers)
    diff_hits: list[tuple[dict[str, Any], SectionSpan]] = []
    for match in GRADE_DIFF_RE.finditer(normalized):
        sec = _section_for_offset(spans, match.start())
        ctx = normalized[max(0, match.start() - 55) : min(len(normalized), match.end() + 45)]
        if GRADE_INSITU_CONTEXT_RE.search(ctx) and not re.search(
            r"\binvasive\b|\binfiltrating\b", ctx, re.I
        ):
            continue
        diff_hits.append(
            (
                {
                    "orig": match.group(0),
                    "norm": re.sub(r"[\s\-]+", " ", match.group(0).lower()).strip(),
                    "start": match.start(),
                    "end": match.end(),
                    "rule": "histologic_grade.terminology",
                },
                sec,
            )
        )
    ranked_diff, _ = _rank_candidates_by_section(diff_hits)
    non_hist_diff = [
        (h, s) for h, s in ranked_diff if s.name not in {"clinical_history", "frozen_section"}
    ]
    if non_hist_diff:
        ranked_diff = non_hist_diff

    if ranked_explicit:
        unique_vals = sorted({h["norm"] for h, _s in ranked_explicit})
        evs = [
            _make_evidence(normalized, spans, h["start"], h["end"], h["rule"])
            for h, _s in ranked_explicit
        ]
        if len(unique_vals) == 1:
            primary = ranked_explicit[0][0]
            rules_fired.append("histologic_grade.explicit")
            qual: dict[str, Any] = {"explicit_numeric": True}
            if ranked_diff:
                qual["terminology"] = ranked_diff[0][0]["norm"]
            return FieldExtractionV2(
                field="histologic_grade",
                status=FindingStatus.present,
                original_value=primary["orig"],
                normalized_value=unique_vals[0],
                qualifier=qual,
                evidence=evs,
                validation_status="valid",
                reason_code="addendum_override" if tier == 4 else "explicit_grade",
            )
        rules_fired.append("histologic_grade.conflict")
        return FieldExtractionV2(
            field="histologic_grade",
            status=FindingStatus.indeterminate,
            qualifier={"conflicting_values": unique_vals},
            evidence=evs,
            validation_status="conflict",
            reason_code="conflicting_grades",
        )

    if ranked_diff:
        unique_terms = sorted({h["norm"] for h, _s in ranked_diff})
        evs = [
            _make_evidence(normalized, spans, h["start"], h["end"], h["rule"])
            for h, _s in ranked_diff
        ]
        if len(unique_terms) == 1:
            primary = ranked_diff[0][0]
            rules_fired.append("histologic_grade.terminology")
            return FieldExtractionV2(
                field="histologic_grade",
                status=FindingStatus.present,
                original_value=primary["orig"],
                normalized_value=primary["norm"],
                qualifier={"explicit_numeric": False, "terminology_preserved": True},
                evidence=evs,
                validation_status="valid",
                reason_code="explicit_differentiation_terminology",
            )
        rules_fired.append("histologic_grade.conflict")
        return FieldExtractionV2(
            field="histologic_grade",
            status=FindingStatus.indeterminate,
            qualifier={"conflicting_terminology": unique_terms},
            evidence=evs,
            validation_status="conflict",
            reason_code="conflicting_differentiation_terminology",
        )

    return FieldExtractionV2(field="histologic_grade", status=FindingStatus.unknown)


# ---------------------------------------------------------------------------
# Tumor Size Extraction (Separates Invasive, DCIS, Tumor Bed, Specimen, Margin)
# ---------------------------------------------------------------------------

EXPLICIT_SIZE_RE = re.compile(
    r"(?:maximum\s+tumor\s+size|tumor\s+size|tumour\s+size|"
    r"greatest\s+(?:tumor\s+)?(?:diameter|dimension)|size\s+of\s+(?:invasive\s+)?tumor)"
    r"(?:\s*\([^)\n]{1,60}\))?"
    r"\s*[:\-]?\s*(?:is\s+|of\s+|approximately\s+)?"
    r"(\d+(?:\.\d+)?)\.?\s*(cm|mm)\b",
    re.I,
)

GREATEST_DIM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\.?\s*(cm|mm)\s+in\s+(?:greatest\s+)?(?:dimension|diameter)",
    re.I,
)

GREATEST_IS_RE = re.compile(
    r"greatest\s+(?:diameter|dimension)(?:\s*\([^)\n]{1,40}\))?(?:\s+[a-z]+){0,6}?\s*(?:is|:)\s*"
    r"(\d+(?:\.\d+)?)\.?\s*(cm|mm)\b",
    re.I,
)

MASS_3D_RE = re.compile(
    r"(?:tumor|tumour|mass|nodule|lesion|neoplasm|carcinoma)"
    r"[^.\n]{0,55}?"
    r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*[x×]\s*"
    r"(\d+(?:\.\d+)?)\s*\.?\s*(cm|mm)\b",
    re.I,
)

MARGIN_DIST_CTX_RE = re.compile(
    r"\b(?:margin|margins|tissue\s+edge|inked\s+edge|closest\s+to|from\s+(?:the\s+)?(?:nearest|closest|deep|anterior|posterior|medial|lateral|superior|inferior|radial|inked))\b",
    re.I,
)
NODE_SIZE_CTX_RE = re.compile(
    r"\b(?:lymph\s+node|sentinel|metastatic\s+focus|metastasis|extranodal)\b", re.I
)
DCIS_SIZE_CTX_RE = re.compile(
    r"\b(?:dcis|ductal\s+carcinoma\s+in[\s\-]*situ|in[\s\-]*situ|intraductal)\b", re.I
)
TUMOR_BED_CTX_RE = re.compile(
    r"\b(?:tumor\s+bed|tumour\s+bed|residual\s+bed|biopsy\s+(?:site|cavity)|fibrous\s+bed)\b",
    re.I,
)
SPECIMEN_CTX_RE = re.compile(
    r"\b(?:specimen|mastectomy|lumpectomy|resection|segment|areola|nipple|skin\s+ellipse|"
    r"ulceration|ulcer|in\s+aggregate|aggregate|container|received\s+(?:fresh|in\s+formalin)|"
    r"piece\s+of|fragment|portion\s+of|bowel|colon\s+measuring|esophagus\s+measuring|"
    r"stomach\s+measuring|kidney\s+measuring|liver\s+measuring|appendix|gallbladder)\b",
    re.I,
)


ANY_1D_OR_3D_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*[x×]\s*\d+(?:\.\d+)?(?:\s*[x×]\s*\d+(?:\.\d+)?)?\s*\.?\s*(?:cm|mm)\b|"
    r"\d+(?:\.\d+)?\.?\s*(?:cm|mm)\b)",
    re.I,
)

DCIS_EXPLICIT_SIZE_RE = re.compile(
    r"(?:dcis|ductal\s+carcinoma\s+in[\s\-]*situ|intraductal(?:\s+component)?)"
    r"(?:\s+size|\s+extent|\s+span)?\s*[:\-]?\s*(?:is\s+|of\s+)?"
    r"(\d+(?:\.\d+)?)\.?\s*(cm|mm)\b",
    re.I,
)


def _to_cm(val: float, unit: str) -> float:
    return round(val / 10.0, 2) if unit.lower() == "mm" else round(val, 2)


def _classify_measurement(normalized: str, start: int, end: int, sec: SectionSpan, explicit_tumor_label: bool) -> str:
    # Restrict context to the same sentence so adjacent sentences don't bleed into classification
    sent_start = max(
        normalized.rfind(".", 0, start) + 1,
        normalized.rfind("\n", 0, start) + 1,
        start - 70,
    )
    sent_end_dot = normalized.find(".", end)
    sent_end_nl = normalized.find("\n", end)
    candidates_end = [x for x in (sent_end_dot, sent_end_nl) if x != -1]
    sent_end = min(candidates_end) if candidates_end else min(len(normalized), end + 55)
    before = normalized[sent_start:start]
    after = normalized[end:sent_end]
    local = normalized[sent_start:sent_end]
    match_text = normalized[start:end]

    if MARGIN_DIST_CTX_RE.search(before) or MARGIN_DIST_CTX_RE.search(after) or (not explicit_tumor_label and MARGIN_DIST_CTX_RE.search(match_text)):
        if not explicit_tumor_label:
            return "margin_distance"
    if NODE_SIZE_CTX_RE.search(before) or NODE_SIZE_CTX_RE.search(after) or (not explicit_tumor_label and NODE_SIZE_CTX_RE.search(match_text)):
        if not explicit_tumor_label:
            return "metastatic_or_node"
    if TUMOR_BED_CTX_RE.search(before) or TUMOR_BED_CTX_RE.search(match_text):
        return "tumor_bed"
    if DCIS_SIZE_CTX_RE.search(before) or DCIS_SIZE_CTX_RE.search(match_text):
        if "invasive" not in match_text.lower() and "invasive" not in before[-40:].lower():
            return "dcis"
    if sec.name == "clinical_history" or re.search(r"\b(?:mammogram|ultrasound|mri|ct\s+scan)\b", local, re.I):
        return "clinical_history"
    if not explicit_tumor_label and (
        SPECIMEN_CTX_RE.search(before)
        or SPECIMEN_CTX_RE.search(match_text)
        or re.search(r"in\s+aggregate|specimen", after, re.I)
    ):
        return "specimen"
    if re.search(r"in\s+aggregate|specimen\s+container", after, re.I):
        return "specimen"
    return "invasive_tumor"


def _extract_tumor_size(
    normalized: str, spans: list[SectionSpan], rules_fired: list[str]
) -> FieldExtractionV2:
    all_measurements: list[dict[str, Any]] = []
    invasive_candidates: list[tuple[dict[str, Any], SectionSpan]] = []
    seen_spans: set[tuple[int, int]] = set()

    def _record(
        start: int,
        end: int,
        raw_num: float,
        unit: str,
        explicit_label: bool,
        rule_id: str,
        allow_invasive: bool = True,
    ) -> None:
        if any(not (end <= s or start >= e) for s, e in seen_spans):
            return
        seen_spans.add((start, end))
        sec = _section_for_offset(spans, start)
        mtype = _classify_measurement(normalized, start, end, sec, explicit_label)
        if not allow_invasive and mtype == "invasive_tumor":
            mtype = "other_unclassified"
        cm_val = _to_cm(raw_num, unit)
        rec = {
            "measurement_type": mtype,
            "original_value": normalized[start:end],
            "raw_number": raw_num,
            "unit": unit.lower(),
            "normalized_cm": cm_val,
            "char_start": start,
            "char_end": end,
            "source_section": sec.name,
            "explicit_label": explicit_label,
            "rule_id": rule_id,
        }
        all_measurements.append(rec)
        if mtype == "invasive_tumor" and allow_invasive:
            invasive_candidates.append((rec, sec))

    for match in EXPLICIT_SIZE_RE.finditer(normalized):
        _record(match.start(), match.end(), float(match.group(1)), match.group(2), True, "tumor_size.explicit_label")

    for match in GREATEST_IS_RE.finditer(normalized):
        _record(match.start(), match.end(), float(match.group(1)), match.group(2), True, "tumor_size.greatest_is")

    for match in GREATEST_DIM_RE.finditer(normalized):
        _record(match.start(), match.end(), float(match.group(1)), match.group(2), False, "tumor_size.greatest_dim")

    for match in MASS_3D_RE.finditer(normalized):
        dims = [float(match.group(i)) for i in (1, 2, 3)]
        _record(match.start(), match.end(), max(dims), match.group(4), False, "tumor_size.mass_3d")

    for match in DCIS_EXPLICIT_SIZE_RE.finditer(normalized):
        _record(match.start(), match.end(), float(match.group(1)), match.group(2), False, "tumor_size.dcis", allow_invasive=False)

    # Record remaining measurements (specimen, margin_distance, clinical_history, tumor_bed) for traceability
    for match in ANY_1D_OR_3D_RE.finditer(normalized):
        text = match.group(0)
        nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
        unit_m = re.search(r"(cm|mm)\b", text, re.I)
        if nums and unit_m:
            _record(
                match.start(),
                match.end(),
                max(nums),
                unit_m.group(1),
                False,
                "tumor_size.context_measurement",
                allow_invasive=False,
            )

    if not invasive_candidates:
        return FieldExtractionV2(
            field="tumor_size",
            status=FindingStatus.unknown,
            qualifier={"all_measurements": all_measurements} if all_measurements else None,
        )

    ranked, tier = _rank_candidates_by_section(invasive_candidates)
    # Within the winning section tier, prefer explicitly labeled tumor sizes over unlabeled 3D/greatest_dim
    explicit_only = [(rec, sec) for rec, sec in ranked if rec["explicit_label"]]
    if explicit_only:
        ranked = explicit_only

    cm_vals = [rec["normalized_cm"] for rec, _sec in ranked]
    evs = [
        _make_evidence(normalized, spans, rec["char_start"], rec["char_end"], rec["rule_id"])
        for rec, _sec in ranked
    ]
    if max(cm_vals) - min(cm_vals) <= 0.2:
        primary = ranked[0][0]
        rules_fired.append("tumor_size.explicit" if len(set(cm_vals)) == 1 else "tumor_size.consistent")
        return FieldExtractionV2(
            field="tumor_size",
            status=FindingStatus.present,
            original_value=primary["original_value"],
            normalized_value=primary["normalized_cm"],
            unit=primary["unit"],
            normalized_unit="cm",
            qualifier={
                "measurement_type": "invasive_tumor",
                "all_measurements": all_measurements,
            },
            evidence=evs,
            validation_status="valid",
            reason_code="consistent_measurements" if len(set(cm_vals)) > 1 else "explicit_invasive_size",
        )

    rules_fired.append("tumor_size.conflict")
    return FieldExtractionV2(
        field="tumor_size",
        status=FindingStatus.indeterminate,
        qualifier={
            "measurement_type": "invasive_tumor",
            "conflicting_cm": sorted(set(cm_vals)),
            "all_measurements": all_measurements,
        },
        evidence=evs,
        validation_status="conflict",
        reason_code="multiple_invasive_tumor_sizes",
    )


# ---------------------------------------------------------------------------
# Lymph Nodes (Separates Positive/Examined, Sentinel/Axillary, Conditional Aggregation)
# ---------------------------------------------------------------------------

COUNT_TOKEN = (
    r"(?:\d+|(?:twenty|thirty)-(?:one|two|three|four|five|six|seven|eight|nine)|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty)"
)

NODE_OF_RE = re.compile(
    rf"(?<![\w-])({COUNT_TOKEN})(?:\s*\(\s*\d+\s*\))?\s+of\s+({COUNT_TOKEN})(?:\s*\(\s*\d+\s*\))?\s+"
    rf"(?:examined\s+)?(?:[a-z]+\s+){{0,3}}lymph\s+nodes?\b[^.\n]{{0,50}}",
    re.I,
)
NODE_AFTER_OF_RE = re.compile(
    rf"lymph\s+nodes?\b[^.\n]{{0,65}}?(?<![\w-])({COUNT_TOKEN})\s+of\s+({COUNT_TOKEN})\b[^.\n]{{0,50}}",
    re.I,
)
NODE_SLASH_RE = re.compile(
    r"(?:sentinel\s+|axillary\s+|regional\s+|non[\s\-]*sentinel\s+)?lymph\s+nodes?[^.\n]{0,80}?\((\d+)\s*/\s*(\d+)\)",
    re.I,
)
NODE_SLASH_COLON_RE = re.compile(
    r"lymph\s+nodes?\s*[:\-]\s*(\d+)\s*/\s*(\d+)\b",
    re.I,
)
NODE_SLASH_BEFORE_RE = re.compile(
    r"\(?(\d+)\s*/\s*(\d+)\)?\s*(?:positive\s+)?(?:examined\s+)?(?:[a-z]+\s+){0,2}lymph\s+nodes?",
    re.I,
)
NODE_NEG_COUNT_RE = re.compile(
    rf"(?<![\w-])({COUNT_TOKEN})\s*(?:\(\s*\d+\s*\))?\s+(?:benign\s+|negative\s+)?(?:[a-z\-]+\s+){{0,4}}lymph\s+nodes?\s*(?:are\s+|were\s+|,?\s*)?(?:negative|benign|free\s+of)\b|"
    rf"(?<![\w-])({COUNT_TOKEN})\s*(?:\(\s*\d+\s*\))?\s+(?:benign|negative)\s+(?:[a-z\-]+\s+){{0,3}}lymph\s+nodes?\b",
    re.I,
)
NODE_POS_COUNT_RE = re.compile(
    rf"(?<![\w-])({COUNT_TOKEN})\s*(?:\(\s*\d+\s*\))?\s+(?:[a-z\-]+\s+){{0,3}}lymph\s+nodes?\s+(?:are\s+|were\s+|is\s+)?(?:positive|involved|metastatic)\b",
    re.I,
)
NODE_EXAMINED_RE = re.compile(
    r"(?:lymph\s+nodes?\s+examined|number(?:\s+of)?\s+(?:(?:lymph\s+)?nodes?\s+)?examined)\s*[:\-]?\s*(\d+)\b",
    re.I,
)
NODE_POSITIVE_RE = re.compile(
    r"(?:positive\s+lymph\s+nodes?|lymph\s+nodes?\s+positive|number\s+(?:of\s+nodes\s+)?(?:involved|positive))\s*[:\-]?\s*(\d+)\b",
    re.I,
)


def _parse_count_token(token: str) -> Optional[int]:
    raw = (token or "").strip().lower()
    if raw.isdigit():
        return int(raw)
    return WORD_COUNTS.get(raw)


def _station_type(normalized: str, start: int, end: int) -> str:
    sent_start = max(
        normalized.rfind(".", 0, start) + 1,
        normalized.rfind("\n", 0, start) + 1,
        start - 55,
    )
    sent_end_dot = normalized.find(".", end)
    sent_end_nl = normalized.find("\n", end)
    end_cands = [x for x in (sent_end_dot, sent_end_nl) if x != -1]
    sent_end = min(end_cands) if end_cands else min(len(normalized), end + 45)
    ctx = normalized[sent_start:sent_end].lower()
    if re.search(r"\btotal\b|\bparts?\s+[a-z]\s*[\-–]\s*[a-z]\b|\bregional\s+lymph\s+nodes?\s*:", ctx):
        return "aggregate"
    if "non-sentinel" in ctx or "non sentinel" in ctx or "non-sentinal" in ctx or "axillary" in ctx:
        return "axillary"
    if "sentinel" in ctx or "sentinal" in ctx:
        return "sentinel"
    return "regional_other"


def _part_label_before(normalized: str, start: int) -> Optional[str]:
    window = normalized[max(0, start - 70) : start]
    m = re.findall(r"(?:^|\n|\.\s)([A-Z]\d?)\.\s*LYMPH\s+NODE", window, re.I)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"(sentinel\s+(?:lymph\s+)?node\s*#?\s*\d+)", window + normalized[start : start + 40], re.I)
    if m2:
        return re.sub(r"\s+", "_", m2[-1].lower())
    return None


def _extract_lymph_nodes(
    normalized: str, spans: list[SectionSpan], rules_fired: list[str]
) -> tuple[FieldExtractionV2, FieldExtractionV2]:
    stations: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()

    def _add_station(start: int, end: int, pos: Optional[int], exam: Optional[int], rule_id: str) -> None:
        if any(not (end <= s or start >= e) for s, e in seen_spans):
            return
        if exam is not None and pos is not None and pos > exam:
            return
        if exam is not None and exam > 150:
            return
        seen_spans.add((start, end))
        sec = _section_for_offset(spans, start)
        if sec.name == "clinical_history" and len(sec.text) < 1200:
            return
        if sec.name in {"gross_description", "specimens_submitted"} and len(sec.text) < 800:
            return
        stations.append(
            {
                "station_type": _station_type(normalized, start, end),
                "part_label": _part_label_before(normalized, start),
                "positive": pos,
                "examined": exam,
                "quote": normalized[start:end],
                "char_start": start,
                "char_end": end,
                "source_section": sec.name,
                "authority": sec.authority,
                "rule_id": rule_id,
            }
        )

    for m in NODE_OF_RE.finditer(normalized):
        pos = _parse_count_token(m.group(1))
        exam = _parse_count_token(m.group(2))
        if pos is None or exam is None:
            continue
        win = m.group(0)
        if re.search(r"positive|involved|metastatic|negative|examined|tumor|carcinoma", win, re.I):
            _add_station(m.start(), m.end(), pos, exam, "lymph_nodes.of")

    for m in NODE_AFTER_OF_RE.finditer(normalized):
        pos = _parse_count_token(m.group(1))
        exam = _parse_count_token(m.group(2))
        if pos is None or exam is None:
            continue
        win = m.group(0)
        if re.search(r"positive|involved|metastatic|negative|examined|tumor|carcinoma", win, re.I):
            _add_station(m.start(), m.end(), pos, exam, "lymph_nodes.after_of")

    for pattern, rule_id in (
        (NODE_SLASH_RE, "lymph_nodes.slash_paren"),
        (NODE_SLASH_COLON_RE, "lymph_nodes.slash_colon"),
        (NODE_SLASH_BEFORE_RE, "lymph_nodes.slash_before"),
    ):
        for m in pattern.finditer(normalized):
            _add_station(m.start(), m.end(), int(m.group(1)), int(m.group(2)), rule_id)

    for m in NODE_NEG_COUNT_RE.finditer(normalized):
        tok = m.group(1) or m.group(2) or ""
        exam = _parse_count_token(tok)
        if exam is not None:
            _add_station(m.start(), m.end(), 0, exam, "lymph_nodes.negative_count")

    for m in NODE_POS_COUNT_RE.finditer(normalized):
        pos = _parse_count_token(m.group(1))
        if pos is not None:
            _add_station(m.start(), m.end(), pos, None, "lymph_nodes.positive_count")

    # Also check separate synoptic lines
    syn_exam = NODE_EXAMINED_RE.search(normalized)
    syn_pos = NODE_POSITIVE_RE.search(normalized)
    if syn_exam and syn_pos:
        _add_station(
            min(syn_exam.start(), syn_pos.start()),
            max(syn_exam.end(), syn_pos.end()),
            int(syn_pos.group(1)),
            int(syn_exam.group(1)),
            "lymph_nodes.synoptic_pair",
        )

    # Filter to highest authority tier if stations exist
    pair_stations = [s for s in stations if s["positive"] is not None and s["examined"] is not None]
    if pair_stations:
        max_auth = max(s["authority"] for s in pair_stations)
        if max_auth == 4:
            pair_stations = [s for s in pair_stations if s["authority"] == 4]
        elif max_auth >= 3:
            pair_stations = [s for s in pair_stations if s["authority"] >= 3]

        agg_stations = [s for s in pair_stations if s["station_type"] == "aggregate"]
        chosen_pos: Optional[int] = None
        chosen_exam: Optional[int] = None
        reason_code = ""
        used_stations = pair_stations

        if len({(s["positive"], s["examined"]) for s in agg_stations}) == 1 and agg_stations:
            chosen_pos = agg_stations[0]["positive"]
            chosen_exam = agg_stations[0]["examined"]
            used_stations = agg_stations
            reason_code = "explicit_aggregate"
        elif len({(s["positive"], s["examined"]) for s in pair_stations}) == 1:
            chosen_pos = pair_stations[0]["positive"]
            chosen_exam = pair_stations[0]["examined"]
            reason_code = "single_or_repeated_station"
        else:
            # Check if distinct labeled parts (e.g. Part B, Part C) can be safely summed
            labeled = [s for s in pair_stations if s["part_label"] is not None and s["station_type"] != "aggregate"]
            labels = [s["part_label"] for s in labeled]
            if labeled and len(labeled) == len(pair_stations) and len(set(labels)) == len(labels):
                chosen_pos = sum(int(s["positive"]) for s in labeled)
                chosen_exam = sum(int(s["examined"]) for s in labeled)
                used_stations = labeled
                reason_code = "aggregated_distinct_parts"

        evs = [
            _make_evidence(normalized, spans, s["char_start"], s["char_end"], s["rule_id"])
            for s in used_stations
        ]
        qual = {
            "stations": stations,
            "aggregation_supported": chosen_pos is not None,
        }
        if chosen_pos is not None and chosen_exam is not None:
            rules_fired.append(f"lymph_nodes.{reason_code}")
            pos_status = FindingStatus.absent if chosen_pos == 0 else FindingStatus.present
            pos_field = FieldExtractionV2(
                field="lymph_nodes_positive",
                status=pos_status,
                original_value=str(chosen_pos),
                normalized_value=chosen_pos,
                qualifier=qual,
                evidence=evs,
                validation_status="valid",
                reason_code=reason_code,
            )
            exam_field = FieldExtractionV2(
                field="lymph_nodes_examined",
                status=FindingStatus.present,
                original_value=str(chosen_exam),
                normalized_value=chosen_exam,
                qualifier=qual,
                evidence=evs,
                validation_status="valid",
                reason_code=reason_code,
            )
            return pos_field, exam_field

        rules_fired.append("lymph_nodes.conflict")
        return (
            FieldExtractionV2(
                field="lymph_nodes_positive",
                status=FindingStatus.indeterminate,
                qualifier=qual,
                evidence=evs,
                validation_status="conflict",
                reason_code="ambiguous_node_stations",
            ),
            FieldExtractionV2(
                field="lymph_nodes_examined",
                status=FindingStatus.indeterminate,
                qualifier=qual,
                evidence=evs,
                validation_status="conflict",
                reason_code="ambiguous_node_stations",
            ),
        )

    # Fallback: separate examined / positive / free of tumor statements
    pos_field = FieldExtractionV2(field="lymph_nodes_positive", status=FindingStatus.unknown)
    exam_field = FieldExtractionV2(field="lymph_nodes_examined", status=FindingStatus.unknown)
    if syn_exam:
        ev = _make_evidence(normalized, spans, syn_exam.start(), syn_exam.end(), "lymph_nodes.examined")
        exam_field = FieldExtractionV2(
            field="lymph_nodes_examined",
            status=FindingStatus.present,
            original_value=syn_exam.group(1),
            normalized_value=int(syn_exam.group(1)),
            qualifier={"stations": stations},
            evidence=[ev],
            validation_status="valid",
            reason_code="explicit_examined_count",
        )
        rules_fired.append("lymph_nodes.examined")
    if syn_pos:
        val = int(syn_pos.group(1))
        ev = _make_evidence(normalized, spans, syn_pos.start(), syn_pos.end(), "lymph_nodes.positive")
        pos_field = FieldExtractionV2(
            field="lymph_nodes_positive",
            status=FindingStatus.absent if val == 0 else FindingStatus.present,
            original_value=str(val),
            normalized_value=val,
            qualifier={"stations": stations},
            evidence=[ev],
            validation_status="valid",
            reason_code="explicit_positive_count",
        )
        rules_fired.append("lymph_nodes.positive")
    else:
        pos_only = [s for s in stations if s["positive"] is not None]
        if len({s["positive"] for s in pos_only}) == 1 and pos_only:
            val = int(pos_only[0]["positive"])
            ev = _make_evidence(normalized, spans, pos_only[0]["char_start"], pos_only[0]["char_end"], pos_only[0]["rule_id"])
            pos_field = FieldExtractionV2(
                field="lymph_nodes_positive",
                status=FindingStatus.absent if val == 0 else FindingStatus.present,
                original_value=str(val),
                normalized_value=val,
                qualifier={"stations": stations},
                evidence=[ev],
                validation_status="valid",
                reason_code="explicit_positive_count",
            )
            rules_fired.append("lymph_nodes.positive_only")
        else:
            free_m = re.search(
                r"lymph\s+nodes?\s*[:\-]?\s*(?:free\s+of\s+tumor|not\s+involved|negative\s+for\s+(?:tumor|metast)|negative)\b",
                normalized,
                re.I,
            )
            if free_m:
                ev = _make_evidence(normalized, spans, free_m.start(), free_m.end(), "lymph_nodes.free")
                pos_field = FieldExtractionV2(
                    field="lymph_nodes_positive",
                    status=FindingStatus.absent,
                    original_value="0",
                    normalized_value=0,
                    qualifier={"stations": stations},
                    evidence=[ev],
                    validation_status="valid",
                    reason_code="explicit_negative_nodes",
                )
                rules_fired.append("lymph_nodes.free")
    return pos_field, exam_field


# ---------------------------------------------------------------------------
# Margins (Separates Status, Distance, Margin Site, Frozen vs Final Resolution)
# ---------------------------------------------------------------------------

MARGIN_SITE_RE = re.compile(
    r"\b(proximal|distal|deep|radial|circumferential|anterior|posterior|medial|lateral|"
    r"superior|inferior|parenchymal|inked|bronchial|ureteral|vascular|vaginal|"
    r"ectocervical|endocervical|nearest|closest|superficial)\b",
    re.I,
)

MARGIN_POS_PATTERNS = [
    re.compile(r"(?:surgical\s+|resection\s+)?margins?\s*(?:are\s+|is\s+|[:\-]\s*)?(?:positive|involved)\b", re.I),
    re.compile(r"\bpositive\s+(?:surgical\s+|resection\s+)?margins?\b", re.I),
    re.compile(r"(?:tumor|carcinoma|adenocarcinoma)\s+(?:is\s+)?(?:present\s+at|extends?\s+to|involves?|abuts?)\s+(?:the\s+)?(?:[a-z]+\s+){0,3}margins?\b", re.I),
    re.compile(r"\b(?:deep|anterior|posterior|medial|lateral|superior|inferior|proximal|distal|radial|parenchymal|inked)\s+(?:surgical\s+|resection\s+)?margin\s*(?:is|are|:)?\s*(?:positive|involved)\b", re.I),
]

MARGIN_NEG_PATTERNS = [
    re.compile(r"(?:all\s+)?(?:surgical\s+|resection\s+)?margins?\s*(?:are\s+|is\s+|[:\-]\s*)?(?:negative|uninvolved|free\s+of\s+(?:tumor|carcinoma|malignancy|neoplasm)|clear)\b", re.I),
    re.compile(r"\b(?:negative|uninvolved|clear)\s+(?:surgical\s+|resection\s+)?margins?\b", re.I),
    re.compile(r"(?:negative|free)\s+for\s+(?:tumor|carcinoma)\s+at\s+(?:all\s+)?(?:surgical\s+|resection\s+)?margins?\b", re.I),
    re.compile(r"all\s+(?:other\s+)?margins?\s+(?:are\s+)?(?:greater\s+than|at\s+least)\s+\d+(?:\.\d+)?\s*(?:cm|mm)", re.I),
]

MARGIN_INDET_PATTERNS = [
    re.compile(r"(?:surgical\s+|resection\s+)?margins?\s*(?:are\s+|is\s+|[:\-]\s*)?(?:close|equivocal|indeterminate|cannot\s+be\s+assessed)\b", re.I),
]

MARGIN_DIST_RE = re.compile(
    r"(?:distance\s+(?:of\s+tumor\s+)?(?:from|to)\s+(?:nearest|closest|[a-z]+)\s+margin\s*(?:is|:)\s*|"
    r"(?:invasive\s+)?(?:carcinoma|tumor)\s+(?:is\s+)?(?:present\s+)?(?:within\s+|at\s+)?)"
    r"(\d+(?:\.\d+)?)\s*(cm|mm)\s*(?:from\s+(?:the\s+)?(?:[a-z]+\s+){0,2}margin)?",
    re.I,
)


def _extract_margins(
    normalized: str, spans: list[SectionSpan], rules_fired: list[str]
) -> FieldExtractionV2:
    details: list[dict[str, Any]] = []
    hits: list[tuple[dict[str, Any], SectionSpan]] = []

    def _add_hit(m: re.Match[str], status: str, rule_id: str) -> None:
        sec = _section_for_offset(spans, m.start())
        if sec.name == "clinical_history" and len(sec.text) < 1200:
            return
        sent_start = max(
            normalized.rfind(".", 0, m.start()) + 1,
            normalized.rfind("\n", 0, m.start()) + 1,
            m.start() - 40,
        )
        sent_end_dot = normalized.find(".", m.end())
        sent_end_nl = normalized.find("\n", m.end())
        end_cands = [x for x in (sent_end_dot, sent_end_nl) if x != -1]
        sent_end = min(end_cands) if end_cands else min(len(normalized), m.end() + 45)
        ctx = normalized[sent_start:sent_end]
        # Guard against "NOT present at margin" or "no tumor at margin"
        if status == "present" and re.search(r"\b(?:no|not|negative\s+for|free\s+of|without)\s+(?:tumor\s+)?(?:at|involving)?\s*$", normalized[max(sent_start, m.start() - 25) : m.start()], re.I):
            return
        site_m = MARGIN_SITE_RE.search(m.group(0)) or MARGIN_SITE_RE.search(ctx)
        dist_m = re.search(r"(\d+(?:\.\d+)?)\s*(cm|mm)\b", ctx, re.I)
        rec = {
            "status": status,
            "margin_site": site_m.group(1).lower() if site_m else None,
            "distance_value": float(dist_m.group(1)) if dist_m else None,
            "distance_unit": dist_m.group(2).lower() if dist_m else None,
            "quote": m.group(0),
            "start": m.start(),
            "end": m.end(),
            "source_section": sec.name,
            "rule_id": rule_id,
        }
        details.append(rec)
        hits.append((rec, sec))

    for pat in MARGIN_POS_PATTERNS:
        for m in pat.finditer(normalized):
            _add_hit(m, "present", "margins.positive")
    for pat in MARGIN_NEG_PATTERNS:
        for m in pat.finditer(normalized):
            _add_hit(m, "absent", "margins.negative")
    for pat in MARGIN_INDET_PATTERNS:
        for m in pat.finditer(normalized):
            _add_hit(m, "indeterminate", "margins.indeterminate")

    # Explicit clear margin distance (e.g. "DISTANCE OF TUMOR FROM NEAREST MARGIN IS 0.4 CM")
    for m in MARGIN_DIST_RE.finditer(normalized):
        if "margin" not in m.group(0).lower():
            continue
        sec = _section_for_offset(spans, m.start())
        if sec.name in {"gross_description", "clinical_history"}:
            continue
        val = float(m.group(1))
        unit = m.group(2).lower()
        cm_val = _to_cm(val, unit)
        site_m = MARGIN_SITE_RE.search(m.group(0))
        if cm_val > 0:
            rec = {
                "status": "absent",
                "margin_site": site_m.group(1).lower() if site_m else "nearest",
                "distance_value": val,
                "distance_unit": unit,
                "quote": m.group(0),
                "start": m.start(),
                "end": m.end(),
                "source_section": sec.name,
                "rule_id": "margins.clear_distance",
            }
            details.append(rec)
            hits.append((rec, sec))

    if not hits:
        return FieldExtractionV2(field="margins", status=FindingStatus.unknown)

    ranked, tier = _rank_candidates_by_section(hits)
    # Ignore frozen_section / gross_description when authoritative final_diagnosis / synoptic exists
    auth_only = [(h, s) for h, s in ranked if s.authority >= 2]
    if auth_only:
        ranked = auth_only

    statuses = {h["status"] for h, _s in ranked}
    evs = [
        _make_evidence(normalized, spans, h["start"], h["end"], h["rule_id"])
        for h, _s in ranked
    ]
    qual = {"margin_details": details}

    if "present" in statuses:
        pos_hits = [h for h, _s in ranked if h["status"] == "present"]
        involved_sites = sorted({h["margin_site"] for h in pos_hits if h["margin_site"]})
        if involved_sites:
            qual["involved_sites"] = involved_sites
        # Positive specific margin alongside negative other margins is involved (not conflict),
        # UNLESS both an overall/unqualified "margins positive" and "margins negative" appear.
        unqualified_pos = any(h["margin_site"] is None for h in pos_hits)
        unqualified_neg = any(h["status"] == "absent" and h["margin_site"] is None for h, _s in ranked)
        if unqualified_pos and unqualified_neg:
            rules_fired.append("margins.conflict")
            return FieldExtractionV2(
                field="margins",
                status=FindingStatus.indeterminate,
                qualifier=qual,
                evidence=evs,
                validation_status="conflict",
                reason_code="conflicting_margin_status",
            )
        rules_fired.append("margins.present")
        return FieldExtractionV2(
            field="margins",
            status=FindingStatus.present,
            original_value=pos_hits[0]["quote"],
            normalized_value="involved",
            qualifier=qual,
            evidence=evs,
            validation_status="valid",
            reason_code="specific_margin_involved" if involved_sites else "explicit_positive_margins",
        )

    if "indeterminate" in statuses and "absent" not in statuses:
        rules_fired.append("margins.indeterminate")
        return FieldExtractionV2(
            field="margins",
            status=FindingStatus.indeterminate,
            qualifier=qual,
            evidence=evs,
            validation_status="valid",
            reason_code="close_or_equivocal_margin",
        )

    if "absent" in statuses:
        neg_hits = [h for h, _s in ranked if h["status"] == "absent"]
        rules_fired.append("margins.absent")
        return FieldExtractionV2(
            field="margins",
            status=FindingStatus.absent,
            original_value=neg_hits[0]["quote"],
            qualifier=qual,
            evidence=evs,
            validation_status="valid",
            reason_code="explicit_clear_distance"
            if all(h["rule_id"] == "margins.clear_distance" for h in neg_hits)
            else "explicit_negative_margins",
        )

    return FieldExtractionV2(field="margins", status=FindingStatus.unknown)


# ---------------------------------------------------------------------------
# Pathologic Stage (Explicit Stage Group Only; TNM Stored Separately in Qualifier)
# ---------------------------------------------------------------------------

STAGE_EXPLICIT_RE = re.compile(
    r"\b(?:(?:pathologic(?:al)?|ajcc|figo|overall)\s+(?:tnm\s+)?)?stage(?:\s+group)?\s*[:\-]?\s*"
    r"(?:stage\s+)?(0|[1-4][abc]?|[iv]{1,3}[abc]?)\b",
    re.I,
)
TNM_SEPARATE_RE = re.compile(r"\b(p?[cyp]?T[0-4][a-d]?)\s*[,;]?\s*(p?[cyp]?N[0-3xX][a-c]?)(?:\s*[,;]?\s*(p?[cyp]?M[0-1xX]))?\b")
ARABIC_TO_ROMAN_STAGE = {"1": "I", "2": "II", "3": "III", "4": "IV"}


def _normalize_stage_group(token: str) -> Optional[str]:
    up = (token or "").strip().upper()
    if up in {"OF", "THE", "IS", "TO", "IN", "AT", "FOR"}:
        return None
    if up and up[0] in ARABIC_TO_ROMAN_STAGE:
        return ARABIC_TO_ROMAN_STAGE[up[0]] + up[1:]
    if re.fullmatch(r"0|[IV]{1,3}[ABC]?", up):
        return up
    return None


def _extract_stage(
    normalized: str, spans: list[SectionSpan], rules_fired: list[str]
) -> FieldExtractionV2:
    tnm_mentions = [m.group(0) for m in TNM_SEPARATE_RE.finditer(normalized)]
    stage_hits: list[tuple[dict[str, Any], SectionSpan]] = []
    for m in STAGE_EXPLICIT_RE.finditer(normalized):
        before = normalized[max(0, m.start() - 25) : m.start()]
        if re.search(r"clinical\s+$", before, re.I):
            continue
        norm = _normalize_stage_group(m.group(1))
        if norm is None:
            continue
        sec = _section_for_offset(spans, m.start())
        if sec.name == "clinical_history" and len(sec.text) < 1200:
            continue
        stage_hits.append(
            (
                {
                    "orig": m.group(0),
                    "norm": norm,
                    "start": m.start(),
                    "end": m.end(),
                    "rule_id": "pathologic_stage.explicit",
                },
                sec,
            )
        )

    if not stage_hits:
        return FieldExtractionV2(
            field="pathologic_stage",
            status=FindingStatus.unknown,
            qualifier={"tnm_statements": tnm_mentions} if tnm_mentions else None,
        )

    ranked, tier = _rank_candidates_by_section(stage_hits)
    unique_stages = sorted({h["norm"] for h, _s in ranked})
    evs = [
        _make_evidence(normalized, spans, h["start"], h["end"], h["rule_id"])
        for h, _s in ranked
    ]
    qual = {"tnm_statements": tnm_mentions} if tnm_mentions else None

    if len(unique_stages) == 1:
        rules_fired.append("pathologic_stage.explicit")
        return FieldExtractionV2(
            field="pathologic_stage",
            status=FindingStatus.present,
            original_value=ranked[0][0]["orig"],
            normalized_value=unique_stages[0],
            qualifier=qual,
            evidence=evs,
            validation_status="valid",
            reason_code="addendum_override" if tier == 4 else "explicit_stage_group",
        )

    rules_fired.append("pathologic_stage.conflict")
    return FieldExtractionV2(
        field="pathologic_stage",
        status=FindingStatus.indeterminate,
        qualifier={"conflicting_stages": unique_stages, **(qual or {})},
        evidence=evs,
        validation_status="conflict",
        reason_code="conflicting_stage_groups",
    )


# ---------------------------------------------------------------------------
# LVI & PNI (Section-Aware Polarity with Conjoined & OCR Support)
# ---------------------------------------------------------------------------

LVI_NEG_EXTRA = [
    re.compile(r"(?:no|negative\s+for|without)\s+(?:angiolymphatic|lymph[\s.\-]*vascular|lymphovascular)\s+(?:or|and)\s+perineural\s+invasion", re.I),
    re.compile(rf"{LVI_INVASION}\s*[:\-]?\s*(?:is|are)?\s*(?:not\s+identified|absent|negative|none|not\s+seen)\b", re.I),
]
LVI_POS_EXTRA = [
    re.compile(r"venous\s*/\s*lymphatic\s+invasion\s*[:\-]?\s*(?:present|identified|positive)\b", re.I),
    re.compile(rf"{LVI_NAME}\s+and\s+perineural\s+invasion\s+(?:is|are)?\s*(?!not\b)(?:present|identified)\b", re.I),
]
LVI_INDET_EXTRA = [
    re.compile(rf"{LVI_INVASION}\s*[:\-]?\s*(?:cannot\s+be\s+(?:assessed|determined)|equivocal|indeterminate|suspicious)\b", re.I),
]

PNI_WORD = r"per[it]neural\s+invasion"
PNI_POS_EXTRA = [
    re.compile(rf"{PNI_WORD}(?:\s+by\s+tumor)?\s*(?:is|are|:|\-)?\s*(?!not\b)(?:present|identified|positive)\b", re.I),
    re.compile(rf"(?:angiolymphatic|lymph[\s.\-]*vascular|lymphovascular)\s+and\s+{PNI_WORD}\s+(?:is|are)?\s*(?!not\b)(?:present|identified)\b", re.I),
]
PNI_NEG_EXTRA = [
    re.compile(rf"(?:no|negative\s+for|without)\s+(?:(?:angiolymphatic|lymph[\s.\-]*vascular|lymphovascular)\s+(?:and|or)\s+)?{PNI_WORD}", re.I),
    re.compile(rf"{PNI_WORD}\s*[:\-]?\s*(?:is|are)?\s*(?:not\s+identified|absent|negative|none|not\s+seen)\b", re.I),
]
PNI_INDET_EXTRA = [
    re.compile(rf"{PNI_WORD}\s*[:\-]?\s*(?:cannot\s+be\s+(?:assessed|determined)|equivocal|indeterminate|suspicious)\b", re.I),
]

LOCAL_NEG_BEFORE_RE = re.compile(
    r"(?:\bno\b|\bnot\b|negative\s+for|without|no\s+evidence\s+of|no\s+definite)(?:\s+[a-z/]+){0,5}\s*$",
    re.I,
)
LOCAL_SPECIFIED_UNKNOWN_RE = re.compile(r"\bnot\s+(?:specified|stated|reported|mentioned)\b", re.I)


def _extract_invasion_field(
    field_name: str,
    normalized: str,
    spans: list[SectionSpan],
    pos_patterns: list[re.Pattern[str]],
    neg_patterns: list[re.Pattern[str]],
    indet_patterns: list[re.Pattern[str]],
    rules_fired: list[str],
) -> FieldExtractionV2:
    hits: list[tuple[dict[str, Any], SectionSpan]] = []

    def _scan(patterns: list[re.Pattern[str]], status: str, check_neg_window: bool) -> None:
        for pat in patterns:
            for m in pat.finditer(normalized):
                sec = _section_for_offset(spans, m.start())
                if sec.name == "clinical_history" and len(sec.text) < 1200:
                    continue
                if LOCAL_SPECIFIED_UNKNOWN_RE.search(m.group(0)):
                    continue
                if check_neg_window:
                    before = normalized[max(0, m.start() - 50) : m.start()]
                    if LOCAL_NEG_BEFORE_RE.search(before):
                        continue
                    # Also guard if "suspicious for" immediately precedes
                    if re.search(r"(?:suspicious|equivocal|possible)\s+(?:for\s+)?$", before, re.I):
                        continue
                hits.append(
                    (
                        {
                            "status": status,
                            "start": m.start(),
                            "end": m.end(),
                            "rule_id": f"{field_name}.{status}",
                        },
                        sec,
                    )
                )

    _scan(indet_patterns, "indeterminate", False)
    _scan(pos_patterns, "present", True)
    _scan(neg_patterns, "absent", False)

    if not hits:
        return FieldExtractionV2(field=field_name, status=FindingStatus.unknown)

    ranked, tier = _rank_candidates_by_section(hits)
    statuses = {h["status"] for h, _s in ranked}
    evs = [
        _make_evidence(normalized, spans, h["start"], h["end"], h["rule_id"])
        for h, _s in ranked
    ]
    if "indeterminate" in statuses or len(statuses) > 1:
        reason = "polarity_conflict" if len(statuses) > 1 else "explicit_indeterminate"
        rules_fired.append(f"{field_name}.{reason}")
        return FieldExtractionV2(
            field=field_name,
            status=FindingStatus.indeterminate,
            evidence=evs,
            validation_status="conflict" if len(statuses) > 1 else "valid",
            reason_code=reason,
        )
    status = next(iter(statuses))
    rules_fired.append(f"{field_name}.{status}")
    return FieldExtractionV2(
        field=field_name,
        status=FindingStatus(status),
        original_value=evs[0].quote,
        normalized_value="present" if status == "present" else None,
        evidence=evs,
        validation_status="valid",
        reason_code="addendum_override" if tier == 4 else f"explicit_{status}",
    )


# ---------------------------------------------------------------------------
# Histology, Site, Laterality
# ---------------------------------------------------------------------------

def _extract_histology(
    normalized: str, spans: list[SectionSpan], rules_fired: list[str]
) -> tuple[FieldExtractionV2, FieldExtractionV2, FieldExtractionV2]:
    clear = re.search(r"clear cell|conventional\s*\(\s*clear cell\s*\)", normalized, re.I)
    rcc = re.search(r"renal cell carcinoma", normalized, re.I)
    cancer_val = histology_val = subtype_val = None
    match_span: Optional[tuple[int, int]] = None

    if clear and rcc:
        combined = re.search(
            r"renal cell carcinoma\s*-?\s*conventional\s*\(\s*clear cell\s*\)\s*type|"
            r"clear cell renal cell carcinoma",
            normalized,
            re.I,
        )
        m = combined or rcc
        cancer_val = "renal cell carcinoma"
        histology_val = "clear cell renal cell carcinoma"
        subtype_val = "clear cell"
        match_span = m.span()
    else:
        # Prefer authoritative section match
        best_score = -1
        for label, pattern in HISTOLOGY_PATTERNS:
            for m in re.finditer(pattern, normalized, re.I):
                sec = _section_for_offset(spans, m.start())
                score = sec.authority * 100 - HISTOLOGY_PATTERNS.index((label, pattern))
                if score > best_score:
                    best_score = score
                    if label == "clear cell renal cell carcinoma":
                        cancer_val = "renal cell carcinoma"
                        histology_val = label
                        subtype_val = "clear cell"
                    else:
                        cancer_val = label
                        histology_val = label
                        subtype_val = None
                    match_span = m.span()

    if not match_span or not histology_val:
        return (
            FieldExtractionV2(field="cancer_type", status=FindingStatus.unknown),
            FieldExtractionV2(field="histology", status=FindingStatus.unknown),
            FieldExtractionV2(field="histologic_subtype", status=FindingStatus.unknown),
        )

    s, e = match_span
    ev_c = _make_evidence(normalized, spans, s, e, "cancer_type.phrase")
    ev_h = _make_evidence(normalized, spans, s, e, "histology.phrase")
    rules_fired.extend(["cancer_type.phrase", "histology.phrase"])
    cancer_f = FieldExtractionV2(
        field="cancer_type",
        status=FindingStatus.present,
        original_value=ev_c.quote,
        normalized_value=cancer_val,
        evidence=[ev_c],
        reason_code="explicit_histology_phrase",
    )
    hist_f = FieldExtractionV2(
        field="histology",
        status=FindingStatus.present,
        original_value=ev_h.quote,
        normalized_value=histology_val,
        evidence=[ev_h],
        reason_code="explicit_histology_phrase",
    )
    if subtype_val:
        ev_s = _make_evidence(normalized, spans, s, e, "histologic_subtype.phrase")
        rules_fired.append("histologic_subtype.phrase")
        sub_f = FieldExtractionV2(
            field="histologic_subtype",
            status=FindingStatus.present,
            original_value=ev_s.quote,
            normalized_value=subtype_val,
            evidence=[ev_s],
            reason_code="explicit_subtype_phrase",
        )
    else:
        sub_f = FieldExtractionV2(field="histologic_subtype", status=FindingStatus.unknown)
    return cancer_f, hist_f, sub_f


def _extract_site_and_laterality(
    normalized: str, spans: list[SectionSpan], rules_fired: list[str]
) -> tuple[FieldExtractionV2, FieldExtractionV2]:
    site_hits: list[tuple[dict[str, Any], SectionSpan]] = []
    for canonical, pattern, aliases in SITE_PATTERNS:
        for m in re.finditer(pattern, normalized, re.I):
            sec = _section_for_offset(spans, m.start())
            if sec.name == "clinical_history" and len(sec.text) < 1200:
                continue
            site_hits.append(
                (
                    {
                        "canonical": canonical,
                        "aliases": aliases,
                        "start": m.start(),
                        "end": m.end(),
                    },
                    sec,
                )
            )
    ranked_sites, _ = _rank_candidates_by_section(site_hits)
    unique_sites: list[dict[str, Any]] = []
    seen_canon: set[str] = set()
    for h, _s in ranked_sites:
        if h["canonical"] not in seen_canon:
            seen_canon.add(h["canonical"])
            unique_sites.append(h)

    if len(unique_sites) == 1:
        site = unique_sites[0]
        ev = _make_evidence(normalized, spans, site["start"], site["end"], "primary_site.lexicon")
        rules_fired.append("primary_site.lexicon")
        site_field = FieldExtractionV2(
            field="primary_site",
            status=FindingStatus.present,
            original_value=ev.quote,
            normalized_value=site["canonical"],
            evidence=[ev],
            reason_code="explicit_primary_site",
        )
        aliases = site["aliases"]
    elif len(unique_sites) > 1:
        evs = [
            _make_evidence(normalized, spans, h["start"], h["end"], "primary_site.multiple")
            for h in unique_sites
        ]
        rules_fired.append("primary_site.multiple")
        site_field = FieldExtractionV2(
            field="primary_site",
            status=FindingStatus.indeterminate,
            qualifier={"candidate_sites": [h["canonical"] for h in unique_sites]},
            evidence=evs,
            validation_status="conflict",
            reason_code="multiple_candidate_sites",
        )
        aliases = [alias for h in unique_sites for alias in h["aliases"]]
    else:
        site_field = FieldExtractionV2(field="primary_site", status=FindingStatus.unknown)
        aliases = []

    lat_hits: list[tuple[dict[str, Any], SectionSpan]] = []
    for m in re.finditer(r"laterality\s*[:\-]\s*(left|right|bilateral)\b", normalized, re.I):
        sec = _section_for_offset(spans, m.start())
        lat_hits.append(
            ({"side": m.group(1).lower(), "start": m.start(), "end": m.end()}, sec)
        )
    for alias in aliases:
        for side in ("left", "right", "bilateral"):
            pat = re.compile(
                rf"\b{side}\b.{{0,30}}\b{alias}\b|\b{alias}\b.{{0,30}}\b{side}\b", re.I
            )
            for m in pat.finditer(normalized):
                sec = _section_for_offset(spans, m.start())
                if sec.name == "clinical_history" and len(sec.text) < 1200:
                    continue
                lat_hits.append(({"side": side, "start": m.start(), "end": m.end()}, sec))

    if not lat_hits:
        return site_field, FieldExtractionV2(field="laterality", status=FindingStatus.unknown)

    ranked_lat, _ = _rank_candidates_by_section(lat_hits)
    sides = {h["side"] for h, _s in ranked_lat}
    evs = [
        _make_evidence(normalized, spans, h["start"], h["end"], "laterality.explicit")
        for h, _s in ranked_lat
    ]
    if "bilateral" in sides:
        rules_fired.append("laterality.present")
        return site_field, FieldExtractionV2(
            field="laterality",
            status=FindingStatus.present,
            original_value=evs[0].quote,
            normalized_value="bilateral",
            evidence=evs,
            reason_code="explicit_laterality",
        )
    concrete = sides & {"left", "right"}
    if len(concrete) == 1:
        side_val = next(iter(concrete))
        rules_fired.append("laterality.present")
        return site_field, FieldExtractionV2(
            field="laterality",
            status=FindingStatus.present,
            original_value=evs[0].quote,
            normalized_value=side_val,
            evidence=evs,
            reason_code="explicit_laterality",
        )
    rules_fired.append("laterality.conflict")
    return site_field, FieldExtractionV2(
        field="laterality",
        status=FindingStatus.indeterminate,
        qualifier={"conflicting_sides": sorted(concrete)},
        evidence=evs,
        validation_status="conflict",
        reason_code="conflicting_laterality",
    )


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------

def extract_report_v2(text: str, report_id: Optional[str] = None) -> ExtractionV2Result:
    """Run conservative v2 deterministic extraction returning ExtractionV2Result."""
    normalized = normalize_report_text(text)
    spans = locate_sections(normalized)
    rules_fired: list[str] = []

    cancer_f, hist_f, sub_f = _extract_histology(normalized, spans, rules_fired)
    site_f, lat_f = _extract_site_and_laterality(normalized, spans, rules_fired)
    size_f = _extract_tumor_size(normalized, spans, rules_fired)
    grade_f = _extract_grade(normalized, spans, rules_fired)
    lvi_f = _extract_invasion_field(
        "lymphovascular_invasion",
        normalized,
        spans,
        list(LVI_POSITIVE) + LVI_POS_EXTRA,
        list(LVI_NEGATIVE) + LVI_NEG_EXTRA,
        list(LVI_INDETERMINATE) + LVI_INDET_EXTRA,
        rules_fired,
    )
    pni_f = _extract_invasion_field(
        "perineural_invasion",
        normalized,
        spans,
        list(PNI_POSITIVE) + PNI_POS_EXTRA,
        list(PNI_NEGATIVE) + PNI_NEG_EXTRA,
        list(PNI_INDETERMINATE) + PNI_INDET_EXTRA,
        rules_fired,
    )
    margins_f = _extract_margins(normalized, spans, rules_fired)
    pos_nodes_f, exam_nodes_f = _extract_lymph_nodes(normalized, spans, rules_fired)
    stage_f = _extract_stage(normalized, spans, rules_fired)

    fields = {
        "cancer_type": cancer_f,
        "primary_site": site_f,
        "histology": hist_f,
        "histologic_subtype": sub_f,
        "laterality": lat_f,
        "tumor_size": size_f,
        "histologic_grade": grade_f,
        "lymphovascular_invasion": lvi_f,
        "perineural_invasion": pni_f,
        "margins": margins_f,
        "lymph_nodes_positive": pos_nodes_f,
        "lymph_nodes_examined": exam_nodes_f,
        "pathologic_stage": stage_f,
    }
    missing = [name for name in FIELD_NAMES if fields[name].status == FindingStatus.unknown]
    return ExtractionV2Result(
        report_id=report_id,
        extractor_version="v2.0",
        fields=fields,
        missing_fields=missing,
        rules_fired=rules_fired,
    )


def to_v1_payload(result: ExtractionV2Result) -> dict[str, Any]:
    """Convert an ExtractionV2Result into a v1-compatible dict for scoring and rendering."""
    payload: dict[str, Any] = {}
    evidence_map: dict[str, str] = {}
    for name in FIELD_NAMES:
        f = result.fields[name]
        quote = f.evidence[0].quote if f.evidence else None
        if f.status != FindingStatus.unknown and quote:
            evidence_map[name] = quote
        if name == "tumor_size":
            payload[name] = {
                "status": f.status.value,
                "value": f.normalized_value if f.status == FindingStatus.present else None,
                "unit": f.normalized_unit if f.status == FindingStatus.present else None,
                "raw": f.original_value,
                "original_unit": f.unit,
                "evidence": quote,
            }
        elif name in {"lymph_nodes_positive", "lymph_nodes_examined"}:
            payload[name] = {
                "status": f.status.value,
                "value": f.normalized_value if f.status in {FindingStatus.present, FindingStatus.absent} else None,
                "evidence": quote,
            }
        else:
            payload[name] = {
                "status": f.status.value,
                "value": f.normalized_value if f.status == FindingStatus.present else None,
                "original_value": f.original_value,
                "evidence": quote,
            }
    payload["evidence"] = evidence_map
    payload["missing_fields"] = list(result.missing_fields)
    return payload
