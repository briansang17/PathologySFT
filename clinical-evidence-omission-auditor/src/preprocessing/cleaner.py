"""OCR artifact cleanup and boilerplate/duplication removal for TCGA pathology reports.

TCGA-Reports texts originate from OCR-processed PDFs containing characteristic
artifacts: stray line-break periods before lowercase continuations (e.g.,
`Tubular adenocarcinoma of the. stomach.`), electronic signature attestations,
page counters (`page 1 / 1`), redaction markers, and duplicated clauses.

Example usage:
    python -c "from src.preprocessing.cleaner import clean_pathology_text; print(clean_pathology_text('Tumor of the. colon. Page 1 / 2.'))"
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

# Common OCR boilerplate / legal attestation / pagination patterns
_BOILERPLATE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(
        r"\b[IJ1]?\s*ATTEST\s+THAT\s+THE\s+ABOVE\s+DIAGNOSIS\s+IS\s+BASED\s+UPON\s+MY\s+PERSONAL\s+"
        r"EXAMINATION[\s\S]{0,240}?(?:REPORT\.?|MATERIAL\)?\.?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bElectronically\s+signed\s+(?:out\s+)?by\b[^\n.]{0,120}\.?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bPage\s+\d+\s*(?:/|of)\s*\d+\b\.?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcopy\s+No\.?\s*\d+\b\.?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bCost\s+of\s+diagnostic\s+procedure\.?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bExpected\s+time\s+of\s+examination\s*:?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bDate\s+of\s+Rece[il]pt\s*:?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bUUID\s*:\s*[A-Fa-f0-9-]{8,}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bTSS\s+Patient\s+ID\s*:?\s*\S*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bREDACTED\b",
        re.IGNORECASE,
    ),
]

# Common TCGA OCR misspellings in staging / clinical headers
_OCR_REPLACEMENTS = [
    (re.compile(r"\bpNO\b"), "pN0"),
    (re.compile(r"\bpMO\b"), "pM0"),
    (re.compile(r"\bpT0O\b"), "pT0"),
    (re.compile(r"\bIHAVE\b"), "I HAVE"),
    (re.compile(r"\bRecelpt\b"), "Receipt"),
    (re.compile(r"\bLymphonodulitis\s+reactivaNo\b"), "Lymphonodulitis reactiva No"),
    (re.compile(r"(\d)\s*[X×]\s*(\d)"), r"\1 x \2"),
]

# Period inserted by OCR line-wrapping directly before a lowercase continuation word
_BROKEN_PERIOD_RE = re.compile(r"(?<=[A-Za-z0-9,])\.\s+(?=[a-z])")
# Stray multiple punctuation or OCR border lines (e.g., "-----", "=====", "*****")
_DECORATION_RE = re.compile(r"[=_*~#]{3,}|-{3,}|\|{2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_PERIOD_RE = re.compile(r"\.{2,}")


def clean_pathology_text(raw_text: str) -> str:
    """Clean OCR artifacts, boilerplate attestations, and duplicated spans from raw report text.

    Args:
        raw_text: Original unstructured pathology report string.

    Returns:
        Normalized and deduplicated pathology report text.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""

    # Normalize Unicode compatibility forms and strip non-printable control chars
    text = unicodedata.normalize("NFKC", raw_text)
    text = "".join(ch if (ch.isprintable() or ch == "\n") else " " for ch in text)

    # Remove decorative borders and known administrative/legal boilerplate
    text = _DECORATION_RE.sub(" ", text)
    for pattern in _BOILERPLATE_PATTERNS:
        text = pattern.sub(" ", text)

    # Apply conservative OCR character fixes
    for pattern, repl in _OCR_REPLACEMENTS:
        text = pattern.sub(repl, text)

    # Repair OCR mid-sentence line-break periods before lowercase words
    # (preserves decimals like 2.4 cm and sentence breaks followed by capitals)
    text = _BROKEN_PERIOD_RE.sub(" ", text)

    # Collapse repeated punctuation and normalize spacing
    text = _MULTI_PERIOD_RE.sub(".", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)

    # Deduplicate consecutive identical lines/clauses (frequent in multi-page OCR footers)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    deduped_lines: List[str] = []
    seen_long_lines = set()
    for ln in lines:
        norm_ln = re.sub(r"\W+", " ", ln.lower()).strip()
        if len(norm_ln) >= 40:
            if norm_ln in seen_long_lines:
                continue
            seen_long_lines.add(norm_ln)
        elif deduped_lines and norm_ln == re.sub(r"\W+", " ", deduped_lines[-1].lower()).strip():
            continue
        deduped_lines.append(ln)

    cleaned = "\n".join(deduped_lines).strip()
    return cleaned
