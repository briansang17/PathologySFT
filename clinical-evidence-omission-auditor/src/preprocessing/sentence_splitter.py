"""Clinical sentence segmentation tailored to surgical pathology reports.

Respects clinical units and abbreviations (`cm.`, `mm.`, `No.`, `Dr.`, `vs.`,
`sec.`, `pT1`, decimal measurements) and handles synoptic checklist key-value
items that lack trailing periods.

Example usage:
    python -c "from src.preprocessing.sentence_splitter import split_clinical_sentences; print(split_clinical_sentences('Tumor Size: Greatest diameter is 2.4 cm. Surgical Margins: Free of tumor.'))"
"""

from __future__ import annotations

import re
from typing import List

# Abbreviations that should NOT trigger a sentence split (except unit-ends before capitalized new sentences)
_ABBREV_PATTERN = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|No|Nos|Fig|Figs|Ref|vs|approx|ca|"
    r"sec|St|Inc|Dept|Lab|Spec|Specimens|Vol|Pt|Pts|Hx|Dx|Tx|neg|pos|mod|diff|"
    r"e\.g|i\.e)\.",
    re.IGNORECASE,
)
# Metric units followed by lowercase continuation (e.g., "2.4 cm. in diameter") stay attached;
# case-sensitive so capitalized new sentences (e.g., "2.4 cm. Margins...") still split cleanly.
_UNIT_LOWER_PATTERN = re.compile(r"\b(?:cm|mm|mg|ml|cc|CM|MM)\.(?=\s+[a-z])")

# Boundary splitter: period/question/exclamation followed by whitespace and uppercase/digit
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[\.\?\!])\s+(?=[A-Z0-9\(])")

# Checklist boundary: synoptic fields separated by semicolons or inline "Field Name:" cues
_SEMICOLON_SPLIT_RE = re.compile(r"\s*;\s+(?=[A-Z][a-zA-Z\s\-]{2,30}:)")
_NEWLINE_SPLIT_RE = re.compile(r"\n+")

_SENTINEL = "<DOT>"


def split_clinical_sentences(
    text: str,
    min_chars: int = 12,
    max_chars: int = 600,
) -> List[str]:
    """Split a pathology report section into clean, deduplicated sentences.

    Args:
        text: Section body text.
        min_chars: Minimum character count to retain a sentence.
        max_chars: Maximum character length; overly long run-on OCR blocks are
            split cleanly on clause punctuation.

    Returns:
        Ordered list of cleaned clinical sentence strings.
    """
    if not text or not text.strip():
        return []

    # Protect decimals (e.g., 2.4 cm) and known clinical abbreviations
    protected = re.sub(r"(?<=\d)\.(?=\d)", _SENTINEL, text)
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0)[:-1] + _SENTINEL, protected)
    protected = _UNIT_LOWER_PATTERN.sub(lambda m: m.group(0)[:-1] + _SENTINEL, protected)
    # Protect numbered list prefixes like "1. Kidney" or "A. Left breast"
    protected = re.sub(r"(?:^|(?<=\s))([A-Z]|\d{1,2})\.(?=\s+[A-Z])", r"\1" + _SENTINEL, protected)

    raw_chunks: List[str] = []
    for line in _NEWLINE_SPLIT_RE.split(protected):
        line = line.strip()
        if not line:
            continue
        for semi_part in _SEMICOLON_SPLIT_RE.split(line):
            for sent in _SENTENCE_BOUNDARY_RE.split(semi_part):
                restored = sent.replace(_SENTINEL, ".").strip()
                if restored:
                    raw_chunks.append(restored)

    # Break excessively long OCR run-on blocks cleanly at semicolons or comma clauses
    final_sentences: List[str] = []
    seen_norm = set()
    for chunk in raw_chunks:
        sub_parts = [chunk]
        if len(chunk) > max_chars:
            sub_parts = [p.strip() for p in re.split(r";\s+|(?<=,)\s+(?=(?:Tumor|Margins?|Lymph|Necrosis|Mitotic|Grade|Invasion|No\s+))", chunk) if p.strip()]
            # Hard fallback wrap by word budget if still > max_chars
            wrapped: List[str] = []
            for sp in sub_parts:
                if len(sp) <= max_chars:
                    wrapped.append(sp)
                else:
                    words = sp.split()
                    cur: List[str] = []
                    cur_len = 0
                    for w in words:
                        if cur_len + len(w) + 1 > max_chars and cur:
                            wrapped.append(" ".join(cur))
                            cur = [w]
                            cur_len = len(w)
                        else:
                            cur.append(w)
                            cur_len += len(w) + 1
                    if cur:
                        wrapped.append(" ".join(cur))
            sub_parts = wrapped

        for s in sub_parts:
            s_clean = re.sub(r"\s+", " ", s).strip(" -•\t")
            if len(s_clean) < min_chars:
                continue
            # Filter out purely numeric/punctuation OCR debris
            alpha_count = sum(c.isalpha() for c in s_clean)
            if alpha_count < 6:
                continue
            norm_key = re.sub(r"\W+", "", s_clean.lower())
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)
            final_sentences.append(s_clean)

    return final_sentences
