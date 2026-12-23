"""Module A: Offset-preserving pathology text preprocessing.

Preserves:
- Verbatim original report text for exact substring evidence grounding
- Negation, uncertainty, rare clinical terms, measurements, and units
- Character map from normalized_text index -> original_text index

Detects:
- Whitespace / formatting artifacts
- Duplicate sentences/paragraphs
- Likely truncated reports
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Optional

from flagit_pathology.contracts import PreprocessedReport

# Known non-clinical OCR / formatting artifacts only (never remove rare medical terms)
_ARTIFACT_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

# Heuristic truncation markers commonly seen in incomplete pathology exports
_TRUNCATION_PATTERNS = [
    re.compile(r"\.\.\.\s*$"),
    re.compile(r"\[truncated\]", re.IGNORECASE),
    re.compile(r"\bcontinued on next page\s*$", re.IGNORECASE),
    re.compile(r"\bsee addendum\b.*$", re.IGNORECASE),
]

_EXPECTED_END_PUNCT = (".", ")", "]", "!", "?", ":")


def normalize_with_offsets(original_text: str) -> tuple[str, list[int]]:
    """Normalize whitespace and control artifacts while mapping indices back to original.

    Returns:
        (normalized_text, char_map) where char_map[i] is the character offset in
        original_text corresponding to normalized_text[i].
    """
    norm_chars: list[str] = []
    char_map: list[int] = []
    prev_space = True
    prev_newline_count = 0

    for idx, ch in enumerate(original_text):
        # Drop invisible control artifacts
        if _ARTIFACT_RE.match(ch):
            continue
        if ch == "\r":
            # Normalize \r\n or \r to \n (avoid double newline for \r\n)
            if idx + 1 < len(original_text) and original_text[idx + 1] == "\n":
                continue
            ch = "\n"

        if ch == "\n":
            # Trim trailing space before newline
            while norm_chars and norm_chars[-1] == " ":
                norm_chars.pop()
                char_map.pop()
            if prev_newline_count < 2:
                norm_chars.append("\n")
                char_map.append(idx)
            prev_newline_count += 1
            prev_space = True
            continue

        prev_newline_count = 0
        if ch in (" ", "\t", "\xa0"):
            if not prev_space:
                norm_chars.append(" ")
                char_map.append(idx)
                prev_space = True
            continue

        # Normalize typographic dashes/quotes only 1-to-1 to preserve exact offset length
        if ch in ("\u2013", "\u2014"):
            ch = "-"
        elif ch in ("\u2018", "\u2019"):
            ch = "'"
        elif ch in ("\u201c", "\u201d"):
            ch = '"'

        norm_chars.append(ch)
        char_map.append(idx)
        prev_space = False

    # Trim trailing whitespace
    while norm_chars and norm_chars[-1] in (" ", "\n"):
        norm_chars.pop()
        char_map.pop()

    return "".join(norm_chars), char_map


def detect_duplicates(text: str, min_length: int = 35) -> list[str]:
    """Return repeated sentences/lines of meaningful length."""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if len(p.strip()) >= min_length]
    counts = Counter(" ".join(p.lower().split()) for p in parts)
    seen_norm = set()
    duplicates: list[str] = []
    for p in parts:
        key = " ".join(p.lower().split())
        if counts[key] > 1 and key not in seen_norm:
            duplicates.append(p)
            seen_norm.add(key)
    return duplicates


def detect_truncation(text: str) -> tuple[bool, list[str]]:
    """Heuristically flag likely truncated pathology reports."""
    warnings: list[str] = []
    stripped = text.strip()
    if not stripped:
        return True, ["empty_report"]
    if len(stripped) < 40:
        warnings.append("very_short_report")
    for pat in _TRUNCATION_PATTERNS:
        if pat.search(stripped):
            warnings.append(f"truncation_marker:{pat.pattern}")
    # Ends abruptly mid-sentence (long text ending on an alphanumeric word with no punctuation)
    if len(stripped) > 200 and not stripped.endswith(_EXPECTED_END_PUNCT):
        last_word = stripped.split()[-1] if stripped.split() else ""
        if last_word.lower() in {"the", "a", "an", "of", "in", "to", "and", "or", "with", "is", "are", "for"}:
            warnings.append("abrupt_stop_word_ending")
    is_truncated = any(
        w.startswith("truncation_marker:") or w in {"empty_report", "abrupt_stop_word_ending"}
        for w in warnings
    )
    return is_truncated, warnings


def preprocess_report(
    report_id: str,
    text: str,
    *,
    patient_id: Optional[str] = None,
    cancer_type: Optional[str] = None,
    institution: Optional[str] = None,
    detect_sections: bool = True,
) -> PreprocessedReport:
    """Run Module A preprocessing (and optionally Module B section detection)."""
    original_text = text if text is not None else ""
    normalized_text, char_map = normalize_with_offsets(original_text)
    sha256 = hashlib.sha256(original_text.encode("utf-8")).hexdigest()
    duplicates = detect_duplicates(normalized_text)
    is_truncated, warnings = detect_truncation(normalized_text)

    if duplicates:
        warnings.append(f"duplicate_segments:{len(duplicates)}")

    sections = []
    if detect_sections and original_text:
        from flagit_pathology.section_detection.detector import detect_report_sections

        sections = detect_report_sections(original_text)

    return PreprocessedReport(
        report_id=report_id,
        patient_id=patient_id,
        cancer_type=cancer_type,
        institution=institution,
        original_text=original_text,
        normalized_text=normalized_text,
        char_map=char_map,
        text_sha256=sha256,
        is_truncated=is_truncated,
        has_duplicates=bool(duplicates),
        duplicate_sentences=duplicates,
        sections=sections,
        warnings=warnings,
    )
