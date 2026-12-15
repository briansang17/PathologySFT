"""Pathology report section header recognition and segmentation.

Handles heterogeneous TCGA report formats across 33 cancer types and hundreds of
contributing tissue source sites without assuming a fixed template.

Example usage:
    python -c "from src.preprocessing.sectionizer import split_into_sections; print(split_into_sections('DIAGNOSIS: Invasive ductal carcinoma. Gross Description: Firm tan mass.'))"
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ReportSection:
    """Represents a detected section within a pathology report."""

    section: str
    raw_header: str
    text: str
    char_start: int
    char_end: int


# Ordered mapping of canonical pathology section names to header regexes
_SECTION_HEADER_PATTERNS: List[Tuple[str, str]] = [
    ("FINAL_DIAGNOSIS", r"(?:FINAL\s+PATHOLOGIC\s+DIAGNOSIS|FINAL\s+DIAGNOSIS|PATHOLOGIC(?:AL)?\s+DIAGNOSIS|HISTOPATHOLOGIC(?:AL)?\s+DIAGNOSIS|SURGICAL\s+PATHOLOGY\s+DIAGNOSIS|DIAGNOSIS\s+DETAILS|DIAGNOSIS|IMPRESSION)"),
    ("SYNOPTIC_SUMMARY", r"(?:SYNOPTIC\s+REPORT|SYNOPTIC\s+SUMMARY|SYNOPTIC\s+DATA|FORMATTED\s+PATH\s+REPORTS|CANCER\s+PROTOCOL|PATHOLOGIC\s+STAGING|STAGING\s+SUMMARY|TUMOR\s+CHECKLIST|TISSUE\s+CHECKLIST)"),
    ("CLINICAL_HISTORY", r"(?:CLINICAL\s+DIAGNOSIS\s*&\s*HISTORY|CLINICAL\s+DIAGNOSIS|CLINICAL\s+HISTORY|CLINICAL\s+INFORMATION|CLINICAL\s+NOTES|PRE-?OP(?:ERATIVE)?\s+DIAGNOSIS|POST-?OP(?:ERATIVE)?\s+DIAGNOSIS|INDICATION)"),
    ("SPECIMEN", r"(?:SPECIMENS?\s+SUBMITTED|SPECIMEN\s+RECEIVED|SPECIMEN\s+TYPE|SPECIMENS?|MATERIAL(?:\s+SUBMITTED)?)"),
    ("GROSS_DESCRIPTION", r"(?:GROSS\s+DESCRIPTION|MACROSCOPIC\s+DESCRIPTION|GROSS\s+EXAMINATION|GROSS\s+PATHOLOGY|GROSS\s+FINDINGS)"),
    ("MICROSCOPIC_DESCRIPTION", r"(?:MICROSCOPIC\s+DESCRIPTION|MICROSCOPIC\s+EXAMINATION|MICROSCOPIC\s+FINDINGS|HISTOLOGIC(?:AL)?\s+DESCRIPTION|HISTOLOGY)"),
    ("IMMUNOHISTOCHEMISTRY", r"(?:IMMUNOHISTOCHEMISTRY|IMMUNOSTAIN(?:S|ING)?|ANCILLARY\s+STUDIES|SPECIAL\s+STAINS|MOLECULAR\s+(?:STUDIES|TESTING|PATHOLOGY)|BIOMARKERS?)"),
    ("ADDENDUM", r"(?:ADDENDUM\s+DIAGNOSIS|ADDENDUM|AMENDMENT|SUPPLEMENTAL\s+REPORT)"),
    ("COMMENT", r"(?:PATHOLOGIST\s+COMMENT|COMMENTS?|NOTE|REMARKS?)"),
]

# Build combined regex matching section headers occurring at line start or after sentence punctuation
_COMBINED_HEADER_PARTS = [
    f"(?P<{name}>{pattern})" for name, pattern in _SECTION_HEADER_PATTERNS
]
_SECTION_REGEX = re.compile(
    r"(?:^|(?<=[\n\.\;\:]))\s*(?:"
    + "|".join(_COMBINED_HEADER_PARTS)
    + r")\s*(?::|(?=\s+[A-Z0-9])|\.(?=\s+[A-Z0-9]))",
    re.IGNORECASE,
)


def split_into_sections(cleaned_text: str) -> List[ReportSection]:
    """Segment a cleaned pathology report into canonical sections.

    If no recognizable headers exist (common in short or non-standard TCGA OCR
    reports), the entire report is returned under a single `UNSTRUCTURED` section.

    Args:
        cleaned_text: Preprocessed report string.

    Returns:
        Ordered list of `ReportSection` spans with non-empty text.
    """
    if not cleaned_text or not cleaned_text.strip():
        return []

    matches = list(_SECTION_REGEX.finditer(cleaned_text))
    if not matches:
        return [
            ReportSection(
                section="UNSTRUCTURED",
                raw_header="",
                text=cleaned_text.strip(),
                char_start=0,
                char_end=len(cleaned_text),
            )
        ]

    sections: List[ReportSection] = []

    # Preserve leading text prior to the first explicit header
    first_start = matches[0].start()
    if first_start > 15:
        lead = cleaned_text[:first_start].strip()
        if lead:
            sections.append(
                ReportSection(
                    section="HEADER_PREAMBLE",
                    raw_header="",
                    text=lead,
                    char_start=0,
                    char_end=first_start,
                )
            )

    for idx, match in enumerate(matches):
        canonical_name = match.lastgroup or "OTHER"
        raw_header = match.group(0).strip()
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_text)
        body_text = cleaned_text[body_start:body_end].strip()
        if body_text:
            sections.append(
                ReportSection(
                    section=canonical_name,
                    raw_header=raw_header,
                    text=body_text,
                    char_start=body_start,
                    char_end=body_end,
                )
            )

    return sections
