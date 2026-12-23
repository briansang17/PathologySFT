"""Module B: Pathology report section identification.

Identifies the 9 target pathology sections while preserving exact character
offsets into the original report text. Supports inline headings common in
TCGA OCR exports (e.g., "Clinical Diagnosis & History: ... Gross Description: ...").
"""

from __future__ import annotations

import re
from typing import Iterable

from flagit_pathology.contracts import SectionSpan

# Lower number = higher authority for final structured values
SECTION_PRIORITY: dict[str, int] = {
    "synoptic_report": 1,
    "final_diagnosis": 2,
    "immunohistochemistry": 3,
    "molecular_findings": 3,
    "microscopic_description": 4,
    "comment": 5,
    "gross_description": 6,
    "specimen": 7,
    "clinical_history": 8,
    "preamble": 9,
}

# Ordered carefully to match multi-word headings before generic substrings
_HEADING_PATTERNS: list[tuple[str, str]] = [
    ("synoptic_report", r"(?:synoptic\s+(?:report|summary|diagnosis|template)|cancer\s+protocol\s+summary|case\s+summary)"),
    ("final_diagnosis", r"(?:final\s+(?:pathologic\s+|anatomic\s+)?diagnosis|surgical\s+pathology\s+diagnosis|pathologic\s+diagnosis|diagnosis(?:\s*\(s\))?)"),
    ("immunohistochemistry", r"(?:immunohistochem(?:istry|ical)(?:\s+(?:studies|stains|results|findings|panel))?|ihc(?:\s+results)?|special\s+stains(?:\s+and\s+immunohistochemistry)?)"),
    ("molecular_findings", r"(?:molecular\s+(?:findings|studies|testing|pathology|analysis|results|profile)|genomic\s+findings|biomarker\s+(?:results|testing|summary)|fish(?:\s+results)?)"),
    ("microscopic_description", r"(?:microscopic\s+(?:description|examination|findings)|histologic\s+(?:description|findings)|microscopic)"),
    ("comment", r"(?:comments?|notes?|addendum|consultation\s+note)"),
    ("gross_description", r"(?:gross\s+(?:description|examination|findings|pathology)|macroscopic\s+(?:description|findings)|gross)"),
    ("specimen", r"(?:specimens?\s+(?:submitted|received|source)|tissue\s+submitted|procedure\s*/\s*specimen)"),
    ("clinical_history", r"(?:clinical\s+(?:history|diagnosis\s*&\s*history|information|data|indication|notes?)|pre[- ]?operative\s+diagnosis|history)"),
]

_COMBINED_HEADING_RE = re.compile(
    r"(?:^|(?<=\n)|(?<=[.;]\s))\s*(?P<heading>"
    + "|".join(f"(?P<{name}>{pat})" for name, pat in _HEADING_PATTERNS)
    + r")\s*:",
    re.IGNORECASE,
)


def _match_section_name(match: re.Match[str]) -> str:
    for name, _ in _HEADING_PATTERNS:
        if match.group(name) is not None:
            return name
    return "preamble"


def detect_report_sections(original_text: str) -> list[SectionSpan]:
    """Segment report text into SectionSpans with verbatim original offsets."""
    if not original_text:
        return []

    matches = list(_COMBINED_HEADING_RE.finditer(original_text))
    if not matches:
        return [
            SectionSpan(
                name="final_diagnosis",
                heading=None,
                start=0,
                end=len(original_text),
                text=original_text,
                priority=SECTION_PRIORITY["final_diagnosis"],
            )
        ]

    sections: list[SectionSpan] = []

    # Capture any text preceding the first heading as preamble
    first_start = matches[0].start("heading")
    if first_start > 0 and original_text[:first_start].strip():
        sections.append(
            SectionSpan(
                name="preamble",
                heading=None,
                start=0,
                end=first_start,
                text=original_text[:first_start],
                priority=SECTION_PRIORITY["preamble"],
            )
        )

    for i, m in enumerate(matches):
        name = _match_section_name(m)
        heading = m.group("heading").strip()
        start = m.start("heading")
        end = matches[i + 1].start("heading") if i + 1 < len(matches) else len(original_text)
        # Skip degenerate empty sections only if completely blank
        chunk = original_text[start:end]
        sections.append(
            SectionSpan(
                name=name,
                heading=heading,
                start=start,
                end=end,
                text=chunk,
                priority=SECTION_PRIORITY.get(name, 9),
            )
        )

    return sections


def get_prioritized_sections(
    sections: Iterable[SectionSpan],
    priority_names: list[str] | None = None,
) -> list[SectionSpan]:
    """Return sections ordered by variable-specific priority, then global priority."""
    sections_list = list(sections)
    if not priority_names:
        return sorted(sections_list, key=lambda s: (s.priority, s.start))
    rank = {name: idx for idx, name in enumerate(priority_names)}
    return sorted(
        sections_list,
        key=lambda s: (rank.get(s.name, 100 + s.priority), s.start),
    )
