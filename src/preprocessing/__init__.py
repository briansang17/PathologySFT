"""Preprocessing facade: text normalization, lossless sectioning, and CueTrim context selection.

Re-exports the verified v2/v3 preprocessing primitives without duplicating code.
"""

from data.extract import normalize_report_text
from data.extract_v2 import SECTION_AUTHORITY, SectionSpan, locate_sections
from data.prompts_v3 import build_context
from retrieval.cue_trim import cue_trim

__all__ = [
    "SECTION_AUTHORITY",
    "SectionSpan",
    "build_context",
    "cue_trim",
    "locate_sections",
    "normalize_report_text",
]
