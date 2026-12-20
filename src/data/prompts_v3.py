"""v3 prompts: one builder per task, shared by training data AND evaluation prompts.

v2 trained on full (truncated) reports but evaluated on BM25 snippets: a
train/test mismatch. v3 removes it: `build_context` (CueTrim) is the only way a
report is turned into model input, for both splits.

Caveman note: the *instructions* are not compressed (Adobe's CAVEWOMAN result:
compressing the user prompt hurts accuracy). Only the report context (what the
model reads) and the targets (what it writes) are made shorter.

Example:
    PYTHONPATH=src .venv/bin/python -c "from data.prompts_v3 import *; print(extraction_prompt_v3('[final_diagnosis]\\nMARGINS NEGATIVE.'))"
"""

from __future__ import annotations

from typing import Sequence

from data.compact_targets import COMPACT_FIELDS
from retrieval.cue_trim import cue_trim

EXTRACTION_FIELDS_ALL: tuple[str, ...] = COMPACT_FIELDS

EXTRACTION_V3 = (
    "Extract findings that are explicitly documented in the pathology report.\n"
    "Write one line per field, in this exact order: " + ", ".join(COMPACT_FIELDS) + ".\n"
    'Line format: field: status=value | "verbatim quote". status is present, absent, unknown, or indeterminate.\n'
    "Use unknown (no value, no quote) when the report does not document the field. Not documented is not absent.\n"
    "Copy quotes exactly from the report. Keep numbers and units exactly. Finish with END."
)

QA_V3 = (
    "Answer the question using only the pathology report.\n"
    'Return JSON with keys answer, status, quotation. status is one of: explicit, absent, not_mentioned, indeterminate, conflicting.\n'
    "If the report states the finding (present or negative), quote that sentence exactly. "
    "Use not_mentioned only when no sentence addresses the finding."
)

SUMMARY_V3 = (
    "Write a concise structured summary of this surgical pathology report, one finding per line.\n"
    "Include diagnosis, histology, grade, size, invasion, margins, lymph nodes, and stage only when documented.\n"
    "Keep numbers, units, and negations exactly. End with a 'Not documented:' line. Do not add facts."
)

UNCERTAINTY_V3 = (
    "Decide how the requested finding is documented in the pathology report.\n"
    "Return JSON with keys finding, documentation_state, quotation.\n"
    "documentation_state is one of: explicit, absent, not_mentioned, indeterminate, conflicting.\n"
    "absent means the report explicitly says negative/not identified. not_mentioned means no sentence addresses it."
)


def build_context(
    report_text: str,
    fields: Sequence[str],
    *,
    focus: Sequence[str] = (),
    max_chars: int = 2200,
    field_coverage_k: int = 1,
) -> str:
    """Turn a report into model input with CueTrim (identical for train and eval)."""
    return cue_trim(report_text, fields, focus=focus, max_chars=max_chars, field_coverage_k=field_coverage_k).context


def extraction_prompt_v3(context: str) -> str:
    """Extraction prompt asking for the compact line format."""
    return f"{EXTRACTION_V3}\n\nReport:\n{context}"


def qa_prompt_v3(context: str, question: str) -> str:
    """Single-question QA prompt with short JSON answer (no boilerplate explanation key)."""
    return f"{QA_V3}\n\nQuestion: {question}\n\nReport:\n{context}"


def summary_prompt_v3(context: str) -> str:
    """Structured summary prompt."""
    return f"{SUMMARY_V3}\n\nReport:\n{context}"


def uncertainty_prompt_v3(context: str, question: str) -> str:
    """Documentation-state classification prompt."""
    return f"{UNCERTAINTY_V3}\n\nQuestion: {question}\n\nReport:\n{context}"
