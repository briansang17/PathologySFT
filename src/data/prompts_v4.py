"""v4 prompt bank: paraphrases the v3 instructions so SFT generalizes across phrasings.

Index 0 of every bank is the exact canonical v3 instruction so v3 evaluation prompts
remain 100% compatible. Paraphrases keep the same output contract and clinical rules
(missing != absent, verbatim quotes, exact numbers/units) while varying wording and
structure so a 1B SLM learns the *task* instead of memorizing one header string.
"""

from __future__ import annotations

import random

from data.compact_targets import COMPACT_FIELDS
from data.prompts_v3 import EXTRACTION_V3, QA_V3, SUMMARY_V3, UNCERTAINTY_V3

_FIELDS_STR = ", ".join(COMPACT_FIELDS)

EXTRACTION_TEMPLATES: tuple[str, ...] = (
    EXTRACTION_V3,
    (
        "Read the surgical pathology report below and extract each documented clinical field.\n"
        f"Output exactly one line per field in order: {_FIELDS_STR}.\n"
        'Format: field: status=value | "exact quote" (status in: present, absent, unknown, indeterminate).\n'
        "If a finding is not mentioned, output field: unknown (never mark missing text as absent). End with END."
    ),
    (
        "Task: Structured pathology extraction.\n"
        f"Fields (preserve order): {_FIELDS_STR}.\n"
        'Use compact lines: field: status=value | "verbatim evidence". '
        "Allowed statuses: present, absent, unknown, indeterminate.\n"
        "Preserve all numbers, units, and negations verbatim. Close with END."
    ),
)

QA_TEMPLATES: tuple[str, ...] = (
    QA_V3,
    (
        "Based strictly on the pathology report, answer the clinical question.\n"
        "Output a JSON object with keys: answer, status, quotation.\n"
        "Valid status values: explicit, absent, not_mentioned, indeterminate, conflicting.\n"
        "Include an exact quote when the report addresses the finding. Use not_mentioned only if it is completely omitted."
    ),
    (
        "Pathology QA — do not guess or infer beyond the text.\n"
        'Return JSON: {"answer": "...", "status": "...", "quotation": "..."}.\n'
        "status must be explicit, absent, not_mentioned, indeterminate, or conflicting. Copy quotations verbatim."
    ),
)

SUMMARY_TEMPLATES: tuple[str, ...] = (
    SUMMARY_V3,
    (
        "Summarize the documented findings from this pathology report, one finding per line.\n"
        "Cover diagnosis, histology, grade, tumor size, invasion, margins, lymph nodes, and stage only if stated.\n"
        "Do not change numbers, units, or negations. Finish with a 'Not documented:' line."
    ),
    (
        "Create a brief factual pathology summary (one item per line).\n"
        "Report only facts explicitly present or explicitly negated in the text. "
        "List omitted fields after 'Not documented:'. Avoid speculation."
    ),
)

UNCERTAINTY_TEMPLATES: tuple[str, ...] = (
    UNCERTAINTY_V3,
    (
        "Classify how the report documents the requested clinical finding.\n"
        "Output JSON with keys: finding, documentation_state, quotation.\n"
        "Allowed states: explicit, absent, not_mentioned, indeterminate, conflicting.\n"
        "Use absent only for explicit negation (e.g., negative/not identified). Use not_mentioned when unstated."
    ),
    (
        "Determine the documentation status of the target finding in the report below.\n"
        'Respond with JSON: {"finding": "...", "documentation_state": "...", "quotation": "..."}.\n'
        "States: explicit, absent, not_mentioned, indeterminate, conflicting."
    ),
)


def pick_template(templates: tuple[str, ...], rng: random.Random, canonical_prob: float = 0.4) -> str:
    """Return the canonical template with probability `canonical_prob`, else a paraphrase."""
    if len(templates) <= 1 or rng.random() < canonical_prob:
        return templates[0]
    return rng.choice(templates[1:])


def extraction_prompt_v4(context: str, rng: random.Random, canonical_prob: float = 0.4) -> str:
    return f"{pick_template(EXTRACTION_TEMPLATES, rng, canonical_prob)}\n\nReport:\n{context}"


def qa_prompt_v4(context: str, question: str, rng: random.Random, canonical_prob: float = 0.4) -> str:
    return f"{pick_template(QA_TEMPLATES, rng, canonical_prob)}\n\nQuestion: {question}\n\nReport:\n{context}"


def summary_prompt_v4(context: str, rng: random.Random, canonical_prob: float = 0.4) -> str:
    return f"{pick_template(SUMMARY_TEMPLATES, rng, canonical_prob)}\n\nReport:\n{context}"


def uncertainty_prompt_v4(context: str, question: str, rng: random.Random, canonical_prob: float = 0.4) -> str:
    return f"{pick_template(UNCERTAINTY_TEMPLATES, rng, canonical_prob)}\n\nQuestion: {question}\n\nReport:\n{context}"
