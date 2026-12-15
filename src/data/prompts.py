"""Self-contained prompts. MLX-LM selects the prompt/completion format when both keys exist."""

EXTRACTION_INSTRUCTIONS = """Extract only findings that are explicitly documented in the surgical pathology report.
Use status "unknown" when a finding is not documented. Do not treat an undocumented finding as absent.
Do not infer tumor stage, grade, or other clinical attributes from unrelated statements.
Preserve numerical values. Record tumor size in centimeters when a cm or mm measurement is explicit.
Include a supporting quotation copied from the report for every field that is not unknown.
Return only JSON matching the pathology extraction schema."""

QA_INSTRUCTIONS = """Answer the question using only the pathology report.
Return JSON with keys answer, status, quotation, and explanation.
status must be one of: explicit, absent, not_mentioned, indeterminate, conflicting.
If the report does not mention the finding, use not_mentioned and do not invent a value.
The quotation must be copied from the report when the finding is explicit, absent, indeterminate, or conflicting."""

SUMMARY_INSTRUCTIONS = """Write a concise structured summary of this surgical pathology report.
Include diagnosis, histology, tumor characteristics, invasion, margins, lymph node findings, and stage only when they are documented.
List important missing information separately.
Do not add facts that are absent from the source report."""

UNCERTAINTY_INSTRUCTIONS = """Decide how the requested finding is documented in the pathology report.
Distinguish explicitly present, explicitly absent, not mentioned, ambiguous, and conflicting statements.
Do not convert an omitted finding into a negative finding.
Return JSON with keys finding, documentation_state, answer, quotation, and explanation.
documentation_state must be one of: explicit, absent, not_mentioned, indeterminate, conflicting."""


def extraction_prompt(report_text: str) -> str:
    """Build the Task A prompt, including the instructions and the full report."""
    return (
        f"{EXTRACTION_INSTRUCTIONS}\n\n"
        "Report:\n"
        f"{report_text}\n\n"
        "Return the JSON object now."
    )


def qa_prompt(report_text: str, question: str) -> str:
    """Build one evidence-grounded question prompt."""
    return f"{QA_INSTRUCTIONS}\n\nQuestion: {question}\n\nReport:\n{report_text}"


def summary_prompt(report_text: str) -> str:
    """Build the summarization prompt."""
    return f"{SUMMARY_INSTRUCTIONS}\n\nReport:\n{report_text}"


def uncertainty_prompt(report_text: str, question: str) -> str:
    """Build one uncertainty question prompt."""
    return f"{UNCERTAINTY_INSTRUCTIONS}\n\nQuestion: {question}\n\nReport:\n{report_text}"
