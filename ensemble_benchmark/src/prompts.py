"""Five equivalent strict-JSON extraction prompts (P1-P5) for E2 and E4."""

from __future__ import annotations

from dataclasses import dataclass

SCORED_FIELDS: tuple[str, ...] = (
    "histologic_grade",
    "histology",
    "laterality",
    "lymph_nodes_examined",
    "lymph_nodes_positive",
    "lymphovascular_invasion",
    "margins",
    "pathologic_stage",
    "perineural_invasion",
    "tumor_size",
)

JSON_CONTRACT = (
    'Return ONLY a single valid JSON object with exactly these 10 keys: '
    + ", ".join(SCORED_FIELDS)
    + ". "
    'Each key maps to an object {"status": ..., "value": ..., "unit": ..., "evidence": ...}. '
    'status MUST be one of: "present", "absent", "unknown", "indeterminate". '
    'Use "unknown" (value: null, evidence: null) when a finding is not reported — NEVER treat missing as "absent". '
    'Use "absent" ONLY when explicitly stated as negative/uninvolved (for lymph_nodes_positive=0, use status="absent", value=0). '
    'Use "indeterminate" when equivocal or conflicting. '
    'Report tumor_size in cm (or mm with unit="mm"). Do not add markdown fences or extra commentary.'
)


@dataclass(frozen=True)
class PromptTemplate:
    prompt_id: str
    label: str
    instruction: str

    def render(self, report_text: str) -> str:
        return f"{self.instruction}\n\nPathology Report:\n{report_text.strip()}\n\nJSON:"


PROMPTS: dict[str, PromptTemplate] = {
    "P1": PromptTemplate(
        prompt_id="P1",
        label="direct_clinical",
        instruction=(
            "Extract the explicitly documented surgical pathology findings from the report below.\n"
            + JSON_CONTRACT
        ),
    ),
    "P2": PromptTemplate(
        prompt_id="P2",
        label="strict_auditor",
        instruction=(
            "You are a careful pathology data extractor. Record only what the report explicitly states; "
            "do not infer or guess unmentioned values.\n"
            + JSON_CONTRACT
        ),
    ),
    "P3": PromptTemplate(
        prompt_id="P3",
        label="status_first",
        instruction=(
            "For each requested pathology field, first determine whether it is present, absent, unknown "
            "(not reported), or indeterminate in the text, then copy its value and supporting quote.\n"
            + JSON_CONTRACT
        ),
    ),
    "P4": PromptTemplate(
        prompt_id="P4",
        label="structured_registry",
        instruction=(
            "Populate a structured cancer registry JSON record using only verbatim evidence from the "
            "following pathology report. Leave undocumented items as unknown.\n"
            + JSON_CONTRACT
        ),
    ),
    "P5": PromptTemplate(
        prompt_id="P5",
        label="negation_aware",
        instruction=(
            "Read the pathology report carefully, paying close attention to negations (negative, uninvolved, "
            "not identified = absent) vs omissions (not mentioned = unknown) vs equivocal phrasing (= indeterminate).\n"
            + JSON_CONTRACT
        ),
    ),
}

PROMPT_IDS: tuple[str, ...] = tuple(PROMPTS.keys())
