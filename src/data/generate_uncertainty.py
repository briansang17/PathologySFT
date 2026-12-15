"""Task D: questions that require a present, absent, missing, or conflicting decision."""

from data.examples import Example, dumps_completion, provenance
from data.extract import extract_report
from data.prompts import uncertainty_prompt
from data.schema import evidence_supported

TARGETS = [
    ("lymphovascular_invasion", "How is lymphovascular invasion documented?"),
    ("perineural_invasion", "How is perineural invasion documented?"),
    ("margins", "How is margin involvement documented?"),
    ("histologic_grade", "How is histologic grade documented?"),
    ("pathologic_stage", "How is pathologic stage documented?"),
    ("tumor_size", "How is tumor size documented?"),
]


def _state(field_name: str, field: dict, rules: list[str]) -> str:
    if any(rule.startswith(f"{field_name}.conflict") for rule in rules):
        return "conflicting"
    status = field["status"]
    if status == "present":
        return "explicit"
    if status == "absent":
        return "absent"
    if status == "unknown":
        return "not_mentioned"
    return "indeterminate"


def _answer(state: str, field: dict) -> str:
    if state == "explicit":
        value = field.get("value")
        unit = field.get("unit")
        if unit:
            return f"Explicitly documented: {value} {unit}."
        return f"Explicitly documented: {value}."
    if state == "absent":
        return "Explicitly documented as absent."
    if state == "not_mentioned":
        return "Not mentioned. This is not evidence of absence."
    if state == "conflicting":
        return "Conflicting statements are present. The finding is indeterminate."
    return "The documentation is ambiguous or indeterminate."


def uncertainty_examples(report: dict, split: str, seed: int, max_questions: int) -> tuple[list[Example], dict | None]:
    """Generate uncertainty items. Prefer a mix of known, absent, and unknown fields."""
    try:
        extraction, rules = extract_report(report["text_normalized"])
    except Exception as exc:
        return [], {
            "report_id": report["report_id"],
            "task": "uncertainty",
            "reason": "schema_or_parse_error",
            "detail": str(exc),
        }
    unsupported = evidence_supported(extraction, report["text_normalized"])
    if unsupported:
        return [], {
            "report_id": report["report_id"],
            "task": "uncertainty",
            "reason": "evidence_not_in_report",
            "fields": unsupported,
        }
    payload = extraction.model_dump(mode="json")
    grouped = {"explicit": [], "absent": [], "not_mentioned": [], "indeterminate": [], "conflicting": []}
    for name, question in TARGETS:
        field = payload[name]
        state = _state(name, field, rules)
        grouped[state].append((name, question, field, state))
    chosen = []
    # Round-robin so a report with only unknowns does not crowd out other states.
    while len(chosen) < max_questions and any(grouped.values()):
        for state in ("explicit", "absent", "not_mentioned", "conflicting", "indeterminate"):
            if grouped[state] and len(chosen) < max_questions:
                chosen.append(grouped[state].pop(0))
    examples = []
    for name, question, field, state in chosen:
        completion = {
            "finding": name,
            "documentation_state": state,
            "answer": _answer(state, field),
            "quotation": field.get("evidence") or "",
            "explanation": "The state is assigned only from explicit report text or from the absence of a statement.",
        }
        examples.append(
            Example(
                task="uncertainty",
                report_id=report["report_id"],
                patient_id=report["patient_id"],
                split=split,
                prompt=uncertainty_prompt(report["text_normalized"], question),
                completion=dumps_completion(completion),
                reference=completion,
                provenance=provenance("generate_uncertainty", rules + [f"uncertainty.{name}"], report, seed),
                text_sha256=report["text_sha256"],
            )
        )
    return examples, None
