"""Task B: evidence-grounded question answering.

Answers are taken from the deterministic extraction. They are not expert labels.
"""

from data.examples import Example, dumps_completion, provenance
from data.extract import extract_report
from data.prompts import qa_prompt
from data.schema import FIELD_NAMES, evidence_supported

QUESTION_PRIORITY = [
    "histologic_grade",
    "tumor_size",
    "lymphovascular_invasion",
    "perineural_invasion",
    "margins",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
    "pathologic_stage",
    "histology",
    "cancer_type",
    "primary_site",
    "laterality",
    "histologic_subtype",
]

QUESTIONS = {
    "histologic_grade": "What histologic grade is documented?",
    "tumor_size": "What tumor size is documented?",
    "lymphovascular_invasion": "Is lymphovascular invasion documented?",
    "perineural_invasion": "Is perineural invasion documented?",
    "margins": "Are the surgical margins involved by tumor?",
    "lymph_nodes_positive": "How many lymph nodes are positive?",
    "lymph_nodes_examined": "How many lymph nodes were examined?",
    "pathologic_stage": "What pathologic stage is documented?",
    "histology": "What histology is documented?",
    "cancer_type": "What cancer type is named in the report?",
    "primary_site": "What primary site is documented?",
    "laterality": "What laterality is documented?",
    "histologic_subtype": "What histologic subtype is documented?",
}

STATUS_TO_QA = {
    "present": "explicit",
    "absent": "absent",
    "unknown": "not_mentioned",
    "indeterminate": "indeterminate",
    "not_applicable": "indeterminate",
}


def _answer_text(name: str, field: dict) -> str:
    status = field["status"]
    if status == "unknown":
        return "Not documented in the report."
    if status == "indeterminate":
        return "The report is ambiguous or contains conflicting statements."
    if status == "absent":
        if name == "lymph_nodes_positive" and field.get("value") == 0:
            return "0 lymph nodes are positive."
        if name == "margins":
            return "Margins are explicitly uninvolved."
        return "The finding is explicitly absent."
    if name == "tumor_size":
        return f"{field['value']} {field['unit']}"
    if name == "lymph_nodes_positive":
        return str(field["value"])
    if name == "lymph_nodes_examined":
        return str(field["value"])
    return str(field.get("value"))


def qa_examples(report: dict, split: str, seed: int, max_questions: int) -> tuple[list[Example], dict | None]:
    """Create up to `max_questions` grounded questions for one report."""
    try:
        extraction, rules = extract_report(report["text_normalized"])
    except Exception as exc:
        return [], {
            "report_id": report["report_id"],
            "task": "qa",
            "reason": "schema_or_parse_error",
            "detail": str(exc),
        }
    unsupported = evidence_supported(extraction, report["text_normalized"])
    if unsupported:
        return [], {
            "report_id": report["report_id"],
            "task": "qa",
            "reason": "evidence_not_in_report",
            "fields": unsupported,
        }
    payload = extraction.model_dump(mode="json")
    examples = []
    ordered = [name for name in QUESTION_PRIORITY if name in FIELD_NAMES]
    reserve_missing = 1 if payload["missing_fields"] else 0
    selected = ordered[: max(0, max_questions - reserve_missing)]
    for name in selected:
        field = payload[name]
        qa_status = STATUS_TO_QA[field["status"]]
        if "conflict" in " ".join(rules) and name in {"histologic_grade", "lymphovascular_invasion", "perineural_invasion", "margins", "pathologic_stage"}:
            if field["status"] == "indeterminate" and any(rule.startswith(f"{name}.conflict") for rule in rules):
                qa_status = "conflicting"
        completion = {
            "answer": _answer_text(name, field),
            "status": qa_status,
            "quotation": field.get("evidence") or "",
            "explanation": (
                "The quotation is copied from the report."
                if field.get("evidence")
                else "No supporting statement was found, so the finding is not documented."
            ),
        }
        if completion["quotation"] and completion["quotation"] not in report["text_normalized"]:
            return [], {
                "report_id": report["report_id"],
                "task": "qa",
                "reason": "quotation_not_in_report",
                "field": name,
            }
        examples.append(
            Example(
                task="qa",
                report_id=report["report_id"],
                patient_id=report["patient_id"],
                split=split,
                prompt=qa_prompt(report["text_normalized"], QUESTIONS[name]),
                completion=dumps_completion(completion),
                reference={"field": name, "extraction": payload, **completion},
                provenance=provenance("generate_qa", rules + [f"question.{name}"], report, seed),
                text_sha256=report["text_sha256"],
            )
        )
    if payload["missing_fields"]:
        missing_completion = {
            "answer": "Not documented: " + ", ".join(payload["missing_fields"]),
            "status": "not_mentioned",
            "quotation": "",
            "explanation": "These schema fields have no explicit statement in the report.",
        }
        examples.append(
            Example(
                task="qa",
                report_id=report["report_id"],
                patient_id=report["patient_id"],
                split=split,
                prompt=qa_prompt(report["text_normalized"], "Which standard findings are not documented?"),
                completion=dumps_completion(missing_completion),
                reference={"field": "missing_fields", "extraction": payload, **missing_completion},
                provenance=provenance("generate_qa", rules + ["question.missing_fields"], report, seed),
                text_sha256=report["text_sha256"],
            )
        )
    return examples[:max_questions], None
