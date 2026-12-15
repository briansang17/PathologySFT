"""Task A: structured extraction examples.

Example:
    python -c "from data.generate_extraction import extraction_example; print('ok')"
"""

from data.examples import Example, dumps_completion, provenance
from data.extract import extract_report
from data.prompts import extraction_prompt
from data.schema import evidence_supported


def extraction_example(report: dict, split: str, seed: int) -> tuple[Example | None, dict | None]:
    """Build one extraction example. A reject record is returned when evidence is unsupported."""
    try:
        extraction, rules = extract_report(report["text_normalized"])
    except Exception as exc:
        return None, {
            "report_id": report["report_id"],
            "task": "extraction",
            "reason": "schema_or_parse_error",
            "detail": str(exc),
        }
    unsupported = evidence_supported(extraction, report["text_normalized"])
    if unsupported:
        return None, {
            "report_id": report["report_id"],
            "task": "extraction",
            "reason": "evidence_not_in_report",
            "fields": unsupported,
        }
    payload = extraction.model_dump(mode="json")
    example = Example(
        task="extraction",
        report_id=report["report_id"],
        patient_id=report["patient_id"],
        split=split,
        prompt=extraction_prompt(report["text_normalized"]),
        completion=dumps_completion(payload),
        reference=payload,
        provenance=provenance("generate_extraction", rules, report, seed),
        text_sha256=report["text_sha256"],
    )
    return example, None
