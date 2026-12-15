"""Task C: summaries that mention only documented facts and named gaps.

Example:
    python -m data.generate_summaries
"""

from data.examples import Example, provenance
from data.extract import extract_report
from data.prompts import summary_prompt
from data.schema import evidence_supported


def render_summary(payload: dict) -> str:
    """Render a summary from an extraction object. Unknown facts are listed as missing."""
    lines = []
    histology = payload["histology"]
    if histology["status"] == "present":
        lines.append(f"Diagnosis/histology: {histology['value']}.")
    subtype = payload["histologic_subtype"]
    if subtype["status"] == "present":
        lines.append(f"Histologic subtype: {subtype['value']}.")
    site = payload["primary_site"]
    if site["status"] == "present":
        lines.append(f"Primary site: {site['value']}.")
    side = payload["laterality"]
    if side["status"] == "present":
        lines.append(f"Laterality: {side['value']}.")
    grade = payload["histologic_grade"]
    if grade["status"] == "present":
        lines.append(f"Histologic grade: {grade['value']}.")
    elif grade["status"] == "indeterminate":
        lines.append("Histologic grade: conflicting or ambiguous statements are present.")
    size = payload["tumor_size"]
    if size["status"] == "present":
        lines.append(f"Tumor size: {size['value']} {size['unit']}.")
    for name, label in (
        ("lymphovascular_invasion", "Lymphovascular invasion"),
        ("perineural_invasion", "Perineural invasion"),
    ):
        field = payload[name]
        if field["status"] == "present":
            lines.append(f"{label}: present.")
        elif field["status"] == "absent":
            lines.append(f"{label}: explicitly absent.")
        elif field["status"] == "indeterminate":
            lines.append(f"{label}: indeterminate.")
    margins = payload["margins"]
    if margins["status"] == "present":
        lines.append("Margins: involved.")
    elif margins["status"] == "absent":
        lines.append("Margins: explicitly uninvolved.")
    elif margins["status"] == "indeterminate":
        lines.append("Margins: indeterminate.")
    positive = payload["lymph_nodes_positive"]
    examined = payload["lymph_nodes_examined"]
    if positive["status"] in {"present", "absent"} and examined["status"] == "present":
        positive_value = 0 if positive["status"] == "absent" else positive["value"]
        lines.append(f"Lymph nodes: {positive_value} positive out of {examined['value']} examined.")
    elif positive["status"] == "absent":
        lines.append("Lymph nodes: explicitly negative.")
    elif positive["status"] == "present":
        lines.append(f"Lymph nodes: {positive['value']} positive.")
    elif positive["status"] == "indeterminate" or examined["status"] == "indeterminate":
        lines.append("Lymph nodes: counts are conflicting or ambiguous.")
    stage = payload["pathologic_stage"]
    if stage["status"] == "present":
        lines.append(f"Pathologic stage: {stage['value']}.")
    # Only fields the extractor left unknown belong on the missing list.
    missing = [name for name in payload["missing_fields"] if payload.get(name, {}).get("status") == "unknown"]
    if missing:
        lines.append("Not documented: " + ", ".join(missing) + ".")
    if not lines:
        lines.append("No standard synoptic findings were explicitly documented.")
    return "\n".join(lines)


def summary_example(report: dict, split: str, seed: int) -> tuple[Example | None, dict | None]:
    """Build one summary example from the rule extraction."""
    try:
        extraction, rules = extract_report(report["text_normalized"])
    except Exception as exc:
        return None, {
            "report_id": report["report_id"],
            "task": "summarization",
            "reason": "schema_or_parse_error",
            "detail": str(exc),
        }
    unsupported = evidence_supported(extraction, report["text_normalized"])
    if unsupported:
        return None, {
            "report_id": report["report_id"],
            "task": "summarization",
            "reason": "evidence_not_in_report",
            "fields": unsupported,
        }
    payload = extraction.model_dump(mode="json")
    text = render_summary(payload)
    return (
        Example(
            task="summarization",
            report_id=report["report_id"],
            patient_id=report["patient_id"],
            split=split,
            prompt=summary_prompt(report["text_normalized"]),
            completion=text,
            reference={"extraction": payload, "summary": text},
            provenance=provenance("generate_summaries", rules, report, seed),
            text_sha256=report["text_sha256"],
        ),
        None,
    )
