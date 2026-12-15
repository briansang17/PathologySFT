"""Score summaries for overlap, coverage, unsupported numbers, and omissions."""

import re

from utils.metrics import bertscore_optional, numbers_in_text, rouge_l, safe_div

ROMAN = {"1": ["1", "i"], "2": ["2", "ii"], "3": ["3", "iii"], "4": ["4", "iv"]}


def _mentions(summary: str, value, unit: str | None = None) -> bool:
    text = summary.lower()
    if value is None:
        return False
    if unit:
        number = str(value)
        return number in text
    token = str(value).lower()
    if token in text:
        return True
    for alias in ROMAN.get(token, []):
        if re.search(rf"\b{re.escape(alias)}\b", text):
            return True
    return False


def documented_facts(extraction: dict) -> list[tuple[str, object, str | None]]:
    """Return present facts that a faithful summary should mention."""
    facts = []
    for name in ("histology", "histologic_grade", "primary_site", "laterality", "pathologic_stage"):
        field = extraction.get(name) or {}
        if field.get("status") == "present":
            facts.append((name, field.get("value"), None))
    size = extraction.get("tumor_size") or {}
    if size.get("status") == "present":
        facts.append(("tumor_size", size.get("value"), size.get("unit")))
    positive = extraction.get("lymph_nodes_positive") or {}
    if positive.get("status") == "present":
        facts.append(("lymph_nodes_positive", positive.get("value"), None))
    return facts


def score_summary_records(records: list[dict], report_texts: dict[str, str] | None = None) -> dict:
    """Score ROUGE-L, fact coverage, unsupported numbers, and omissions."""
    report_texts = report_texts or {}
    rouge_scores = []
    covered = 0
    fact_total = 0
    unsupported_numbers = 0
    number_total = 0
    omissions = 0
    predictions = []
    references = []
    for record in records:
        prediction = record.get("output") or record.get("completion") or ""
        reference = record.get("reference") or {}
        reference_summary = reference.get("summary") or ""
        extraction = reference.get("extraction") or {}
        rouge_scores.append(rouge_l(prediction, reference_summary)["f1"])
        predictions.append(prediction)
        references.append(reference_summary)
        facts = documented_facts(extraction)
        fact_total += len(facts)
        for _name, value, unit in facts:
            if _mentions(prediction, value, unit):
                covered += 1
            else:
                omissions += 1
        report = report_texts.get(record.get("report_id"), "")
        for number in numbers_in_text(prediction):
            number_total += 1
            if report and number not in report and number not in reference_summary:
                # Millimeter/centimeter conversions can be the same fact.
                try:
                    as_mm = str(round(float(number) * 10, 2)).rstrip("0").rstrip(".")
                    as_cm = str(round(float(number) / 10, 2)).rstrip("0").rstrip(".")
                except ValueError:
                    as_mm = as_cm = ""
                if as_mm not in report and as_cm not in report:
                    unsupported_numbers += 1
    return {
        "n": len(records),
        "rouge_l": 0.0 if not rouge_scores else sum(rouge_scores) / len(rouge_scores),
        "clinical_fact_coverage": safe_div(covered, fact_total),
        "important_omission_rate": safe_div(omissions, fact_total),
        "unsupported_statement_rate": safe_div(unsupported_numbers, number_total),
        "bertscore": bertscore_optional(predictions, references) if predictions else {"available": False, "reason": "no records"},
    }
