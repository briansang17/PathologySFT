"""Cheap consistency checks between a source report and a generated summary.

These checks use the repaired extractor. They are automatic silver labels, not
clinician omission judgments.

Example:
    python -c "from data.summary_consistency import summary_omits_documented_field; print(summary_omits_documented_field('Negative for lymphovascular invasion.', 'Not documented: lymphovascular_invasion.'))"
"""

from data.extract import extract_report

DOCUMENTED = {"present", "absent", "indeterminate"}
FIELD_TOKENS = {
    "lymphovascular_invasion": "lymphovascular_invasion",
    "lymph_nodes_positive": "lymph_nodes_positive",
    "lymph_nodes_examined": "lymph_nodes_examined",
    "margins": "margins",
    "histologic_grade": "histologic_grade",
    "tumor_size": "tumor_size",
    "histology": "histology",
    "laterality": "laterality",
    "perineural_invasion": "perineural_invasion",
}


def missing_tokens(summary: str) -> set[str]:
    """Return field names listed after a Not documented marker."""
    text = summary or ""
    if "Not documented:" not in text:
        return set()
    tail = text.split("Not documented:", 1)[1]
    tokens = set()
    for raw in tail.replace(".", ",").split(","):
        token = raw.strip()
        if token:
            tokens.add(token)
    return tokens


def summary_omits_documented_field(report_text: str, summary: str) -> list[str]:
    """Return documented fields that the summary still lists as not documented."""
    extraction, _rules = extract_report(report_text)
    payload = extraction.model_dump(mode="json")
    listed = missing_tokens(summary)
    omitted = []
    for field, token in FIELD_TOKENS.items():
        status = payload.get(field, {}).get("status")
        if status in DOCUMENTED and token in listed:
            omitted.append(field)
    return omitted
