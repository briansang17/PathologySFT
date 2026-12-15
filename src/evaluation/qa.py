"""Score evidence-grounded QA outputs."""

from evaluation.common import parse_json_object
from utils.metrics import safe_div


def score_qa_records(records: list[dict], report_texts: dict[str, str] | None = None) -> dict:
    """Score answer status, evidence overlap, and unsupported answers."""
    report_texts = report_texts or {}
    correct = 0
    evidence_hits = 0
    evidence_predicted = 0
    evidence_gold = 0
    evidence_recalled = 0
    unsupported = 0
    failures = []
    for record in records:
        reference = record.get("reference") or {}
        parsed, error = parse_json_object(record.get("output") or record.get("completion") or "")
        if error:
            failures.append({"report_id": record.get("report_id"), "reason": error})
            parsed = {}
        gold_status = reference.get("status")
        pred_status = parsed.get("status")
        if gold_status is not None and pred_status == gold_status:
            correct += 1
        quotation = parsed.get("quotation") or ""
        gold_quote = reference.get("quotation") or ""
        report = report_texts.get(record.get("report_id"), "")
        if quotation:
            evidence_predicted += 1
            if report and quotation in report:
                evidence_hits += 1
            elif not report and gold_quote and quotation == gold_quote:
                evidence_hits += 1
        if gold_quote:
            evidence_gold += 1
            blob = (record.get("output") or record.get("completion") or "")
            if gold_quote in blob or (quotation and gold_quote in quotation):
                evidence_recalled += 1
        if pred_status in {"explicit", "absent"} and (not quotation or (report and quotation not in report)):
            unsupported += 1
    n = len(records)
    return {
        "n": n,
        "answer_accuracy": safe_div(correct, n),
        "evidence_precision": safe_div(evidence_hits, evidence_predicted),
        "evidence_recall": safe_div(evidence_recalled, evidence_gold),
        "unsupported_answer_rate": safe_div(unsupported, n),
        "failures": failures,
    }
