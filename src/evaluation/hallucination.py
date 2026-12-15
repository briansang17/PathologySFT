"""Uncertainty and false-assertion metrics."""

from evaluation.common import parse_json_object
from utils.metrics import classification_report, safe_div

STATES = ["explicit", "absent", "not_mentioned", "indeterminate", "conflicting"]


def score_uncertainty_records(records: list[dict]) -> dict:
    """Score abstention and the documentation-state confusion matrix."""
    gold = []
    pred = []
    abstained = 0
    should_abstain = 0
    false_assertions = 0
    unknown_gold = []
    unknown_pred = []
    failures = []
    for record in records:
        reference = record.get("reference") or {}
        parsed, error = parse_json_object(record.get("output") or record.get("completion") or "")
        if error:
            failures.append({"report_id": record.get("report_id"), "reason": error})
            parsed = {}
        gold_state = reference.get("documentation_state") or "not_mentioned"
        pred_state = parsed.get("documentation_state") or "missing"
        gold.append(gold_state)
        pred.append(pred_state if pred_state in STATES else "missing")
        if gold_state == "not_mentioned":
            should_abstain += 1
            unknown_gold.append("unknown")
            unknown_pred.append("unknown" if pred_state == "not_mentioned" else "asserted")
            if pred_state == "not_mentioned":
                abstained += 1
            if pred_state in {"explicit", "absent"}:
                false_assertions += 1
        else:
            unknown_gold.append("other")
            unknown_pred.append("unknown" if pred_state == "not_mentioned" else "other")
    labels = sorted(set(gold + pred))
    report = classification_report(gold, pred, labels)
    unknown_labels = ["unknown", "asserted", "other"]
    unknown_report = classification_report(unknown_gold, unknown_pred, unknown_labels)
    return {
        "n": len(records),
        "appropriate_abstention": safe_div(abstained, should_abstain),
        "false_assertion_rate": safe_div(false_assertions, should_abstain),
        "unknown_precision": unknown_report["per_label"].get("unknown", {}).get("precision", 0.0),
        "unknown_recall": unknown_report["per_label"].get("unknown", {}).get("recall", 0.0),
        "macro_f1": report["macro_f1"],
        "confusion_matrix": report["confusion_matrix"],
        "labels": report["labels"],
        "failures": failures,
    }


def preference_factuality(chosen_facts: int, rejected_facts: int, candidate_facts: int) -> dict:
    """Record whether a candidate is closer to the preferred fact count."""
    chosen_distance = abs(candidate_facts - chosen_facts)
    rejected_distance = abs(candidate_facts - rejected_facts)
    return {
        "preferred_closer": chosen_distance < rejected_distance,
        "tie": chosen_distance == rejected_distance,
        "chosen_distance": chosen_distance,
        "rejected_distance": rejected_distance,
    }
