"""Score structured extraction against reference JSON.

Example:
    python -m evaluation.extraction --predictions results/predictions/extraction.jsonl
"""

import json

from data.schema import FIELD_NAMES, FindingStatus
from evaluation.common import field_status, field_value, parse_json_object
from utils.io import iter_jsonl
from utils.metrics import classification_report, exact_match_rate, field_label

STATUSES = [status.value for status in FindingStatus]


def score_extraction_records(records: list[dict]) -> dict:
    """Score a list of prediction records that include reference extractions."""
    per_field_gold = {name: [] for name in FIELD_NAMES}
    per_field_pred = {name: [] for name in FIELD_NAMES}
    per_field_status_gold = {name: [] for name in FIELD_NAMES}
    per_field_status_pred = {name: [] for name in FIELD_NAMES}
    json_valid = 0
    failures = []
    for record in records:
        reference = record.get("reference") or {}
        if "histologic_grade" not in reference and "extraction" in reference:
            reference = reference["extraction"]
        parsed, error = parse_json_object(record.get("output") or record.get("completion") or "")
        if error is None:
            json_valid += 1
        else:
            failures.append({"report_id": record.get("report_id"), "reason": error, "output": record.get("output")})
            parsed = {}
        for name in FIELD_NAMES:
            gold_status = field_status(reference, name)
            pred_status = field_status(parsed, name) if parsed else "missing"
            per_field_status_gold[name].append(gold_status)
            per_field_status_pred[name].append(pred_status if pred_status in STATUSES else "missing")
            per_field_gold[name].append(field_label(gold_status, field_value(reference, name)))
            per_field_pred[name].append(
                field_label(pred_status, field_value(parsed, name) if parsed else None)
            )
    field_scores = {}
    macro_values = []
    for name in FIELD_NAMES:
        labels = sorted(set(per_field_status_gold[name] + per_field_status_pred[name]))
        status_report = classification_report(per_field_status_gold[name], per_field_status_pred[name], labels)
        exact = exact_match_rate(per_field_gold[name], per_field_pred[name])
        field_scores[name] = {
            "exact_match": exact,
            "status_precision": status_report["precision"],
            "status_recall": status_report["recall"],
            "status_macro_f1": status_report["macro_f1"],
            "support": status_report["support"],
        }
        macro_values.append(status_report["macro_f1"])
    return {
        "n": len(records),
        "json_validity": 0.0 if not records else json_valid / len(records),
        "macro_f1": 0.0 if not macro_values else sum(macro_values) / len(macro_values),
        "per_field": field_scores,
        "failures": failures,
    }


def main() -> None:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Score extraction predictions.")
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    records = list(iter_jsonl(Path(args.predictions)))
    print(json.dumps(score_extraction_records(records), indent=2))


if __name__ == "__main__":
    main()
