"""Build audited preference pairs by perturbing validated extraction JSON.

Rejected responses are controlled errors. This module does not train a model
and does not replace DPO with SFT.

Example:
    python -m data.generate_preferences --config configs/data.yaml
"""

import copy
import json
import random

from tqdm import tqdm

from data.examples import provenance
from data.extract import extract_report
from data.prompts import extraction_prompt
from data.schema import evidence_supported, finalize_extraction
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.seed import set_seed
from utils.version import PROJECT_VERSION

LOGGER = get_logger("generate_preferences")

PERTURBATIONS = [
    "corrupt_grade",
    "corrupt_size",
    "unsupported_negative",
    "hallucinated_invasion",
    "wrong_nodes",
    "unsupported_stage",
    "omission",
]


def _dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def apply_perturbation(payload: dict, name: str) -> dict | None:
    """Return a rejected payload, or None when the perturbation does not apply."""
    rejected = copy.deepcopy(payload)
    if name == "corrupt_grade":
        grade = rejected["histologic_grade"]
        if grade["status"] != "present" or grade["value"] not in {"1", "2", "3", "4"}:
            return None
        grade["value"] = {"1": "2", "2": "3", "3": "4", "4": "3"}[grade["value"]]
        return rejected
    if name == "corrupt_size":
        size = rejected["tumor_size"]
        if size["status"] != "present" or size["value"] is None:
            return None
        size["value"] = round(float(size["value"]) + 1.0, 2)
        size["raw"] = f"{size['value']} cm"
        return rejected
    if name == "unsupported_negative":
        for field_name in ("perineural_invasion", "lymphovascular_invasion", "histologic_grade"):
            field = rejected[field_name]
            if field["status"] == "unknown":
                rejected[field_name] = {
                    "status": "absent",
                    "value": None,
                    "evidence": "This negative statement was not written in the source report.",
                }
                return rejected
        return None
    if name == "hallucinated_invasion":
        field = rejected["lymphovascular_invasion"]
        if field["status"] != "unknown":
            return None
        rejected["lymphovascular_invasion"] = {
            "status": "present",
            "value": "present",
            "evidence": "Lymphovascular invasion is present in a statement that the report does not contain.",
        }
        return rejected
    if name == "wrong_nodes":
        nodes = rejected["lymph_nodes_positive"]
        if nodes["status"] == "present" and isinstance(nodes["value"], int):
            nodes["value"] = nodes["value"] + 3
            return rejected
        if nodes["status"] == "absent":
            rejected["lymph_nodes_positive"] = {
                "status": "present",
                "value": 4,
                "evidence": nodes["evidence"],
            }
            return rejected
        return None
    if name == "unsupported_stage":
        stage = rejected["pathologic_stage"]
        if stage["status"] == "unknown":
            rejected["pathologic_stage"] = {
                "status": "present",
                "value": "IV",
                "evidence": "Pathologic stage IV is asserted without support in the report.",
            }
            return rejected
        if stage["status"] == "present":
            stage["value"] = "IV" if stage["value"] != "IV" else "I"
            return rejected
        return None
    if name == "omission":
        for field_name in ("histologic_grade", "tumor_size", "pathologic_stage", "histology"):
            field = rejected[field_name]
            if field["status"] == "present":
                if field_name == "tumor_size":
                    rejected[field_name] = {
                        "status": "unknown",
                        "value": None,
                        "unit": None,
                        "raw": None,
                        "evidence": None,
                    }
                elif field_name in {"lymph_nodes_positive", "lymph_nodes_examined"}:
                    rejected[field_name] = {"status": "unknown", "value": None, "evidence": None}
                else:
                    rejected[field_name] = {"status": "unknown", "value": None, "evidence": None}
                return rejected
        return None
    raise ValueError(f"Unknown perturbation {name}")


def audit_pair(report_text: str, chosen: dict, rejected: dict, perturbation: str) -> str | None:
    """Return a rejection reason, or None when the pair is usable."""
    if chosen == rejected:
        return "chosen_equals_rejected"
    try:
        chosen_model = finalize_extraction(copy.deepcopy(chosen))
        finalize_extraction(copy.deepcopy(rejected))
    except Exception as exc:
        return f"schema_invalid:{exc}"
    missing = evidence_supported(chosen_model, report_text)
    if missing:
        return "chosen_evidence_not_in_report"
    if perturbation == "corrupt_grade" and chosen["histologic_grade"]["value"] == rejected["histologic_grade"]["value"]:
        return "grade_not_changed"
    if perturbation == "corrupt_size" and chosen["tumor_size"]["value"] == rejected["tumor_size"]["value"]:
        return "size_not_changed"
    if perturbation == "unsupported_stage" and chosen["pathologic_stage"]["value"] == rejected["pathologic_stage"]["value"]:
        return "stage_not_changed"
    if perturbation in {"unsupported_negative", "hallucinated_invasion"} or (
        perturbation == "unsupported_stage" and chosen["pathologic_stage"]["status"] == "unknown"
    ):
        fabricated = [
            field["evidence"]
            for field in rejected.values()
            if isinstance(field, dict) and field.get("evidence") and field["evidence"] not in report_text
        ]
        if not fabricated:
            return "expected_a_quotation_that_is_absent_from_the_report"
    return None


def preference_record(report: dict, perturbation: str, seed: int) -> tuple[dict | None, dict | None]:
    """Create one audited preference pair for a report."""
    extraction, rules = extract_report(report["text_normalized"])
    chosen = extraction.model_dump(mode="json")
    rejected_payload = apply_perturbation(chosen, perturbation)
    if rejected_payload is None:
        return None, {
            "report_id": report["report_id"],
            "perturbation": perturbation,
            "reason": "perturbation_not_applicable",
        }
    reason = audit_pair(report["text_normalized"], chosen, rejected_payload, perturbation)
    if reason:
        return None, {"report_id": report["report_id"], "perturbation": perturbation, "reason": reason}
    prompt = extraction_prompt(report["text_normalized"])
    record = {
        "prompt": prompt,
        "chosen": _dump(chosen),
        "rejected": _dump(rejected_payload),
        "perturbation": perturbation,
        "report_id": report["report_id"],
        "patient_id": report["patient_id"],
        "text_sha256": report["text_sha256"],
        "provenance": provenance("generate_preferences", rules + [f"perturbation.{perturbation}"], report, seed),
        "project_version": PROJECT_VERSION,
        "annotation_status": "machine_generated_unverified",
    }
    return record, None


def generate_preferences(config: dict) -> dict:
    """Write train and validation preference JSONL from the training split only."""
    set_seed(int(config.get("seed", 42)))
    rng = random.Random(int(config.get("seed", 42)))
    manifest = {row["report_id"]: row for row in iter_jsonl(resolve_path(config["manifest_path"]))}
    splits = [row for row in iter_jsonl(resolve_path(config["splits_path"])) if row["split"] in {"train", "validation"}]
    rng.shuffle(splits)
    cap = int(config.get("max_preference_pairs", 2000))
    max_validation = max(1, int(round(cap * 0.15)))
    max_train = max(1, cap - max_validation)
    out_dir = resolve_path(config["preference_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        "train": (out_dir / "train.jsonl").open("w", encoding="utf-8"),
        "validation": (out_dir / "valid.jsonl").open("w", encoding="utf-8"),
    }
    reject_path = out_dir / "rejected.jsonl"
    reject_handle = reject_path.open("w", encoding="utf-8")
    counts = {"train": 0, "validation": 0, "rejected": 0}
    try:
        for index, split_row in enumerate(tqdm(splits, desc="Building preference pairs", unit="report")):
            if counts["train"] >= max_train and counts["validation"] >= max_validation:
                break
            split_name = "validation" if split_row["split"] == "validation" else "train"
            if split_name == "train" and counts["train"] >= max_train:
                continue
            if split_name == "validation" and counts["validation"] >= max_validation:
                continue
            report = manifest.get(split_row["report_id"])
            if report is None:
                reject_handle.write(json.dumps({"report_id": split_row["report_id"], "reason": "missing_manifest"}) + "\n")
                counts["rejected"] += 1
                continue
            perturbation = PERTURBATIONS[index % len(PERTURBATIONS)]
            # Try the assigned perturbation first, then the rest, so applicable errors are found.
            ordered = [perturbation] + [name for name in PERTURBATIONS if name != perturbation]
            record = None
            last_reject = None
            for name in ordered:
                record, last_reject = preference_record(report, name, int(config.get("seed", 42)))
                if record is not None:
                    break
            if record is None:
                reject_handle.write(json.dumps(last_reject) + "\n")
                counts["rejected"] += 1
                continue
            handles[split_name].write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split_name] += 1
    finally:
        for handle in handles.values():
            handle.close()
        reject_handle.close()
    summary = {"project_version": PROJECT_VERSION, "counts": counts, "output_dir": str(out_dir)}
    write_json(out_dir / "summary.json", summary)
    LOGGER.info("Preference counts: %s", counts)
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate audited DPO preference pairs.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    print(json.dumps(generate_preferences(load_config(args.config))["counts"]))


if __name__ == "__main__":
    main()
