"""Split reports by patient. Every report from one patient stays in one split.

Example:
    python -m data.split_reports --config configs/data.yaml
"""

import json
import random
from collections import defaultdict

from tqdm import tqdm

from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.seed import set_seed
from utils.version import PROJECT_VERSION

LOGGER = get_logger("split_reports")


def allocation_counts(n_patients: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Return train, validation, and test patient counts that sum to n_patients."""
    if n_patients <= 0:
        return 0, 0, 0
    if n_patients == 1:
        return 1, 0, 0
    if n_patients == 2:
        return 1, 0, 1
    n_train = int(n_patients * train_ratio)
    n_val = int(n_patients * val_ratio)
    n_train = max(n_train, 1)
    n_test = n_patients - n_train - n_val
    if n_test < 0:
        n_val = max(0, n_val + n_test)
        n_test = n_patients - n_train - n_val
    while n_train + n_val + n_test < n_patients:
        n_train += 1
    return n_train, n_val, n_test


def assign_patients(patients: list[dict], config: dict, excluded: set[str]) -> dict[str, str]:
    """Assign each patient id to one split. Excluded patients are external_reserved."""
    rng = random.Random(int(config.get("seed", 42)))
    held_out = {item.upper() for item in config.get("held_out_cancer_types") or []}
    pools: dict[str, list[dict]] = defaultdict(list)
    assignments: dict[str, str] = {}
    for patient in patients:
        if patient["patient_id"] in excluded:
            assignments[patient["patient_id"]] = "external_reserved"
            continue
        cancer = (patient.get("cancer_type") or "UNKNOWN").upper()
        if cancer in held_out:
            assignments[patient["patient_id"]] = "cancer_heldout"
            continue
        pools[cancer].append(patient)
    train_ratio = float(config["train_ratio"])
    val_ratio = float(config["val_ratio"])
    for cancer in sorted(pools):
        group = pools[cancer]
        rng.shuffle(group)
        n_train, n_val, _n_test = allocation_counts(len(group), train_ratio, val_ratio)
        for index, patient in enumerate(group):
            if index < n_train:
                split = "train"
            elif index < n_train + n_val:
                split = "validation"
            else:
                split = "test"
            assignments[patient["patient_id"]] = split
    return assignments


def split_reports(config: dict, excluded_patient_ids: set[str] | None = None) -> dict:
    """Write a report-level split file from the manifest."""
    manifest_path = resolve_path(config["manifest_path"])
    if not manifest_path.exists():
        raise PipelineError(f"Manifest not found: {manifest_path}. Run ingestion first.")
    set_seed(int(config.get("seed", 42)))
    by_patient: dict[str, dict] = {}
    report_rows = []
    for record in tqdm(iter_jsonl(manifest_path), desc="Reading manifest", unit="report"):
        patient_id = record["patient_id"]
        bucket = by_patient.setdefault(
            patient_id,
            {
                "patient_id": patient_id,
                "cancer_type": record.get("cancer_type_metadata"),
                "report_ids": [],
            },
        )
        bucket["report_ids"].append(record["report_id"])
        if bucket["cancer_type"] is None and record.get("cancer_type_metadata"):
            bucket["cancer_type"] = record["cancer_type_metadata"]
        report_rows.append(record)
    excluded = set(excluded_patient_ids or [])
    if config.get("exclude_benchmark_overlap", True):
        overlap_path = resolve_path(config["overlap_report_path"])
        if overlap_path.exists():
            overlap = json.loads(overlap_path.read_text(encoding="utf-8"))
            excluded.update(overlap.get("overlapping_patient_ids") or [])
        elif config.get("exclude_benchmark_overlap", True):
            LOGGER.warning("Overlap report %s is missing. Split will not reserve benchmark patients.", overlap_path)
    assignments = assign_patients(list(by_patient.values()), config, {item.upper() for item in excluded})
    splits_path = resolve_path(config["splits_path"])
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = defaultdict(int)
    cancer_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    with splits_path.open("w", encoding="utf-8") as handle:
        for record in report_rows:
            split = assignments[record["patient_id"]]
            row = {
                "report_id": record["report_id"],
                "patient_id": record["patient_id"],
                "split": split,
                "cancer_type_metadata": record.get("cancer_type_metadata"),
                "text_sha256": record["text_sha256"],
                "project_version": PROJECT_VERSION,
            }
            handle.write(json.dumps(row) + "\n")
            counts[split] += 1
            cancer = record.get("cancer_type_metadata") or "UNKNOWN"
            cancer_counts[cancer][split] += 1
    summary = {
        "project_version": PROJECT_VERSION,
        "seed": int(config.get("seed", 42)),
        "n_patients": len(by_patient),
        "n_reports": len(report_rows),
        "report_counts": dict(counts),
        "held_out_cancer_types": list(config.get("held_out_cancer_types") or []),
        "excluded_patient_count": len(excluded),
        "cancer_type_counts": {key: dict(value) for key, value in sorted(cancer_counts.items())},
        "ratios": {
            "train": config["train_ratio"],
            "validation": config["val_ratio"],
            "test": config["test_ratio"],
        },
    }
    write_json(resolve_path(config["split_summary_path"]), summary)
    LOGGER.info("Split counts: %s", dict(counts))
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Split pathology reports by patient.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    summary = split_reports(load_config(args.config))
    print(json.dumps(summary["report_counts"]))


if __name__ == "__main__":
    main()
