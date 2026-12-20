"""Create a frozen, patient-level, cancer-stratified dev/final split for TCGA-242.

Neither half is ever used as training data. Error analysis, rule tuning,
retrieval, and verifier tuning may inspect only the `dev` half. The `final` half
is scored once per final system and reports aggregate metrics only.

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.tcga242_split \
        --output data/splits/tcga242_split_v1.json
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from data.overlap import iter_benchmark_reports
from utils.config import resolve_path
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("evaluation.tcga242_split")

PRIOR_EXPOSURE_NOTE = (
    "TCGA-242 scores were examined earlier in this project (Dec 6-15), "
    "so the final half is not a pristine unseen test set."
)


def _ceoa_overlap_patients(
    ceoa_synthetic_dir: Path, benchmark_patients: set[str]
) -> dict[str, list[str]]:
    """Record any TCGA-242 patients present in CEOA synthetic splits (sensitivity check)."""
    hits: dict[str, list[str]] = {}
    if not ceoa_synthetic_dir.exists():
        return hits
    try:
        import pandas as pd
    except ImportError:
        return hits

    for filename in ("train_pairs.parquet", "val_pairs.parquet"):
        path = ceoa_synthetic_dir / filename
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        found: set[str] = set()
        for col in ("patient_id", "report_id"):
            if col in frame.columns:
                vals = {str(val)[:12].upper() for val in frame[col].dropna().unique()}
                found.update(vals & benchmark_patients)
        if found:
            hits[filename] = sorted(found)
    return hits


def build_tcga242_split(
    *,
    benchmark_zip: Path,
    splits_path: Path | None = None,
    ceoa_synthetic_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically split TCGA-242 by patient, stratified by cancer_category."""
    if not benchmark_zip.exists():
        raise FileNotFoundError(f"TCGA-242 archive not found: {benchmark_zip}")

    reports_by_name = {
        Path(item["benchmark_path"]).name: item
        for item in iter_benchmark_reports(benchmark_zip)
    }

    gold_by_filename: dict[str, dict[str, Any]] = {}
    duplicate_gold_files: list[dict[str, str]] = []
    skipped_gold_files: list[dict[str, Any]] = []

    with zipfile.ZipFile(benchmark_zip) as archive:
        gold_members = sorted(
            name
            for name in archive.namelist()
            if "/annotations/gold/" in name and name.endswith(".json")
        )
        for member in gold_members:
            payload = json.loads(archive.read(member))
            filename = (payload.get("_meta") or {}).get("filename")
            if not filename:
                skipped_gold_files.append({"member": member, "reason": "missing_meta_filename"})
                continue
            if filename in gold_by_filename:
                duplicate_gold_files.append(
                    {"member": member, "duplicate_of_filename": filename}
                )
                continue
            if not isinstance(payload.get("cancer_data"), dict):
                skipped_gold_files.append(
                    {
                        "member": member,
                        "filename": filename,
                        "reason": "missing_or_null_cancer_data",
                        "cancer_category": payload.get("cancer_category"),
                    }
                )
                continue
            report = reports_by_name.get(filename)
            if report is None or not report.get("patient_id"):
                skipped_gold_files.append(
                    {
                        "member": member,
                        "filename": filename,
                        "reason": "missing_report_or_patient_id",
                    }
                )
                continue
            gold_by_filename[filename] = {
                "filename": filename,
                "member": member,
                "patient_id": str(report["patient_id"]).upper(),
                "cancer_category": str(payload.get("cancer_category") or "unknown").lower(),
            }

    # Group strictly by patient_id so multi-report patients stay in one half.
    patients: dict[str, dict[str, Any]] = {}
    for filename in sorted(gold_by_filename):
        row = gold_by_filename[filename]
        pid = row["patient_id"]
        entry = patients.setdefault(
            pid,
            {
                "patient_id": pid,
                "cancer_category": row["cancer_category"],
                "report_ids": [],
            },
        )
        entry["report_ids"].append(filename)

    by_category: dict[str, list[str]] = defaultdict(list)
    for pid in sorted(patients):
        by_category[patients[pid]["cancer_category"]].append(pid)

    rng = random.Random(int(seed))
    dev_patients: list[str] = []
    final_patients: list[str] = []
    singleton_categories: dict[str, dict[str, Any]] = {}
    category_counts: dict[str, dict[str, int]] = {}

    for category in sorted(by_category):
        pids = list(by_category[category])
        rng.shuffle(pids)
        if len(pids) == 1:
            dev_pids = pids
            final_pids = []
            singleton_categories[category] = {
                "patient_id": pids[0],
                "assigned_to": "dev",
                "reason": "singleton_category_cannot_stratify_both_halves",
            }
        else:
            # Split 50/50; alternate extra odd patient deterministically via index parity.
            n_dev = len(pids) // 2 + (len(pids) % 2 if len(category_counts) % 2 == 0 else 0)
            dev_pids = pids[:n_dev]
            final_pids = pids[n_dev:]
        dev_patients.extend(dev_pids)
        final_patients.extend(final_pids)
        category_counts[category] = {
            "total_patients": len(pids),
            "dev_patients": len(dev_pids),
            "final_patients": len(final_pids),
            "dev_reports": sum(len(patients[p]["report_ids"]) for p in dev_pids),
            "final_reports": sum(len(patients[p]["report_ids"]) for p in final_pids),
        }

    dev_patient_set = set(dev_patients)
    final_patient_set = set(final_patients)
    if dev_patient_set & final_patient_set:
        raise RuntimeError("Patient overlap detected between dev and final TCGA-242 halves")

    if splits_path is not None and splits_path.exists():
        internal_forbidden = {
            str(row["patient_id"]).upper()
            for row in iter_jsonl(splits_path)
            if row.get("split") in {"train", "validation", "test", "cancer_heldout"}
        }
        leaked = (dev_patient_set | final_patient_set) & internal_forbidden
        if leaked:
            raise RuntimeError(f"TCGA-242 patients found in internal splits: {sorted(leaked)}")

    dev_report_ids = sorted(rid for pid in dev_patients for rid in patients[pid]["report_ids"])
    final_report_ids = sorted(rid for pid in final_patients for rid in patients[pid]["report_ids"])
    ceoa_overlap = (
        _ceoa_overlap_patients(ceoa_synthetic_dir, dev_patient_set | final_patient_set)
        if ceoa_synthetic_dir is not None
        else {}
    )

    return {
        "project_version": PROJECT_VERSION,
        "seed": int(seed),
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "evidence_spans_present": False,
        "duplicate_gold_files": duplicate_gold_files,
        "skipped_gold_files": skipped_gold_files,
        "singleton_categories": singleton_categories,
        "ceoa_train_val_overlap_patients": ceoa_overlap,
        "counts": {
            "total_scored_reports": len(dev_report_ids) + len(final_report_ids),
            "total_unique_patients": len(patients),
            "dev_patients": len(dev_patients),
            "final_patients": len(final_patients),
            "dev_reports": len(dev_report_ids),
            "final_reports": len(final_report_ids),
            "by_cancer_category": category_counts,
        },
        "dev_patient_ids": sorted(dev_patients),
        "final_patient_ids": sorted(final_patients),
        "dev_report_ids": dev_report_ids,
        "final_report_ids": final_report_ids,
    }


def load_tcga242_split(path: str | Path = "data/splits/tcga242_split_v1.json") -> dict[str, Any]:
    """Load the committed TCGA-242 patient split."""
    resolved = resolve_path(path)
    return json.loads(resolved.read_text(encoding="utf-8"))


def filter_cases_by_split(
    cases: list[dict[str, Any]], split_data: dict[str, Any], split_name: str
) -> list[dict[str, Any]]:
    """Filter loaded TCGA-242 case dicts to `dev` or `final`."""
    if split_name == "all":
        return list(cases)
    if split_name not in {"dev", "final"}:
        raise ValueError(f"Unsupported TCGA-242 split_name: {split_name}")
    allowed = set(split_data[f"{split_name}_report_ids"])
    return [case for case in cases if case.get("report_id") in allowed]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create patient-stratified TCGA-242 dev/final split.")
    parser.add_argument("--benchmark-zip", default="data/raw/tcga242.zip")
    parser.add_argument("--splits-path", default="data/processed/splits.jsonl")
    parser.add_argument(
        "--ceoa-synthetic-dir", default="clinical-evidence-omission-auditor/data/synthetic"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/splits/tcga242_split_v1.json")
    args = parser.parse_args()

    split_data = build_tcga242_split(
        benchmark_zip=resolve_path(args.benchmark_zip),
        splits_path=resolve_path(args.splits_path),
        ceoa_synthetic_dir=resolve_path(args.ceoa_synthetic_dir),
        seed=args.seed,
    )
    out_path = resolve_path(args.output)
    write_json(out_path, split_data)
    LOGGER.info("Wrote TCGA-242 split to %s", out_path)
    print(json.dumps(split_data["counts"], indent=2))


if __name__ == "__main__":
    main()
