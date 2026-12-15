"""Compare TCGA-Reports with the TCGA-242 benchmark and reserve overlapping patients.

Example:
    python -m data.overlap --config configs/data.yaml
"""

import json
import re
import zipfile
from pathlib import Path

from tqdm import tqdm

from data.extract import content_hash, normalize_report_text
from data.parse_reports import patient_id_from_name
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("overlap")
FILENAME_LINE = re.compile(r"patient_filename:\s*(\S+)", re.I)


def benchmark_body(text: str) -> tuple[str, str | None]:
    """Separate an optional patient_filename prefix from the report body."""
    filename = None
    match = FILENAME_LINE.search(text)
    if match:
        filename = match.group(1)
    body = text
    marker = re.search(r"(?i)\btext:\s*", text)
    if marker:
        body = text[marker.end() :]
    return body, filename


def iter_benchmark_reports(path: Path):
    """Yield report records from the TCGA-242 zip."""
    if not path.exists():
        raise PipelineError(f"Benchmark archive not found: {path}")
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.startswith("tcga/reports/") and name.endswith(".txt")]
        for name in names:
            raw = archive.read(name).decode("utf-8", errors="replace")
            body, filename = benchmark_body(raw)
            normalized = normalize_report_text(body)
            patient_id = patient_id_from_name(filename or "", normalized)
            yield {
                "benchmark_path": name,
                "source_filename": filename,
                "patient_id": patient_id,
                "text_normalized": normalized,
                "text_sha256": content_hash(normalized),
            }


def compute_overlap(config: dict) -> dict:
    """Hash- and identifier-level overlap between the manifest and TCGA-242."""
    manifest_path = resolve_path(config["manifest_path"])
    if not manifest_path.exists():
        raise PipelineError(f"Manifest not found: {manifest_path}")
    by_hash = {}
    by_patient = {}
    for record in tqdm(iter_jsonl(manifest_path), desc="Indexing manifest", unit="report"):
        by_hash.setdefault(record["text_sha256"], []).append(record["report_id"])
        by_patient.setdefault(record["patient_id"], []).append(record["report_id"])
    matches = []
    benchmark_patients = set()
    benchmark_items = list(iter_benchmark_reports(resolve_path(config["benchmark_zip"])))
    for item in tqdm(benchmark_items, desc="Checking benchmark", unit="report"):
        if item["patient_id"]:
            benchmark_patients.add(item["patient_id"])
        hash_hits = by_hash.get(item["text_sha256"], [])
        id_hits = by_patient.get(item["patient_id"], []) if item["patient_id"] else []
        if hash_hits or id_hits:
            matches.append(
                {
                    "benchmark_path": item["benchmark_path"],
                    "patient_id": item["patient_id"],
                    "source_filename": item["source_filename"],
                    "text_sha256": item["text_sha256"],
                    "hash_match_report_ids": hash_hits,
                    "patient_match_report_ids": id_hits,
                }
            )
    overlapping_patients = sorted({row["patient_id"] for row in matches if row["patient_id"]})
    summary = {
        "project_version": PROJECT_VERSION,
        "n_benchmark_reports_checked": len(benchmark_items),
        "n_benchmark_patients": len(benchmark_patients),
        "n_hash_matches": sum(1 for row in matches if row["hash_match_report_ids"]),
        "n_patient_matches": sum(1 for row in matches if row["patient_match_report_ids"]),
        "n_overlapping_records": len(matches),
        "n_overlapping_patients": len(overlapping_patients),
        "overlapping_patient_ids": overlapping_patients,
        "matches": matches,
        "policy": "Overlapping patients are excluded from train, validation, internal test, and preference generation.",
    }
    write_json(resolve_path(config["overlap_report_path"]), summary)
    LOGGER.info(
        "Overlap patients=%s hash_matches=%s",
        summary["n_overlapping_patients"],
        summary["n_hash_matches"],
    )
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Check TCGA-242 overlap against the training corpus.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    summary = compute_overlap(load_config(args.config))
    print(json.dumps({key: summary[key] for key in ("n_overlapping_patients", "n_hash_matches", "n_patient_matches")}))


if __name__ == "__main__":
    main()
