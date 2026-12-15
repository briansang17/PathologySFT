"""Stream pathology reports into a report-level manifest.

Example:
    python -m data.parse_reports --config configs/data.yaml
"""

import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

from tqdm import tqdm

from data.extract import content_hash, normalize_report_text, split_sections
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("parse_reports")
PATIENT_RE = re.compile(r"(TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4})")


def patient_id_from_name(filename: str, text: str = "") -> str | None:
    """Return the TCGA patient barcode from a filename or the report text."""
    for source in (filename or "", text or ""):
        match = PATIENT_RE.search(source)
        if match:
            return match.group(1).upper()
    return None


def iter_csv_rows(path: Path, member: str | None, filename_column: str, text_column: str):
    """Yield filename/text pairs from a CSV or a CSV stored inside a zip."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.startswith("__MACOSX")]
            chosen = member if member in names else names[0]
            with archive.open(chosen) as raw:
                yield from _read_csv(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), filename_column, text_column)
        return
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        yield from _read_csv(handle, filename_column, text_column)


def _read_csv(handle, filename_column: str, text_column: str):
    csv.field_size_limit(sys.maxsize)
    reader = csv.DictReader(handle)
    if reader.fieldnames is None:
        raise PipelineError("CSV has no header")
    if filename_column not in reader.fieldnames or text_column not in reader.fieldnames:
        raise PipelineError(
            f"CSV columns {reader.fieldnames} do not include {filename_column} and {text_column}"
        )
    for row in reader:
        yield row.get(filename_column) or "", row.get(text_column) or ""


def load_cancer_types(path: Path | None) -> dict[str, str]:
    """Load a patient barcode to TCGA project-code map. Missing file returns empty."""
    if path is None or not path.exists():
        return {}
    mapping = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "patient_id" not in reader.fieldnames or "cancer_type" not in reader.fieldnames:
            raise PipelineError(f"Cancer-type file {path} must have patient_id and cancer_type columns")
        for row in reader:
            patient = (row.get("patient_id") or "").strip().upper()
            cancer = (row.get("cancer_type") or "").strip().upper()
            if patient and cancer:
                mapping[patient] = cancer
    return mapping


def ingest_reports(config: dict) -> dict:
    """Normalize reports, drop empty rows, and remove normalized-text duplicates.

    Every input row is written to the ingest log. Valid unique reports are written
    to the manifest. Nothing is discarded without a reason.
    """
    source = resolve_path(config["raw_reports_csv"])
    if not source.exists():
        raise PipelineError(f"Report source does not exist: {source}")
    manifest_path = resolve_path(config["manifest_path"])
    log_path = resolve_path(config["ingest_log_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cancer_types = load_cancer_types(resolve_path(config["cancer_type_csv"]) if config.get("cancer_type_csv") else None)
    min_chars = int(config.get("min_chars", 40))
    seen_hashes: dict[str, str] = {}
    counts = {
        "rows": 0,
        "kept": 0,
        "empty_or_short": 0,
        "duplicates": 0,
        "missing_patient_id": 0,
    }
    with manifest_path.open("w", encoding="utf-8") as manifest, log_path.open("w", encoding="utf-8") as log:
        rows = iter_csv_rows(
            source,
            config.get("csv_member"),
            config.get("filename_column", "patient_filename"),
            config.get("text_column", "text"),
        )
        for filename, text in tqdm(rows, desc="Ingesting reports", unit="report"):
            counts["rows"] += 1
            report_id = (filename or "").strip() or f"row-{counts['rows']}"
            normalized = normalize_report_text(text)
            patient_id = patient_id_from_name(report_id, normalized)
            digest = content_hash(normalized)
            outcome = {
                "report_id": report_id,
                "patient_id": patient_id,
                "text_sha256": digest,
                "n_chars": len(normalized),
                "project_version": PROJECT_VERSION,
            }
            if len(normalized) < min_chars or not re.search(r"[A-Za-z]", normalized):
                counts["empty_or_short"] += 1
                outcome["status"] = "rejected"
                outcome["reason"] = "empty_or_invalid"
                log.write(json.dumps(outcome) + "\n")
                continue
            if digest in seen_hashes:
                counts["duplicates"] += 1
                outcome["status"] = "rejected"
                outcome["reason"] = "exact_normalized_duplicate"
                outcome["duplicate_of"] = seen_hashes[digest]
                log.write(json.dumps(outcome) + "\n")
                continue
            if patient_id is None:
                counts["missing_patient_id"] += 1
                outcome["status"] = "rejected"
                outcome["reason"] = "missing_patient_id"
                log.write(json.dumps(outcome) + "\n")
                continue
            seen_hashes[digest] = report_id
            record = {
                "report_id": report_id,
                "patient_id": patient_id,
                "source_filename": report_id,
                "text_original": text,
                "text_normalized": normalized,
                "text_sha256": digest,
                "sections": split_sections(normalized),
                "cancer_type_metadata": cancer_types.get(patient_id),
                "n_chars": len(normalized),
                "project_version": PROJECT_VERSION,
                "source": str(source),
            }
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            outcome["status"] = "kept"
            outcome["reason"] = None
            log.write(json.dumps(outcome) + "\n")
            counts["kept"] += 1
    summary = {
        "project_version": PROJECT_VERSION,
        "source": str(source),
        "manifest_path": str(manifest_path),
        "ingest_log_path": str(log_path),
        "counts": counts,
        "annotation_status": "source_text_not_ground_truth",
    }
    write_json(manifest_path.with_name("ingest_summary.json"), summary)
    LOGGER.info("Ingested %s reports (%s kept)", counts["rows"], counts["kept"])
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Ingest pathology reports into a JSONL manifest.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    summary = ingest_reports(load_config(args.config))
    print(json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
