"""TCGA-Reports dataset downloader and local importer.

Supports fetching `TCGA_Reports.csv.zip` and `tcga_patient_to_cancer_type.csv`
from the public `compbiomed/TCGA-Reports` repository or importing existing local
copies from `data/raw/` (or configured local fallback).

Example usage:
    python -m src.ingestion.tcga_loader --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import requests
from tqdm import tqdm

from src.config import load_config, resolve_path
from src.utils import setup_logging

logger = logging.getLogger("ceoa.ingestion")


def _download_file(url: str, dest_path: Path, timeout: int = 120) -> Path:
    """Download a file from a URL with a tqdm progress bar.

    Args:
        url: Remote HTTP/HTTPS URL.
        dest_path: Local target file path.
        timeout: Request timeout in seconds.

    Returns:
        Path to the downloaded file.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, dest_path)
    resp = requests.get(url, stream=True, timeout=timeout)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with dest_path.open("wb") as fh, tqdm(
        total=total if total > 0 else None,
        unit="B",
        unit_scale=True,
        desc=f"Downloading {dest_path.name}",
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=1024 * 64):
            if chunk:
                fh.write(chunk)
                pbar.update(len(chunk))
    return dest_path


def ensure_raw_tcga_files(cfg: Dict[str, Any]) -> Tuple[Path, Path]:
    """Ensure TCGA reports archive and cancer-type CSV exist in `data/raw/`.

    Resolution order:
        1. Already present in `cfg['paths']['raw_dir']`.
        2. Copy from `cfg['paths']['local_fallback_raw_dir']` if available.
        3. Download from `https://github.com/compbiomed/TCGA-Reports`.

    Args:
        cfg: Loaded experiment configuration.

    Returns:
        Tuple of `(reports_zip_path, cancer_type_csv_path)`.
    """
    raw_dir = resolve_path(cfg, "raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    fallback_dir = resolve_path(cfg, "local_fallback_raw_dir")

    reports_name = cfg["ingestion"]["raw_reports_filename"]
    cancer_name = cfg["ingestion"]["cancer_type_filename"]

    reports_path = raw_dir / reports_name
    cancer_path = raw_dir / cancer_name

    for filename, target_path, url in [
        (reports_name, reports_path, cfg["ingestion"]["tcga_repo_zip_url"]),
        (cancer_name, cancer_path, cfg["ingestion"]["tcga_cancer_type_url"]),
    ]:
        if target_path.exists() and target_path.stat().st_size > 0:
            logger.info("Found local raw file: %s", target_path)
            continue

        fallback_file = fallback_dir / filename
        if fallback_file.exists() and fallback_file.stat().st_size > 0:
            logger.info("Importing raw file from local fallback: %s -> %s", fallback_file, target_path)
            shutil.copy2(fallback_file, target_path)
            continue

        _download_file(url, target_path)

    return reports_path, cancer_path


def load_raw_tcga_reports(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Load raw TCGA pathology reports joined with cancer type metadata.

    Preserves `patient_id` (TCGA-XX-XXXX barcode) and `report_id` (full UUID filename).

    Args:
        cfg: Loaded experiment configuration.

    Returns:
        DataFrame with columns `['patient_id', 'report_id', 'cancer_type', 'raw_text', 'source']`.
    """
    reports_path, cancer_path = ensure_raw_tcga_files(cfg)

    if reports_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(reports_path, "r") as zf:
            csv_members = [
                m for m in zf.namelist()
                if m.lower().endswith(".csv") and not m.startswith("__MACOSX")
            ]
            if not csv_members:
                raise ValueError(f"No CSV file found inside {reports_path}")
            with zf.open(csv_members[0]) as fh:
                df = pd.read_csv(fh)
    else:
        df = pd.read_csv(reports_path)

    if "patient_filename" not in df.columns or "text" not in df.columns:
        raise ValueError(f"Unexpected TCGA_Reports columns: {df.columns.tolist()}")

    df = df.dropna(subset=["patient_filename", "text"]).copy()
    df["report_id"] = df["patient_filename"].astype(str).str.strip()
    df["patient_id"] = df["report_id"].str.split(".").str[0].str.strip()
    df["raw_text"] = df["text"].astype(str)

    cancer_df = pd.read_csv(cancer_path)
    cancer_df["patient_id"] = cancer_df["patient_id"].astype(str).str.strip()
    cancer_df["cancer_type"] = cancer_df["cancer_type"].astype(str).str.strip().str.upper()
    cancer_df = cancer_df.drop_duplicates(subset=["patient_id"])

    merged = df.merge(cancer_df[["patient_id", "cancer_type"]], on="patient_id", how="left")
    merged["cancer_type"] = merged["cancer_type"].fillna("UNKNOWN")
    merged["source"] = "TCGA-Reports"

    max_reports = cfg["ingestion"].get("max_reports")
    if max_reports is not None and int(max_reports) > 0:
        merged = merged.iloc[: int(max_reports)].copy()

    result = merged[["patient_id", "report_id", "cancer_type", "raw_text", "source"]].reset_index(drop=True)
    logger.info(
        "Loaded %d TCGA reports across %d unique patients and %d cancer types.",
        len(result),
        result["patient_id"].nunique(),
        result["cancer_type"].nunique(),
    )
    return result


def main() -> None:
    """CLI entry point to verify and load raw TCGA reports."""
    parser = argparse.ArgumentParser(description="Ingest raw TCGA-Reports pathology dataset.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    df = load_raw_tcga_reports(cfg)
    print(f"Loaded {len(df)} reports | cancer types: {df['cancer_type'].nunique()}")


if __name__ == "__main__":
    main()
