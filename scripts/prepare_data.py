#!/usr/bin/env python3
"""Prepare v3 CueTrim + compact datasets and run the data-quality & leakage audit.

Usage:
    python scripts/prepare_data.py --audit-only
    python scripts/prepare_data.py --config configs/v3/data_v3.yaml --rebuild
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from data.data_quality_audit import run_data_audit
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PathologySFT data and run leakage/quality audit.")
    parser.add_argument("--config", default="configs/v3/data_v3.yaml")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild v3 CueTrim+compact JSONL files.")
    parser.add_argument("--audit-only", action="store_true", help="Run only the data quality & split-leakage audit.")
    parser.add_argument("--out-dir", default="evaluation/reports")
    args = parser.parse_args()

    result: dict = {}
    if args.rebuild and not args.audit_only:
        from data.build_dataset_v3 import build_v3_dataset

        cfg = load_config(args.config)
        result["build"] = build_v3_dataset(cfg)

    audit = run_data_audit(out_dir=args.out_dir)
    result["audit"] = {
        "total_reports": audit["corpus"]["total_reports_in_splits"],
        "zero_patient_leakage": audit["leakage_checks"]["zero_patient_leakage"],
        "v3_train_rows": audit["v3_train_audit"].get("n_train_rows"),
        "v3_quote_grounding_rate": audit["v3_train_audit"].get("quote_grounding_rate"),
    }
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
