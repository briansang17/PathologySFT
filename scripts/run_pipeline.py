#!/usr/bin/env python3
"""Single documented entry point for the PathologySFT pipeline.

Usage:
    python scripts/run_pipeline.py --config configs/pipeline.yaml
    python scripts/run_pipeline.py --config configs/pipeline.yaml --stage evaluate --split dev
    python scripts/run_pipeline.py --config configs/pipeline.yaml --stage train --execute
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
from evaluation.comprehensive_eval import run_comprehensive_eval
from evaluation.error_analysis import run_error_analysis
from models import detect_hardware_profile
from training.train_sft import train_sft
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the unified PathologySFT pipeline.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument(
        "--stage",
        choices=["all", "audit", "train", "evaluate"],
        default="all",
        help="Run all stages (audit + train dry-run + evaluate) or a single stage.",
    )
    parser.add_argument("--split", choices=["dev", "final"], default=None, help="Override evaluation split.")
    parser.add_argument("--execute", action="store_true", help="Execute MLX training instead of dry-run.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary: dict = {
        "project": cfg.get("project", {}),
        "hardware": detect_hardware_profile(),
        "stages": {},
    }

    if args.stage in ("all", "audit"):
        audit = run_data_audit(out_dir="evaluation/reports")
        summary["stages"]["audit"] = {
            "total_reports": audit["corpus"]["total_reports_in_splits"],
            "zero_patient_leakage": audit["leakage_checks"]["zero_patient_leakage"],
            "v3_train_rows": audit["v3_train_audit"].get("n_train_rows"),
            "v3_quote_grounding_rate": audit["v3_train_audit"].get("quote_grounding_rate"),
        }

    if args.stage in ("all", "train"):
        train_cfg_path = cfg["stages"]["train"]["config"]
        train_status = train_sft(load_config(train_cfg_path), execute=args.execute)
        summary["stages"]["train"] = {
            "config": train_cfg_path,
            "executed": train_status.get("executed"),
            "reason": train_status.get("reason"),
            "returncode": train_status.get("returncode"),
        }

    if args.stage in ("all", "evaluate"):
        eval_cfg_path = cfg["configs"]["evaluation"]
        split = args.split or cfg["stages"]["evaluate"].get("split", "dev")
        eval_res = run_comprehensive_eval(eval_cfg_path, split=split)
        summary["stages"]["evaluate"] = {
            "split": split,
            "n_cases": eval_res["n_cases_in_split"],
            "systems": {
                name: {
                    "macro_f1": m["primary"]["macro_f1"],
                    "balanced_accuracy": m["primary"]["balanced_accuracy"],
                    "verified_extraction_f1": m["primary"]["verified_extraction_f1"],
                    "parse_validity": m["parse_validity_rate"],
                }
                for name, m in eval_res["systems"].items()
            },
        }
        err_sys = "v3_seed42_greedy" if split == "dev" else "v3_seed42_vote5"
        if err_sys in eval_res["systems"]:
            err_res = run_error_analysis(eval_cfg_path, split=split, system=err_sys)
            summary["stages"]["error_analysis"] = {
                "system": err_sys,
                "total_errors": err_res["total_errors"],
                "by_error_type": err_res["by_error_type"],
            }

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
