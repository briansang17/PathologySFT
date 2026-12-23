#!/usr/bin/env python3
"""Unified evaluation & error-analysis entry point for PathologySFT.

Usage:
    python scripts/evaluate.py --split dev
    python scripts/evaluate.py --split final --error-system v3_seed42_vote5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaluation.comprehensive_eval import run_comprehensive_eval
from evaluation.error_analysis import run_error_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive PathologySFT evaluation and error analysis.")
    parser.add_argument("--config", default="configs/evaluation/v3_eval.yaml")
    parser.add_argument("--split", choices=["dev", "final"], default="dev")
    parser.add_argument("--error-system", default=None, help="Optional system name for automated error analysis.")
    args = parser.parse_args()

    eval_res = run_comprehensive_eval(args.config, split=args.split)
    out: dict = {
        "split": args.split,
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

    err_sys = args.error_system or ("v3_seed42_greedy" if args.split == "dev" else "v3_seed42_vote5")
    if err_sys in eval_res["systems"]:
        err_res = run_error_analysis(args.config, split=args.split, system=err_sys)
        out["error_analysis"] = {
            "system": err_sys,
            "total_errors": err_res["total_errors"],
            "top_error_types": err_res["by_error_type"],
        }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
