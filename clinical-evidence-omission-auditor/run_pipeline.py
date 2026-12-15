"""Unified reproducible CLI runner for the Clinical Evidence Omission Auditor (CEOA).

Executes Phases 1 through 7 in sequence (or any selected subset of phases) while
saving resolved configuration snapshots, intermediate Parquet/checkpoint artifacts,
and CSV evaluation reports.

Example usage:
    python run_pipeline.py --config configs/default_config.yaml --phases 1 2 3 4 5 6 7
    python run_pipeline.py --phases 7
"""

from __future__ import annotations

import argparse
import logging
from typing import List

from src.annotation.finding_tagger import run_phase1_ingestion_and_preprocessing
from src.config import load_config, resolve_path, save_config_snapshot
from src.evaluation.experiments import run_phase7_experiments
from src.models.baselines import run_phase3_baselines
from src.synthetic_data.dataset_builder import run_phase2_synthetic_generation
from src.training.train_coverage import run_phase5_coverage
from src.training.train_prioritization import run_phase6_prioritization
from src.training.train_salience import run_phase4_salience
from src.utils import set_seed, setup_logging


def main() -> None:
    """Parse CLI arguments and run requested CEOA pipeline phases sequentially."""
    parser = argparse.ArgumentParser(description="Run Clinical Evidence Omission Auditor (CEOA) pipeline.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--phases",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7],
        choices=[1, 2, 3, 4, 5, 6, 7],
        help="Pipeline phases to run in order.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = resolve_path(cfg, "results_dir")
    logger = setup_logging(cfg["project"]["log_level"], log_file=results_dir / "pipeline.log")
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    save_config_snapshot(cfg, results_dir / "resolved_config.yaml")

    phase_runners = {
        1: ("Phase 1: Ingestion & Preprocessing", run_phase1_ingestion_and_preprocessing),
        2: ("Phase 2: Synthetic Summaries & Omissions", run_phase2_synthetic_generation),
        3: ("Phase 3: Baselines", run_phase3_baselines),
        4: ("Phase 4: Model A (Salience Classifier)", run_phase4_salience),
        5: ("Phase 5: Model B (Semantic Coverage Classifier)", run_phase5_coverage),
        6: ("Phase 6: Model C (Omission Prioritization)", run_phase6_prioritization),
        7: ("Phase 7: Combined Pipeline & Experiments A-H", run_phase7_experiments),
    }

    selected: List[int] = sorted(set(args.phases))
    for p in selected:
        label, fn = phase_runners[p]
        logger.info("================ Starting %s ================", label)
        fn(cfg)
        logger.info("================ Finished %s ================", label)


if __name__ == "__main__":
    main()
