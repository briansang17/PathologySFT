"""Phase 6: Training and evaluating Model C (LightGBM Omission Prioritization Model).

Trains Model C using out-of-sample salience probabilities (Model A) and 4-class
semantic coverage probabilities (Model B) plus structured clinical metadata, then
evaluates omission detection, proxy severity classification, and severity ranking
quality (NDCG@5/10, Precision@5/10, Recall@5/10, AUROC, AUPRC, ECE) on both
untouched test and held-out cancer types.

Example usage:
    python -m src.training.train_prioritization --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import polars as pl

from src.config import load_config, resolve_path
from src.evaluation.metrics import compute_binary_omission_metrics, compute_multiclass_metrics
from src.models.prioritization_model import OmissionPrioritizationModel, PrioritizationFeatureBuilder
from src.synthetic_data.dataset_builder import SEVERITY_LABELS
from src.utils import directory_size_mb, get_memory_usage_mb, save_json, set_seed, setup_logging

logger = logging.getLogger("ceoa.train_prioritization")


def run_phase6_prioritization(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Phase 6: train LightGBM Model C, evaluate on test & held-out cancers, save artifacts."""
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    syn_dir = resolve_path(cfg, "synthetic_dir")
    ckpt_root = resolve_path(cfg, "checkpoints_dir")
    prio_dir = ckpt_root / "prioritization_model"
    results_dir = resolve_path(cfg, "results_dir")
    prio_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = pl.read_parquet(syn_dir / "train_pairs.parquet").to_pandas()
    val_df = pl.read_parquet(syn_dir / "val_pairs.parquet").to_pandas()
    test_df = pl.read_parquet(syn_dir / "test_pairs.parquet").to_pandas()
    gen_df = pl.read_parquet(syn_dir / "heldout_cancer_test_pairs.parquet").to_pandas()

    sal_npz = np.load(ckpt_root / "salience_model" / "salience_predictions.npz")
    cov_npz = np.load(ckpt_root / "coverage_model" / "coverage_predictions.npz")

    t0 = time.perf_counter()
    model = OmissionPrioritizationModel(
        feature_builder=PrioritizationFeatureBuilder(),
        lgb_params=cfg["prioritization_model"],
        seed=cfg["project"]["seed"],
    )
    model.fit(
        train_df, sal_npz["train_probs"], cov_npz["train_probs"],
        val_df, sal_npz["val_probs"], cov_npz["val_probs"],
    )
    train_sec = round(time.perf_counter() - t0, 2)

    ckpt_path = model.save(prio_dir / "prioritizer_lgbm.pkl")

    k_vals = cfg["evaluation"]["top_k_values"]
    ece_bins = int(cfg["evaluation"]["ece_bins"])

    rows = []
    split_details: Dict[str, Any] = {}
    for split_name, df, sal_p, cov_p in [
        ("test", test_df, sal_npz["test_probs"], cov_npz["test_probs"]),
        ("heldout_cancer_test", gen_df, sal_npz["gen_probs"], cov_npz["gen_probs"]),
    ]:
        preds = model.predict(df, sal_p, cov_p)
        eval_df = df.copy()
        eval_df["_score"] = preds["priority_score"]
        eval_df["_omit_prob"] = preds["omission_prob"]
        eval_df["_pred"] = (preds["omission_prob"] >= 0.50).astype(int)

        bin_m = compute_binary_omission_metrics(
            eval_df, score_col="_score", pred_col="_pred", k_values=k_vals, ece_bins=ece_bins
        )
        # Also compute ECE on calibrated omission_prob specifically
        from src.evaluation.metrics import expected_calibration_error
        bin_m["ece_omission_prob"] = round(
            expected_calibration_error(eval_df["is_omission_or_issue"].to_numpy(), preds["omission_prob"], n_bins=ece_bins),
            4,
        )
        sev_m = compute_multiclass_metrics(
            eval_df["severity_id"].to_numpy(dtype=int),
            preds["severity_id"],
            preds["severity_probs"],
            SEVERITY_LABELS,
            ece_bins=ece_bins,
        )
        split_details[split_name] = {
            "omission_ranking_metrics": bin_m,
            "severity_classification_metrics": sev_m,
        }
        rows.append(
            {
                "split": split_name,
                **bin_m,
                "severity_macro_f1": sev_m["macro_f1"],
                "severity_accuracy": sev_m["accuracy"],
                "severity_ece": sev_m["ece"],
            }
        )

    csv_out = results_dir / "phase6_prioritization.csv"
    pd.DataFrame(rows).to_csv(csv_out, index=False)

    summary = {
        "phase": "phase6_omission_prioritization",
        "model_type": "LightGBM",
        "train_seconds": train_sec,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_dir_mb": round(directory_size_mb(prio_dir), 3),
        "peak_rss_mb": round(get_memory_usage_mb(), 1),
        "top_feature_importances": model.feature_importances(),
        "splits": split_details,
        "csv_path": str(csv_out),
    }
    save_json(summary, results_dir / "phase6_summary.json")
    logger.info("Phase 6 complete. Saved prioritization metrics to %s", csv_out)
    return summary


def main() -> None:
    """CLI entry point for Phase 6 omission prioritization training."""
    parser = argparse.ArgumentParser(description="Train and evaluate Model C (Omission Prioritization).")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    summary = run_phase6_prioritization(cfg)
    print(pd.read_csv(summary["csv_path"]).to_string(index=False))


if __name__ == "__main__":
    main()
