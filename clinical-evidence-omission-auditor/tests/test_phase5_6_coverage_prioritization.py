"""Unit and integration tests for Phase 5 (Model B Coverage) and Phase 6 (Model C Prioritization)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.models.prioritization_model import OmissionPrioritizationModel, PrioritizationFeatureBuilder


def test_prioritization_feature_builder_ablation_flags():
    df = pd.DataFrame(
        {
            "finding_type": ["Margin status", "Other"],
            "polarity": ["Negative", "Not applicable"],
            "section": ["FINAL_DIAGNOSIS", "GROSS_DESCRIPTION"],
            "relative_position": [0.1, 0.8],
            "source_sentence": ["Surgical margins are free of tumor (closest 0.4 cm).", "Specimen received in formalin."],
        }
    )
    sal = np.array([0.95, 0.05])
    cov = np.array([[0.05, 0.05, 0.85, 0.05], [0.1, 0.1, 0.7, 0.1]])

    full_x = PrioritizationFeatureBuilder().transform(df, sal, cov)
    no_pol_x = PrioritizationFeatureBuilder(use_polarity=False).transform(df, sal, cov)
    no_sec_x = PrioritizationFeatureBuilder(use_section=False).transform(df, sal, cov)
    assert "polarity_id" in full_x.columns and "polarity_id" not in no_pol_x.columns
    assert "section_id" in full_x.columns and "section_id" not in no_sec_x.columns


def test_phase5_coverage_checkpoint_and_metrics():
    cfg = load_config()
    ckpt = resolve_path(cfg, "checkpoints_dir") / "coverage_model" / "coverage_model.pt"
    csv_path = resolve_path(cfg, "results_dir") / "phase5_coverage.csv"
    assert ckpt.exists(), "Run Phase 5 coverage training first."
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    test_row = df[df["split"] == "test"].iloc[0]
    assert test_row["macro_f1"] > 0.75
    assert test_row["contradiction_f1"] > 0.75


def test_phase6_prioritization_checkpoint_and_metrics():
    cfg = load_config()
    ckpt = resolve_path(cfg, "checkpoints_dir") / "prioritization_model" / "prioritizer_lgbm.pkl"
    csv_path = resolve_path(cfg, "results_dir") / "phase6_prioritization.csv"
    assert ckpt.exists(), "Run Phase 6 prioritization training first."
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    test_row = df[df["split"] == "test"].iloc[0]
    assert test_row["auroc"] > 0.90
    assert test_row["ndcg_at_5"] > 0.85
