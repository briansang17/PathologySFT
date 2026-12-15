"""Unit and integration tests for Phase 3: baseline omission detectors and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.evaluation.metrics import (
    expected_calibration_error,
    ndcg_at_k_per_report,
    precision_recall_at_k_per_report,
)
from src.models.baselines import KeywordOverlapBaseline, TfidfCosineBaseline


def test_metrics_ece_and_ranking():
    ece = expected_calibration_error(np.array([0, 1, 1, 0]), np.array([0.05, 0.95, 0.90, 0.10]))
    assert 0.0 <= ece <= 0.15

    df = pd.DataFrame(
        {
            "report_id": ["r1"] * 4,
            "score": [0.9, 0.7, 0.3, 0.1],
            "label": [1, 1, 0, 0],
            "severity_id": [4, 3, 0, 0],
        }
    )
    prk = precision_recall_at_k_per_report(df, "score", "label", k_values=[2])
    assert prk["precision_at_2"] == 1.0
    assert prk["recall_at_2"] == 1.0
    ndcg = ndcg_at_k_per_report(df, "score", "severity_id", k_values=[2])
    assert ndcg["ndcg_at_2"] == 1.0


def test_keyword_and_tfidf_baselines_rank_omission_higher_than_exact_match():
    df = pd.DataFrame(
        {
            "source_sentence": [
                "Surgical margins are free of tumor.",
                "Perineural invasion is extensively present.",
            ],
            "summary_text": [
                "Surgical margins are free of tumor. Renal cell carcinoma grade II.",
                "Surgical margins are free of tumor. Renal cell carcinoma grade II.",
            ],
        }
    )
    kw = KeywordOverlapBaseline()
    scores_kw, _ = kw.score_pairs(df)
    assert scores_kw[1] > scores_kw[0]

    tf = TfidfCosineBaseline().fit(df["source_sentence"].tolist() + df["summary_text"].tolist())
    scores_tf, _ = tf.score_pairs(df)
    assert scores_tf[1] > scores_tf[0]


def test_phase3_baseline_results_csv_exists():
    cfg = load_config()
    csv_path = resolve_path(cfg, "results_dir") / "phase3_baselines.csv"
    assert csv_path.exists(), "Run Phase 3 baselines first."
    res = pd.read_csv(csv_path)
    assert len(res) >= 4
    assert {"auroc", "auprc", "macro_f1", "precision_at_5", "paraphrase_fpr"}.issubset(res.columns)
