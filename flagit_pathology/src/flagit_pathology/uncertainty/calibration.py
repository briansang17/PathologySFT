"""Module I: Calibration & risk-coverage evaluation metrics.

Adapted from Flag-It's `evals/categorizer/score.py` coverage_curve philosophy,
extended with ECE and Brier score for calibrated abstention assessment.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool | int],
    n_bins: int = 10,
) -> float:
    """Compute binned Expected Calibration Error (ECE)."""
    conf = np.asarray(confidences, dtype=float)
    acc = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf >= bins[i]) & (conf <= bins[i + 1])
        else:
            mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(acc[mask]) - np.mean(conf[mask])))
    return round(float(ece), 5)


def brier_score(
    confidences: Sequence[float],
    correct: Sequence[bool | int],
) -> float:
    """Compute binary Brier score of predicted confidence vs correctness."""
    conf = np.asarray(confidences, dtype=float)
    acc = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return float("nan")
    return round(float(np.mean((conf - acc) ** 2)), 5)


def risk_coverage_curve(
    confidences: Sequence[float],
    correct: Sequence[bool | int],
    thresholds: Sequence[float] = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, float]]:
    """Compute selective accuracy, risk (1 - accuracy), coverage, and human-review rate."""
    conf = np.asarray(confidences, dtype=float)
    acc = np.asarray(correct, dtype=float)
    n = len(conf)
    if n == 0:
        return []
    curve: list[dict[str, float]] = []
    for t in thresholds:
        keep = conf >= t
        k = int(np.sum(keep))
        coverage = k / n
        sel_acc = float(np.mean(acc[keep])) if k > 0 else float("nan")
        risk = 1.0 - sel_acc if k > 0 else float("nan")
        curve.append(
            {
                "threshold": round(float(t), 3),
                "coverage": round(float(coverage), 4),
                "selective_accuracy": round(sel_acc, 4) if k > 0 else float("nan"),
                "risk": round(risk, 4) if k > 0 else float("nan"),
                "human_review_rate": round(1.0 - float(coverage), 4),
                "n_accepted": k,
            }
        )
    return curve
