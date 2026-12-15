"""Comprehensive clinical NLP evaluation metrics for CEOA.

Implements AUROC, AUPRC, Macro F1, Per-class P/R/F1, Confusion Matrix,
report-level Precision@K & Recall@K, Expected Calibration Error (ECE),
paraphrase false-positive rate, contradiction F1, and severity ranking NDCG@K.

Example usage:
    python -c "from src.evaluation.metrics import expected_calibration_error; import numpy as np; print(expected_calibration_error(np.array([0,1,1,0]), np.array([0.1,0.9,0.8,0.2])))"
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute binary AUROC safely, returning NaN if only one class is present."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute binary AUPRC (Average Precision) safely."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) for binary or multiclass probabilities.

    Args:
        y_true: Ground-truth integer labels (0/1 for binary or 0..C-1 for multiclass).
        y_prob: Predicted probabilities of shape `(N,)` for binary or `(N, C)` for multiclass.
        n_bins: Number of uniform confidence bins in `[0, 1]`.

    Returns:
        Scalar ECE in `[0, 1]` (lower is better calibrated).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if y_prob.ndim == 2:
        confidences = np.max(y_prob, axis=1)
        preds = np.argmax(y_prob, axis=1)
        accuracies = (preds == y_true).astype(np.float64)
    else:
        confidences = np.where(y_prob >= 0.5, y_prob, 1.0 - y_prob)
        preds = (y_prob >= 0.5).astype(int)
        accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_acc = float(np.mean(accuracies[mask]))
            avg_conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def precision_recall_at_k_per_report(
    df: pd.DataFrame,
    score_col: str,
    label_col: str,
    k_values: Sequence[int] = (5, 10),
    group_col: str = "report_id",
) -> Dict[str, float]:
    """Compute macro-averaged report-level Precision@K and Recall@K.

    Args:
        df: Evaluation DataFrame containing per-sentence scores and binary ground truth.
        score_col: Column name holding predicted priority/omission/salience scores.
        label_col: Binary ground-truth label column (0/1).
        k_values: Cutoffs K (e.g., `[5, 10]`).
        group_col: Report grouping column.

    Returns:
        Dictionary with `precision_at_{k}` and `recall_at_{k}` for each K.
    """
    metrics: Dict[str, float] = {}
    for k in k_values:
        precs: List[float] = []
        recs: List[float] = []
        for _, grp in df.groupby(group_col, sort=False):
            ranked = grp.sort_values(score_col, ascending=False)
            top_k = ranked.head(k)
            n_rel = int(grp[label_col].sum())
            hits = int(top_k[label_col].sum())
            denom_p = min(k, len(ranked))
            if denom_p > 0:
                precs.append(hits / denom_p)
            if n_rel > 0:
                recs.append(hits / n_rel)
        metrics[f"precision_at_{k}"] = float(np.mean(precs)) if precs else 0.0
        metrics[f"recall_at_{k}"] = float(np.mean(recs)) if recs else 0.0
    return metrics


def ndcg_at_k_per_report(
    df: pd.DataFrame,
    score_col: str,
    relevance_col: str = "severity_id",
    k_values: Sequence[int] = (5, 10),
    group_col: str = "report_id",
) -> Dict[str, float]:
    """Compute report-level Normalized Discounted Cumulative Gain (NDCG@K) for severity ranking.

    Args:
        df: DataFrame with predicted scores and integer severity relevance grades (0..4).
        score_col: Predicted omission priority score column.
        relevance_col: Ground-truth graded severity column.
        k_values: Cutoffs K.
        group_col: Report grouping column.

    Returns:
        Dictionary with `ndcg_at_{k}` and mean `spearman_rho`.
    """
    def _dcg(rels: np.ndarray) -> float:
        if len(rels) == 0:
            return 0.0
        discounts = np.log2(np.arange(2, len(rels) + 2, dtype=np.float64))
        gains = (2.0 ** rels.astype(np.float64)) - 1.0
        return float(np.sum(gains / discounts))

    out: Dict[str, float] = {}
    for k in k_values:
        ndcgs: List[float] = []
        for _, grp in df.groupby(group_col, sort=False):
            ideal_rels = np.sort(grp[relevance_col].to_numpy())[::-1][:k]
            idcg = _dcg(ideal_rels)
            if idcg <= 0:
                continue
            pred_rels = grp.sort_values(score_col, ascending=False)[relevance_col].to_numpy()[:k]
            ndcgs.append(_dcg(pred_rels) / idcg)
        out[f"ndcg_at_{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0

    # Global Spearman rank correlation on severity grade
    if len(df) > 2 and df[relevance_col].nunique() > 1 and df[score_col].nunique() > 1:
        rho, _ = spearmanr(df[score_col].to_numpy(), df[relevance_col].to_numpy())
        out["spearman_rho"] = float(rho) if not np.isnan(rho) else 0.0
    else:
        out["spearman_rho"] = 0.0
    return out


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray],
    class_names: List[str],
    ece_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Macro F1, per-class precision/recall/F1, confusion matrix, and ECE."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        class_names[i]: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in labels
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    result: Dict[str, Any] = {
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "accuracy": round(float(np.mean(y_true == y_pred)), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_names": class_names,
    }
    if y_probs is not None:
        result["ece"] = round(expected_calibration_error(y_true, y_probs, n_bins=ece_bins), 4)
    return result


def compute_binary_omission_metrics(
    df: pd.DataFrame,
    score_col: str,
    pred_col: str,
    label_col: str = "is_omission_or_issue",
    k_values: Sequence[int] = (5, 10),
    ece_bins: int = 10,
) -> Dict[str, float]:
    """Compute end-to-end binary omission detection, ranking, paraphrase FPR, and calibration metrics."""
    y_true = df[label_col].to_numpy(dtype=int)
    y_score = df[score_col].to_numpy(dtype=np.float64)
    y_pred = df[pred_col].to_numpy(dtype=int)

    auroc = safe_auroc(y_true, y_score)
    auprc = safe_auprc(y_true, y_score)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    binary_f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    ece = expected_calibration_error(y_true, np.clip(y_score, 0.0, 1.0), n_bins=ece_bins)

    # Paraphrase false-positive rate: paraphrased Fully covered findings falsely flagged as omissions
    para_mask = (df["coverage_label"] == "Fully covered") & (df["is_paraphrase"] == 1)
    if int(para_mask.sum()) > 0:
        paraphrase_fpr = float(np.mean(y_pred[para_mask.to_numpy()] == 1))
    else:
        paraphrase_fpr = float("nan")

    # Negative-finding omission recall: omitted salient negative findings correctly flagged
    neg_omit_mask = (df["polarity"] == "Negative") & (df[label_col] == 1)
    if int(neg_omit_mask.sum()) > 0:
        neg_omission_recall = float(np.mean(y_pred[neg_omit_mask.to_numpy()] == 1))
    else:
        neg_omission_recall = float("nan")

    prk = precision_recall_at_k_per_report(df, score_col=score_col, label_col=label_col, k_values=k_values)
    ndcg = ndcg_at_k_per_report(df, score_col=score_col, relevance_col="severity_id", k_values=k_values)

    out = {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "macro_f1": round(macro_f1, 4),
        "binary_f1": round(binary_f1, 4),
        "paraphrase_fpr": round(paraphrase_fpr, 4) if not np.isnan(paraphrase_fpr) else float("nan"),
        "negative_finding_recall": round(neg_omission_recall, 4) if not np.isnan(neg_omission_recall) else float("nan"),
        "ece": round(ece, 4),
    }
    for k, v in prk.items():
        out[k] = round(v, 4)
    for k, v in ndcg.items():
        out[k] = round(v, 4)
    return out
