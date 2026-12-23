"""Metrics for PathologySFT ensemble benchmark.

Primary metric: Macro-F1 = unweighted mean of per-field macro-F1 across all 10 scored fields.
Invalid predictions count as errors (assigned class "__INVALID__", which produces false
negatives for gold classes and never matches any gold label).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np

from .normalize import NUMERIC_FIELDS, POLARITY_FIELDS, NormalizedField
from .prompts import SCORED_FIELDS

CATEGORICAL_BAL_ACC_FIELDS: tuple[str, ...] = (
    "histologic_grade",
    "histology",
    "laterality",
    "lymphovascular_invasion",
    "margins",
    "pathologic_stage",
    "perineural_invasion",
)


def fields_match(field: str, pred: NormalizedField, gold: NormalizedField) -> bool:
    """Exact field matching rule defined in benchmark_plan.yaml."""
    if pred.status == "invalid":
        return False
    if pred.status != gold.status:
        return False
    if gold.status in ("unknown", "indeterminate"):
        return True
    if field in POLARITY_FIELDS:
        return True
    if field in NUMERIC_FIELDS:
        if pred.value is None or gold.value is None:
            return pred.value == gold.value
        p = float(pred.value)
        g = float(gold.value)
        tol = max(0.1, 0.01 * abs(g))
        return abs(p - g) <= tol + 1e-9
    return str(pred.value) == str(gold.value)


def class_label(field: str, nf: NormalizedField) -> str:
    """Discrete label for confusion-matrix / F1 computation."""
    if nf.status == "invalid":
        return "__INVALID__"
    if nf.status == "unknown":
        return "unknown"
    if nf.status == "indeterminate":
        return "indeterminate"
    if field in POLARITY_FIELDS:
        return nf.status
    if field in NUMERIC_FIELDS and isinstance(nf.value, (int, float)):
        return f"present:{float(nf.value):.2f}"
    return f"{nf.status}:{nf.value}"


def macro_f1_from_labels(gold_labels: Sequence[str], pred_labels: Sequence[str]) -> float:
    """Macro-F1 averaged uniformly across all GOLD classes present in the evaluated set.

    Any predicted class not in gold (including __INVALID__) lowers precision/recall for
    the gold classes via FP/FN, without artificially inflating the denominator with rare
    hallucinated strings.
    """
    gold_classes = sorted(set(gold_labels))
    if not gold_classes:
        return 0.0
    tp = Counter()
    fp = Counter()
    fn = Counter()
    for g, p in zip(gold_labels, pred_labels):
        if g == p:
            tp[g] += 1
        else:
            fn[g] += 1
            fp[p] += 1
    f1s: list[float] = []
    for c in gold_classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s.append((2 * tp[c] / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def balanced_accuracy_from_labels(gold_labels: Sequence[str], pred_labels: Sequence[str]) -> float:
    """Unweighted mean recall across all gold classes present in the evaluated set."""
    gold_classes = sorted(set(gold_labels))
    if not gold_classes:
        return 0.0
    recalls: list[float] = []
    for c in gold_classes:
        n_c = sum(1 for g in gold_labels if g == c)
        n_ok = sum(1 for g, p in zip(gold_labels, pred_labels) if g == c and p == c)
        recalls.append(n_ok / n_c if n_c > 0 else 0.0)
    return float(np.mean(recalls))


def score_predictions(
    preds: Sequence[dict[str, NormalizedField]],
    golds: Sequence[dict[str, NormalizedField]],
    *,
    json_valid_flags: Sequence[bool] | None = None,
    latencies: Sequence[float] | None = None,
    tokens: Sequence[int] | None = None,
    fields: Sequence[str] = SCORED_FIELDS,
) -> dict[str, Any]:
    """Compute primary & secondary metrics for a list of report-level predictions."""
    n = len(golds)
    if n == 0 or len(preds) != n:
        raise ValueError("preds and golds must have the same non-zero length")

    per_field_f1: dict[str, float] = {}
    per_field_acc: dict[str, float] = {}
    per_field_bal_acc: dict[str, float] = {}
    halluc_num = 0
    halluc_den = 0

    for f in fields:
        g_lbls: list[str] = []
        p_lbls: list[str] = []
        matches = 0
        for pred_rec, gold_rec in zip(preds, golds):
            pf = pred_rec[f]
            gf = gold_rec[f]
            gl = class_label(f, gf)
            pl = gl if fields_match(f, pf, gf) else class_label(f, pf)
            if gl == pl and fields_match(f, pf, gf):
                matches += 1
            g_lbls.append(gl)
            p_lbls.append(pl)
            if gf.status == "unknown":
                halluc_den += 1
                if pf.status in ("present", "absent", "indeterminate"):
                    halluc_num += 1
        per_field_f1[f] = round(macro_f1_from_labels(g_lbls, p_lbls), 6)
        per_field_acc[f] = round(matches / n, 6)
        if f in CATEGORICAL_BAL_ACC_FIELDS:
            per_field_bal_acc[f] = round(balanced_accuracy_from_labels(g_lbls, p_lbls), 6)

    macro_f1 = float(np.mean(list(per_field_f1.values())))
    cat_bal_acc = float(np.mean(list(per_field_bal_acc.values()))) if per_field_bal_acc else 0.0
    halluc_rate = (halluc_num / halluc_den) if halluc_den > 0 else 0.0
    json_validity = float(np.mean(json_valid_flags)) if json_valid_flags is not None else float(
        np.mean([all(rec[f].status != "invalid" for f in fields) for rec in preds])
    )

    out: dict[str, Any] = {
        "n_reports": n,
        "macro_f1": round(macro_f1, 6),
        "balanced_accuracy_categorical": round(cat_bal_acc, 6),
        "hallucination_rate": round(halluc_rate, 6),
        "hallucination_num": halluc_num,
        "hallucination_den": halluc_den,
        "json_validity_rate": round(json_validity, 6),
        "per_category_f1": per_field_f1,
        "per_category_accuracy": per_field_acc,
        "per_category_balanced_accuracy": per_field_bal_acc,
    }
    if latencies is not None and len(latencies) > 0:
        arr = np.asarray(latencies, dtype=np.float64)
        out["latency_mean_sec"] = round(float(arr.mean()), 4)
        out["latency_median_sec"] = round(float(np.median(arr)), 4)
        out["latency_p95_sec"] = round(float(np.percentile(arr, 95)), 4)
    if tokens is not None and len(tokens) > 0:
        tarr = np.asarray(tokens, dtype=np.float64)
        out["tokens_mean"] = round(float(tarr.mean()), 2)
        out["tokens_total"] = int(tarr.sum())
    return out


def compute_abstention_curve(
    vote_results_per_doc: Sequence[dict[str, Any]],
    golds: Sequence[dict[str, NormalizedField]],
    thresholds: Sequence[float] = (0.0, 0.4, 0.6, 0.8, 1.0),
    fields: Sequence[str] = SCORED_FIELDS,
) -> list[dict[str, float]]:
    """Accuracy vs coverage across agreement thresholds."""
    total = len(golds) * len(fields)
    curve: list[dict[str, float]] = []
    for tau in thresholds:
        covered = 0
        correct = 0
        for vr_map, gold_rec in zip(vote_results_per_doc, golds):
            for f in fields:
                vr = vr_map[f]
                if vr.prediction.status != "invalid" and vr.agreement >= tau - 1e-12:
                    covered += 1
                    if fields_match(f, vr.prediction, gold_rec[f]):
                        correct += 1
        curve.append({
            "threshold": float(tau),
            "coverage": round(covered / total, 6) if total > 0 else 0.0,
            "accuracy": round(correct / covered, 6) if covered > 0 else 0.0,
            "n_covered": covered,
            "n_total": total,
        })
    return curve
