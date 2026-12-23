"""Per-variable extraction, numeric, and missingness evaluation metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

import numpy as np

from flagit_pathology.contracts import MissingnessStatus, VariablePrediction


def _norm_val(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v).strip().lower()


def _macro_micro_f1(y_true: list[str], y_pred: list[str]) -> tuple[float, float]:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return float("nan"), float("nan")
    f1s: list[float] = []
    tp_total = 0
    fp_total = 0
    fn_total = 0
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        tp_total += tp
        fp_total += fp
        fn_total += fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    micro_p = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    micro_r = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    return round(float(np.mean(f1s)), 4), round(float(micro_f1), 4)


def compute_extraction_metrics(
    gold_records: list[dict[str, dict[str, Any]]],
    pred_records: list[dict[str, VariablePrediction]],
    variables: list[str],
    numeric_variables: set[str] | None = None,
) -> dict[str, Any]:
    """Compute per-variable and aggregate exact-match, F1, numeric MAE, and missingness metrics."""
    num_vars = numeric_variables or {"tumor_size", "lymph_nodes_examined", "lymph_nodes_positive", "breslow_thickness"}
    per_variable: dict[str, dict[str, Any]] = {}

    all_em: list[bool] = []
    all_status_acc: list[bool] = []
    neg_vs_miss_correct = 0
    neg_vs_miss_total = 0

    for var in variables:
        y_true_val: list[str] = []
        y_pred_val: list[str] = []
        y_true_status: list[str] = []
        y_pred_status: list[str] = []
        abs_errors: list[float] = []
        unit_hits = 0
        unit_total = 0
        exact_num_hits = 0
        exact_num_total = 0
        var_em: list[bool] = []

        for g_rec, p_rec in zip(gold_records, pred_records):
            g = g_rec.get(var, {"value": None, "status": "not_reported", "unit": None})
            p = p_rec.get(var)
            g_status = str(g.get("status", "not_reported"))
            p_status = p.status.value if p else "not_reported"
            g_val = g.get("value")
            p_val = p.value if p else None

            y_true_status.append(g_status)
            y_pred_status.append(p_status)
            all_status_acc.append(g_status == p_status)

            if g_status in (MissingnessStatus.EXPLICITLY_NEGATIVE.value, MissingnessStatus.NOT_REPORTED.value):
                neg_vs_miss_total += 1
                if p_status == g_status:
                    neg_vs_miss_correct += 1

            g_key = _norm_val(g_val) or f"<{g_status}>"
            p_key = _norm_val(p_val) or f"<{p_status}>"
            y_true_val.append(g_key)
            y_pred_val.append(p_key)
            em = g_key == p_key
            var_em.append(em)
            all_em.append(em)

            if var in num_vars and g_val is not None:
                exact_num_total += 1
                if p_val is not None:
                    try:
                        err = abs(float(p_val) - float(g_val))
                        abs_errors.append(err)
                        if err <= 1e-3:
                            exact_num_hits += 1
                    except (TypeError, ValueError):
                        pass
                if g.get("unit"):
                    unit_total += 1
                    if p and p.unit and p.unit.lower() == str(g["unit"]).lower():
                        unit_hits += 1

        macro_f1, micro_f1 = _macro_micro_f1(y_true_val, y_pred_val)
        status_macro_f1, _ = _macro_micro_f1(y_true_status, y_pred_status)
        entry: dict[str, Any] = {
            "n": len(var_em),
            "exact_match": round(float(np.mean(var_em)), 4) if var_em else float("nan"),
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "status_accuracy": round(float(np.mean([a == b for a, b in zip(y_true_status, y_pred_status)])), 4)
            if y_true_status
            else float("nan"),
            "status_macro_f1": status_macro_f1,
            "gold_status_counts": dict(Counter(y_true_status)),
        }
        if var in num_vars:
            entry["exact_numeric_match"] = round(exact_num_hits / exact_num_total, 4) if exact_num_total else None
            entry["mae"] = round(float(np.mean(abs_errors)), 4) if abs_errors else None
            entry["unit_accuracy"] = round(unit_hits / unit_total, 4) if unit_total else None
        per_variable[var] = entry

    return {
        "n_reports": len(gold_records),
        "aggregate": {
            "exact_match": round(float(np.mean(all_em)), 4) if all_em else float("nan"),
            "status_accuracy": round(float(np.mean(all_status_acc)), 4) if all_status_acc else float("nan"),
            "explicit_neg_vs_not_reported_acc": round(neg_vs_miss_correct / neg_vs_miss_total, 4)
            if neg_vs_miss_total
            else float("nan"),
            "macro_f1_mean": round(
                float(np.nanmean([v["macro_f1"] for v in per_variable.values()])), 4
            )
            if per_variable
            else float("nan"),
        },
        "per_variable": per_variable,
    }
