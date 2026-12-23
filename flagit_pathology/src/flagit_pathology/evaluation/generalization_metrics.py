"""Flag-It-inspired slice generalization and costly-error evaluation metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from flagit_pathology.contracts import VariablePrediction


def compute_slice_metrics(
    slice_labels: list[str],
    gold_records: list[dict[str, dict[str, Any]]],
    pred_records: list[dict[str, VariablePrediction]],
    variables: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute exact-match accuracy broken down by cancer type, institution, or template slice."""
    buckets: dict[str, list[bool]] = defaultdict(list)
    counts: Counter[str] = Counter()

    for sl, g_rec, p_rec in zip(slice_labels, gold_records, pred_records):
        counts[sl] += 1
        for var in variables:
            g = g_rec.get(var, {"value": None, "status": "not_reported"})
            p = p_rec.get(var)
            g_key = str(g.get("value")) if g.get("value") is not None else f"<{g.get('status', 'not_reported')}>"
            p_key = str(p.value) if (p and p.value is not None) else f"<{p.status.value if p else 'not_reported'}>"
            buckets[sl].append(g_key.lower() == p_key.lower())

    return {
        sl: {
            "n_reports": counts[sl],
            "exact_match": round(float(np.mean(vals)), 4) if vals else float("nan"),
        }
        for sl, vals in sorted(buckets.items())
    }


def compute_costly_errors(
    gold_records: list[dict[str, dict[str, Any]]],
    pred_records: list[dict[str, VariablePrediction]],
    variables: list[str],
    *,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Rank high-impact clinical errors (Flag-It's costly_errors pattern).

    Prioritizes errors where a reported/positive finding is missed or flipped to
    explicitly_negative/not_reported.
    """
    counter: Counter[tuple[str, str, str]] = Counter()
    for g_rec, p_rec in zip(gold_records, pred_records):
        for var in variables:
            g = g_rec.get(var, {"value": None, "status": "not_reported"})
            p = p_rec.get(var)
            g_val = f"{g.get('value')}" if g.get("value") is not None else g.get("status", "not_reported")
            p_val = f"{p.value}" if (p and p.value is not None) else (p.status.value if p else "not_reported")
            if g_val != p_val:
                counter[(var, str(g_val), str(p_val))] += 1

    return [
        {"variable": var, "gold": gv, "predicted": pv, "count": cnt}
        for (var, gv, pv), cnt in counter.most_common(top_k)
    ]
