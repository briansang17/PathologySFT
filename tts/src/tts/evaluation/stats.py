"""Patient-cluster bootstrap CIs, paired tests, McNemar test, and BH-FDR correction.

Respects TCGA patient-level clustering (`patient_id`) so multi-report patients
never violate independence in confidence intervals or paired p-values.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.evaluation.stats import patient_cluster_bootstrap_ci
    print(patient_cluster_bootstrap_ci([('P1', 8, 10), ('P2', 9, 10), ('P3', 7, 10)]))
    "
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

from scipy.stats import binomtest


def patient_cluster_bootstrap_ci(
    patient_num_den: list[tuple[str, float, float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Compute point estimate and 95% percentile CI resampling by `patient_id`."""
    by_pid: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for pid, num, den in patient_num_den:
        by_pid[str(pid)][0] += float(num)
        by_pid[str(pid)][1] += float(den)
    pids = sorted(by_pid.keys())
    tot_num = sum(v[0] for v in by_pid.values())
    tot_den = sum(v[1] for v in by_pid.values())
    if not pids or tot_den <= 0:
        return {"estimate": None, "ci95_low": None, "ci95_high": None, "n_clusters": len(pids)}

    point = tot_num / tot_den
    if len(pids) < 2:
        return {
            "estimate": round(point, 4),
            "ci95_low": round(point, 4),
            "ci95_high": round(point, 4),
            "n_clusters": len(pids),
        }

    rng = random.Random(seed)
    k = len(pids)
    replicates: list[float] = []
    for _ in range(n_boot):
        b_num = 0.0
        b_den = 0.0
        for _ in range(k):
            vals = by_pid[pids[rng.randrange(k)]]
            b_num += vals[0]
            b_den += vals[1]
        if b_den > 0:
            replicates.append(b_num / b_den)
    replicates.sort()
    lo = replicates[int(0.025 * len(replicates))]
    hi = replicates[min(len(replicates) - 1, int(0.975 * len(replicates)))]
    return {
        "estimate": round(point, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "n_clusters": k,
    }


def paired_patient_bootstrap_diff(
    rows_a: list[tuple[str, float, float]],
    rows_b: list[tuple[str, float, float]],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired patient-cluster bootstrap for ratio difference `metric(B) - metric(A)`."""
    by_a: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    by_b: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for pid, n, d in rows_a:
        by_a[str(pid)][0] += float(n)
        by_a[str(pid)][1] += float(d)
    for pid, n, d in rows_b:
        by_b[str(pid)][0] += float(n)
        by_b[str(pid)][1] += float(d)

    shared = sorted(set(by_a.keys()) & set(by_b.keys()))
    if not shared:
        return {"diff_b_minus_a": None, "ci95_low": None, "ci95_high": None, "p_two_sided": None}

    est_a = sum(by_a[p][0] for p in shared) / max(1e-9, sum(by_a[p][1] for p in shared))
    est_b = sum(by_b[p][0] for p in shared) / max(1e-9, sum(by_b[p][1] for p in shared))
    obs_diff = est_b - est_a

    rng = random.Random(seed)
    k = len(shared)
    diffs: list[float] = []
    for _ in range(n_boot):
        na = da = nb = db = 0.0
        for _ in range(k):
            p = shared[rng.randrange(k)]
            na += by_a[p][0]
            da += by_a[p][1]
            nb += by_b[p][0]
            db += by_b[p][1]
        if da > 0 and db > 0:
            diffs.append((nb / db) - (na / da))
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    le_zero = sum(1 for d in diffs if d <= 0.0) / len(diffs)
    ge_zero = sum(1 for d in diffs if d >= 0.0) / len(diffs)
    p_val = min(1.0, 2.0 * min(le_zero, ge_zero))
    return {
        "metric_a": round(est_a, 4),
        "metric_b": round(est_b, 4),
        "diff_b_minus_a": round(obs_diff, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "p_two_sided": round(p_val, 4),
        "n_clusters": k,
    }


def exact_mcnemar_test(correct_a: list[bool], correct_b: list[bool]) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test on discordant binary outcomes."""
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have equal length")
    b_only = sum(1 for a, b in zip(correct_a, correct_b) if (not a) and b)
    a_only = sum(1 for a, b in zip(correct_a, correct_b) if a and (not b))
    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(b_only, n=discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_items": len(correct_a),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "p_mcnemar_exact": round(p_val, 6),
    }


def benjamini_hochberg(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Benjamini-Hochberg FDR adjustment across named hypothesis p-values."""
    if not p_values:
        return {}
    ranked = sorted(p_values.items(), key=lambda kv: (math.isnan(kv[1]), kv[1]))
    m = len(ranked)
    adjusted: dict[str, float] = {}
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        key, p = ranked[rank_rev]
        rank = rank_rev + 1
        q = min(running_min, (p * m) / rank)
        running_min = q
        adjusted[key] = round(min(1.0, q), 6)
    return adjusted
