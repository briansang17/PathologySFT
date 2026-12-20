"""Patient-clustered paired bootstrap confidence intervals.

Avoids importing MLX so evaluation statistics remain lightweight and deterministic.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from interfaces.contracts import PairedBootstrapResult


def paired_bootstrap_ratio_diff(
    cluster_rows: Iterable[tuple[str, float, float, float, float]],
    *,
    metric_name: str,
    system_a: str,
    system_b: str,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    low_n_threshold: int = 20,
) -> PairedBootstrapResult:
    """Compute a patient-clustered paired bootstrap CI for `ratio(B) - ratio(A)`.

    Each item in `cluster_rows` is `(cluster_id, num_a, den_a, num_b, den_b)`.
    """
    grouped: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    n_items = 0
    for cluster_id, num_a, den_a, num_b, den_b in cluster_rows:
        key = str(cluster_id)
        acc = grouped[key]
        acc[0] += float(num_a)
        acc[1] += float(den_a)
        acc[2] += float(num_b)
        acc[3] += float(den_b)
        acc[4] += 1.0
        n_items += 1

    if not grouped:
        return PairedBootstrapResult(
            metric_name=metric_name,
            system_a=system_a,
            system_b=system_b,
            point_a=0.0,
            point_b=0.0,
            delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            n_clusters=0,
            n_items=0,
            bootstrap_resamples=n_resamples,
            seed=seed,
            low_n_warning=True,
            low_n_threshold=low_n_threshold,
        )

    keys = sorted(grouped)
    mat = np.array([grouped[k][:4] for k in keys], dtype=np.float64)
    n_clusters = len(keys)

    tot_num_a, tot_den_a, tot_num_b, tot_den_b = mat.sum(axis=0)
    point_a = float(tot_num_a / tot_den_a) if tot_den_a > 0 else 0.0
    point_b = float(tot_num_b / tot_den_b) if tot_den_b > 0 else 0.0
    delta = point_b - point_a

    if n_clusters == 1:
        return PairedBootstrapResult(
            metric_name=metric_name,
            system_a=system_a,
            system_b=system_b,
            point_a=round(point_a, 6),
            point_b=round(point_b, 6),
            delta=round(delta, 6),
            ci_low=round(delta, 6),
            ci_high=round(delta, 6),
            n_clusters=n_clusters,
            n_items=n_items,
            bootstrap_resamples=n_resamples,
            seed=seed,
            low_n_warning=n_clusters < low_n_threshold,
            low_n_threshold=low_n_threshold,
        )

    rng = np.random.default_rng(int(seed))
    deltas = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        sampled = mat[idx].sum(axis=0)
        ra = (sampled[0] / sampled[1]) if sampled[1] > 0 else 0.0
        rb = (sampled[2] / sampled[3]) if sampled[3] > 0 else 0.0
        deltas[i] = rb - ra

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(deltas, [low_q, high_q])
    return PairedBootstrapResult(
        metric_name=metric_name,
        system_a=system_a,
        system_b=system_b,
        point_a=round(point_a, 6),
        point_b=round(point_b, 6),
        delta=round(delta, 6),
        ci_low=round(float(ci_low), 6),
        ci_high=round(float(ci_high), 6),
        n_clusters=n_clusters,
        n_items=n_items,
        bootstrap_resamples=n_resamples,
        seed=seed,
        low_n_warning=n_clusters < low_n_threshold,
        low_n_threshold=low_n_threshold,
    )


def paired_bootstrap_mean_diff(
    cluster_rows: Sequence[tuple[str, float, float]],
    *,
    metric_name: str,
    system_a: str,
    system_b: str,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    low_n_threshold: int = 20,
) -> PairedBootstrapResult:
    """Compute a patient-clustered paired bootstrap CI for `mean(B) - mean(A)`."""
    ratio_rows = [(cluster_id, float(val_a), 1.0, float(val_b), 1.0) for cluster_id, val_a, val_b in cluster_rows]
    return paired_bootstrap_ratio_diff(
        ratio_rows,
        metric_name=metric_name,
        system_a=system_a,
        system_b=system_b,
        n_resamples=n_resamples,
        seed=seed,
        alpha=alpha,
        low_n_threshold=low_n_threshold,
    )
