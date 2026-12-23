"""Patient-level statistical testing for PathologySFT ensemble benchmark.

Implements the frozen statistical plan:
  - Unit: patient (all reports of a patient stay together during resampling/flipping).
  - Primary test: two-sided paired patient-level permutation test (10,000) +
    95% paired patient-level bootstrap CI (10,000).
  - 5 ensemble realizations for sampled arms: averaged WITHIN each patient resample
    so realizations never inflate sample size.
  - Holm-Bonferroni correction across secondary comparison families & across categories.
  - McNemar exact test & Cochran's Q strictly on ONE preselected report per patient.
  - Smallest adequate size rule: lower 95% CI of (smaller - best) > -0.01.
  - Non-significant phrasing: "not shown" (never "equivalent").
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.stats import binomtest, chi2


@dataclass(frozen=True)
class PairedTestResult:
    comparison: str
    metric_name: str
    point_a: float
    point_b: float
    delta_b_minus_a: float
    ci_low: float
    ci_high: float
    p_value: float
    n_patients: int
    n_realizations_b: int
    n_permutations: int
    n_bootstrap: int
    seed: int
    significant_uncorrected: bool
    finding_label: str  # "significant" or "not shown"

    def to_dict(self) -> dict[str, object]:
        return {
            "comparison": self.comparison,
            "metric_name": self.metric_name,
            "point_a": self.point_a,
            "point_b": self.point_b,
            "delta_b_minus_a": self.delta_b_minus_a,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "n_patients": self.n_patients,
            "n_realizations_b": self.n_realizations_b,
            "n_permutations": self.n_permutations,
            "n_bootstrap": self.n_bootstrap,
            "seed": self.seed,
            "significant_uncorrected": self.significant_uncorrected,
            "finding_label": self.finding_label,
        }


def group_indices_by_patient(patient_ids: Sequence[str]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(patient_ids):
        grouped[str(pid)].append(i)
    return dict(sorted(grouped.items()))


def preselect_one_report_per_patient(
    report_ids: Sequence[str],
    patient_ids: Sequence[str],
) -> list[int]:
    """Deterministically pick the lexicographically first report_id per patient."""
    best: dict[str, tuple[str, int]] = {}
    for idx, (rid, pid) in enumerate(zip(report_ids, patient_ids)):
        key = str(pid)
        cand = (str(rid), idx)
        if key not in best or cand[0] < best[key][0]:
            best[key] = cand
    return [best[k][1] for k in sorted(best.keys())]


def paired_patient_permutation_and_bootstrap(
    patient_ids: Sequence[str],
    scores_a: Sequence[float],
    scores_b_realizations: Sequence[Sequence[float]],
    *,
    comparison: str,
    metric_name: str,
    n_permutations: int = 10000,
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> PairedTestResult:
    """Two-sided paired patient-level sign-flip permutation test + paired bootstrap CI.

    For sampled arms, `scores_b_realizations` is a list of R arrays (e.g. R=5), each of
    length N (reports). Within each patient we average across realizations FIRST (and
    within each bootstrap resample we average the patient-level mean of B across R),
    so R realizations never inflate `n_patients`.
    """
    if len(scores_b_realizations) == 0:
        raise ValueError("scores_b_realizations must contain at least 1 realization")
    n = len(patient_ids)
    if len(scores_a) != n or any(len(r) != n for r in scores_b_realizations):
        raise ValueError("All score arrays must match patient_ids length")

    grouped = group_indices_by_patient(patient_ids)
    pids = list(grouped.keys())
    n_pat = len(pids)
    r_cnt = len(scores_b_realizations)

    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b_realizations, dtype=np.float64)  # shape (R, N)

    # Collapse to patient-level mean scores (and average across R realizations).
    pat_a = np.array([arr_a[grouped[p]].mean() for p in pids], dtype=np.float64)
    pat_b_per_r = np.array([[arr_b[r, grouped[p]].mean() for p in pids] for r in range(r_cnt)], dtype=np.float64)
    pat_b = pat_b_per_r.mean(axis=0)  # shape (n_pat,)

    point_a = float(pat_a.mean())
    point_b = float(pat_b.mean())
    diffs = pat_b - pat_a
    obs_delta = float(diffs.mean())

    rng = np.random.default_rng(int(seed))

    # Vectorized sign-flip permutation test (two-sided, +1 smoothing prevents p=0).
    chunk = 2000
    exceed = 0
    done = 0
    while done < n_permutations:
        cur = min(chunk, n_permutations - done)
        signs = rng.choice((-1.0, 1.0), size=(cur, n_pat))
        perm_deltas = (signs * diffs[None, :]).mean(axis=1)
        exceed += int(np.sum(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12))
        done += cur
    p_value = (exceed + 1) / (n_permutations + 1)

    # Vectorized paired patient-level bootstrap CI (averaged over realizations inside each resample).
    boot_deltas = np.empty(n_bootstrap, dtype=np.float64)
    done = 0
    while done < n_bootstrap:
        cur = min(chunk, n_bootstrap - done)
        idx = rng.integers(0, n_pat, size=(cur, n_pat))
        boot_deltas[done:done + cur] = diffs[idx].mean(axis=1)
        done += cur
    ci_low, ci_high = np.percentile(boot_deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])

    sig = p_value < alpha
    return PairedTestResult(
        comparison=comparison,
        metric_name=metric_name,
        point_a=round(point_a, 6),
        point_b=round(point_b, 6),
        delta_b_minus_a=round(obs_delta, 6),
        ci_low=round(float(ci_low), 6),
        ci_high=round(float(ci_high), 6),
        p_value=round(float(p_value), 6),
        n_patients=n_pat,
        n_realizations_b=r_cnt,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
        significant_uncorrected=sig,
        finding_label="significant" if sig else "not shown",
    )


def paired_patient_macro_f1_test(
    patient_ids: Sequence[str],
    metric_fn: Callable[[list[int], int], tuple[float, float]],
    *,
    comparison: str,
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | str]:
    """Patient-cluster paired bootstrap CI for non-additive metrics like Macro-F1.

    `metric_fn(report_indices, realization_idx)` returns `(score_a, score_b)`.
    """
    grouped = group_indices_by_patient(patient_ids)
    pids = list(grouped.keys())
    n_pat = len(pids)
    all_idx = list(range(len(patient_ids)))
    point_a, point_b = metric_fn(all_idx, 0)
    obs_delta = point_b - point_a

    rng = np.random.default_rng(int(seed))
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        chosen = rng.integers(0, n_pat, size=n_pat)
        idxs: list[int] = []
        for c in chosen:
            idxs.extend(grouped[pids[c]])
        sa, sb = metric_fn(idxs, 0)
        deltas[i] = sb - sa
    ci_low, ci_high = np.percentile(deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "comparison": comparison,
        "point_a": round(float(point_a), 6),
        "point_b": round(float(point_b), 6),
        "delta_b_minus_a": round(float(obs_delta), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "n_patients": n_pat,
        "n_bootstrap": n_bootstrap,
    }


def holm_correction(p_values: Sequence[float], alpha: float = 0.05) -> list[dict[str, float | bool | str]]:
    """Holm-Bonferroni step-down multiplicity adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * float(p_values[idx])
        running_max = max(running_max, scaled)
        adj[idx] = min(1.0, running_max)
    return [
        {
            "p_raw": round(float(p_values[i]), 6),
            "p_holm": round(float(adj[i]), 6),
            "significant_holm": bool(adj[i] < alpha),
            "finding_label": "significant" if adj[i] < alpha else "not shown",
        }
        for i in range(m)
    ]


def mcnemar_exact(correct_a: Sequence[int], correct_b: Sequence[int]) -> dict[str, float | int]:
    """Two-sided exact McNemar test on one preselected report per patient."""
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have equal length")
    b01 = sum(1 for a, b in zip(correct_a, correct_b) if a == 0 and b == 1)
    b10 = sum(1 for a, b in zip(correct_a, correct_b) if a == 1 and b == 0)
    n_disc = b01 + b10
    p_val = 1.0 if n_disc == 0 else float(binomtest(b01, n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n_patients": len(correct_a),
        "a_wrong_b_right": b01,
        "a_right_b_wrong": b10,
        "p_value": round(p_val, 6),
        "finding_label": "significant" if p_val < 0.05 else "not shown",
    }


def cochran_q_test(matrix_correct: Sequence[Sequence[int]]) -> dict[str, float | int]:
    """Cochran's Q test across k >= 2 binary systems on N preselected patient reports.

    `matrix_correct` shape: (N_patients, k_systems) with 0/1 entries.
    """
    arr = np.asarray(matrix_correct, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("matrix_correct must be 2D with at least 2 systems")
    n, k = arr.shape
    row_sums = arr.sum(axis=1)
    col_sums = arr.sum(axis=0)
    total = col_sums.sum()
    denom = k * total - float(np.sum(row_sums ** 2))
    if denom <= 0:
        return {"q_stat": 0.0, "df": k - 1, "p_value": 1.0, "n_patients": n, "k_systems": k}
    q = (k - 1) * (k * float(np.sum(col_sums ** 2)) - total ** 2) / denom
    p_val = float(chi2.sf(q, df=k - 1))
    return {
        "q_stat": round(float(q), 6),
        "df": k - 1,
        "p_value": round(p_val, 6),
        "n_patients": n,
        "k_systems": k,
        "finding_label": "significant" if p_val < 0.05 else "not shown",
    }


def smallest_adequate_size(
    size_diffs_ci_low: dict[int, float],
    *,
    margin: float = -0.01,
) -> int:
    """Smallest ensemble size where lower 95% CI of (smaller - best) > margin (-0.01)."""
    adequate = [k for k, ci_low in size_diffs_ci_low.items() if ci_low > margin]
    return min(adequate) if adequate else max(size_diffs_ci_low.keys())
