"""Per-category voting, tie-breaking, abstention, and disagreement/correlation utilities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .normalize import NormalizedField
from .prompts import SCORED_FIELDS

# Conservative tie-break priority when weight and primary-member checks both tie.
TIE_STATUS_PRIORITY: dict[str, int] = {
    "indeterminate": 3,
    "unknown": 2,
    "absent": 1,
    "present": 0,
}


@dataclass(frozen=True)
class VoteResult:
    field: str
    prediction: NormalizedField
    winner_weight: float
    total_weight: float
    valid_weight: float
    agreement: float  # winner_weight / total_weight (invalid members reduce agreement)
    tie_broken: bool
    abstained: bool
    vote_counts: dict[str, float]


def vote_field(
    field: str,
    member_preds: Sequence[NormalizedField],
    *,
    weights: Sequence[float] | None = None,
    primary_idx: int = 0,
    abstain_threshold: float = 0.0,
) -> VoteResult:
    """Aggregate per-member NormalizedField votes for a single field.

    Rules:
      - Invalid votes contribute to `total_weight` but NOT to valid candidates.
      - If no member produced a valid vote, ensemble returns status="invalid".
      - Ties among valid vote keys break by:
          1. Presence of the highest-weighted member (or `primary_idx` if equal)
          2. Conservative status order: indeterminate > unknown > absent > present
          3. Lexicographically first canonical value string
      - If `agreement < abstain_threshold`, `abstained=True`.
    """
    n = len(member_preds)
    if n == 0:
        raise ValueError("member_preds must be non-empty")
    ws = [1.0] * n if weights is None else [float(w) for w in weights]
    if len(ws) != n:
        raise ValueError("weights length must match member_preds length")

    total_weight = sum(ws)
    key_weights: dict[tuple[str, str], float] = defaultdict(float)
    key_rep: dict[tuple[str, str], NormalizedField] = {}
    key_members: dict[tuple[str, str], list[int]] = defaultdict(list)
    valid_weight = 0.0

    for idx, (pred, w) in enumerate(zip(member_preds, ws)):
        k = pred.vote_key(field)
        if pred.status == "invalid":
            continue
        valid_weight += w
        key_weights[k] += w
        key_members[k].append(idx)
        if k not in key_rep:
            key_rep[k] = pred

    vote_counts = {f"{k[0]}={k[1]}": round(v, 6) for k, v in sorted(key_weights.items())}

    if not key_weights:
        return VoteResult(
            field=field,
            prediction=NormalizedField(status="invalid", value=None),
            winner_weight=0.0,
            total_weight=total_weight,
            valid_weight=0.0,
            agreement=0.0,
            tie_broken=False,
            abstained=True if abstain_threshold > 0 else False,
            vote_counts={},
        )

    max_w = max(key_weights.values())
    tied = [k for k, v in key_weights.items() if abs(v - max_w) < 1e-12]
    tie_broken = len(tied) > 1

    if not tie_broken:
        win_key = tied[0]
    else:
        # Highest-weight member index (break weight ties in favor of primary_idx)
        ref_idx = max(range(n), key=lambda i: (ws[i], 1 if i == primary_idx else 0, -i))

        def _tie_rank(k: tuple[str, str]) -> tuple[int, int, str]:
            has_ref = 1 if ref_idx in key_members[k] else 0
            st_prio = TIE_STATUS_PRIORITY.get(k[0], -1)
            # Invert lexical string order by picking min in separate step if needed;
            # here we sort explicitly below.
            return (has_ref, st_prio, k[1])

        tied_sorted = sorted(
            tied,
            key=lambda k: (-_tie_rank(k)[0], -_tie_rank(k)[1], _tie_rank(k)[2]),
        )
        win_key = tied_sorted[0]

    agreement = (max_w / total_weight) if total_weight > 0 else 0.0
    abstained = agreement < abstain_threshold

    return VoteResult(
        field=field,
        prediction=key_rep[win_key],
        winner_weight=round(max_w, 6),
        total_weight=round(total_weight, 6),
        valid_weight=round(valid_weight, 6),
        agreement=round(agreement, 6),
        tie_broken=tie_broken,
        abstained=abstained,
        vote_counts=vote_counts,
    )


def vote_record(
    member_records: Sequence[dict[str, NormalizedField]],
    *,
    weights: Sequence[float] | None = None,
    field_weights: dict[str, Sequence[float]] | None = None,
    primary_idx: int = 0,
    abstain_threshold: float = 0.0,
) -> dict[str, VoteResult]:
    """Per-category vote across all 10 scored fields for one report."""
    out: dict[str, VoteResult] = {}
    for f in SCORED_FIELDS:
        fw = field_weights[f] if (field_weights and f in field_weights) else weights
        out[f] = vote_field(
            f,
            [rec[f] for rec in member_records],
            weights=fw,
            primary_idx=primary_idx,
            abstain_threshold=abstain_threshold,
        )
    return out


def pairwise_disagreement_matrix(
    member_records_list: Sequence[Sequence[dict[str, NormalizedField]]],
    fields: Sequence[str] = SCORED_FIELDS,
) -> np.ndarray:
    """Compute M x M matrix of fraction of (report, field) predictions that differ."""
    m = len(member_records_list)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64)
    n_docs = len(member_records_list[0])
    mat = np.zeros((m, m), dtype=np.float64)
    total = n_docs * len(fields)
    if total == 0:
        return mat
    for i in range(m):
        for j in range(i + 1, m):
            diff = 0
            for d in range(n_docs):
                for f in fields:
                    if member_records_list[i][d][f].vote_key(f) != member_records_list[j][d][f].vote_key(f):
                        diff += 1
            rate = diff / total
            mat[i, j] = rate
            mat[j, i] = rate
    return mat


def pairwise_error_correlation_matrix(
    correctness_by_member: Sequence[Sequence[int]],
) -> np.ndarray:
    """Compute M x M Pearson correlation matrix of binary error indicators (1=wrong, 0=right)."""
    arr = np.asarray(correctness_by_member, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    errors = 1.0 - arr
    m = errors.shape[0]
    corr = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            si = errors[i].std()
            sj = errors[j].std()
            if si < 1e-12 or sj < 1e-12:
                c = 0.0
            else:
                c = float(np.corrcoef(errors[i], errors[j])[0, 1])
            corr[i, j] = c
            corr[j, i] = c
    return corr
