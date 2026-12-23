"""Phase 3: Validation baselines (existing compact-format dev runs + rules_v2)
and patient-level power analysis (minimum detectable difference at 80% power).

Strictly uses TCGA-242 `dev` (validation) ONLY. Never reads `final` (test).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from data.compact_targets import looks_compact, parse_compact
from ensemble_benchmark.src.metrics import fields_match, score_predictions
from ensemble_benchmark.src.normalize import NormalizedField, normalize_field_entry, normalize_gold_record
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from ensemble_benchmark.src.stats import group_indices_by_patient
from ensemble_benchmark.src.voting import pairwise_disagreement_matrix, pairwise_error_correlation_matrix, vote_record
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split


def _load_compact_preds(path: Path, report_order: list[str]) -> tuple[list[dict[str, NormalizedField]], list[bool]]:
    by_id: dict[str, dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            by_id[str(r["report_id"])] = r
    preds: list[dict[str, NormalizedField]] = []
    valid_flags: list[bool] = []
    for rid in report_order:
        rec = by_id.get(rid)
        raw = ""
        if rec is not None:
            raw = rec.get("output") or rec.get("prediction") or rec.get("raw_output") or ""
        if raw and looks_compact(raw):
            parsed, _ = parse_compact(raw)
            if isinstance(parsed, dict):
                nf_map = {f: normalize_field_entry(f, parsed.get(f)) for f in SCORED_FIELDS}
                ok = all(nf_map[f].status != "invalid" for f in SCORED_FIELDS)
                preds.append(nf_map)
                valid_flags.append(ok)
                continue
        preds.append({f: NormalizedField(status="invalid", value=None) for f in SCORED_FIELDS})
        valid_flags.append(False)
    return preds, valid_flags


def _mdd_paired_two_sided(sd_diff: float, n_patients: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Normal-approximation minimum detectable difference for paired two-sided test."""
    z_a = norm.ppf(1.0 - alpha / 2.0)
    z_b = norm.ppf(power)
    return float((z_a + z_b) * sd_diff / np.sqrt(n_patients))


def _power_for_delta(delta: float, sd_diff: float, n_patients: int, alpha: float = 0.05) -> float:
    if sd_diff <= 1e-12:
        return 1.0 if abs(delta) > 0 else alpha
    z_a = norm.ppf(1.0 - alpha / 2.0)
    ncp = abs(delta) * np.sqrt(n_patients) / sd_diff
    return float(1.0 - norm.cdf(z_a - ncp) + norm.cdf(-z_a - ncp))


def main() -> None:
    out_dir = ROOT / "ensemble_benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    dev_cases = sorted(filter_cases_by_split(cases, split, "dev"), key=lambda x: x["report_id"])
    report_ids = [c["report_id"] for c in dev_cases]
    patient_ids = [c["patient_id"] for c in dev_cases]
    golds = [normalize_gold_record(c["gold"]) for c in dev_cases]
    grouped = group_indices_by_patient(patient_ids)
    n_patients = len(grouped)

    sources = {
        "rules_v2_compact_ref": ROOT / "results/v3/preds/dev_ext_rules_v2.jsonl",
        "gemma3_1b_v3_seed42_compact_ref": ROOT / "results/v3/preds/dev_ext_v3_seed42_greedy.jsonl",
        "gemma3_1b_v3_seed137_compact_ref": ROOT / "results/v3/preds/dev_ext_v3_seed137_greedy.jsonl",
        "gemma3_1b_v3_seed2026_compact_ref": ROOT / "results/v3/preds/dev_ext_v3_seed2026_greedy.jsonl",
    }

    baseline_metrics: dict[str, Any] = {}
    preds_map: dict[str, list[dict[str, NormalizedField]]] = {}
    pat_acc_map: dict[str, np.ndarray] = {}
    flat_corr_list: list[list[int]] = []
    names = list(sources.keys())

    for name, path in sources.items():
        preds, valid = _load_compact_preds(path, report_ids)
        preds_map[name] = preds
        m = score_predictions(preds, golds, json_valid_flags=valid)
        # Note: compact format is NOT strict JSON; relabel parse validity explicitly
        m["compact_parse_validity_rate"] = m.pop("json_validity_rate")
        m["format_note"] = "compact_v3_line_format (reference baseline for power analysis; strict-JSON runs occur in Phase 3b/4)"
        baseline_metrics[name] = m

        rep_acc = [
            float(np.mean([fields_match(f, preds[i][f], golds[i][f]) for f in SCORED_FIELDS]))
            for i in range(len(dev_cases))
        ]
        pat_acc_map[name] = np.array([np.mean([rep_acc[i] for i in idxs]) for idxs in grouped.values()], dtype=np.float64)
        flat_corr_list.append([
            int(fields_match(f, preds[i][f], golds[i][f]))
            for i in range(len(dev_cases))
            for f in SCORED_FIELDS
        ])

    # Quick reference: 3-seed Gemma v3 majority vote on dev (compact reference)
    g3_seeds = ["gemma3_1b_v3_seed42_compact_ref", "gemma3_1b_v3_seed137_compact_ref", "gemma3_1b_v3_seed2026_compact_ref"]
    g3_vote_preds = [
        {f: vr[f].prediction for f in SCORED_FIELDS}
        for vr in (vote_record([preds_map[s][i] for s in g3_seeds], primary_idx=0) for i in range(len(dev_cases)))
    ]
    g3_vote_m = score_predictions(g3_vote_preds, golds)
    g3_vote_m["compact_parse_validity_rate"] = g3_vote_m.pop("json_validity_rate")
    baseline_metrics["gemma3_1b_v3_3seed_majority_ref"] = g3_vote_m
    rep_acc_v = [float(np.mean([fields_match(f, g3_vote_preds[i][f], golds[i][f]) for f in SCORED_FIELDS])) for i in range(len(dev_cases))]
    pat_acc_map["gemma3_1b_v3_3seed_majority_ref"] = np.array([np.mean([rep_acc_v[i] for i in idxs]) for idxs in grouped.values()], dtype=np.float64)

    # Disagreement & error correlation across the 4 reference systems
    disagree = pairwise_disagreement_matrix([preds_map[k] for k in names])
    err_corr = pairwise_error_correlation_matrix(flat_corr_list)

    # Power analysis (paired patient-level SD of differences)
    pairs = [
        ("gemma3_1b_v3_seed137_compact_ref", "gemma3_1b_v3_seed42_compact_ref"),
        ("gemma3_1b_v3_3seed_majority_ref", "gemma3_1b_v3_seed42_compact_ref"),
        ("rules_v2_compact_ref", "gemma3_1b_v3_seed42_compact_ref"),
    ]
    power_rows = []
    for a, b in pairs:
        diff = pat_acc_map[a] - pat_acc_map[b]
        sd_diff = float(np.std(diff, ddof=1))
        mdd_80 = _mdd_paired_two_sided(sd_diff, n_patients, alpha=0.05, power=0.80)
        mdd_90 = _mdd_paired_two_sided(sd_diff, n_patients, alpha=0.05, power=0.90)
        power_rows.append({
            "pair": f"{a} - {b}",
            "mean_diff": round(float(diff.mean()), 4),
            "sd_diff_patient": round(sd_diff, 4),
            "n_patients": n_patients,
            "mdd_80_power_alpha05": round(mdd_80, 4),
            "mdd_90_power_alpha05": round(mdd_90, 4),
            "power_for_0.01": round(_power_for_delta(0.01, sd_diff, n_patients), 4),
            "power_for_0.02": round(_power_for_delta(0.02, sd_diff, n_patients), 4),
            "power_for_0.03": round(_power_for_delta(0.03, sd_diff, n_patients), 4),
            "power_for_0.05": round(_power_for_delta(0.05, sd_diff, n_patients), 4),
        })

    # Generic power curve for planning on final (n=116 patients)
    sd_grid = [0.05, 0.08, 0.10, 0.12, 0.15]
    test_mdd_grid = [
        {"sd_diff": s, "n_test_patients": 116, "mdd_80_power": round(_mdd_paired_two_sided(s, 116), 4)}
        for s in sd_grid
    ]

    summary = {
        "split": "TCGA-242 dev (validation only; final untouched)",
        "n_reports": len(dev_cases),
        "n_patients": n_patients,
        "baselines_compact_reference": baseline_metrics,
        "disagreement_labels": names,
        "pairwise_disagreement": np.round(disagree, 4).tolist(),
        "pairwise_error_correlation": np.round(err_corr, 4).tolist(),
        "power_analysis_dev_field_accuracy": power_rows,
        "power_grid_test_n116": test_mdd_grid,
    }
    (out_dir / "phase3_baselines_and_power.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved -> {out_dir / 'phase3_baselines_and_power.json'}")
    print("\n=== COMPACT-FORMAT VALIDATION BASELINES (dev, n=120 / 119 pts) ===")
    for k, m in baseline_metrics.items():
        print(f"  {k:36s} macro_F1={m['macro_f1']:.4f}  bal_acc={m['balanced_accuracy_categorical']:.4f}  halluc={m['hallucination_rate']:.4f}  parse={m['compact_parse_validity_rate']:.3f}")
    print("\n=== POWER ANALYSIS (paired patient-level field accuracy, alpha=0.05, two-sided) ===")
    for row in power_rows:
        print(f"  {row['pair']}: sd={row['sd_diff_patient']:.4f}, MDD@80%={row['mdd_80_power_alpha05']:.4f}, power(0.02)={row['power_for_0.02']:.3f}, power(0.03)={row['power_for_0.03']:.3f}")


if __name__ == "__main__":
    main()
