"""Phase 4: Evaluate all arms on validation (TCGA-242 dev), calibrate weights,
select E0 & winning ensemble, and write a FROZEN configuration for Phase 5.

Reads ONLY files in `ensemble_benchmark/results/raw/dev_*.jsonl` and TCGA-242 `dev`.
Never reads `final` (test).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ensemble_benchmark.src.metrics import compute_abstention_curve, fields_match, score_predictions
from ensemble_benchmark.src.normalize import NormalizedField, normalize_gold_record, parse_strict_json
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from ensemble_benchmark.src.stats import (
    cochran_q_test,
    holm_correction,
    mcnemar_exact,
    paired_patient_permutation_and_bootstrap,
    preselect_one_report_per_patient,
    smallest_adequate_size,
)
from ensemble_benchmark.src.voting import (
    pairwise_disagreement_matrix,
    pairwise_error_correlation_matrix,
    vote_record,
)
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_raw_run(path: Path, report_order: list[str]) -> dict[str, Any]:
    by_id: dict[str, dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_id[str(r["report_id"])] = r
    preds: list[dict[str, NormalizedField]] = []
    valid_flags: list[bool] = []
    latencies: list[float] = []
    tokens: list[int] = []
    for rid in report_order:
        rec = by_id.get(rid)
        if rec is None:
            preds.append({f: NormalizedField("invalid", None) for f in SCORED_FIELDS})
            valid_flags.append(False)
            latencies.append(0.0)
            tokens.append(0)
            continue
        ok, nf_map, _ = parse_strict_json(rec.get("raw_output", ""))
        preds.append(nf_map)
        valid_flags.append(ok)
        latencies.append(float(rec.get("latency_sec", 0.0)))
        tokens.append(int(rec.get("total_tokens", 0)))
    return {
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "preds": preds,
        "valid_flags": valid_flags,
        "latencies": latencies,
        "tokens": tokens,
        "n_present": sum(1 for rid in report_order if rid in by_id),
    }


def _report_accuracy_vec(
    preds: list[dict[str, NormalizedField]],
    golds: list[dict[str, NormalizedField]],
) -> list[float]:
    return [
        float(np.mean([fields_match(f, preds[i][f], golds[i][f]) for f in SCORED_FIELDS]))
        for i in range(len(golds))
    ]


def _flat_correctness(
    preds: list[dict[str, NormalizedField]],
    golds: list[dict[str, NormalizedField]],
) -> list[int]:
    return [
        int(fields_match(f, preds[i][f], golds[i][f]))
        for i in range(len(golds))
        for f in SCORED_FIELDS
    ]


def evaluate_ensemble_arm(
    member_runs: list[dict[str, Any]],
    golds: list[dict[str, NormalizedField]],
    *,
    weights: list[float] | None = None,
    field_weights: dict[str, list[float]] | None = None,
    primary_idx: int = 0,
) -> dict[str, Any]:
    n = len(golds)
    vote_docs = [
        vote_record(
            [m["preds"][i] for m in member_runs],
            weights=weights,
            field_weights=field_weights,
            primary_idx=primary_idx,
        )
        for i in range(n)
    ]
    preds = [{f: vr[f].prediction for f in SCORED_FIELDS} for vr in vote_docs]
    valid_flags = [all(preds[i][f].status != "invalid" for f in SCORED_FIELDS) for i in range(n)]
    lats = [sum(m["latencies"][i] for m in member_runs) for i in range(n)]
    toks = [sum(m["tokens"][i] for m in member_runs) for i in range(n)]
    metrics = score_predictions(preds, golds, json_valid_flags=valid_flags, latencies=lats, tokens=toks)
    abst = compute_abstention_curve(vote_docs, golds)
    return {
        "metrics": metrics,
        "preds": preds,
        "vote_docs": vote_docs,
        "abstention_curve": abst,
        "acc_vec": _report_accuracy_vec(preds, golds),
        "flat_correct": _flat_correctness(preds, golds),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSON mapping arm definitions to raw JSONL files")
    ap.add_argument("--out-dir", default="ensemble_benchmark/results/phase4")
    ap.add_argument("--freeze-out", default="ensemble_benchmark/configs/FROZEN_CONFIG.json")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / args.manifest).read_text())

    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    dev_cases = sorted(filter_cases_by_split(cases, split, "dev"), key=lambda x: x["report_id"])
    report_ids = [c["report_id"] for c in dev_cases]
    patient_ids = [c["patient_id"] for c in dev_cases]
    golds = [normalize_gold_record(c["gold"]) for c in dev_cases]
    pre_idx = preselect_one_report_per_patient(report_ids, patient_ids)

    # 1. Load & score all candidate single models
    loaded_runs: dict[str, dict[str, Any]] = {}
    single_metrics: dict[str, Any] = {}
    single_acc_vecs: dict[str, list[float]] = {}
    for name, rel_path in manifest["single_models"].items():
        run = load_raw_run(ROOT / rel_path, report_ids)
        loaded_runs[name] = run
        single_metrics[name] = score_predictions(
            run["preds"], golds,
            json_valid_flags=run["valid_flags"],
            latencies=run["latencies"],
            tokens=run["tokens"],
        )
        single_acc_vecs[name] = _report_accuracy_vec(run["preds"], golds)

    # Select E0 = best single model on dev by macro_f1
    e0_name = max(single_metrics.keys(), key=lambda k: single_metrics[k]["macro_f1"])
    e0_acc = single_acc_vecs[e0_name]

    # 2. Build B1 = per-category routing to best single model on validation (no voting)
    b1_routing: dict[str, str] = {}
    b1_preds: list[dict[str, NormalizedField]] = [{} for _ in range(len(dev_cases))]
    for f in SCORED_FIELDS:
        best_m = max(single_metrics.keys(), key=lambda k: single_metrics[k]["per_category_f1"][f])
        b1_routing[f] = best_m
        for i in range(len(dev_cases)):
            b1_preds[i][f] = loaded_runs[best_m]["preds"][i][f]
    b1_metrics = score_predictions(b1_preds, golds)
    b1_acc = _report_accuracy_vec(b1_preds, golds)

    # 3. Evaluate each ensemble arm (majority + weighted using dev macro_f1 weights)
    arm_results: dict[str, Any] = {}
    arm_summary: dict[str, Any] = {
        "E0": {"selected_model": e0_name, "metrics": single_metrics[e0_name]},
        "B1": {"routing": b1_routing, "metrics": b1_metrics},
    }
    arm_acc_realizations: dict[str, list[list[float]]] = {}
    arm_weights_saved: dict[str, list[float]] = {}

    for arm_name, arm_cfg in manifest.get("arms", {}).items():
        realizations_paths: list[list[str]] = arm_cfg["realizations"]
        r_maj_metrics = []
        r_wgt_metrics = []
        r_maj_accs = []
        r_wgt_accs = []
        last_maj = None
        last_wgt = None
        last_weights: list[float] = []
        for r_paths in realizations_paths:
            m_runs = []
            m_f1s = []
            for p in r_paths:
                key = p
                if key not in loaded_runs:
                    loaded_runs[key] = load_raw_run(ROOT / p, report_ids)
                mr = loaded_runs[key]
                m_runs.append(mr)
                sm = score_predictions(mr["preds"], golds, json_valid_flags=mr["valid_flags"])
                m_f1s.append(max(0.01, sm["macro_f1"]))
            maj = evaluate_ensemble_arm(m_runs, golds, weights=None, primary_idx=0)
            wgt = evaluate_ensemble_arm(m_runs, golds, weights=m_f1s, primary_idx=int(np.argmax(m_f1s)))
            r_maj_metrics.append(maj["metrics"])
            r_wgt_metrics.append(wgt["metrics"])
            r_maj_accs.append(maj["acc_vec"])
            r_wgt_accs.append(wgt["acc_vec"])
            last_maj, last_wgt, last_weights = maj, wgt, m_f1s

        arm_weights_saved[arm_name] = [round(w, 6) for w in last_weights]
        arm_acc_realizations[f"{arm_name}_maj"] = r_maj_accs
        arm_acc_realizations[f"{arm_name}_wgt"] = r_wgt_accs

        # Pairwise disagreement & error correlation on first realization
        first_runs = [loaded_runs[p] for p in realizations_paths[0]]
        disagree = pairwise_disagreement_matrix([r["preds"] for r in first_runs])
        err_corr = pairwise_error_correlation_matrix([_flat_correctness(r["preds"], golds) for r in first_runs])

        arm_summary[arm_name] = {
            "k": len(realizations_paths[0]),
            "n_realizations": len(realizations_paths),
            "majority_macro_f1_mean": round(float(np.mean([m["macro_f1"] for m in r_maj_metrics])), 6),
            "weighted_macro_f1_mean": round(float(np.mean([m["macro_f1"] for m in r_wgt_metrics])), 6),
            "majority_metrics_r0": last_maj["metrics"] if last_maj else {},
            "weighted_metrics_r0": last_wgt["metrics"] if last_wgt else {},
            "abstention_curve_majority_r0": last_maj["abstention_curve"] if last_maj else [],
            "pairwise_disagreement_mean": round(float(disagree[np.triu_indices(len(first_runs), 1)].mean()), 4) if len(first_runs) > 1 else 0.0,
            "pairwise_error_corr_mean": round(float(err_corr[np.triu_indices(len(first_runs), 1)].mean()), 4) if len(first_runs) > 1 else 0.0,
            "weights_last_realization": arm_weights_saved[arm_name],
        }
        arm_results[arm_name] = {"maj": r_maj_metrics, "wgt": r_wgt_metrics}

    # Select winning ensemble arm (among majority & weighted) by mean dev macro_f1
    candidates: list[tuple[float, str, str]] = []
    for arm_name in manifest.get("arms", {}):
        candidates.append((arm_summary[arm_name]["majority_macro_f1_mean"], arm_name, "majority"))
        candidates.append((arm_summary[arm_name]["weighted_macro_f1_mean"], arm_name, "weighted"))
    candidates.sort(reverse=True)
    win_f1, win_arm, win_mode = candidates[0] if candidates else (single_metrics[e0_name]["macro_f1"], "E0", "single")

    # Quick statistical checks on dev (for logging only; confirmatory tests run ONCE on final in Phase 5)
    stat_rows = []
    for arm_name in manifest.get("arms", {}):
        res = paired_patient_permutation_and_bootstrap(
            patient_ids, e0_acc, arm_acc_realizations[f"{arm_name}_maj"],
            comparison=f"{arm_name}_maj vs E0 ({e0_name})",
            metric_name="field_accuracy",
            n_permutations=args.n_perm, n_bootstrap=args.n_boot, seed=42,
        )
        stat_rows.append(res.to_dict())

    val_report = {
        "split": "TCGA-242 dev (validation only; final untouched)",
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_reports": len(dev_cases),
        "n_patients": len(set(patient_ids)),
        "single_models": single_metrics,
        "arms": arm_summary,
        "selected_e0": e0_name,
        "selected_ensemble": {"arm": win_arm, "voting": win_mode, "dev_macro_f1": win_f1},
        "dev_paired_tests_vs_e0": stat_rows,
    }
    (out_dir / "phase4_validation_results.json").write_text(json.dumps(val_report, indent=2) + "\n")

    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "selected_e0": e0_name,
        "selected_ensemble_arm": win_arm,
        "selected_voting_mode": win_mode,
        "b1_routing": b1_routing,
        "arm_weights_from_dev": arm_weights_saved,
        "manifest_used": args.manifest,
        "statistical_plan": {
            "unit": "patient",
            "alpha": 0.05,
            "n_permutations": args.n_perm,
            "n_bootstrap": args.n_boot,
            "seed": 42,
            "primary_comparison": f"{win_arm}_{win_mode} vs E0 ({e0_name})",
            "mcnemar_cochran_q_policy": "one preselected report per patient (lexicographically first report_id)",
            "smallest_adequate_size_margin": -0.01,
            "nonsignificant_wording": "not shown",
        },
        "sha256_manifest": hashlib.sha256((ROOT / args.manifest).read_bytes()).hexdigest(),
    }
    freeze_path = ROOT / args.freeze_out
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text(json.dumps(frozen, indent=2) + "\n")

    print(f"Phase 4 complete! Results -> {out_dir / 'phase4_validation_results.json'}")
    print(f"Frozen config -> {freeze_path}")
    print(f"Selected E0: {e0_name} (macro_F1={single_metrics[e0_name]['macro_f1']:.4f})")
    print(f"Selected Ensemble: {win_arm} [{win_mode}] (macro_F1={win_f1:.4f})")


if __name__ == "__main__":
    main()
