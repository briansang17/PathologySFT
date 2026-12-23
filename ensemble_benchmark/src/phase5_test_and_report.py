"""Phase 5: Single-shot locked test evaluation (TCGA-242 final), CSVs, key plots,
and FINAL_REPORT.md generation with limitations.

Reads the FROZEN configuration written by Phase 4 (`FROZEN_CONFIG.json`).
Does NOT tune, select, or re-weight anything on `final`.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ensemble_benchmark.src.metrics import fields_match, score_predictions
from ensemble_benchmark.src.normalize import normalize_gold_record
from ensemble_benchmark.src.phase4_eval_and_freeze import evaluate_ensemble_arm, load_raw_run
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from ensemble_benchmark.src.stats import (
    cochran_q_test,
    holm_correction,
    mcnemar_exact,
    paired_patient_permutation_and_bootstrap,
    preselect_one_report_per_patient,
)
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _report_acc_vec(preds: list[dict], golds: list[dict]) -> list[float]:
    return [
        float(np.mean([fields_match(f, preds[i][f], golds[i][f]) for f in SCORED_FIELDS]))
        for i in range(len(golds))
    ]


def _make_plots(
    summary_rows: list[dict[str, Any]],
    per_cat_f1: dict[str, dict[str, float]],
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Macro-F1 bar chart across systems
    names = [r["system"] for r in summary_rows]
    vals = [r["macro_f1"] for r in summary_rows]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(range(len(names)), vals, color="#2E6F95")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Macro-F1 (10 fields)")
    ax.set_ylim(0, min(1.0, max(vals + [0.5]) + 0.15))
    ax.set_title("TCGA-242 Final (Locked Test): Macro-F1 by System")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "macro_f1_by_system.png", dpi=150)
    plt.close(fig)

    # Plot 2: Per-category F1 heatmap
    if per_cat_f1:
        sys_names = list(per_cat_f1.keys())
        mat = np.array([[per_cat_f1[s][f] for f in SCORED_FIELDS] for s in sys_names], dtype=np.float64)
        fig, ax = plt.subplots(figsize=(11, max(3.5, 0.55 * len(sys_names) + 1.5)))
        im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="YlGnBu")
        ax.set_xticks(range(len(SCORED_FIELDS)))
        ax.set_xticklabels(SCORED_FIELDS, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(sys_names)))
        ax.set_yticklabels(sys_names, fontsize=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > 0.6 else "black")
        fig.colorbar(im, ax=ax, label="Field Macro-F1")
        ax.set_title("TCGA-242 Final: Per-Category F1 Heatmap")
        fig.tight_layout()
        fig.savefig(plots_dir / "per_category_f1_heatmap.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-config", default="ensemble_benchmark/configs/FROZEN_CONFIG.json")
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--out-dir", default="ensemble_benchmark/results/phase5_final")
    ap.add_argument("--plots-dir", default="ensemble_benchmark/plots")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = ROOT / args.plots_dir

    frozen = json.loads((ROOT / args.frozen_config).read_text())
    test_manifest = json.loads((ROOT / args.test_manifest).read_text())
    sp = frozen["statistical_plan"]
    n_perm = int(sp["n_permutations"])
    n_boot = int(sp["n_bootstrap"])
    seed = int(sp["seed"])

    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    fin_cases = sorted(filter_cases_by_split(cases, split, "final"), key=lambda x: x["report_id"])
    report_ids = [c["report_id"] for c in fin_cases]
    patient_ids = [c["patient_id"] for c in fin_cases]
    golds = [normalize_gold_record(c["gold"]) for c in fin_cases]
    pre_idx = preselect_one_report_per_patient(report_ids, patient_ids)

    loaded: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    per_cat_f1: dict[str, dict[str, float]] = {}
    acc_vecs: dict[str, list[float]] = {}
    preds_by_sys: dict[str, list[dict]] = {}

    # Single models
    for name, rel_path in test_manifest["single_models"].items():
        run = load_raw_run(ROOT / rel_path, report_ids)
        loaded[name] = run
        m = score_predictions(run["preds"], golds, json_valid_flags=run["valid_flags"],
                              latencies=run["latencies"], tokens=run["tokens"])
        summary_rows.append({
            "system": name,
            "kind": "single",
            "macro_f1": m["macro_f1"],
            "bal_acc_cat": m["balanced_accuracy_categorical"],
            "halluc_rate": m["hallucination_rate"],
            "json_validity": m["json_validity_rate"],
            "latency_mean_sec": m.get("latency_mean_sec", 0.0),
            "tokens_mean": m.get("tokens_mean", 0.0),
        })
        per_cat_f1[name] = m["per_category_f1"]
        acc_vecs[name] = _report_acc_vec(run["preds"], golds)
        preds_by_sys[name] = run["preds"]

    # B1 routing (frozen from dev)
    b1_routing = frozen["b1_routing"]
    b1_preds = [{f: loaded[b1_routing[f]]["preds"][i][f] for f in SCORED_FIELDS} for i in range(len(fin_cases))]
    b1_m = score_predictions(b1_preds, golds)
    summary_rows.append({
        "system": "B1_routed",
        "kind": "routing",
        "macro_f1": b1_m["macro_f1"],
        "bal_acc_cat": b1_m["balanced_accuracy_categorical"],
        "halluc_rate": b1_m["hallucination_rate"],
        "json_validity": b1_m["json_validity_rate"],
        "latency_mean_sec": 0.0,
        "tokens_mean": 0.0,
    })
    per_cat_f1["B1_routed"] = b1_m["per_category_f1"]
    acc_vecs["B1_routed"] = _report_acc_vec(b1_preds, golds)
    preds_by_sys["B1_routed"] = b1_preds

    # Ensemble arms (weights frozen from dev)
    arm_real_accs: dict[str, list[list[float]]] = {}
    for arm_name, arm_cfg in test_manifest.get("arms", {}).items():
        w_frozen = frozen["arm_weights_from_dev"].get(arm_name)
        r_accs_maj, r_accs_wgt = [], []
        last_maj, last_wgt = None, None
        for r_paths in arm_cfg["realizations"]:
            m_runs = []
            for p in r_paths:
                if p not in loaded:
                    loaded[p] = load_raw_run(ROOT / p, report_ids)
                m_runs.append(loaded[p])
            maj = evaluate_ensemble_arm(m_runs, golds, weights=None, primary_idx=0)
            wgt = evaluate_ensemble_arm(m_runs, golds, weights=w_frozen, primary_idx=0)
            r_accs_maj.append(maj["acc_vec"])
            r_accs_wgt.append(wgt["acc_vec"])
            last_maj, last_wgt = maj, wgt
        arm_real_accs[f"{arm_name}_majority"] = r_accs_maj
        arm_real_accs[f"{arm_name}_weighted"] = r_accs_wgt
        for mode, res in [("majority", last_maj), ("weighted", last_wgt)]:
            sname = f"{arm_name}_{mode}"
            m = res["metrics"]
            summary_rows.append({
                "system": sname,
                "kind": "ensemble",
                "macro_f1": m["macro_f1"],
                "bal_acc_cat": m["balanced_accuracy_categorical"],
                "halluc_rate": m["hallucination_rate"],
                "json_validity": m["json_validity_rate"],
                "latency_mean_sec": m.get("latency_mean_sec", 0.0),
                "tokens_mean": m.get("tokens_mean", 0.0),
            })
            per_cat_f1[sname] = m["per_category_f1"]
            acc_vecs[sname] = res["acc_vec"]
            preds_by_sys[sname] = res["preds"]

    # Primary & secondary statistical tests (patient-level, one preselected report per patient for McNemar/Q)
    e0 = frozen["selected_e0"]
    sel_arm = f"{frozen['selected_ensemble_arm']}_{frozen['selected_voting_mode']}"
    primary_res = paired_patient_permutation_and_bootstrap(
        patient_ids, acc_vecs[e0], arm_real_accs.get(sel_arm, [acc_vecs[sel_arm]]),
        comparison=f"{sel_arm} vs E0 ({e0})",
        metric_name="field_accuracy",
        n_permutations=n_perm, n_bootstrap=n_boot, seed=seed,
    )

    sec_tests = []
    sec_pvals = []
    for sname in list(acc_vecs.keys()):
        if sname == e0:
            continue
        r = paired_patient_permutation_and_bootstrap(
            patient_ids, acc_vecs[e0], arm_real_accs.get(sname, [acc_vecs[sname]]),
            comparison=f"{sname} vs E0 ({e0})",
            metric_name="field_accuracy",
            n_permutations=n_perm, n_bootstrap=n_boot, seed=seed,
        )
        sec_tests.append(r.to_dict())
        sec_pvals.append(r.p_value)
    holm_res = holm_correction(sec_pvals)
    for row, h in zip(sec_tests, holm_res):
        row.update(h)

    # Exact McNemar (primary vs E0) on preselected report per patient
    bin_e0 = [int(acc_vecs[e0][i] >= 0.7) for i in pre_idx]
    bin_sel = [int(acc_vecs[sel_arm][i] >= 0.7) for i in pre_idx]
    mcn = mcnemar_exact(bin_e0, bin_sel)

    # Write CSVs
    with (out_dir / "summary_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (out_dir / "secondary_tests_holm.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sec_tests[0].keys()))
        w.writeheader()
        w.writerows(sec_tests)

    _make_plots(summary_rows, per_cat_f1, plots_dir)

    report = {
        "split": "TCGA-242 final (single-shot locked test)",
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_reports": len(fin_cases),
        "n_patients": len(set(patient_ids)),
        "frozen_config_used": args.frozen_config,
        "primary_test": primary_res.to_dict(),
        "mcnemar_preselected": mcn,
        "summary_rows": summary_rows,
        "secondary_tests_holm": sec_tests,
    }
    (out_dir / "phase5_final_results.json").write_text(json.dumps(report, indent=2) + "\n")

    md = [
        "# PathologySFT Ensemble Benchmark — Final Report",
        "",
        f"- **Test split:** TCGA-242 `final` (`{len(fin_cases)}` reports, `{len(set(patient_ids))}` unique patients)",
        f"- **Git commit:** `{report['git_commit']}`",
        f"- **Frozen selection:** E0 = `{e0}`, Ensemble = `{sel_arm}`",
        "",
        "> **Limitations:** TCGA-242 scores were examined earlier in this project (Dec 6–15), so `final` is not a pristine unseen test set. Sparse fields (`pathologic_stage` n=5 present, `perineural_invasion` n=6 present) yield wide CIs. Non-significant results mean **not shown**, not **equivalent**.",
        "",
        "## Primary Result",
        f"- **Comparison:** `{primary_res.comparison}`",
        f"- **Field accuracy delta (B − A):** `{primary_res.delta_b_minus_a:+.4f}` (95% paired bootstrap CI: `[{primary_res.ci_low:+.4f}, {primary_res.ci_high:+.4f}]`, permutation p = `{primary_res.p_value:.4f}`, verdict: **{primary_res.finding_label}**)",
        "",
        "## Summary Table",
        "| System | Kind | Macro-F1 | Bal. Acc (cat.) | Halluc. Rate | JSON Validity | Mean Lat (s) | Mean Tok |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(f"| `{r['system']}` | {r['kind']} | {r['macro_f1']:.4f} | {r['bal_acc_cat']:.4f} | {r['halluc_rate']:.4f} | {r['json_validity']:.3f} | {r['latency_mean_sec']:.2f} | {r['tokens_mean']:.0f} |")
    (ROOT / "ensemble_benchmark" / "FINAL_REPORT.md").write_text("\n".join(md) + "\n")
    print(f"Phase 5 complete! Report -> {ROOT / 'ensemble_benchmark' / 'FINAL_REPORT.md'}")


if __name__ == "__main__":
    main()
