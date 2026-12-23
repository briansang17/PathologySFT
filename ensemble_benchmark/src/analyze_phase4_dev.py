"""Complete Phase 4 analysis across all finished TCGA-242 dev runs (n=120 / 119 pts).

Evaluates:
  - Single base SLMs (gemma3_1b, qwen25_15b, llama32_1b, qwen25_3b) — strict & lenient JSON
  - rules_v2 deterministic baseline (non-LLM reference)
  - E2: qwen25_15b_base across P1-P5 (majority & weighted)
  - E3: 4 distinct base SLMs on P1, k=4 (majority & weighted)
  - E3_hybrid: 4 base SLMs + rules_v2, k=5 (majority & weighted)
  - E5: 2-stage Qwen Evidence Agent (native verifier-weighted vote + unweighted 3-voter ablation)
  - E3_plus_E5: 4 base SLMs + E5 (pure-LLM k=5)
  - E3_hyb_plus_E5: 4 base SLMs + E5 + rules_v2 (k=6)
  - B1: per-category routing (SLM-only, and SLM+rules_v2)
  - Ensemble size ablation: k=1, k=3, k=4, k=5 with smallest adequate size rule
  - Pairwise disagreement, error correlation, abstention curve
  - Writes FROZEN_CONFIG.json for Phase 5 single-shot test evaluation.
"""

from __future__ import annotations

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
from ensemble_benchmark.src.normalize import NormalizedField, normalize_field_entry, normalize_gold_record, parse_strict_json
from ensemble_benchmark.src.phase3_baselines_and_power import _load_compact_preds
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from ensemble_benchmark.src.run_evidence_agent import _parse_agent_voter
from ensemble_benchmark.src.score_pilot20 import _lenient_json_parse
from ensemble_benchmark.src.stats import (
    holm_correction,
    paired_patient_permutation_and_bootstrap,
    smallest_adequate_size,
)
from ensemble_benchmark.src.voting import (
    pairwise_disagreement_matrix,
    pairwise_error_correlation_matrix,
    vote_record,
)
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split

RAW = ROOT / "ensemble_benchmark/results/raw"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _load_slm_jsonl(path: Path, rids: list[str]) -> dict[str, Any]:
    by_id = {json.loads(l)["report_id"]: json.loads(l) for l in path.open() if l.strip()}
    sp, lp, sv, lv, lats, toks = [], [], [], [], [], []
    for rid in rids:
        rec = by_id[rid]
        raw = rec.get("raw_output", "")
        ok_s, nf_s, _ = parse_strict_json(raw)
        ok_l, nf_l = _lenient_json_parse(raw)
        sp.append(nf_s)
        lp.append(nf_l)
        sv.append(ok_s)
        lv.append(ok_l)
        lats.append(float(rec.get("latency_sec", 0.0)))
        toks.append(int(rec.get("total_tokens", 0)))
    return {
        "strict_preds": sp,
        "lenient_preds": lp,
        "strict_valid": sv,
        "lenient_valid": lv,
        "latencies": lats,
        "tokens": toks,
    }


def _load_e5_jsonl(path: Path, rids: list[str]) -> dict[str, Any]:
    by_id = {json.loads(l)["report_id"]: json.loads(l) for l in path.open() if l.strip()}
    native_preds, unwt_preds, lats, toks, ev_counts = [], [], [], [], []
    strict_voter_ok, agent_voter_ok = [], []
    for rid in rids:
        rec = by_id[rid]
        mf = rec["merged_fields"]
        native_preds.append({f: normalize_field_entry(f, mf[f]) for f in SCORED_FIELDS})

        # Ablation: unweighted majority across the 3 Stage-2 voters (without 0.5-unknown / 0.0-unverified gate)
        v_maps = []
        for vl in rec["stage2_voters"]:
            s_ok, a_ok, nf_map, _ = _parse_agent_voter(vl["raw_output"])
            strict_voter_ok.append(s_ok)
            agent_voter_ok.append(a_ok)
            v_maps.append(nf_map)
        vr = vote_record(v_maps, primary_idx=2)
        unwt_preds.append({f: vr[f].prediction for f in SCORED_FIELDS})
        lats.append(float(rec.get("latency_sec", 0.0)))
        toks.append(int(rec.get("total_tokens", 0)))
        ev_counts.append(int(rec.get("evidence_vars_found", 0)))
    return {
        "native_preds": native_preds,
        "unweighted_preds": unwt_preds,
        "latencies": lats,
        "tokens": toks,
        "ev_vars_mean": round(float(np.mean(ev_counts)), 3),
        "strict_voter_json_valid": round(float(np.mean(strict_voter_ok)), 4),
        "agent_voter_json_valid": round(float(np.mean(agent_voter_ok)), 4),
    }


def _acc_vec(preds: list[dict[str, NormalizedField]], golds: list[dict[str, NormalizedField]]) -> list[float]:
    return [float(np.mean([fields_match(f, preds[i][f], golds[i][f]) for f in SCORED_FIELDS])) for i in range(len(golds))]


def _flat_correct(preds: list[dict[str, NormalizedField]], golds: list[dict[str, NormalizedField]]) -> list[int]:
    return [int(fields_match(f, preds[i][f], golds[i][f])) for i in range(len(golds)) for f in SCORED_FIELDS]


def _vote_ensemble(member_preds: list[list[dict[str, NormalizedField]]], weights: list[float] | None, primary_idx: int, n: int):
    vdocs = [vote_record([m[i] for m in member_preds], weights=weights, primary_idx=primary_idx) for i in range(n)]
    preds = [{f: vr[f].prediction for f in SCORED_FIELDS} for vr in vdocs]
    return preds, vdocs


def main() -> None:
    out_dir = ROOT / "ensemble_benchmark/results/phase4"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    dev = sorted(filter_cases_by_split(cases, split, "dev"), key=lambda x: x["report_id"])
    rids = [c["report_id"] for c in dev]
    pids = [c["patient_id"] for c in dev]
    golds = [normalize_gold_record(c["gold"]) for c in dev]
    n = len(dev)

    # 1. Load all single base SLMs (P1)
    slm_files = {
        "gemma3_1b_base": RAW / "dev_gemma3_1b_base_P1_t0.0_s42.jsonl",
        "qwen25_15b_base": RAW / "dev_qwen25_15b_base_P1_t0.0_s42.jsonl",
        "llama32_1b_base": RAW / "dev_llama32_1b_base_P1_t0.0_s42.jsonl",
        "qwen25_3b_base": RAW / "dev_qwen25_3b_base_P1_t0.0_s42.jsonl",
    }
    slm_data = {k: _load_slm_jsonl(p, rids) for k, p in slm_files.items()}
    single_metrics = {}
    single_strict_metrics = {}
    for k, d in slm_data.items():
        single_metrics[k] = score_predictions(d["lenient_preds"], golds, json_valid_flags=d["lenient_valid"], latencies=d["latencies"], tokens=d["tokens"])
        single_strict_metrics[k] = score_predictions(d["strict_preds"], golds, json_valid_flags=d["strict_valid"], latencies=d["latencies"], tokens=d["tokens"])

    # rules_v2 reference
    r_preds, r_val = _load_compact_preds(ROOT / "results/v3/preds/dev_ext_rules_v2.jsonl", rids)
    r_m = score_predictions(r_preds, golds, json_valid_flags=r_val)

    # 2. Load E2 (qwen25_15b_base P1-P5)
    e2_pids = ["P1", "P2", "P3", "P4", "P5"]
    e2_data = {p: _load_slm_jsonl(RAW / f"dev_qwen25_15b_base_{p}_t0.0_s42.jsonl", rids) for p in e2_pids}
    e2_weights = [max(0.01, score_predictions(e2_data[p]["lenient_preds"], golds)["macro_f1"]) for p in e2_pids]

    # 3. Load E5 (qwen25_15b_evidence_agent)
    e5 = _load_e5_jsonl(RAW / "dev_qwen25_15b_evidence_agent_s42.jsonl", rids)
    e5_native_m = score_predictions(e5["native_preds"], golds, latencies=e5["latencies"], tokens=e5["tokens"])
    e5_unwt_m = score_predictions(e5["unweighted_preds"], golds, latencies=e5["latencies"], tokens=e5["tokens"])

    # 4. Build all ensemble arms
    slm_names = list(slm_files.keys())
    slm_preds_list = [slm_data[k]["lenient_preds"] for k in slm_names]
    slm_weights = [max(0.01, single_metrics[k]["macro_f1"]) for k in slm_names]

    arms_preds: dict[str, list[dict[str, NormalizedField]]] = {}
    arms_vdocs: dict[str, Any] = {}
    arms_metrics: dict[str, dict[str, Any]] = {}

    def _register(name: str, m_preds: list[list[dict[str, NormalizedField]]], w: list[float] | None, prim: int, lat_sum: list[float] | None = None):
        pr, vd = _vote_ensemble(m_preds, w, prim, n)
        arms_preds[name] = pr
        arms_vdocs[name] = vd
        arms_metrics[name] = score_predictions(pr, golds, latencies=lat_sum)

    # E2
    e2_lats = [sum(e2_data[p]["latencies"][i] for p in e2_pids) for i in range(n)]
    _register("E2_5prompt_maj", [e2_data[p]["lenient_preds"] for p in e2_pids], None, 0, e2_lats)
    _register("E2_5prompt_wgt", [e2_data[p]["lenient_preds"] for p in e2_pids], e2_weights, 0, e2_lats)

    # E3 (k=4 SLMs)
    e3_lats = [sum(slm_data[k]["latencies"][i] for k in slm_names) for i in range(n)]
    _register("E3_4slm_maj", slm_preds_list, None, 3, e3_lats)
    _register("E3_4slm_wgt", slm_preds_list, slm_weights, 3, e3_lats)

    # E3_hybrid (k=5: 4 SLMs + rules_v2)
    _register("E3_hybrid_maj", slm_preds_list + [r_preds], None, 4, e3_lats)
    _register("E3_hybrid_wgt", slm_preds_list + [r_preds], slm_weights + [r_m["macro_f1"]], 4, e3_lats)

    # E3_plus_E5 (k=5 pure-LLM: 4 SLMs + E5 unweighted)
    e3e5_lats = [e3_lats[i] + e5["latencies"][i] for i in range(n)]
    _register("E3_plus_E5_unwt_maj", slm_preds_list + [e5["unweighted_preds"]], None, 3, e3e5_lats)
    _register("E3_plus_E5_unwt_wgt", slm_preds_list + [e5["unweighted_preds"]], slm_weights + [max(0.01, e5_unwt_m["macro_f1"])], 3, e3e5_lats)

    # E3_hyb_plus_E5 (k=6: 4 SLMs + E5 unweighted + rules_v2)
    _register("E3_hyb_plus_E5_wgt", slm_preds_list + [e5["unweighted_preds"], r_preds],
              slm_weights + [max(0.01, e5_unwt_m["macro_f1"]), r_m["macro_f1"]], 5, e3e5_lats)

    # E5 standalone
    arms_preds["E5_agent_native"] = e5["native_preds"]
    arms_metrics["E5_agent_native"] = e5_native_m
    arms_preds["E5_agent_unweighted"] = e5["unweighted_preds"]
    arms_metrics["E5_agent_unweighted"] = e5_unwt_m

    # B1 routing (SLM-only, and SLM+rules_v2)
    b1_slm_route = {f: max(slm_names, key=lambda k: single_metrics[k]["per_category_f1"][f]) for f in SCORED_FIELDS}
    b1_slm_preds = [{f: slm_data[b1_slm_route[f]]["lenient_preds"][i][f] for f in SCORED_FIELDS} for i in range(n)]
    arms_preds["B1_slm_routed"] = b1_slm_preds
    arms_metrics["B1_slm_routed"] = score_predictions(b1_slm_preds, golds)

    all_for_b1 = {**{k: slm_data[k]["lenient_preds"] for k in slm_names}, "rules_v2": r_preds, "E5_agent_unweighted": e5["unweighted_preds"]}
    all_b1_m = {**single_metrics, "rules_v2": r_m, "E5_agent_unweighted": e5_unwt_m}
    b1_all_route = {f: max(all_for_b1.keys(), key=lambda k: all_b1_m[k]["per_category_f1"][f]) for f in SCORED_FIELDS}
    b1_all_preds = [{f: all_for_b1[b1_all_route[f]][i][f] for f in SCORED_FIELDS} for i in range(n)]
    arms_preds["B1_all_routed"] = b1_all_preds
    arms_metrics["B1_all_routed"] = score_predictions(b1_all_preds, golds)

    # Size ablation: k=1 (qwen25_3b), k=3 (qwen25_3b, qwen25_15b, gemma3_1b), k=4 (all SLMs), k=5 (+rules_v2)
    k3_names = ["qwen25_3b_base", "qwen25_15b_base", "gemma3_1b_base"]
    k3_preds, _ = _vote_ensemble([slm_data[k]["lenient_preds"] for k in k3_names], [max(0.01, single_metrics[k]["macro_f1"]) for k in k3_names], 0, n)
    k3_m = score_predictions(k3_preds, golds)
    size_acc = {
        1: _acc_vec(slm_data["qwen25_3b_base"]["lenient_preds"], golds),
        3: _acc_vec(k3_preds, golds),
        4: _acc_vec(arms_preds["E3_4slm_wgt"], golds),
        5: _acc_vec(arms_preds["E3_hybrid_wgt"], golds),
    }
    best_size_acc = size_acc[5]
    size_ci_lows = {}
    for k_sz in [1, 3, 4, 5]:
        if k_sz == 5:
            size_ci_lows[5] = 0.0
        else:
            res_sz = paired_patient_permutation_and_bootstrap(
                pids, best_size_acc, [size_acc[k_sz]],
                comparison=f"k={k_sz} - k=5", metric_name="field_accuracy",
                n_permutations=2000, n_bootstrap=2000, seed=42,
            )
            size_ci_lows[k_sz] = res_sz.ci_low
    adeq_k = smallest_adequate_size(size_ci_lows, margin=-0.01)

    # Pairwise disagreement & error correlation across E3 (4 SLMs)
    e3_dis = pairwise_disagreement_matrix(slm_preds_list)
    e3_err_corr = pairwise_error_correlation_matrix([_flat_correct(p, golds) for p in slm_preds_list])
    e2_dis = pairwise_disagreement_matrix([e2_data[p]["lenient_preds"] for p in e2_pids])

    # Abstention curve for E3_hybrid_wgt
    abst_hyb = compute_abstention_curve(arms_vdocs["E3_hybrid_wgt"], golds)

    # Paired patient-level tests vs E0 (qwen25_3b_base) on dev
    e0_name = "qwen25_3b_base"
    e0_acc = _acc_vec(slm_data[e0_name]["lenient_preds"], golds)
    comparisons = [
        "E2_5prompt_wgt", "E3_4slm_maj", "E3_4slm_wgt", "E3_hybrid_maj", "E3_hybrid_wgt",
        "E5_agent_native", "E5_agent_unweighted", "E3_plus_E5_unwt_wgt", "E3_hyb_plus_E5_wgt",
        "B1_slm_routed", "B1_all_routed",
    ]
    comp_rows = []
    comp_pvals = []
    for cname in comparisons:
        r = paired_patient_permutation_and_bootstrap(
            pids, e0_acc, [_acc_vec(arms_preds[cname], golds)],
            comparison=f"{cname} vs E0 ({e0_name})",
            metric_name="field_accuracy",
            n_permutations=10000, n_bootstrap=10000, seed=42,
        )
        comp_rows.append(r.to_dict())
        comp_pvals.append(r.p_value)
    for row, h in zip(comp_rows, holm_correction(comp_pvals)):
        row.update(h)

    # Select winning ensemble arm on dev
    ens_candidates = ["E2_5prompt_wgt", "E3_4slm_wgt", "E3_hybrid_wgt", "E5_agent_native", "E5_agent_unweighted", "E3_plus_E5_unwt_wgt", "E3_hyb_plus_E5_wgt"]
    win_arm = max(ens_candidates, key=lambda k: arms_metrics[k]["macro_f1"])

    full_out = {
        "split": "TCGA-242 dev (validation only; final untouched)",
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_reports": n,
        "n_patients": len(set(pids)),
        "single_models_lenient": single_metrics,
        "single_models_strict": single_strict_metrics,
        "rules_v2_ref": r_m,
        "E5_diagnostics": {
            "evidence_vars_found_mean": e5["ev_vars_mean"],
            "strict_voter_json_valid": e5["strict_voter_json_valid"],
            "agent_voter_json_valid": e5["agent_voter_json_valid"],
        },
        "arms": arms_metrics,
        "B1_slm_routing": b1_slm_route,
        "B1_all_routing": b1_all_route,
        "size_ablation": {
            "k1_qwen3b_macro_f1": single_metrics["qwen25_3b_base"]["macro_f1"],
            "k3_top3_slm_macro_f1": k3_m["macro_f1"],
            "k4_all_slm_macro_f1": arms_metrics["E3_4slm_wgt"]["macro_f1"],
            "k5_hybrid_macro_f1": arms_metrics["E3_hybrid_wgt"]["macro_f1"],
            "ci_low_vs_k5": size_ci_lows,
            "smallest_adequate_k": adeq_k,
        },
        "disagreement": {
            "E2_mean_pairwise_disagreement": round(float(e2_dis[np.triu_indices(5, 1)].mean()), 4),
            "E3_slm_labels": slm_names,
            "E3_pairwise_disagreement": np.round(e3_dis, 4).tolist(),
            "E3_pairwise_error_corr": np.round(e3_err_corr, 4).tolist(),
        },
        "abstention_E3_hybrid_wgt": abst_hyb,
        "dev_paired_tests_vs_e0_holm": comp_rows,
        "selected_e0": e0_name,
        "selected_ensemble": win_arm,
    }
    (out_dir / "phase4_validation_full.json").write_text(json.dumps(full_out, indent=2) + "\n")

    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "selected_e0": e0_name,
        "selected_ensemble_arm": win_arm,
        "parsing_policy": "lenient_fence_stripped (with strict_json_validity reported alongside every model)",
        "slm_weights_from_dev": {k: round(w, 6) for k, w in zip(slm_names, slm_weights)},
        "rules_v2_weight_from_dev": round(r_m["macro_f1"], 6),
        "e5_unweighted_weight_from_dev": round(e5_unwt_m["macro_f1"], 6),
        "b1_slm_routing": b1_slm_route,
        "b1_all_routing": b1_all_route,
        "statistical_plan": {
            "unit": "patient",
            "alpha": 0.05,
            "n_permutations": 10000,
            "n_bootstrap": 10000,
            "seed": 42,
            "primary_comparison": f"{win_arm} vs E0 ({e0_name})",
            "mcnemar_cochran_q_policy": "one preselected report per patient (lexicographically first report_id)",
            "smallest_adequate_size_margin": -0.01,
            "nonsignificant_wording": "not shown",
        },
        "sha256_phase4_results": hashlib.sha256((out_dir / "phase4_validation_full.json").read_bytes()).hexdigest(),
    }
    freeze_path = ROOT / "ensemble_benchmark/configs/FROZEN_CONFIG.json"
    freeze_path.write_text(json.dumps(frozen, indent=2) + "\n")

    print("=== PHASE 4 COMPLETE VALIDATION TABLE (TCGA-242 dev, n=120 / 119 pts) ===")
    for k in slm_names:
        m = single_metrics[k]
        ms = single_strict_metrics[k]
        print(f"  {k:22s} strict_OK={ms['json_validity_rate']:.3f} len_OK={m['json_validity_rate']:.3f} F1={m['macro_f1']:.4f} bal={m['balanced_accuracy_categorical']:.4f} hal={m['hallucination_rate']:.3f} lat={m['latency_mean_sec']:.1f}s")
    print(f"  {'rules_v2_ref':22s} strict_OK=  n/a len_OK={r_m['json_validity_rate']:.3f} F1={r_m['macro_f1']:.4f} bal={r_m['balanced_accuracy_categorical']:.4f} hal={r_m['hallucination_rate']:.3f} lat=0.0s")
    print("-" * 92)
    for k, m in arms_metrics.items():
        print(f"  {k:22s}                           F1={m['macro_f1']:.4f} bal={m['balanced_accuracy_categorical']:.4f} hal={m['hallucination_rate']:.3f} lat={m.get('latency_mean_sec', 0.0):.1f}s")
    print(f"\nE5 diagnostics: ev_vars={e5['ev_vars_mean']}/10, strict_voter_OK={e5['strict_voter_json_valid']}, agent_voter_OK={e5['agent_voter_json_valid']}")
    print(f"Size ablation: k1={single_metrics['qwen25_3b_base']['macro_f1']:.4f} k3={k3_m['macro_f1']:.4f} k4={arms_metrics['E3_4slm_wgt']['macro_f1']:.4f} k5={arms_metrics['E3_hybrid_wgt']['macro_f1']:.4f} -> adequate_k={adeq_k}")
    print(f"Selected E0: {e0_name} | Selected Ensemble: {win_arm} (F1={arms_metrics[win_arm]['macro_f1']:.4f})")
    print(f"Frozen config -> {freeze_path}")


if __name__ == "__main__":
    main()
