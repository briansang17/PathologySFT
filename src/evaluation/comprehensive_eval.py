"""Comprehensive per-category evaluation framework for PathologySFT.

Computes primary, secondary, and extraction-specific metrics with patient-cluster
bootstrap 95% confidence intervals on TCGA-242 (dev for internal validation;
final for locked held-out evaluation):

Primary metrics:
  - Balanced Accuracy (3-class status: present / absent / unknown)
  - Macro-F1 (across categories and status classes)
  - Per-Category F1, Precision, Recall, Specificity, Support, Confusion Matrix

Secondary & extraction-specific metrics:
  - Micro-F1, Weighted-F1, Exact-Match Accuracy, Field-Level Accuracy
  - Numerical Extraction Accuracy (unit-normalized: 2.4 cm == 24 mm)
  - Categorical Extraction Accuracy (canonical synonym matching)
  - Evidence Grounding Rate & Unsupported Extraction Rate
  - Missing-Value Accuracy (unknown recall) & Negation Accuracy (absent recall)
  - Parse / Structured Output Validity Rate

Usage:
    PYTHONPATH=src .venv/bin/python -m evaluation.comprehensive_eval --split dev
    PYTHONPATH=src .venv/bin/python -m evaluation.comprehensive_eval --split final
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.compact_targets import looks_compact, parse_compact
from evaluation.eval_retrieval_extraction import FIELDS as EXT_FIELDS
from evaluation.eval_retrieval_extraction import _normalize_candidate, _parse_extraction_json
from evaluation.eval_v3 import canonical_value, quote_grounded
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json
from validation import measurements_equivalent
from verification.verifier import verify_extraction_bundle

STATUS_CLASSES = ("present", "absent", "unknown")
NUMERIC_FIELDS = ("tumor_size", "lymph_nodes_positive", "lymph_nodes_examined")
CATEGORICAL_FIELDS = (
    "histology",
    "laterality",
    "histologic_grade",
    "lymphovascular_invasion",
    "perineural_invasion",
    "margins",
    "pathologic_stage",
)


def _norm_status(status: Any) -> str:
    s = str(status or "unknown").strip().lower()
    if s in ("present", "explicit", "positive", "involved"):
        return "present"
    if s in ("absent", "negative", "uninvolved"):
        return "absent"
    return "unknown"


def _parse_prediction(raw_output: str) -> tuple[dict[str, dict[str, Any]] | None, bool]:
    """Parse either v3 compact output or JSON extraction output into normalized field dicts."""
    if not raw_output or not str(raw_output).strip():
        return None, False
    text = str(raw_output)
    raw_obj: dict[str, Any] | None = None
    if looks_compact(text):
        parsed, _diag = parse_compact(text)
        if isinstance(parsed, dict) and parsed:
            raw_obj = parsed
    if raw_obj is None:
        parsed_json = _parse_extraction_json(text)
        obj = parsed_json[0] if isinstance(parsed_json, tuple) else parsed_json
        if isinstance(obj, dict) and obj:
            raw_obj = obj
    if raw_obj is None:
        return None, False
    normalized = {f: _normalize_candidate(f, raw_obj.get(f)) for f in EXT_FIELDS}
    return normalized, True


def _values_match(field: str, gold_val: Any, pred_val: Any, tol_cm: float = 0.15) -> bool:
    if gold_val is None and pred_val is None:
        return True
    if gold_val is None or pred_val is None:
        return False
    if field == "tumor_size":
        return measurements_equivalent(gold_val, pred_val, tol_cm=tol_cm)
    if field in ("lymph_nodes_positive", "lymph_nodes_examined"):
        try:
            return int(float(str(gold_val).strip())) == int(float(str(pred_val).strip()))
        except (ValueError, TypeError):
            return False
    cg = canonical_value(field, gold_val)
    cp = canonical_value(field, pred_val)
    return cg is not None and cp is not None and cg == cp


def _prf_from_cm(cm: dict[str, Counter[str]], labels: tuple[str, ...]) -> dict[str, Any]:
    per_class: dict[str, dict[str, float | int]] = {}
    total = sum(sum(row.values()) for row in cm.values())
    total_tp = 0
    for cls in labels:
        tp = cm[cls][cls]
        fp = sum(cm[g][cls] for g in labels if g != cls)
        fn = sum(cm[cls][p] for p in labels if p != cls)
        tn = total - tp - fp - fn
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        total_tp += tp
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    active = [cls for cls in labels if per_class[cls]["support"] > 0]
    macro_f1 = sum(per_class[c]["f1"] for c in active) / len(active) if active else 0.0
    bal_acc = sum(per_class[c]["recall"] for c in active) / len(active) if active else 0.0
    weighted_f1 = (
        sum(per_class[c]["f1"] * per_class[c]["support"] for c in active) / max(total, 1)
        if active
        else 0.0
    )
    micro_f1 = total_tp / total if total > 0 else 0.0
    return {
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {g: {p: cm[g][p] for p in labels} for g in labels},
    }


def _patient_bootstrap_ci(
    per_report_records: list[dict[str, Any]],
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in per_report_records:
        by_patient[rec["patient_id"]].append(rec)
    pids = sorted(by_patient.keys())
    if not pids:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        sampled: list[dict[str, Any]] = []
        for pid in rng.choices(pids, k=len(pids)):
            sampled.extend(by_patient[pid])
        vals.append(float(metric_fn(sampled)))
    vals.sort()
    return {
        "mean": round(sum(vals) / len(vals), 4),
        "ci_low": round(vals[int(0.025 * len(vals))], 4),
        "ci_high": round(vals[int(0.975 * len(vals))], 4),
    }


def evaluate_system(
    cases: list[dict[str, Any]],
    preds_path: Path,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    tol_cm: float = 0.15,
) -> dict[str, Any]:
    pred_map: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(preds_path):
        pred_map[row["report_id"]] = row

    overall_cm: dict[str, Counter[str]] = {c: Counter() for c in STATUS_CLASSES}
    field_cm: dict[str, dict[str, Counter[str]]] = {
        f: {c: Counter() for c in STATUS_CLASSES} for f in EXT_FIELDS
    }
    field_stats: dict[str, Counter[str]] = {f: Counter() for f in EXT_FIELDS}

    parse_ok = 0
    total_reports = 0
    exact_match_cells = 0
    total_cells = 0
    num_correct = 0
    num_known = 0
    cat_correct = 0
    cat_known = 0
    claims_total = 0
    claims_grounded = 0
    claims_verified = 0
    claims_verified_correct = 0
    gold_known_total = 0

    per_report_records: list[dict[str, Any]] = []

    for case in cases:
        rid = case["report_id"]
        pid = case["patient_id"]
        report_text = case["text"]
        gold_map = case["gold"]
        pred_row = pred_map.get(rid)
        if pred_row is None:
            continue
        total_reports += 1
        parsed, is_valid = _parse_prediction(pred_row.get("output", ""))
        if is_valid:
            parse_ok += 1

        verified_bundle = (
            verify_extraction_bundle(parsed, report_text)
            if parsed is not None
            else {}
        )

        rep_tp_v = 0
        rep_fp_v = 0
        rep_fn_v = 0
        rep_status_hits = 0
        rep_total_fields = 0

        for field in EXT_FIELDS:
            g = gold_map.get(field) or {"status": "unknown", "value": None}
            g_status = _norm_status(g.get("status"))
            g_val = g.get("value")

            p = (parsed or {}).get(field) or {"status": "unknown", "value": None, "evidence": None}
            p_status = _norm_status(p.get("status"))
            p_val = p.get("value")
            p_ev = p.get("evidence")

            overall_cm[g_status][p_status] += 1
            field_cm[field][g_status][p_status] += 1
            total_cells += 1
            rep_total_fields += 1
            if g_status == p_status:
                rep_status_hits += 1

            # Exact match (status + canonical/unit-normalized value when non-unknown)
            if g_status == "unknown" and p_status == "unknown":
                exact_match_cells += 1
                field_stats[field]["exact_match"] += 1
            elif g_status == p_status and g_status in ("present", "absent"):
                if g_status == "absent" or _values_match(field, g_val, p_val, tol_cm=tol_cm):
                    exact_match_cells += 1
                    field_stats[field]["exact_match"] += 1

            if g_status in ("present", "absent"):
                gold_known_total += 1
                field_stats[field]["gold_known"] += 1
                val_ok = (g_status == p_status) and (
                    g_status == "absent" or _values_match(field, g_val, p_val, tol_cm=tol_cm)
                )
                if val_ok:
                    field_stats[field]["known_value_correct"] += 1
                if field in NUMERIC_FIELDS:
                    num_known += 1
                    if val_ok:
                        num_correct += 1
                else:
                    cat_known += 1
                    if val_ok:
                        cat_correct += 1

            # Evidence & verifier tracking for non-unknown claims
            ver_res = verified_bundle.get(field)
            is_verified_claim = bool(
                p_status in ("present", "absent")
                and ver_res is not None
                and getattr(ver_res, "verifier_status", None) == "verified"
            )
            if p_status in ("present", "absent"):
                claims_total += 1
                field_stats[field]["claims_total"] += 1
                if quote_grounded(p_ev, report_text):
                    claims_grounded += 1
                    field_stats[field]["claims_grounded"] += 1
                if is_verified_claim:
                    claims_verified += 1
                    field_stats[field]["claims_verified"] += 1
                    val_ok = (g_status == p_status) and (
                        g_status == "absent" or _values_match(field, g_val, p_val, tol_cm=tol_cm)
                    )
                    if val_ok:
                        claims_verified_correct += 1
                        field_stats[field]["claims_verified_correct"] += 1
                        rep_tp_v += 1
                    else:
                        rep_fp_v += 1
                else:
                    field_stats[field]["claims_unverified"] += 1
            if g_status in ("present", "absent"):
                val_ok_v = is_verified_claim and (g_status == p_status) and (
                    g_status == "absent" or _values_match(field, g_val, p_val, tol_cm=tol_cm)
                )
                if not val_ok_v:
                    rep_fn_v += 1

        per_report_records.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "tp_v": rep_tp_v,
                "fp_v": rep_fp_v,
                "fn_v": rep_fn_v,
                "status_acc": rep_status_hits / max(rep_total_fields, 1),
            }
        )

    overall_status = _prf_from_cm(overall_cm, STATUS_CLASSES)
    per_category: dict[str, Any] = {}
    cat_f1s: list[float] = []
    for f in EXT_FIELDS:
        st_metrics = _prf_from_cm(field_cm[f], STATUS_CLASSES)
        fs = field_stats[f]
        vp = fs["claims_verified_correct"] / max(fs["claims_verified"], 1) if fs["claims_verified"] else 0.0
        vr = fs["claims_verified_correct"] / max(fs["gold_known"], 1) if fs["gold_known"] else 0.0
        vf1 = (2 * vp * vr / (vp + vr)) if (vp + vr) > 0 else 0.0
        cat_f1s.append(st_metrics["macro_f1"])
        per_category[f] = {
            "n_samples": total_reports,
            "gold_known": fs["gold_known"],
            "status_balanced_accuracy": st_metrics["balanced_accuracy"],
            "status_macro_f1": st_metrics["macro_f1"],
            "status_weighted_f1": st_metrics["weighted_f1"],
            "exact_match_accuracy": round(fs["exact_match"] / max(total_reports, 1), 4),
            "known_value_accuracy": round(fs["known_value_correct"] / max(fs["gold_known"], 1), 4),
            "verified_precision": round(vp, 4),
            "verified_recall": round(vr, 4),
            "verified_f1": round(vf1, 4),
            "per_class": st_metrics["per_class"],
            "confusion_matrix": st_metrics["confusion_matrix"],
        }

    v_prec = claims_verified_correct / claims_verified if claims_verified else 0.0
    v_rec = claims_verified_correct / gold_known_total if gold_known_total else 0.0
    v_f1 = (2 * v_prec * v_rec / (v_prec + v_rec)) if (v_prec + v_rec) > 0 else 0.0

    def _boot_vf1(recs: list[dict[str, Any]]) -> float:
        tp = sum(r["tp_v"] for r in recs)
        fp = sum(r["fp_v"] for r in recs)
        fn = sum(r["fn_v"] for r in recs)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    def _boot_status_acc(recs: list[dict[str, Any]]) -> float:
        return sum(r["status_acc"] for r in recs) / max(len(recs), 1)

    return {
        "n_reports": total_reports,
        "parse_validity_rate": round(parse_ok / max(total_reports, 1), 4),
        "primary": {
            "balanced_accuracy": overall_status["balanced_accuracy"],
            "macro_f1": overall_status["macro_f1"],
            "mean_per_category_macro_f1": round(sum(cat_f1s) / max(len(cat_f1s), 1), 4),
            "verified_extraction_f1": round(v_f1, 4),
            "verified_extraction_f1_ci95": _patient_bootstrap_ci(per_report_records, _boot_vf1, n_boot=n_boot, seed=seed),
        },
        "secondary": {
            "micro_f1": overall_status["micro_f1"],
            "weighted_f1": overall_status["weighted_f1"],
            "exact_match_accuracy": round(exact_match_cells / max(total_cells, 1), 4),
            "field_level_status_accuracy": round(overall_status["micro_f1"], 4),
            "field_level_status_accuracy_ci95": _patient_bootstrap_ci(
                per_report_records, _boot_status_acc, n_boot=n_boot, seed=seed
            ),
            "per_status_class": overall_status["per_class"],
            "overall_confusion_matrix": overall_status["confusion_matrix"],
        },
        "extraction_specific": {
            "numerical_extraction_accuracy": round(num_correct / max(num_known, 1), 4),
            "categorical_extraction_accuracy": round(cat_correct / max(cat_known, 1), 4),
            "evidence_grounding_rate": round(claims_grounded / max(claims_total, 1), 4),
            "unsupported_extraction_rate": round(1.0 - (claims_grounded / max(claims_total, 1)), 4) if claims_total else 0.0,
            "missing_value_accuracy": overall_status["per_class"]["unknown"]["recall"],
            "negation_accuracy": overall_status["per_class"]["absent"]["recall"],
            "verified_precision": round(v_prec, 4),
            "verified_recall": round(v_rec, 4),
        },
        "per_category": per_category,
    }


def run_comprehensive_eval(
    config_path: str | Path = "configs/evaluation/v3_eval.yaml",
    split: str = "dev",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    eval_cfg = load_config("configs/eval.yaml")
    all_cases = load_tcga242_cases(eval_cfg)
    split_obj = load_tcga242_split(resolve_path(cfg["tcga242_split"]))
    cases = filter_cases_by_split(all_cases, split_obj, split)

    systems_cfg = cfg.get("systems", {}).get(split, {})
    results: dict[str, Any] = {}
    for name, rel_path in systems_cfg.items():
        p = resolve_path(rel_path)
        if not p.exists():
            continue
        results[name] = evaluate_system(
            cases,
            p,
            n_boot=int(cfg.get("bootstrap_samples", 1000)),
            seed=int(cfg.get("seed", 42)),
        )

    out_sub = "internal_validation" if split == "dev" else "held_out_testing"
    out_dir = resolve_path(cfg["output_dirs"][out_sub])
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": split,
        "n_cases_in_split": len(cases),
        "systems": results,
    }
    write_json(out_dir / f"comprehensive_eval_{split}.json", payload)
    _write_md(payload, out_dir / f"comprehensive_eval_{split}.md")
    return payload


def _write_md(payload: dict[str, Any], path: Path) -> None:
    split = payload["split"]
    systems = payload["systems"]
    lines = [
        f"# Comprehensive Extraction Evaluation (`TCGA-242 {split}`, `n = {payload['n_cases_in_split']}`)",
        "",
        "## 1. Unified Model Comparison",
        "",
        "| System | Macro-F1 (Status) | Balanced Acc | Micro-F1 | Weighted-F1 | Verified Ext F1 (95% CI) | Num Acc | Cat Acc | Missing Acc | Negation Acc | Ev. Grounding | Parse Valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in systems.items():
        p = m["primary"]
        s = m["secondary"]
        e = m["extraction_specific"]
        ci = p["verified_extraction_f1_ci95"]
        lines.append(
            f"| `{name}` | {p['macro_f1']:.3f} | {p['balanced_accuracy']:.3f} | {s['micro_f1']:.3f} | "
            f"{s['weighted_f1']:.3f} | **{p['verified_extraction_f1']:.3f}** [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] | "
            f"{e['numerical_extraction_accuracy']:.3f} | {e['categorical_extraction_accuracy']:.3f} | "
            f"{e['missing_value_accuracy']:.3f} | {e['negation_accuracy']:.3f} | "
            f"{e['evidence_grounding_rate']:.3f} | {m['parse_validity_rate']:.3f} |"
        )

    # Per-category table for the best SLM and rules_v2_tool
    focus_systems = [s for s in ("v3_seed42_vote5", "v3_seed2026_greedy", "v3_seed42_greedy", "rules_v2_tool") if s in systems]
    for sys_name in focus_systems[:2]:
        m = systems[sys_name]
        lines += [
            "",
            f"## 2. Per-Category Breakdown: `{sys_name}`",
            "",
            "| Category | Gold Known | Status Macro-F1 | Balanced Acc | Known Value Acc | Verified P | Verified R | Verified F1 | Exact Match |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for field, fm in m["per_category"].items():
            lines.append(
                f"| `{field}` | {fm['gold_known']} | {fm['status_macro_f1']:.3f} | "
                f"{fm['status_balanced_accuracy']:.3f} | {fm['known_value_accuracy']:.3f} | "
                f"{fm['verified_precision']:.3f} | {fm['verified_recall']:.3f} | "
                f"**{fm['verified_f1']:.3f}** | {fm['exact_match_accuracy']:.3f} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive per-category PathologySFT evaluation.")
    parser.add_argument("--config", default="configs/evaluation/v3_eval.yaml")
    parser.add_argument("--split", choices=["dev", "final"], default="dev")
    args = parser.parse_args()
    res = run_comprehensive_eval(args.config, split=args.split)
    summary = {
        name: {
            "macro_f1": m["primary"]["macro_f1"],
            "balanced_accuracy": m["primary"]["balanced_accuracy"],
            "verified_f1": m["primary"]["verified_extraction_f1"],
            "parse_valid": m["parse_validity_rate"],
        }
        for name, m in res["systems"].items()
    }
    print(json.dumps({"split": args.split, "systems": summary}, indent=2))


if __name__ == "__main__":
    main()
