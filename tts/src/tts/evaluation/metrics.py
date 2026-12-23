"""Field-level, numeric, calibration, and redesigned evidence metrics (Section 9).

CRITICAL INVARIANTS:
  1. `NOT_REPORTED` and `ABSENT` are scored distinctly and never merged.
  2. No span precision/recall against gold spans is computed because `TCGA-242`
     has `evidence_spans_present=False`. Instead we compute `exact_substring_rate`,
     `normalized_substring_rate`, `evidence_support_rate`,
     `unsupported_extraction_rate`, and `hallucination_rate_on_not_reported`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.evaluation.metrics import compute_calibration_metrics; print(compute_calibration_metrics([(0.9, True), (0.2, False)]))"
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from tts.evaluation.stats import patient_cluster_bootstrap_ci
from tts.schemas import (
    ExtractedField,
    ExtractionStatus,
    InferenceResult,
    PathologyExample,
    VerificationStatus,
)
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.matching import fields_match_gold


def _safe_div(num: float, den: float) -> float | None:
    """Return rounded ratio or None when denominator is zero."""
    return round(num / den, 4) if den > 0 else None


def _f1(p: float | None, r: float | None) -> float | None:
    """Harmonic mean returning 0.0 when precision or recall is zero."""
    if r is None:
        return None
    if not p or not r:
        return 0.0
    return round(2.0 * p * r / (p + r), 4)


def compute_calibration_metrics(conf_correct: list[tuple[float, bool]], n_bins: int = 10) -> dict[str, Any]:
    """Compute Brier score, 10-bin ECE, and selective risk-coverage curve."""
    if not conf_correct:
        return {"brier_score": None, "ece_10bin": None, "selective_risk_coverage": []}

    n = len(conf_correct)
    brier = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in conf_correct) / n

    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for c, ok in conf_correct:
        idx = min(n_bins - 1, max(0, int(c * n_bins)))
        bins[idx].append((c, ok))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_c = sum(x[0] for x in bucket) / len(bucket)
        avg_acc = sum(1.0 if x[1] else 0.0 for x in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_c)

    # Selective prediction risk-coverage table sorted by descending confidence
    ordered = sorted(conf_correct, key=lambda pair: pair[0], reverse=True)
    curve: list[dict[str, float]] = []
    for cov_target in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = max(1, int(round(cov_target * n)))
        sub = ordered[:k]
        acc = sum(1.0 if ok else 0.0 for _, ok in sub) / len(sub)
        curve.append(
            {
                "coverage": round(len(sub) / n, 4),
                "accuracy": round(acc, 4),
                "risk": round(1.0 - acc, 4),
                "min_confidence": round(sub[-1][0], 4),
            }
        )
    return {
        "brier_score": round(brier, 4),
        "ece_10bin": round(ece, 4),
        "selective_risk_coverage": curve,
    }


def score_subset(
    results: list[InferenceResult],
    examples_by_id: dict[str, PathologyExample],
    schema: SchemaSpec,
    *,
    compute_cis: bool = True,
) -> dict[str, Any]:
    """Compute complete extraction, status, numeric, and redesigned evidence metrics."""
    scored_fields = schema.scored_field_names

    total_cells = 0
    canonical_correct = 0
    strict_raw_correct = 0
    status_correct = 0

    # Claim-level micro counters (non-NOT_REPORTED predictions vs non-NOT_REPORTED gold)
    micro_claimed = 0
    micro_gold_known = 0
    micro_true_claims = 0

    # Distinct NOT_REPORTED vs ABSENT tracking
    gold_not_reported_n = 0
    gold_not_reported_ok = 0
    gold_not_reported_hallucinated = 0
    gold_not_reported_pred_absent = 0

    gold_absent_n = 0
    gold_absent_ok = 0
    gold_absent_pred_not_reported = 0
    gold_absent_pred_present = 0

    # Numeric error tracking
    size_abs_errors: list[float] = []
    size_within_tol_n = 0
    size_eval_n = 0
    node_abs_errors: list[float] = []

    # Redesigned evidence metrics across all non-NOT_REPORTED extracted fields (13 fields)
    all_extracted_claims = 0
    exact_sub_ok = 0
    norm_sub_ok = 0
    verified_support_ok = 0
    unsupported_claims = 0

    # Per-field & per-category accumulators
    per_field_counts: dict[str, Counter[str]] = {f: Counter() for f in scored_fields}
    per_cat_counts: dict[str, Counter[str]] = defaultdict(Counter)

    # Patient-cluster bootstrap tuples: (patient_id, num, den)
    ci_canon_rows: list[tuple[str, float, float]] = []
    ci_claim_prec_rows: list[tuple[str, float, float]] = []
    ci_claim_rec_rows: list[tuple[str, float, float]] = []
    ci_halluc_rows: list[tuple[str, float, float]] = []
    ci_unsup_rows: list[tuple[str, float, float]] = []

    conf_correct_pairs: list[tuple[float, bool]] = []
    status_confusion: Counter[str] = Counter()

    # Format / reliability counters
    n_reports = len(results)
    n_schema_valid = 0
    n_all_keys_present = 0
    n_json_parsed = 0
    n_parse_recovered = 0
    n_truncated = 0

    for res in results:
        ex = examples_by_id[res.example_id]
        rec = res.final_prediction
        pid = ex.patient_id

        parse_failed = any(fl.startswith("parse_failed:") for fl in rec.validation_flags)
        if not parse_failed:
            n_json_parsed += 1
        if not parse_failed and not rec.missing_keys:
            n_all_keys_present += 1
        if rec.schema_valid:
            n_schema_valid += 1
        if rec.parse_recovered:
            n_parse_recovered += 1
        if any(c.generation.truncated for c in res.candidates):
            n_truncated += 1

        # Evidence audit across all schema fields where model made a non-NOT_REPORTED claim
        rep_claims = 0
        rep_unsup = 0
        for fname in schema.field_names:
            ef = rec.fields.get(fname)
            if ef is None or ef.status == ExtractionStatus.NOT_REPORTED:
                continue
            all_extracted_claims += 1
            rep_claims += 1
            if ef.exact_substring:
                exact_sub_ok += 1
            if ef.normalized_substring:
                norm_sub_ok += 1
            if ef.verification_status == VerificationStatus.VERIFIED:
                verified_support_ok += 1
            if (not ef.normalized_substring) or ef.verification_status == VerificationStatus.REJECTED:
                unsupported_claims += 1
                rep_unsup += 1
        if rep_claims > 0:
            ci_unsup_rows.append((pid, float(rep_unsup), float(rep_claims)))

        if not ex.gold_fields:
            continue

        rep_cells = 0
        rep_canon_ok = 0
        rep_claimed = 0
        rep_gold_known = 0
        rep_true_claim = 0
        rep_gold_nr = 0
        rep_halluc = 0

        for fname in scored_fields:
            gold_f = ex.gold_fields.get(fname)
            if gold_f is None:
                continue
            pred_f = rec.fields.get(fname) or ExtractedField(
                field_name=fname, status=ExtractionStatus.NOT_REPORTED
            )
            fspec = schema.fields[fname]
            tol = fspec.tolerance

            st_ok, canon_ok = fields_match_gold(
                fname, pred_f, gold_f, size_tolerance_cm=tol, strict_raw=False
            )
            _, raw_ok = fields_match_gold(
                fname, pred_f, gold_f, size_tolerance_cm=tol, strict_raw=True
            )

            total_cells += 1
            rep_cells += 1
            status_correct += int(st_ok)
            canonical_correct += int(canon_ok)
            strict_raw_correct += int(raw_ok)
            rep_canon_ok += int(canon_ok)

            status_confusion[f"gold={gold_f.status.value}->pred={pred_f.status.value}"] += 1

            pf_c = per_field_counts[fname]
            pf_c["n"] += 1
            pf_c["status_ok"] += int(st_ok)
            pf_c["canon_ok"] += int(canon_ok)
            pf_c["raw_ok"] += int(raw_ok)

            cat_c = per_cat_counts[fspec.category]
            cat_c["n"] += 1
            cat_c["canon_ok"] += int(canon_ok)

            pred_is_claim = pred_f.status != ExtractionStatus.NOT_REPORTED
            gold_is_known = gold_f.status != ExtractionStatus.NOT_REPORTED

            if pred_is_claim:
                micro_claimed += 1
                rep_claimed += 1
                pf_c["claimed"] += 1
                cat_c["claimed"] += 1
            if gold_is_known:
                micro_gold_known += 1
                rep_gold_known += 1
                pf_c["gold_known"] += 1
                cat_c["gold_known"] += 1
            if pred_is_claim and gold_is_known and canon_ok:
                micro_true_claims += 1
                rep_true_claim += 1
                pf_c["true_claim"] += 1
                cat_c["true_claim"] += 1

            # NOT_REPORTED vs ABSENT separation
            if gold_f.status == ExtractionStatus.NOT_REPORTED:
                gold_not_reported_n += 1
                rep_gold_nr += 1
                if pred_f.status == ExtractionStatus.NOT_REPORTED:
                    gold_not_reported_ok += 1
                else:
                    gold_not_reported_hallucinated += 1
                    rep_halluc += 1
                    if pred_f.status == ExtractionStatus.ABSENT:
                        gold_not_reported_pred_absent += 1
            elif gold_f.status == ExtractionStatus.ABSENT:
                gold_absent_n += 1
                if pred_f.status == ExtractionStatus.ABSENT:
                    gold_absent_ok += 1
                elif pred_f.status == ExtractionStatus.NOT_REPORTED:
                    gold_absent_pred_not_reported += 1
                elif pred_f.status == ExtractionStatus.PRESENT:
                    gold_absent_pred_present += 1

            # Numeric MAE tracking when both gold and prediction provide numeric values
            if fname == "tumor_size" and gold_f.status == ExtractionStatus.PRESENT:
                size_eval_n += 1
                if canon_ok:
                    size_within_tol_n += 1
                if pred_f.status == ExtractionStatus.PRESENT and isinstance(pred_f.normalized_value, (int, float)):
                    size_abs_errors.append(abs(float(pred_f.normalized_value) - float(gold_f.normalized_value)))

            if fname in {"lymph_nodes_positive", "lymph_nodes_examined"} and gold_f.normalized_value is not None:
                if pred_f.normalized_value is not None and isinstance(pred_f.normalized_value, int):
                    node_abs_errors.append(abs(float(pred_f.normalized_value) - float(gold_f.normalized_value)))

            conf_val = pred_f.confidence if pred_f.confidence is not None else 0.5
            conf_correct_pairs.append((float(conf_val), bool(canon_ok)))

        if rep_cells > 0:
            ci_canon_rows.append((pid, float(rep_canon_ok), float(rep_cells)))
        if rep_claimed > 0:
            ci_claim_prec_rows.append((pid, float(rep_true_claim), float(rep_claimed)))
        if rep_gold_known > 0:
            ci_claim_rec_rows.append((pid, float(rep_true_claim), float(rep_gold_known)))
        if rep_gold_nr > 0:
            ci_halluc_rows.append((pid, float(rep_halluc), float(rep_gold_nr)))

    # Per-field metrics & macro F1
    per_field_out: dict[str, Any] = {}
    field_f1s: list[float] = []
    field_accs: list[float] = []
    for fname in scored_fields:
        c = per_field_counts[fname]
        acc = _safe_div(c["canon_ok"], c["n"])
        raw_acc = _safe_div(c["raw_ok"], c["n"])
        st_acc = _safe_div(c["status_ok"], c["n"])
        p = _safe_div(c["true_claim"], c["claimed"])
        r = _safe_div(c["true_claim"], c["gold_known"])
        f1_v = _f1(p, r)
        if f1_v is not None:
            field_f1s.append(f1_v)
        if acc is not None:
            field_accs.append(acc)
        per_field_out[fname] = {
            "n": c["n"],
            "gold_known": c["gold_known"],
            "claimed": c["claimed"],
            "canonical_accuracy": acc,
            "strict_raw_accuracy": raw_acc,
            "status_accuracy": st_acc,
            "claim_precision": p,
            "claim_recall": r,
            "claim_f1": f1_v,
        }

    per_category_out: dict[str, Any] = {}
    for cat, c in sorted(per_cat_counts.items()):
        p = _safe_div(c["true_claim"], c["claimed"])
        r = _safe_div(c["true_claim"], c["gold_known"])
        per_category_out[cat] = {
            "n": c["n"],
            "canonical_accuracy": _safe_div(c["canon_ok"], c["n"]),
            "claim_precision": p,
            "claim_recall": r,
            "claim_f1": _f1(p, r),
        }

    micro_prec = _safe_div(micro_true_claims, micro_claimed)
    micro_rec = _safe_div(micro_true_claims, micro_gold_known)
    micro_f1_val = _f1(micro_prec, micro_rec)
    macro_f1_val = round(sum(field_f1s) / len(field_f1s), 4) if field_f1s else None
    macro_acc_val = round(sum(field_accs) / len(field_accs), 4) if field_accs else None

    out: dict[str, Any] = {
        "n_reports": n_reports,
        "n_scored_cells": total_cells,
        "headline": {
            "canonical_field_accuracy": _safe_div(canonical_correct, total_cells),
            "macro_field_accuracy": macro_acc_val,
            "strict_raw_field_accuracy": _safe_div(strict_raw_correct, total_cells),
            "status_accuracy": _safe_div(status_correct, total_cells),
            "claim_precision": micro_prec,
            "claim_recall": micro_rec,
            "micro_claim_f1": micro_f1_val,
            "macro_claim_f1": macro_f1_val,
        },
        "status_separation": {
            "gold_not_reported_n": gold_not_reported_n,
            "not_reported_accuracy": _safe_div(gold_not_reported_ok, gold_not_reported_n),
            "hallucination_rate_on_not_reported": _safe_div(
                gold_not_reported_hallucinated, gold_not_reported_n
            ),
            "not_reported_predicted_as_absent_rate": _safe_div(
                gold_not_reported_pred_absent, gold_not_reported_n
            ),
            "gold_absent_n": gold_absent_n,
            "absent_accuracy": _safe_div(gold_absent_ok, gold_absent_n),
            "absent_predicted_as_not_reported_rate": _safe_div(
                gold_absent_pred_not_reported, gold_absent_n
            ),
            "absent_predicted_as_present_polarity_error_rate": _safe_div(
                gold_absent_pred_present, gold_absent_n
            ),
            "status_confusion_counts": dict(sorted(status_confusion.items())),
        },
        "numeric": {
            "tumor_size_gold_present_n": size_eval_n,
            "tumor_size_within_tol_accuracy": _safe_div(size_within_tol_n, size_eval_n),
            "tumor_size_mae_cm": (
                round(sum(size_abs_errors) / len(size_abs_errors), 4) if size_abs_errors else None
            ),
            "tumor_size_paired_numeric_n": len(size_abs_errors),
            "lymph_node_count_mae": (
                round(sum(node_abs_errors) / len(node_abs_errors), 4) if node_abs_errors else None
            ),
            "lymph_node_paired_numeric_n": len(node_abs_errors),
        },
        "evidence_grounding": {
            "gold_evidence_spans_available": False,
            "note": (
                "TCGA-242 has no gold character spans; span precision/recall vs gold are "
                "intentionally omitted per Amendment 3."
            ),
            "total_non_not_reported_claims": all_extracted_claims,
            "exact_substring_rate": _safe_div(exact_sub_ok, all_extracted_claims),
            "normalized_substring_rate": _safe_div(norm_sub_ok, all_extracted_claims),
            "evidence_support_rate": _safe_div(verified_support_ok, all_extracted_claims),
            "unsupported_extraction_rate": _safe_div(unsupported_claims, all_extracted_claims),
        },
        "format_reliability": {
            "json_parse_rate": _safe_div(n_json_parsed, n_reports),
            "all_keys_present_rate": _safe_div(n_all_keys_present, n_reports),
            "schema_validity_rate": _safe_div(n_schema_valid, n_reports),
            "parse_recovery_rate": _safe_div(n_parse_recovered, n_reports),
            "truncation_rate": _safe_div(n_truncated, n_reports),
        },
        "calibration": compute_calibration_metrics(conf_correct_pairs),
        "per_field": per_field_out,
        "per_category": per_category_out,
    }

    if compute_cis:
        out["patient_cluster_cis"] = {
            "canonical_field_accuracy": patient_cluster_bootstrap_ci(ci_canon_rows),
            "claim_precision": patient_cluster_bootstrap_ci(ci_claim_prec_rows),
            "claim_recall": patient_cluster_bootstrap_ci(ci_claim_rec_rows),
            "hallucination_rate_on_not_reported": patient_cluster_bootstrap_ci(ci_halluc_rows),
            "unsupported_extraction_rate": patient_cluster_bootstrap_ci(ci_unsup_rows),
        }
    return out
