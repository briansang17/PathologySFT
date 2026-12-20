"""DCLM-style model-based quality filter, aimed at *label* quality instead of text quality.

DataComp-LM (arXiv 2406.11794) found that a cheap fastText classifier, trained on a small
"high-quality" reference set, was the single best way to pick pretraining data. Our training
text is fine; the problem is the silver labels written by the rule extractor (it recovers only
~45% of the facts the expert marks as known). So the classifier here predicts, for one
(report, field), the probability that the rule extractor's silver label agrees with an expert.

  reference set : TCGA-242 *dev* half (120 reports x 10 fields, expert gold). Final half untouched.
  label         : 1 if the silver status/value matches gold (same matcher as the scorer), else 0
  features      : field, silver status, rule id, evidence section, validation status, quote
                  length, how many cue sentences mention the field (and in which sections),
                  negations / numbers near the cue, report length  (all computable on any report)
  model         : logistic regression on one-hot features (the fastText analogue: linear + cheap)
  validation    : 5-fold patient-grouped cross-validation -> out-of-fold AUC vs a field+status prior

Steps:
  train : build the dev table, cross-validate, fit on all dev, save model + report
  score : score every report used by the v3 SFT data -> field_scores.jsonl

Example:
    PYTHONPATH=src .venv/bin/python -m filtering.label_quality --config configs/v3/label_quality.yaml --step all
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from data.compact_targets import render_compact
from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2, to_v1_payload

from evaluation.eval_retrieval_extraction import FIELDS
from evaluation.eval_v3 import load_split_cases, parse_extraction_any, value_match_v3
from retrieval.cue_trim import FIELD_CUES, NEGATION_CUES, NUMBER_UNIT, split_sentences
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

AUTHORITY = {"final_diagnosis", "synoptic", "diagnosis", "addendum"}
CUE_RE = {f: re.compile("|".join(p), re.I) for f, p in FIELD_CUES.items()}


def _bucket(n: int, edges=(0, 1, 2, 4, 8)) -> str:
    """Coarse count bucket so the linear model sees '0', '1', '2-3', '4-7', '8+'."""
    for lo, hi in zip(edges, edges[1:]):
        if n < hi:
            return f"{lo}" if hi - lo == 1 else f"{lo}-{hi - 1}"
    return f"{edges[-1]}+"


def report_features(norm: str, report_id: str | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, dict]]:
    """Per-field feature dicts for one normalized report, plus the silver candidates.

    Returns (features_by_field, silver_cands_by_field); silver cands are parsed through the
    same compact path the scorer uses, so the label matches how rules_v2_tool is graded.
    """
    result = extract_report_v2(norm, report_id=report_id)
    cands, _ = parse_extraction_any(render_compact(to_v1_payload(result)))
    sents = split_sentences(norm)
    n_sections = len({s.section for s in sents})
    length = "short" if len(norm) < 1500 else "medium" if len(norm) < 4000 else "long"
    feats: dict[str, dict[str, Any]] = {}
    for f in FIELDS:
        fx = result.fields.get(f)
        status = cands[f]["status"] if cands else "unknown"
        ev = fx.evidence[0] if fx is not None and fx.evidence else None
        cue_sents = [s for s in sents if CUE_RE[f].search(s.text)]
        auth = [s for s in cue_sents if s.section in AUTHORITY]
        neg = any(NEGATION_CUES.search(s.text) for s in cue_sents)
        num = any(NUMBER_UNIT.search(s.text) for s in cue_sents)
        d = {
            "field": f,
            "status": status,
            "field|status": f"{f}|{status}",
            "rule": ev.rule_id if ev else "none",
            "section": ev.source_section if ev else "none",
            "field|section": f"{f}|{ev.source_section if ev else 'none'}",
            "validation": fx.validation_status if fx is not None else "none",
            "reason": (fx.reason_code or "none") if fx is not None else "none",
            "n_evidence": _bucket(len(fx.evidence) if fx is not None else 0),
            "quote_len": "none" if not ev else "short" if len(ev.quote) < 25 else "medium" if len(ev.quote) < 80 else "long",
            "cue_sents": _bucket(len(cue_sents)),
            "cue_auth": _bucket(len(auth)),
            "field|status|cue_auth": f"{f}|{status}|{_bucket(len(auth))}",
            "cue_neg": str(neg),
            "cue_num": str(num),
            "length": length,
            "n_sections": _bucket(n_sections),
        }
        feats[f] = d
    return feats, (cands or {f: {"status": "unknown", "value": None} for f in FIELDS})


def build_dev_table(cfg: dict) -> list[dict]:
    """One row per (dev report, field): features, silver-vs-gold agreement label, patient group."""
    cases = load_split_cases(load_config(cfg["eval_config"]), cfg.get("reference_split", "dev"))
    tol = float(cfg.get("size_tolerance_cm", 0.15))
    table = []
    for c in tqdm(cases, desc="Dev reference table", unit="report"):
        norm = normalize_report_text(c["text"])
        feats, cands = report_features(norm, str(c["report_id"]))
        for f in FIELDS:
            pred = {"status": cands[f]["status"], "value": cands[f]["value"]}
            table.append({
                "report_id": str(c["report_id"]),
                "patient_id": str(c.get("patient_id") or c["report_id"]),
                "field": f,
                "gold_status": c["gold"][f].get("status"),
                "silver_status": pred["status"],
                "label": int(value_match_v3(f, c["gold"][f], pred, tol)),
                "features": feats[f],
            })
    return table


def _fit(X_dicts: list[dict], y: np.ndarray, C: float):
    """DictVectorizer (one-hot) + class-balanced L2 logistic regression."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(DictVectorizer(sparse=True), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
    model.fit(X_dicts, y)
    return model


def cross_validate(table: list[dict], cfg: dict) -> dict[str, Any]:
    """Patient-grouped K-fold: out-of-fold AUC/Brier for the full model and a field+status prior."""
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    X = [r["features"] for r in table]
    X_prior = [{"field|status": r["features"]["field|status"]} for r in table]
    y = np.array([r["label"] for r in table])
    groups = [r["patient_id"] for r in table]
    C = float(cfg.get("C", 0.5))
    oof, oof_prior = np.zeros(len(y)), np.zeros(len(y))
    folds = GroupKFold(n_splits=int(cfg.get("cv_folds", 5)))
    for tr, te in tqdm(list(folds.split(X, y, groups)), desc="Grouped CV", unit="fold"):
        m = _fit([X[i] for i in tr], y[tr], C)
        oof[te] = m.predict_proba([X[i] for i in te])[:, 1]
        mp = _fit([X_prior[i] for i in tr], y[tr], C)
        oof_prior[te] = mp.predict_proba([X_prior[i] for i in te])[:, 1]
    order = np.argsort(oof)
    deciles = np.array_split(order, 5)
    per_field = defaultdict(lambda: [0, 0])
    for r in table:
        per_field[r["field"]][0] += r["label"]
        per_field[r["field"]][1] += 1
    flagged = np.argsort(oof)[: max(1, len(oof) * 3 // 10)]
    return {
        "n": int(len(y)),
        "silver_agreement_rate": round(float(y.mean()), 4),
        "oof_auc": round(float(roc_auc_score(y, oof)), 4),
        "oof_auc_prior_field_status": round(float(roc_auc_score(y, oof_prior)), 4),
        "oof_brier": round(float(brier_score_loss(y, oof)), 4),
        "agreement_by_score_quintile": [round(float(y[idx].mean()), 3) for idx in deciles],
        "agreement_in_bottom30_flagged": round(float(y[flagged].mean()), 3),
        "agreement_in_top70_kept": round(float(np.delete(y, flagged).mean()), 3),
        "silver_agreement_by_field": {f: round(a / n, 3) for f, (a, n) in per_field.items()},
        "silver_vs_gold_status": {k: v for k, v in Counter(f"{r['silver_status']}->{r['gold_status']}" for r in table).most_common()},
    }, oof


def top_coefficients(model, k: int = 12) -> dict[str, list]:
    """Most positive / negative features (what the filter trusts vs distrusts)."""
    vec, lr = model.steps[0][1], model.steps[1][1]
    names = np.array(vec.get_feature_names_out())
    coef = lr.coef_[0]
    order = np.argsort(coef)
    return {"distrust": [(names[i], round(float(coef[i]), 3)) for i in order[:k]],
            "trust": [(names[i], round(float(coef[i]), 3)) for i in order[::-1][:k]]}


def step_train(cfg: dict) -> dict:
    """Build the dev table, cross-validate, fit on all dev, and save model + report."""
    out = resolve_path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    table = build_dev_table(cfg)
    report, oof = cross_validate(table, cfg)
    model = _fit([r["features"] for r in table], np.array([r["label"] for r in table]), float(cfg.get("C", 0.5)))
    report["top_coefficients"] = top_coefficients(model)
    report["config"] = cfg
    with (out / "label_quality_model.pkl").open("wb") as fh:
        pickle.dump(model, fh)
    with (out / "dev_table_oof.jsonl").open("w", encoding="utf-8") as fh:
        for r, p in zip(table, oof):
            fh.write(json.dumps({k: v for k, v in r.items() if k != "features"} | {"oof_p": round(float(p), 4)}) + "\n")
    write_json(out / "label_quality_report.json", report)
    return report


def step_score(cfg: dict) -> int:
    """Score every report referenced by the v3 SFT train/valid files; write field_scores.jsonl."""
    out = resolve_path(cfg["out_dir"])
    with (out / "label_quality_model.pkl").open("rb") as fh:
        model = pickle.load(fh)
    data_dir = resolve_path(cfg["sft_data_dir"])
    wanted = set()
    for name in ("train.jsonl", "valid.jsonl"):
        wanted |= {r["report_id"] for r in iter_jsonl(data_dir / name)}
    n = 0
    with (out / "field_scores.jsonl").open("w", encoding="utf-8") as fh:
        for rep in tqdm(iter_jsonl(resolve_path(cfg["manifest_path"])), desc="Scoring SFT reports", unit="report"):
            if rep["report_id"] not in wanted:
                continue
            try:
                feats, cands = report_features(normalize_report_text(rep["text_normalized"]), rep["report_id"])
            except Exception:
                continue
            probs = model.predict_proba([feats[f] for f in FIELDS])[:, 1]
            fh.write(json.dumps({"report_id": rep["report_id"], "scores": {f: round(float(p), 4) for f, p in zip(FIELDS, probs)},
                                 "silver_status": {f: cands[f]["status"] for f in FIELDS}}) + "\n")
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Label-quality classifier (DCLM-style filter for silver labels).")
    parser.add_argument("--config", default="configs/v3/label_quality.yaml")
    parser.add_argument("--step", choices=["train", "score", "all"], default="all")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.step in {"train", "all"}:
        rep = step_train(cfg)
        print(json.dumps({k: rep[k] for k in ("n", "silver_agreement_rate", "oof_auc", "oof_auc_prior_field_status", "oof_brier",
                                              "agreement_by_score_quintile", "agreement_in_bottom30_flagged", "agreement_in_top70_kept")}, indent=2))
    if args.step in {"score", "all"}:
        print(json.dumps({"scored_reports": step_score(cfg)}))


if __name__ == "__main__":
    main()
