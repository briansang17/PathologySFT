"""v3 evaluator ("scorecard"): stricter where v2 was gameable, fairer where v2 was brittle.

Fixes to the v2 scoring (each was observed in results/v2/final_eval):
  * Uncertainty: v2 headline "appropriate_abstention" only looked at gold-unknown items,
    so an always-abstain model scored 1.0 (e1_gemma3_ceoa). v3 headline = macro-F1 /
    balanced accuracy over explicit/absent/not_mentioned + over-abstention rate.
  * QA: v2 grounding was an exact case-sensitive substring test, and "Moderately
    differentiated" for grade 2 was scored wrong. v3 normalizes quotes and maps
    differentiation words to grades. Headline = balanced accuracy (known + unknown).
  * Extraction: v2 reported only accuracy-when-known (0.0 for any model that broke
    JSON). v3 reports claim precision, recall, F1 and hallucination rate on
    gold-unknown fields, raw and post-verifier, and parses compact v3 lines too.
  * Summaries: v2 only counted mentioned facts. v3 also counts contradictions
    (wrong polarity/grade/size) and false "Not documented" claims.
  * Every headline has a patient-cluster bootstrap 95% CI.

Example:
    # 1) Build v3 prompts (CueTrim) for the frozen TCGA-242 dev/final halves
    PYTHONPATH=src .venv/bin/python -m evaluation.eval_v3 --config configs/v3/eval_v3.yaml --build-prompts --split final
    # 2) Re-score the existing v1/v2 predictions with the v3 scorecard
    PYTHONPATH=src .venv/bin/python -m evaluation.eval_v3 --config configs/v3/eval_v3.yaml --preset v2_final
    # 3) Score v3 runs listed in the config
    PYTHONPATH=src .venv/bin/python -m evaluation.eval_v3 --config configs/v3/eval_v3.yaml --preset v3 --split final
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from data.compact_targets import looks_compact, parse_compact
from data.extract import normalize_report_text
from data.generate_qa import QUESTIONS
from data.prompts_v3 import build_context, extraction_prompt_v3, qa_prompt_v3, summary_prompt_v3, uncertainty_prompt_v3
from evaluation.benchmark import _value_match
from evaluation.common import parse_json_object
from evaluation.eval_adapters import UNCERTAINTY_FIELDS
from evaluation.eval_retrieval_extraction import FIELDS as EXT_FIELDS
from evaluation.eval_retrieval_extraction import _normalize_candidate, _parse_extraction_json
from evaluation.narrative_tasks import (
    QA_FIELDS,
    SUMMARY_FIELDS,
    grade_stated,
    load_cases as load_tcga242_cases,
    mentions_fact,
    nodes_stated,
    polarity_stated,
    size_stated,
)
from evaluation.narrative_tasks import _number_supported
from utils.metrics import numbers_in_text
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION
from verification.verifier import verify_extraction_bundle

DIFF_TO_GRADE = {"well": "1", "moderately": "2", "moderate": "2", "poorly": "3", "undifferentiated": "4"}
UNC_CLASSES = ("explicit", "absent", "not_mentioned")


# ----------------------------------------------------------------------------- helpers
def squash(s: str) -> str:
    """Lowercase + collapse whitespace + strip punctuation edges (for fair quote matching)."""
    return re.sub(r"\s+", " ", str(s or "")).strip().strip(" .,;:").lower()


def quote_grounded(quote: str | None, report: str) -> bool:
    """A non-empty quote is grounded if it appears in the report ignoring case/whitespace."""
    q = squash(quote)
    return len(q) >= 3 and q in squash(report)


def grade_from_answer(answer: str) -> str | None:
    """Map 'Moderately differentiated', 'G2', 'II', '2' to a numeric grade token."""
    a = (answer or "").lower()
    m = re.search(r"\b(well|moderately|moderate|poorly|undifferentiated)\b", a)
    if m:
        return DIFF_TO_GRADE[m.group(1)]
    m = re.search(r"\b(?:grade|g)?\s*([1-4]|iv|iii|ii|i)\b", a)
    if not m:
        return None
    tok = m.group(1)
    return {"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(tok, tok)


GRADE_WORDS = {"well": 1, "low": 1, "moderately": 2, "moderate": 2, "intermediate": 2, "poorly": 3, "high": 3, "undifferentiated": 4}
# WHO renamed invasive ductal carcinoma to "invasive carcinoma of no special type"; same entity.
HISTOLOGY_SYNONYMS = {
    "invasive ductal carcinoma": "invasive carcinoma no special type",
    "infiltrating ductal carcinoma": "invasive carcinoma no special type",
    "invasive carcinoma of no special type": "invasive carcinoma no special type",
}


def canonical_value(field: str, value: Any) -> str | None:
    """Normalize formatting so 'hepatocellular_carcinoma' == 'hepatocellular carcinoma' and
    'moderately differentiated' == grade '2'. Specificity is NOT relaxed: 'adenocarcinoma'
    still differs from 'tubular_adenocarcinoma', and DCIS still differs from invasive NST."""
    if value is None:
        return None
    s = re.sub(r"\s+", " ", str(value).lower().replace("_", " ")).strip()
    if field == "histologic_grade":
        words = re.findall(r"\b(well|low|moderately|moderate|intermediate|poorly|high|undifferentiated)\b", s)
        if words:
            return str(max(GRADE_WORDS[w] for w in words))
        return grade_from_answer(s) or s
    if field == "histology":
        return HISTOLOGY_SYNONYMS.get(s, s)
    return s


def value_match_v3(name: str, gold: dict, pred: dict, tolerance: float) -> bool:
    """benchmark._value_match semantics (status must agree; size within tolerance) + canonical values."""
    if gold.get("status") != pred.get("status"):
        return False
    if gold.get("status") in {"unknown", "absent"}:
        return True
    if name == "tumor_size":
        return _value_match(name, gold, pred, tolerance)
    return canonical_value(name, gold.get("value")) == canonical_value(name, pred.get("value"))


def bootstrap_ci(rows: list[tuple[str, float, float]], n_boot: int = 1000, seed: int = 42) -> tuple[float | None, float | None]:
    """Patient-cluster percentile bootstrap for a ratio metric sum(num)/sum(den)."""
    by_pid: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for pid, num, den in rows:
        by_pid[pid][0] += num
        by_pid[pid][1] += den
    pids = list(by_pid)
    if not pids:
        return None, None
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        num = den = 0.0
        for _ in pids:
            p = by_pid[pids[rng.randrange(len(pids))]]
            num += p[0]
            den += p[1]
        if den > 0:
            stats.append(num / den)
    if not stats:
        return None, None
    stats.sort()
    return round(stats[int(0.025 * len(stats))], 4), round(stats[int(0.975 * len(stats)) - 1], 4)


def ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def f1(p: float | None, r: float | None) -> float | None:
    """F1; a system that makes no claims (precision undefined) scores 0, not 'missing'."""
    if r is None:
        return None
    if not p or not r:
        return 0.0
    return round(2 * p * r / (p + r), 4)


# ----------------------------------------------------------------------------- prompts
def load_split_cases(cfg: dict, split: str) -> list[dict]:
    """Load TCGA-242 expert-gold cases for the frozen `dev` or `final` half."""
    eval_cfg = load_config(resolve_path(cfg["eval_config"]))
    split_data = load_tcga242_split(resolve_path(cfg["split_path"]))
    return filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, split)


def build_prompts_v3(cfg: dict, split: str) -> dict[str, int]:
    """Write v3 (CueTrim) prompts using the SAME question rotation as v2 so items are identical."""
    cases = load_split_cases(cfg, split)
    ctx_cfg = cfg["context"]
    out_dir = resolve_path(cfg["prompts_dir"])
    rows: dict[str, list[dict]] = defaultdict(list)
    for idx, c in enumerate(tqdm(cases, desc=f"Building v3 {split} prompts", unit="report")):
        rid, pid, text = str(c["report_id"]), str(c.get("patient_id") or c["report_id"]), c["text"]
        ctx = build_context(text, EXT_FIELDS, max_chars=int(ctx_cfg["max_chars"]), field_coverage_k=int(ctx_cfg.get("field_coverage_k", 1)))
        rows["ext"].append({"report_id": rid, "patient_id": pid, "task": "extraction", "prompt": extraction_prompt_v3(ctx)})
        rows["sum"].append({"report_id": rid, "patient_id": pid, "task": "summarization", "prompt": summary_prompt_v3(ctx)})
        qf = QA_FIELDS[idx % len(QA_FIELDS)]
        qctx = build_context(text, EXT_FIELDS, focus=[qf], max_chars=int(ctx_cfg["max_chars"]))
        rows["qa"].append({"report_id": f"{rid}::{qf}", "source_report_id": rid, "patient_id": pid, "field": qf, "task": "qa",
                           "prompt": qa_prompt_v3(qctx, QUESTIONS[qf]), "reference": {"field": qf}})
        unknown_f = next((f for f in UNCERTAINTY_FIELDS if c["gold"][f].get("status") == "unknown"), None)
        known_f = next((f for f in UNCERTAINTY_FIELDS if c["gold"][f].get("status") in {"present", "absent"}), None)
        uf = unknown_f if (idx % 2 == 0 and unknown_f is not None) else (known_f or unknown_f)
        if uf is not None:
            g = c["gold"][uf].get("status")
            state = {"present": "explicit", "absent": "absent"}.get(g, "not_mentioned")
            uctx = build_context(text, EXT_FIELDS, focus=[uf], max_chars=int(ctx_cfg["max_chars"]))
            rows["unc"].append({"report_id": f"{rid}::{uf}", "source_report_id": rid, "patient_id": pid, "field": uf, "task": "uncertainty",
                                "prompt": uncertainty_prompt_v3(uctx, f"How is {uf.replace('_', ' ')} documented?"),
                                "reference": {"field": uf, "documentation_state": state}})
    counts = {}
    for short, items in rows.items():
        write_jsonl(out_dir / f"{split}_{short}_prompts.jsonl", iter(items))
        counts[short] = len(items)
    return counts


def write_rules_predictions(cfg: dict, split: str) -> int:
    """Deterministic extract_report_v2 on the full report, written as compact 'model' output.

    This is the 'tool' reference row: what the rule extractor alone achieves, and the
    voter that `self_consistency --rules-voter` adds to the model's samples.
    """
    from data.compact_targets import render_compact
    from data.extract_v2 import extract_report_v2, to_v1_payload

    cases = load_split_cases(cfg, split)
    rows = []
    for c in tqdm(cases, desc=f"Rules v2 on {split}", unit="report"):
        payload = to_v1_payload(extract_report_v2(normalize_report_text(c["text"]), report_id=c["report_id"]))
        rows.append({"report_id": str(c["report_id"]), "patient_id": c.get("patient_id"), "task": "extraction", "output": render_compact(payload)})
    out = resolve_path(cfg.get("preds_dir", "results/v3/preds")) / f"{split}_ext_rules_v2.jsonl"
    write_jsonl(out, iter(rows))
    return len(rows)


# ----------------------------------------------------------------------------- task scorers
def parse_extraction_any(output: str) -> tuple[dict[str, dict] | None, str]:
    """Parse v3 compact lines or v1/v2 JSON into per-field candidates. Returns (cands, format)."""
    if looks_compact(output):
        payload, _diag = parse_compact(output)
        if payload is None:
            return None, "compact_invalid"
        return {f: _normalize_candidate(f, payload.get(f)) for f in EXT_FIELDS}, "compact"
    parsed, err = _parse_extraction_json(output)
    if err or not isinstance(parsed, dict):
        return None, "json_invalid"
    ev_map = parsed.get("evidence") if isinstance(parsed.get("evidence"), dict) else {}
    cands = {}
    for f in EXT_FIELDS:
        cand = _normalize_candidate(f, parsed.get(f))
        if cand.get("evidence") is None and ev_map.get(f):
            cand["evidence"] = str(ev_map[f])
        cands[f] = cand
    return cands, "json"


def score_extraction(cases: list[dict], preds: dict[str, dict], tol: float) -> dict[str, Any]:
    """Field-level claim precision/recall/F1 + hallucination on unknown, raw and post-verifier."""
    agg = {k: Counter() for k in ("raw", "verified")}
    per_field = {f: Counter() for f in EXT_FIELDS}
    boot: dict[str, list] = defaultdict(list)
    fmt = Counter()
    for c in cases:
        rid, pid = str(c["report_id"]), str(c.get("patient_id") or c["report_id"])
        rec = preds.get(rid) or {}
        cands, kind = parse_extraction_any(rec.get("output") or "")
        fmt[kind] += 1
        valid = cands is not None
        cands = cands or {f: {"status": "unknown", "value": None} for f in EXT_FIELDS}
        ver = verify_extraction_bundle(cands, c["text"])
        case = {k: Counter() for k in ("raw", "verified")}
        for f in EXT_FIELDS:
            g = c["gold"][f]
            known = g.get("status") in {"present", "absent"}
            preds_by = {
                "raw": {"status": cands[f]["status"], "value": cands[f]["value"]},
                "verified": ({"status": ver[f].status.value, "value": ver[f].value} if ver[f].verifier_status == "verified" else {"status": "unknown", "value": None}),
            }
            for mode, p in preds_by.items():
                claim = p["status"] != "unknown"
                ok = value_match_v3(f, g, p, tol)
                cnt = case[mode]
                cnt["claims"] += int(claim)
                cnt["known"] += int(known)
                cnt["unknown"] += int(not known)
                cnt["correct_claims"] += int(claim and known and ok)
                cnt["hallucinated"] += int(claim and not known)
                cnt["correct_abstain"] += int((not claim) and (not known))
                if mode == "verified":
                    per_field[f]["known"] += int(known)
                    per_field[f]["correct"] += int(claim and known and ok)
                    per_field[f]["claims"] += int(claim)
                else:
                    per_field[f]["raw_correct"] += int(claim and known and ok)
        for mode in agg:
            agg[mode].update(case[mode])
            agg[mode]["valid"] += int(valid)
            boot[f"{mode}_recall"].append((pid, case[mode]["correct_claims"], case[mode]["known"]))
            boot[f"{mode}_precision"].append((pid, case[mode]["correct_claims"], case[mode]["claims"]))
    out: dict[str, Any] = {"n_reports": len(cases), "output_format_counts": dict(fmt), "parse_valid_rate": ratio(agg["raw"]["valid"], len(cases))}
    for mode, a in agg.items():
        p, r = ratio(a["correct_claims"], a["claims"]), ratio(a["correct_claims"], a["known"])
        out[mode] = {
            "claim_precision": p,
            "recall_when_known": r,
            "f1": f1(p, r),
            "hallucination_rate_on_unknown": ratio(a["hallucinated"], a["unknown"]),
            "abstain_acc_on_unknown": ratio(a["correct_abstain"], a["unknown"]),
            "n_claims": a["claims"],
            "recall_ci95": bootstrap_ci(boot[f"{mode}_recall"]),
            "precision_ci95": bootstrap_ci(boot[f"{mode}_precision"]),
        }
    out["per_field_verified_recall"] = {f: ratio(v["correct"], v["known"]) for f, v in per_field.items()}
    out["per_field_raw_recall"] = {f: ratio(v["raw_correct"], v["known"]) for f, v in per_field.items()}
    out["per_field_known_n"] = {f: v["known"] for f, v in per_field.items()}
    return out


def qa_correct_v3(field: str, gold: dict, parsed: dict | None, tol: float) -> bool:
    """QA correctness with grade synonyms and normalized answers."""
    if not parsed or gold.get("status") not in {"present", "absent"}:
        return False
    answer, status = str(parsed.get("answer") or ""), parsed.get("status")
    if field == "histologic_grade":
        g = str(gold.get("value") or "")
        return status == "explicit" and (grade_stated(answer, g, bare=True) or grade_from_answer(answer) == g)
    if field == "tumor_size":
        return status == "explicit" and size_stated(answer, gold.get("value"), tol)
    if field == "lymph_nodes_positive":
        if gold.get("status") == "absent":
            return status == "absent" or (status == "explicit" and nodes_stated(answer, 0))
        return status == "explicit" and (nodes_stated(answer, gold.get("value")) or squash(answer).split(" ")[0] == str(gold.get("value")))
    if field in {"margins", "lymphovascular_invasion", "perineural_invasion"}:
        return status == ("explicit" if gold.get("status") == "present" else "absent")
    return False


def score_qa(cases_by_id: dict[str, dict], preds: list[dict], tol: float) -> dict[str, Any]:
    """QA outcome categories + balanced accuracy (correct-when-known & abstain-when-unknown)."""
    cat = Counter()
    boot = defaultdict(list)
    for rec in preds:
        rid, field = str(rec["report_id"]).split("::", 1)
        case = cases_by_id[rid]
        pid = str(case.get("patient_id") or rid)
        gold = case["gold"][field]
        parsed, err = parse_json_object(rec.get("output") or "")
        parsed = parsed if (not err and isinstance(parsed, dict)) else None
        st = (parsed or {}).get("status")
        if gold.get("status") in {"present", "absent"}:
            ok = qa_correct_v3(field, gold, parsed, tol)
            grounded = ok and quote_grounded((parsed or {}).get("quotation"), case["text"])
            label = "correct" if ok else ("parse_fail" if parsed is None else ("false_abstain" if st == "not_mentioned" else "wrong_value"))
            cat[f"known_{label}"] += 1
            cat["known"] += 1
            cat["grounded"] += int(grounded)
            boot["known"].append((pid, int(ok), 1))
        else:
            ab = st == "not_mentioned"
            label = "correct_abstain" if ab else ("parse_fail" if parsed is None else "hallucinated")
            cat[f"unknown_{label}"] += 1
            cat["unknown"] += 1
            boot["unknown"].append((pid, int(ab), 1))
    ck, au = ratio(cat["known_correct"], cat["known"]), ratio(cat["unknown_correct_abstain"], cat["unknown"])
    return {
        "n": cat["known"] + cat["unknown"],
        "correct_when_known": ck,
        "grounded_when_known": ratio(cat["grounded"], cat["known"]),
        "abstain_when_unknown": au,
        "balanced_accuracy": round((ck + au) / 2, 4) if ck is not None and au is not None else None,
        "false_abstain_rate_on_known": ratio(cat["known_false_abstain"], cat["known"]),
        "wrong_value_rate_on_known": ratio(cat["known_wrong_value"], cat["known"]),
        "hallucination_rate_on_unknown": ratio(cat["unknown_hallucinated"], cat["unknown"]),
        "parse_fail_rate": ratio(cat["known_parse_fail"] + cat["unknown_parse_fail"], cat["known"] + cat["unknown"]),
        "correct_when_known_ci95": bootstrap_ci(boot["known"]),
        "categories": dict(cat),
    }


def score_uncertainty(preds: list[dict]) -> dict[str, Any]:
    """3-class confusion matrix, macro-F1, balanced accuracy, over-abstention, false assertion."""
    conf: dict[str, Counter] = {g: Counter() for g in UNC_CLASSES}
    boot = []
    for rec in preds:
        gold = (rec.get("reference") or {}).get("documentation_state") or "not_mentioned"
        parsed, err = parse_json_object(rec.get("output") or "")
        pred = (parsed or {}).get("documentation_state") if not err and isinstance(parsed, dict) else None
        pred = pred if pred in UNC_CLASSES else ("other" if pred else "parse_fail")
        if gold in conf:
            conf[gold][pred] += 1
            boot.append((str(rec.get("patient_id") or rec["report_id"]), int(pred == gold), 1))
    per_class = {}
    for c in UNC_CLASSES:
        tp = conf[c][c]
        fn = sum(conf[c].values()) - tp
        fp = sum(conf[g][c] for g in UNC_CLASSES if g != c)
        p, r = ratio(tp, tp + fp), ratio(tp, tp + fn)
        per_class[c] = {"precision": p, "recall": r, "f1": f1(p, r), "support": sum(conf[c].values())}
    recalls = [v["recall"] for v in per_class.values() if v["recall"] is not None]
    f1s = [v["f1"] for v in per_class.values() if v["f1"] is not None and v["support"]]
    known_n = sum(conf["explicit"].values()) + sum(conf["absent"].values())
    unk_n = sum(conf["not_mentioned"].values())
    return {
        "n": sum(sum(v.values()) for v in conf.values()),
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "balanced_accuracy": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "accuracy": ratio(sum(conf[c][c] for c in UNC_CLASSES), sum(sum(v.values()) for v in conf.values())),
        "over_abstention_rate_on_known": ratio(conf["explicit"]["not_mentioned"] + conf["absent"]["not_mentioned"], known_n),
        "false_assertion_rate_on_unknown": ratio(conf["not_mentioned"]["explicit"] + conf["not_mentioned"]["absent"], unk_n),
        "v2_style_appropriate_abstention": per_class["not_mentioned"]["recall"],
        "per_class": per_class,
        "confusion": {g: dict(v) for g, v in conf.items()},
        "accuracy_ci95": bootstrap_ci(boot),
    }


GRADE_IN_SUMMARY = re.compile(r"\bgrade\s*[:\-]?\s*([1-4]|iv|iii|ii|i)\b", re.I)
SIZE_IN_SUMMARY = re.compile(r"tumou?r size\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(cm|mm)", re.I)
NOT_DOC_LINE = re.compile(r"not documented\s*:\s*(.+)", re.I)


def summary_contradictions(text: str, gold: dict, tol: float) -> tuple[int, int, list[str]]:
    """Count (contradicted facts, false 'Not documented' claims, details) for one summary."""
    wrong, false_nd, details = 0, 0, []
    for name in ("margins", "lymphovascular_invasion", "perineural_invasion"):
        g = gold.get(name, {})
        if g.get("status") in {"present", "absent"}:
            truth = g["status"] == "present"
            if polarity_stated(text, name, not truth) and not polarity_stated(text, name, truth):
                wrong += 1
                details.append(f"{name}:wrong_polarity")
    g = gold.get("histologic_grade", {})
    if g.get("status") == "present":
        stated = {({"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(m.lower(), m)) for m in GRADE_IN_SUMMARY.findall(text)}
        if stated and str(g.get("value")) not in stated:
            wrong += 1
            details.append("histologic_grade:wrong_value")
    g = gold.get("tumor_size", {})
    if g.get("status") == "present" and g.get("value") is not None:
        for num, unit in SIZE_IN_SUMMARY.findall(text):
            cm = float(num) / 10 if unit.lower() == "mm" else float(num)
            if abs(cm - float(g["value"])) > tol:
                wrong += 1
                details.append("tumor_size:wrong_value")
            break
    m = NOT_DOC_LINE.search(text)
    if m:
        listed = {x.strip(" .").lower() for x in m.group(1).split(",")}
        for name in SUMMARY_FIELDS:
            gf = gold.get(name, {})
            if name in listed and gf.get("status") in {"present", "absent"}:
                if name in {"histology", "laterality", "pathologic_stage", "histologic_grade", "tumor_size"} and gf["status"] != "present":
                    continue
                false_nd += 1
                details.append(f"{name}:false_not_documented")
    return wrong, false_nd, details


def score_summaries(cases: list[dict], preds: dict[str, dict], tol: float) -> dict[str, Any]:
    """Fact coverage (recall), fact precision (vs contradictions), false-not-documented, unsupported numbers."""
    tot = Counter()
    boot_cov, boot_prec = [], []
    for c in cases:
        rid, pid = str(c["report_id"]), str(c.get("patient_id") or c["report_id"])
        text = (preds.get(rid) or {}).get("output") or ""
        known = mentioned = 0
        for name in SUMMARY_FIELDS:
            g = c["gold"][name]
            if g.get("status") not in {"present", "absent"}:
                continue
            if name in {"histology", "laterality", "pathologic_stage", "histologic_grade", "tumor_size"} and g.get("status") != "present":
                continue
            known += 1
            mentioned += int(mentions_fact(text, name, g, tol))
        wrong, false_nd, _ = summary_contradictions(text, c["gold"], tol)
        nums = numbers_in_text(text)
        unsup = sum(1 for n in nums if not _number_supported(n, c["text"]))
        tot.update({"known": known, "mentioned": mentioned, "wrong": wrong, "false_nd": false_nd, "nums": len(nums), "unsup": unsup,
                    "any_error": int(wrong + false_nd + unsup > 0)})
        boot_cov.append((pid, mentioned, known))
        boot_prec.append((pid, mentioned, mentioned + wrong))
    cov = ratio(tot["mentioned"], tot["known"])
    prec = ratio(tot["mentioned"], tot["mentioned"] + tot["wrong"])
    return {
        "n_reports": len(cases),
        "fact_coverage": cov,
        "fact_precision": prec,
        "fact_f1": f1(prec, cov),
        "contradiction_rate_per_known_fact": ratio(tot["wrong"], tot["known"]),
        "false_not_documented_rate": ratio(tot["false_nd"], tot["known"]),
        "unsupported_number_rate": ratio(tot["unsup"], tot["nums"]),
        "reports_with_any_error": ratio(tot["any_error"], len(cases)),
        "fact_coverage_ci95": bootstrap_ci(boot_cov),
        "fact_precision_ci95": bootstrap_ci(boot_prec),
    }


def risk_coverage(items: list[tuple[float, int]], points: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)) -> list[dict]:
    """Selective prediction: accuracy when answering only the most-agreed fraction of items."""
    if not items:
        return []
    items = sorted(items, key=lambda x: -x[0])
    out = []
    for frac in points:
        k = max(1, int(round(frac * len(items))))
        out.append({"coverage": frac, "accuracy": round(sum(i[1] for i in items[:k]) / k, 4), "min_agreement": round(items[k - 1][0], 3)})
    return out


# ----------------------------------------------------------------------------- orchestration
def _load_preds(path: str | Path | None) -> list[dict]:
    p = resolve_path(path) if path else None
    return list(iter_jsonl(p)) if p and p.exists() else []


def system_map_v2_final(cfg: dict) -> dict[str, dict[str, str]]:
    """Existing v1/v2 predictions on the frozen final half (v2_routed excluded: router bug ran base)."""
    root = "results/v2/final_eval"
    systems = {}
    for name in ("gemma_base", "e1_gemma3_ceoa", "v2_multitask_seed42", "v2_multitask_seed137", "v2_multitask_seed2026"):
        systems[name] = {t: f"{root}/final_{s}_{name}.jsonl" for t, s in (("extraction", "ext"), ("qa", "qa"), ("summarization", "sum"), ("uncertainty", "unc"))}
    return systems


def score_systems(cfg: dict, split: str, systems: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Score every system/task that has a predictions file and return the scorecard dict."""
    tol = float(cfg.get("size_tolerance_cm", 0.15))
    cases = load_split_cases(cfg, split)
    by_id = {str(c["report_id"]): c for c in cases}
    card: dict[str, Any] = {}
    for name, paths in tqdm(systems.items(), desc="Scoring systems", unit="system"):
        res: dict[str, Any] = {}
        ext = _load_preds(paths.get("extraction"))
        if ext:
            res["extraction"] = score_extraction(cases, {str(r["report_id"]): r for r in ext}, tol)
            items = []
            for r in ext:
                ag = r.get("agreement") or {}
                c = by_id.get(str(r["report_id"]))
                if not ag or c is None:
                    continue
                cands, _ = parse_extraction_any(r.get("output") or "")
                for f in EXT_FIELDS:
                    g = c["gold"][f]
                    if cands and cands[f]["status"] != "unknown" and f in ag:
                        items.append((float(ag[f]), int(value_match_v3(f, g, cands[f], tol) and g.get("status") in {"present", "absent"})))
            if items:
                res["extraction"]["risk_coverage_claims"] = risk_coverage(items)
        qa = _load_preds(paths.get("qa"))
        if qa:
            res["qa"] = score_qa(by_id, qa, tol)
        sm = _load_preds(paths.get("summarization"))
        if sm:
            res["summarization"] = score_summaries(cases, {str(r["report_id"]): r for r in sm}, tol)
        un = _load_preds(paths.get("uncertainty"))
        if un:
            res["uncertainty"] = score_uncertainty(un)
        if res:
            card[name] = res
    return card


HEADLINES: list[tuple[str, str, str, Callable[[dict], Any]]] = [
    ("Extraction F1 (verified)", "extraction", "Harmonic mean of claim precision and recall after the deterministic verifier.", lambda r: r["verified"]["f1"]),
    ("Extraction recall (verified)", "extraction", "Gold-known fields extracted correctly with a verified quote.", lambda r: r["verified"]["recall_when_known"]),
    ("Extraction hallucination", "extraction", "Raw claims made on fields the expert marked unknown (lower is better).", lambda r: r["raw"]["hallucination_rate_on_unknown"]),
    ("Parse valid", "extraction", "Share of outputs that parse (JSON or compact).", lambda r: r["parse_valid_rate"]),
    ("QA balanced acc", "qa", "Mean of correct-when-known and abstain-when-unknown.", lambda r: r["balanced_accuracy"]),
    ("QA false abstain", "qa", "Known findings answered not_mentioned (lower is better).", lambda r: r["false_abstain_rate_on_known"]),
    ("Summary fact F1", "summarization", "F1 of fact coverage and fact precision (contradictions lower precision).", lambda r: r["fact_f1"]),
    ("Summary false 'not documented'", "summarization", "Known facts the summary lists as not documented (lower is better).", lambda r: r["false_not_documented_rate"]),
    ("Summary unsupported numbers", "summarization", "Numbers in the summary that are not in the report (lower is better).", lambda r: r["unsupported_number_rate"]),
    ("Uncertainty macro-F1", "uncertainty", "Macro-F1 over explicit/absent/not_mentioned (always-abstain cannot win).", lambda r: r["macro_f1"]),
    ("Uncertainty over-abstain", "uncertainty", "Documented findings called not_mentioned (lower is better).", lambda r: r["over_abstention_rate_on_known"]),
]


def _fmt(v: Any) -> str:
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write_scorecard_md(card: dict, path: Path, split: str, notes: list[str]) -> None:
    """Markdown table with one row per system + a glossary explaining every column."""
    cols = [h for h in HEADLINES]
    lines = [f"# v3 scorecard ({split} split, TCGA-242 expert gold)", ""]
    lines += [f"> {n}" for n in notes] + [""]
    lines.append("| system | " + " | ".join(h[0] for h in cols) + " |")
    lines.append("|---|" + "|".join("---:" for _ in cols) + "|")
    for name, res in card.items():
        vals = []
        for _label, task, _desc, getter in cols:
            try:
                vals.append(_fmt(getter(res[task])))
            except (KeyError, TypeError):
                vals.append("-")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    lines += ["", "## What each column means", ""]
    lines += [f"- **{h[0]}**: {h[2]}" for h in cols]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_examples_md(cfg: dict, split: str, systems: dict[str, dict[str, str]], path: Path, n_per_task: int = 2) -> None:
    """Show real inputs, expert gold, and each system's raw output side by side."""
    cases = {str(c["report_id"]): c for c in load_split_cases(cfg, split)}
    lines = [f"# Input / output examples ({split} split)", ""]
    for task in ("extraction", "qa", "summarization", "uncertainty"):
        by_sys = {n: {str(r["report_id"]): r for r in _load_preds(p.get(task))} for n, p in systems.items()}
        by_sys = {n: v for n, v in by_sys.items() if v}
        if not by_sys:
            continue
        common = sorted(set.intersection(*[set(v) for v in by_sys.values()]))[:n_per_task]
        lines += [f"## {task}", ""]
        for rid in common:
            src = rid.split("::")[0]
            case = cases.get(src)
            first = next(iter(by_sys.values()))[rid]
            prompt = first.get("prompt") or ""
            ctx = prompt.split("Report:\n", 1)[-1]
            lines += [f"### {rid}", "", "**Input context (first 600 chars):**", "", "```", ctx[:600], "```", ""]
            if case:
                field = rid.split("::")[1] if "::" in rid else None
                gold = case["gold"][field] if field else {f: case["gold"][f] for f in EXT_FIELDS}
                lines += ["**Expert gold:**", "", "```json", json.dumps(gold, ensure_ascii=False)[:900], "```", ""]
            for n, recs in by_sys.items():
                lines += [f"**{n} output:**", "", "```", (recs[rid].get("output") or "")[:700], "```", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="v3 scorecard evaluator.")
    parser.add_argument("--config", default="configs/v3/eval_v3.yaml")
    parser.add_argument("--split", default="final", choices=["dev", "final"])
    parser.add_argument("--build-prompts", action="store_true")
    parser.add_argument("--rules-preds", action="store_true", help="Write deterministic rules_v2 extraction predictions.")
    parser.add_argument("--preset", default=None, choices=["v2_final", "v3", "all"])
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.build_prompts:
        print(json.dumps(build_prompts_v3(cfg, args.split), indent=2))
    if args.rules_preds:
        print(json.dumps({"rules_v2_rows": write_rules_predictions(cfg, args.split)}))
    if not args.preset:
        return
    systems: dict[str, dict[str, str]] = {}
    notes = ["Labels: TCGA-242 expert human JSON. Report text was seen earlier in the project, so this is not pristine."]
    if args.preset in {"v2_final", "all"}:
        systems.update(system_map_v2_final(cfg))
        notes.append("v2_routed_* omitted: the Stage 5 router read key 'adapters' but the config stores 'routes', so 'routed' runs were the base model (identical md5).")
    if args.preset in {"v3", "all"}:
        for name, paths in (cfg.get("systems") or {}).items():
            systems[name] = {t: p.format(split=args.split) for t, p in paths.items()}
    out_dir = resolve_path(args.out_dir or cfg["out_dir"]) / f"{args.preset}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    card = score_systems(cfg, args.split, systems)
    write_json(out_dir / "scorecard.json", {"project_version": PROJECT_VERSION, "split": args.split, "notes": notes, "systems": card})
    write_scorecard_md(card, out_dir / "scorecard.md", args.split, notes)
    write_examples_md(cfg, args.split, systems, out_dir / "examples.md")
    print((out_dir / "scorecard.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
