"""Automated structured error analysis for PathologySFT extraction outputs.

Classifies every discrepancy against expert gold into actionable error types:
  - parse_failure
  - hallucinated_information (claiming a value when gold is unknown)
  - missing_value_error (false abstention on a documented gold finding)
  - negation_error (present vs absent inversion)
  - incorrect_numerical_extraction (wrong size or node count)
  - multi_specimen_or_nodal_summation (lymph node count mismatch in multi-station reports)
  - histological_confusion (wrong histology label)
  - evidence_attribution_error (correct value, but ungrounded/paraphrased quote)
  - incorrect_categorical_value (other categorical value mismatch)

Usage:
    PYTHONPATH=src .venv/bin/python -m evaluation.error_analysis --split final --system v3_seed42_vote5
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evaluation.comprehensive_eval import (
    NUMERIC_FIELDS,
    _norm_status,
    _parse_prediction,
    _values_match,
)
from evaluation.eval_retrieval_extraction import FIELDS as EXT_FIELDS
from evaluation.eval_v3 import quote_grounded
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

CORRECTIVE_ACTIONS: dict[str, str] = {
    "parse_failure": "Use compact line target format with END stop marker and full 1-epoch SFT budget.",
    "hallucinated_information": "Apply deterministic substring verifier + verifier-weighted voting; increase negative/unknown supervision for this field.",
    "missing_value_error": "Check CueTrim sentence retention for field cues and reduce over-abstention via balanced state sampling or rules-v2 hybrid routing.",
    "negation_error": "Add explicit negation/polarity contrast examples (e.g., 'negative for LVI', '0/12 nodes') and check negation cue preservation in CueTrim.",
    "incorrect_numerical_extraction": "Normalize cm/mm units, distinguish tumor size from margin/specimen dimensions, or route numeric field to deterministic rules_v2.",
    "multi_specimen_or_nodal_summation": "Add multi-station lymph-node summation logic in rules_v2 and train with multi-part specimen examples.",
    "histological_confusion": "Standardize WHO histology terminology and expand rare subtype examples in training data.",
    "evidence_attribution_error": "Enforce exact-span copy supervision in SFT targets so the model copies verbatim substrings instead of paraphrasing.",
    "incorrect_categorical_value": "Audit rule-derived silver targets for this field (e.g., Nottingham grade mapping) and add targeted examples.",
}

_MULTI_STATION_RE = re.compile(r"\b(?:sentinel|axillary|station|part\s+[b-f]|specimen\s+[2-9]|level\s+[iv]+)\b", re.I)


def classify_error(
    field: str,
    g_status: str,
    g_val: Any,
    p_status: str,
    p_val: Any,
    p_ev: Any,
    report_text: str,
    parse_ok: bool,
) -> tuple[str | None, str]:
    """Return (error_type, explanation) or (None, '') if prediction is fully correct and grounded."""
    if not parse_ok:
        return "parse_failure", "Model output could not be parsed into structured fields."

    if g_status == "unknown":
        if p_status == "unknown":
            return None, ""
        return (
            "hallucinated_information",
            f"Predicted {p_status}={p_val!r} on a field marked unknown (not reported) by expert gold.",
        )

    # Gold is present or absent
    if p_status == "unknown":
        return (
            "missing_value_error",
            f"False abstention: predicted unknown when expert gold is {g_status}={g_val!r}.",
        )

    if g_status != p_status:
        return (
            "negation_error",
            f"Polarity inversion: predicted {p_status}={p_val!r} when expert gold is {g_status}={g_val!r}.",
        )

    # Same non-unknown status; check value match
    val_ok = g_status == "absent" or _values_match(field, g_val, p_val)
    if not val_ok:
        if field in ("lymph_nodes_positive", "lymph_nodes_examined") and len(_MULTI_STATION_RE.findall(report_text)) >= 2:
            return (
                "multi_specimen_or_nodal_summation",
                f"Predicted {p_val!r} vs gold {g_val!r} in a multi-station/multi-specimen report.",
            )
        if field in NUMERIC_FIELDS:
            return (
                "incorrect_numerical_extraction",
                f"Numeric value mismatch: predicted {p_val!r} vs gold {g_val!r}.",
            )
        if field == "histology":
            return (
                "histological_confusion",
                f"Histology mismatch: predicted {p_val!r} vs gold {g_val!r}.",
            )
        return (
            "incorrect_categorical_value",
            f"Categorical mismatch: predicted {p_val!r} vs gold {g_val!r}.",
        )

    # Status and value are correct — check verbatim evidence grounding
    if not quote_grounded(p_ev, report_text):
        return (
            "evidence_attribution_error",
            f"Value ({p_status}={p_val!r}) matches gold, but cited quote {p_ev!r} is not a verbatim substring of the report.",
        )

    return None, ""


def run_error_analysis(
    config_path: str | Path = "configs/evaluation/v3_eval.yaml",
    split: str = "final",
    system: str = "v3_seed42_vote5",
    max_examples_per_type: int = 5,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    eval_cfg = load_config("configs/eval.yaml")
    all_cases = load_tcga242_cases(eval_cfg)
    split_obj = load_tcga242_split(resolve_path(cfg["tcga242_split"]))
    cases = filter_cases_by_split(all_cases, split_obj, split)

    rel_path = cfg.get("systems", {}).get(split, {}).get(system)
    if not rel_path:
        raise ValueError(f"System '{system}' not configured for split '{split}'.")
    preds_path = resolve_path(rel_path)
    pred_map = {row["report_id"]: row for row in iter_jsonl(preds_path)}

    by_error_type: Counter[str] = Counter()
    by_category: dict[str, Counter[str]] = defaultdict(Counter)
    records: list[dict[str, Any]] = []

    for case in cases:
        rid = case["report_id"]
        report_text = case["text"]
        gold_map = case["gold"]
        pred_row = pred_map.get(rid)
        if pred_row is None:
            continue
        parsed, parse_ok = _parse_prediction(pred_row.get("output", ""))
        for field in EXT_FIELDS:
            g = gold_map.get(field) or {"status": "unknown", "value": None}
            g_status = _norm_status(g.get("status"))
            g_val = g.get("value")
            p = (parsed or {}).get(field) or {"status": "unknown", "value": None, "evidence": None}
            p_status = _norm_status(p.get("status"))
            p_val = p.get("value")
            p_ev = p.get("evidence")

            err_type, explanation = classify_error(
                field, g_status, g_val, p_status, p_val, p_ev, report_text, parse_ok
            )
            if err_type is None:
                continue
            by_error_type[err_type] += 1
            by_category[field][err_type] += 1
            records.append(
                {
                    "report_id": rid,
                    "patient_id": case["patient_id"],
                    "category": field,
                    "error_type": err_type,
                    "ground_truth": {"status": g_status, "value": g_val},
                    "prediction": {"status": p_status, "value": p_val, "evidence": p_ev},
                    "explanation": explanation,
                    "corrective_action": CORRECTIVE_ACTIONS.get(err_type, ""),
                    "report_excerpt": report_text[:350].replace("\n", " "),
                }
            )

    summary = {
        "split": split,
        "system": system,
        "total_errors": len(records),
        "by_error_type": dict(by_error_type.most_common()),
        "by_category": {k: dict(v.most_common()) for k, v in sorted(by_category.items())},
        "sample_errors": records[: max_examples_per_type * max(len(by_error_type), 1)],
    }

    out_dir = resolve_path(cfg["output_dirs"]["error_analysis"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"error_analysis_{split}_{system}.json", summary)
    _write_md(summary, records, out_dir / f"error_analysis_{split}_{system}.md", max_examples_per_type)
    return summary


def _write_md(summary: dict[str, Any], records: list[dict[str, Any]], path: Path, max_ex: int) -> None:
    lines = [
        f"# Automated Error Analysis: `{summary['system']}` (`TCGA-242 {summary['split']}`)",
        "",
        f"- **Total field-level errors:** `{summary['total_errors']}`",
        "",
        "## 1. Error Distribution by Type",
        "",
        "| Error Type | Count | Share | Recommended Corrective Action |",
        "| --- | ---: | ---: | --- |",
    ]
    total = max(summary["total_errors"], 1)
    for etype, cnt in summary["by_error_type"].items():
        lines.append(
            f"| `{etype}` | {cnt} | {cnt / total:.1%} | {CORRECTIVE_ACTIONS.get(etype, '')} |"
        )

    lines += [
        "",
        "## 2. Error Distribution by Pathology Category",
        "",
        "| Category | Total Errors | Top Error Types |",
        "| --- | ---: | --- |",
    ]
    for cat, counts in sorted(summary["by_category"].items(), key=lambda kv: -sum(kv[1].values())):
        tot_c = sum(counts.values())
        top_str = ", ".join(f"`{k}` ({v})" for k, v in list(counts.items())[:3])
        lines.append(f"| `{cat}` | {tot_c} | {top_str} |")

    lines += ["", "## 3. Representative Error Examples", ""]
    seen_per_type: Counter[str] = Counter()
    for rec in records:
        et = rec["error_type"]
        if seen_per_type[et] >= max_ex:
            continue
        seen_per_type[et] += 1
        lines += [
            f"### `{rec['report_id']}` · `{rec['category']}` · `{et}`",
            f"- **Gold:** `{rec['ground_truth']}`",
            f"- **Prediction:** `{rec['prediction']}`",
            f"- **Explanation:** {rec['explanation']}",
            f"- **Corrective Action:** {rec['corrective_action']}",
            f"- **Report Excerpt:** `{rec['report_excerpt']}...`",
            "",
        ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated error analysis on extraction predictions.")
    parser.add_argument("--config", default="configs/evaluation/v3_eval.yaml")
    parser.add_argument("--split", choices=["dev", "final"], default="final")
    parser.add_argument("--system", default="v3_seed42_vote5")
    args = parser.parse_args()
    res = run_error_analysis(args.config, split=args.split, system=args.system)
    print(json.dumps({"split": res["split"], "system": res["system"], "total_errors": res["total_errors"], "by_error_type": res["by_error_type"]}, indent=2))


if __name__ == "__main__":
    main()
