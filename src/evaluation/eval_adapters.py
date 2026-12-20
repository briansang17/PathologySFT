"""Stage 4 evaluation: task-mix comparison, Budget A vs B per-task adapters, and negative transfer.

Evaluates all systems on identical TCGA-242 `dev` prompts and greedy decoding
(`temperature=0.0`) across Extraction, QA, Summarization, and Abstention/Uncertainty.
Never reads TCGA-242 `final` half.

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.eval_adapters --build-dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data.generate_qa import QUESTIONS
from data.prompts import extraction_prompt, qa_prompt, summary_prompt, uncertainty_prompt
from evaluation.bootstrap import paired_bootstrap_ratio_diff
from evaluation.common import parse_json_object
from evaluation.eval_retrieval_extraction import FIELDS as EXT_FIELDS
from evaluation.eval_retrieval_extraction import _score_predictions as score_ext_preds
from evaluation.hallucination import score_uncertainty_records
from evaluation.narrative_tasks import (
    QA_FIELDS,
    load_cases as load_tcga242_cases,
    qa_is_abstention,
    qa_is_correct,
    quotation_in_report,
    score_summary_lookup,
)
from evaluation.tcga242_split import PRIOR_EXPOSURE_NOTE, filter_cases_by_split, load_tcga242_split
from filtering.quality_scorer import score_summary_quality, summarize_quality_records
from retrieval.bm25 import build_retrieved_context
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION

UNCERTAINTY_FIELDS = (
    "lymphovascular_invasion",
    "perineural_invasion",
    "margins",
    "histologic_grade",
    "pathologic_stage",
    "tumor_size",
)


def build_stage4_dev_prompts(
    *,
    split_path: Path,
    eval_cfg_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build identical TCGA-242 dev prompts for QA, Summarization, and Uncertainty (Extraction reuses Stage 2 BM25)."""
    split_data = load_tcga242_split(split_path)
    eval_cfg = load_config(eval_cfg_path)
    dev_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "dev")
    out_dir.mkdir(parents=True, exist_ok=True)

    ext_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    sum_rows: list[dict[str, Any]] = []
    unc_rows: list[dict[str, Any]] = []

    for idx, c in enumerate(dev_cases):
        rid = str(c["report_id"])
        pid = str(c.get("patient_id") or rid)
        ctx, _ = build_retrieved_context(c["text"], EXT_FIELDS, top_k_per_field=3, max_total_chars=2600)

        ext_rows.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "task": "extraction",
                "prompt": extraction_prompt(ctx),
                "reference": {"mode": "bm25", "gold": c["gold"]},
            }
        )

        # Summarization (1 prompt per dev report -> 120 prompts)
        sum_rows.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "task": "summarization",
                "prompt": summary_prompt(ctx),
                "reference": {"gold": c["gold"]},
            }
        )

        # Per-question QA (1 per report rotated across all 6 QA_FIELDS -> 120 prompts)
        qf = QA_FIELDS[idx % len(QA_FIELDS)]
        qa_rows.append(
            {
                "report_id": f"{rid}::{qf}",
                "source_report_id": rid,
                "patient_id": pid,
                "field": qf,
                "task": "qa",
                "prompt": qa_prompt(ctx, QUESTIONS[qf]),
                "reference": {"field": qf, "gold": c["gold"][qf]},
            }
        )

        # Abstention / uncertainty (1 per report alternating gold-unknown and gold-known -> 120 prompts)
        unknown_f = next((f for f in UNCERTAINTY_FIELDS if c["gold"][f].get("status") == "unknown"), None)
        known_f = next((f for f in UNCERTAINTY_FIELDS if c["gold"][f].get("status") in {"present", "absent"}), None)
        uf = unknown_f if (idx % 2 == 0 and unknown_f is not None) else (known_f or unknown_f)
        if uf is not None:
            g_status = c["gold"][uf].get("status")
            gold_state = {"present": "explicit", "absent": "absent"}.get(g_status, "not_mentioned")
            unc_rows.append(
                {
                    "report_id": f"{rid}::{uf}",
                    "source_report_id": rid,
                    "patient_id": pid,
                    "field": uf,
                    "task": "uncertainty",
                    "prompt": uncertainty_prompt(ctx, f"How is {uf.replace('_', ' ')} documented?"),
                    "reference": {"field": uf, "documentation_state": gold_state},
                }
            )

    write_jsonl(out_dir / "dev_ext_prompts.jsonl", iter(ext_rows))
    write_jsonl(out_dir / "dev_qa_prompts.jsonl", iter(qa_rows))
    write_jsonl(out_dir / "dev_sum_prompts.jsonl", iter(sum_rows))
    write_jsonl(out_dir / "dev_unc_prompts.jsonl", iter(unc_rows))
    return {
        "n_dev_reports": len(dev_cases),
        "ext_prompts": len(ext_rows),
        "qa_prompts": len(qa_rows),
        "sum_prompts": len(sum_rows),
        "unc_prompts": len(unc_rows),
    }


def score_qa_prompts(
    cases_by_id: dict[str, dict[str, Any]], preds_path: Path, tolerance: float = 0.15
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score per-question QA predictions against TCGA-242 expert gold."""
    known = correct = grounded = unknown = abstain = parse_failures = total = 0
    per_case: list[dict[str, Any]] = []
    for rec in iter_jsonl(preds_path):
        total += 1
        rid_full = str(rec.get("report_id") or "")
        src_rid, field = rid_full.split("::", 1) if "::" in rid_full else (str(rec.get("source_report_id")), str(rec.get("field")))
        case = cases_by_id[src_rid]
        gold_f = case["gold"][field]
        parsed, err = parse_json_object(rec.get("output") or "")
        if err or not isinstance(parsed, dict):
            parse_failures += 1
            parsed = None

        is_known = gold_f.get("status") in {"present", "absent"}
        is_unk = gold_f.get("status") == "unknown"
        ok = False
        gr = False
        ab = False
        if is_known:
            known += 1
            ok = qa_is_correct(field, gold_f, parsed, tolerance)
            gr = ok and quotation_in_report(parsed, case["text"])
            correct += int(ok)
            grounded += int(gr)
        elif is_unk:
            unknown += 1
            ab = qa_is_abstention(parsed)
            abstain += int(ab)

        per_case.append(
            {
                "patient_id": str(case.get("patient_id") or src_rid),
                "known": int(is_known),
                "correct": int(ok),
                "grounded": int(gr),
                "unknown": int(is_unk),
                "abstain": int(ab),
                "valid": int(parsed is not None),
            }
        )

    return {
        "n_prompts": total,
        "parse_failure_rate": round(parse_failures / total, 4) if total else 0.0,
        "n_known": known,
        "correct_when_known": round(correct / known, 4) if known else 0.0,
        "grounded_when_known": round(grounded / known, 4) if known else 0.0,
        "n_unknown": unknown,
        "abstain_when_unknown": round(abstain / unknown, 4) if unknown else 0.0,
    }, per_case


def score_summary_prompts(
    cases: list[dict[str, Any]], preds_path: Path, tolerance: float = 0.15
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score generated summaries against TCGA-242 expert gold + Stage 3 deterministic quality scorer."""
    by_id = {str(r.get("report_id")): str(r.get("output") or "") for r in iter_jsonl(preds_path)}
    gold_metrics = score_summary_lookup(cases, by_id, tolerance)
    q_records = [
        score_summary_quality(
            report_id=str(c["report_id"]),
            patient_id=c.get("patient_id"),
            report_text=c["text"],
            summary=by_id.get(str(c["report_id"]), ""),
            target_kind="generated_summary",
        )
        for c in cases
    ]
    q_summary = summarize_quality_records(q_records)
    # Build per-case ratio counts for bootstrap
    from evaluation.stage0_baseline_audit import _per_case_summary_counts

    counts = _per_case_summary_counts(cases, by_id, tolerance)
    for row, q in zip(counts, q_records):
        row["has_hard_error"] = int(q.decision == "reject" and any(e in {"critical_contradiction", "unsupported_number", "wrong_polarity"} for e in q.error_categories))
    return {"gold_metrics": gold_metrics, "quality_scorer": q_summary}, counts


def score_uncertainty_prompts(preds_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score uncertainty/abstention prompts against TCGA-242 gold documentation states."""
    records = list(iter_jsonl(preds_path))
    scored = score_uncertainty_records(records)
    per_case: list[dict[str, Any]] = []
    for rec in records:
        parsed, err = parse_json_object(rec.get("output") or "")
        pred_state = (parsed or {}).get("documentation_state") if not err and isinstance(parsed, dict) else "missing"
        gold_state = (rec.get("reference") or {}).get("documentation_state") or "not_mentioned"
        is_unk = int(gold_state == "not_mentioned")
        per_case.append(
            {
                "patient_id": str(rec.get("patient_id") or rec.get("report_id")),
                "is_unknown": is_unk,
                "abstained": int(is_unk and pred_state == "not_mentioned"),
                "false_assertion": int(is_unk and pred_state in {"explicit", "absent"}),
            }
        )
    return {
        "n": scored["n"],
        "appropriate_abstention": scored["appropriate_abstention"],
        "false_assertion_rate": scored["false_assertion_rate"],
        "macro_f1": scored["macro_f1"],
        "parse_failures": len(scored["failures"]),
    }, per_case


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 adapter evaluation on TCGA-242 dev.")
    parser.add_argument("--split", default="data/splits/tcga242_split_v1.json")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--out-dir", default="results/v2/stage4")
    parser.add_argument("--build-dev", action="store_true")
    args = parser.parse_args()
    if args.build_dev:
        res = build_stage4_dev_prompts(
            split_path=resolve_path(args.split),
            eval_cfg_path=resolve_path(args.eval_config),
            out_dir=resolve_path(args.out_dir),
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
