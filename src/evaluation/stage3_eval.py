"""Stage 3 evaluation: score generated dev summaries across filter ablations.

Applies the exact same unified quality scorer (`target_kind="generated_summary"`)
plus TCGA-242 expert gold fact coverage and paired bootstrap 95% CIs, and writes
`results/v2/stage3/audit_generated_summaries.csv` and `filtering_ablation.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.bootstrap import paired_bootstrap_ratio_diff
from evaluation.eval_adapters import score_summary_prompts
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import PRIOR_EXPOSURE_NOTE, filter_cases_by_split, load_tcga242_split
from filtering.quality_scorer import score_summary_quality, summarize_quality_records, write_audit_csv
from interfaces.contracts import QualityScoreRecord
from interfaces.manifest import create_run_manifest, write_run_manifest
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION


def score_stage3_ablation(
    *,
    split_path: Path,
    eval_cfg_path: Path,
    filter_cfg_path: Path,
    preds_map: dict[str, Path],
    out_dir: Path,
) -> dict[str, Any]:
    split_data = load_tcga242_split(split_path)
    eval_cfg = load_config(eval_cfg_path)
    filter_cfg = load_config(filter_cfg_path)
    dev_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "dev")
    tolerance = float(eval_cfg.get("size_tolerance_cm", 0.15))
    penalties = filter_cfg.get("penalties") or {}
    min_score = float(filter_cfg.get("min_score", -6.0))

    systems_out: dict[str, Any] = {}
    counts_by_sys: dict[str, list[dict[str, Any]]] = {}
    all_audit_records: list[QualityScoreRecord] = []

    ceoa_by_sys_id: dict[tuple[str, str], dict[str, Any]] = {}
    ceoa_dev_path = out_dir / "ceoa_dev_summaries.jsonl"
    if ceoa_dev_path.exists():
        for rec in iter_jsonl(ceoa_dev_path):
            ceoa_by_sys_id[(str(rec.get("system")), str(rec.get("report_id")))] = rec

    for name, pred_path in preds_map.items():
        if not pred_path.exists():
            continue
        scored, counts = score_summary_prompts(dev_cases, pred_path, tolerance)
        by_id = {str(r.get("report_id")): str(r.get("output") or "") for r in iter_jsonl(pred_path)}
        q_recs = [
            score_summary_quality(
                report_id=f"{name}::{c['report_id']}",
                patient_id=c.get("patient_id"),
                report_text=c["text"],
                summary=by_id.get(str(c["report_id"]), ""),
                target_kind="generated_summary",
                ceoa_audit=ceoa_by_sys_id.get((name, str(c["report_id"]))),
                penalties_config=penalties,
                min_score=min_score,
            )
            for c in dev_cases
        ]
        all_audit_records.extend(q_recs)
        systems_out[name] = {
            **scored,
            "quality_audit": summarize_quality_records(q_recs),
        }
        counts_by_sys[name] = counts

    comparisons = []
    for sys_a, sys_b in (
        ("gemma_base", "filter_none"),
        ("gemma_base", "filter_weighted"),
        ("e1_gemma3_ceoa", "filter_weighted"),
        ("filter_none", "filter_current_ceoa"),
        ("filter_none", "filter_weighted"),
        ("filter_current_ceoa", "filter_weighted"),
    ):
        if sys_a not in counts_by_sys or sys_b not in counts_by_sys:
            continue
        ca, cb = counts_by_sys[sys_a], counts_by_sys[sys_b]
        comparisons.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["facts_mentioned"], a["facts_known"], b["facts_mentioned"], b["facts_known"]) for a, b in zip(ca, cb)],
                metric_name="fact_coverage",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
        comparisons.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["numbers_unsupported"], a["numbers_total"], b["numbers_unsupported"], b["numbers_total"]) for a, b in zip(ca, cb)],
                metric_name="unsupported_number_rate",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
        comparisons.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["has_hard_error"], 1.0, b["has_hard_error"], 1.0) for a, b in zip(ca, cb)],
                metric_name="hard_reject_error_rate",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_audit_csv(all_audit_records, out_dir / "audit_generated_summaries.csv")

    build_summary_path = out_dir / "filter_build_summary.json"
    build_summary = json.loads(build_summary_path.read_text(encoding="utf-8")) if build_summary_path.exists() else {}

    report = {
        "project_version": PROJECT_VERSION,
        "stage": "stage3_filtering_ablation",
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "label_kind": "expert_human",
        "split": "tcga242_dev",
        "n_reports": len(dev_cases),
        "filter_build_summary": build_summary,
        "systems": systems_out,
        "paired_bootstrap_95ci": comparisons,
    }
    write_json(out_dir / "filtering_ablation.json", report)
    manifest = create_run_manifest(
        run_id="stage3_filtering_ablation",
        stage="stage3",
        data_version="v2_stage3_filters",
        split="tcga242_dev",
        output_dir=out_dir,
        config_path=filter_cfg_path,
        seed=42,
        reproduction_command="PYTHONPATH=src .venv/bin/python -m evaluation.stage3_eval",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage 3 filtering ablation dev summaries.")
    parser.add_argument("--out-dir", default="results/v2/stage3")
    args = parser.parse_args()
    out_dir = resolve_path(args.out_dir)
    preds = {
        "gemma_base": out_dir / "dev_sum_gemma_base.jsonl",
        "e1_gemma3_ceoa": out_dir / "dev_sum_e1_gemma3_ceoa.jsonl",
        "filter_none": out_dir / "dev_sum_filter_none.jsonl",
        "filter_current_ceoa": out_dir / "dev_sum_filter_current_ceoa.jsonl",
        "filter_weighted": out_dir / "dev_sum_filter_weighted.jsonl",
    }
    rep = score_stage3_ablation(
        split_path=resolve_path("data/splits/tcga242_split_v1.json"),
        eval_cfg_path=resolve_path("configs/eval.yaml"),
        filter_cfg_path=resolve_path("configs/v2/quality_filter.yaml"),
        preds_map=preds,
        out_dir=out_dir,
    )
    print(json.dumps({k: {"cov": v["gold_metrics"]["fact_coverage"], "unsup": v["gold_metrics"]["unsupported_number_rate"], "audit": v["quality_audit"]} for k, v in rep["systems"].items()}, indent=2))


if __name__ == "__main__":
    main()
