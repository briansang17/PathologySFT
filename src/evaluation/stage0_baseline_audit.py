"""Stage 0 baseline reproduction and discrepancy audit.

Reads existing datasets, splits, and saved prediction files without modifying any
existing artifact, and writes `results/v2/stage0/baseline_audit.json` plus
`results/v2/stage0/run_manifest.json`.

For the frozen TCGA-242 `final` half, only aggregate metrics are recorded.

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.stage0_baseline_audit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data.extract import extract_report
from evaluation.benchmark import _status_match, _value_match
from evaluation.bootstrap import paired_bootstrap_ratio_diff
from evaluation.ceoa_audit import load_summary_outputs
from evaluation.hancock_external import (
    apply_grade,
    hancock_grade_candidates,
    load_cases as load_hancock_cases,
    note_states_grade,
    rule_grade,
    score_grades,
)
from evaluation.llm_repair import parse_size_choice
from evaluation.narrative_tasks import (
    SUMMARY_FIELDS,
    _number_supported,
    load_cases as load_tcga242_cases,
    mentions_fact,
    rule_summary,
    score_summary_lookup,
)
from evaluation.tcga242_split import PRIOR_EXPOSURE_NOTE, filter_cases_by_split, load_tcga242_split
from interfaces.manifest import create_run_manifest, write_run_manifest
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.metrics import numbers_in_text
from utils.version import PROJECT_VERSION

LOGGER = get_logger("evaluation.stage0_baseline_audit")

EXTRACTOR_FIELDS = (
    "laterality",
    "histology",
    "tumor_size",
    "lymphovascular_invasion",
    "perineural_invasion",
    "margins",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
    "histologic_grade",
    "pathologic_stage",
)


def _score_extractor_cases(cases: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
    """Compute overall and conditional per-field extractor metrics (aggregate only)."""
    stats = {
        name: {
            "n": 0,
            "status_correct": 0,
            "value_correct": 0,
            "gold_known": 0,
            "status_when_known": 0,
            "value_when_known": 0,
            "gold_unknown": 0,
            "abstain_when_unknown": 0,
        }
        for name in EXTRACTOR_FIELDS
    }
    patient_ids: set[str] = set()
    for case in cases:
        if case.get("patient_id"):
            patient_ids.add(str(case["patient_id"]))
        extraction, _rules = extract_report(case["text"])
        pred = extraction.model_dump(mode="json")
        for name in EXTRACTOR_FIELDS:
            gold_field = case["gold"][name]
            pred_field = pred[name]
            bucket = stats[name]
            bucket["n"] += 1
            s_ok = _status_match(gold_field, pred_field)
            v_ok = _value_match(name, gold_field, pred_field, tolerance)
            bucket["status_correct"] += int(s_ok)
            bucket["value_correct"] += int(v_ok)
            if gold_field.get("status") in {"present", "absent"}:
                bucket["gold_known"] += 1
                bucket["status_when_known"] += int(s_ok)
                bucket["value_when_known"] += int(v_ok)
            elif gold_field.get("status") == "unknown":
                bucket["gold_unknown"] += 1
                bucket["abstain_when_unknown"] += int(pred_field.get("status") == "unknown")

    per_field: dict[str, dict[str, Any]] = {}
    status_accs: list[float] = []
    value_accs: list[float] = []
    for name in EXTRACTOR_FIELDS:
        b = stats[name]
        n = b["n"]
        gk = b["gold_known"]
        gu = b["gold_unknown"]
        s_acc = round(b["status_correct"] / n, 6) if n else 0.0
        v_acc = round(b["value_correct"] / n, 6) if n else 0.0
        status_accs.append(s_acc)
        value_accs.append(v_acc)
        per_field[name] = {
            "n": n,
            "status_accuracy": s_acc,
            "value_accuracy": v_acc,
            "gold_known": gk,
            "status_when_known": round(b["status_when_known"] / gk, 3) if gk else None,
            "value_when_known": round(b["value_when_known"] / gk, 3) if gk else None,
            "gold_unknown": gu,
            "abstain_when_unknown": round(b["abstain_when_unknown"] / gu, 3) if gu else None,
            "low_n_warning": gk < 20,
        }
    return {
        "n_reports": len(cases),
        "n_patients": len(patient_ids),
        "macro_status_accuracy": round(sum(status_accs) / len(status_accs), 6),
        "macro_value_accuracy": round(sum(value_accs) / len(value_accs), 6),
        "per_field": per_field,
    }


def _per_case_summary_counts(
    cases: list[dict[str, Any]], summaries: dict[str, str], tolerance: float
) -> list[dict[str, Any]]:
    """Return per-case fact-coverage and unsupported-number numerator/denominator counts."""
    rows: list[dict[str, Any]] = []
    for case in cases:
        rid = str(case["report_id"])
        pid = str(case.get("patient_id") or rid)
        text = summaries.get(rid) or ""
        known = 0
        mentioned = 0
        for name in SUMMARY_FIELDS:
            field = case["gold"][name]
            if field.get("status") not in {"present", "absent"}:
                continue
            if (
                name in {"histology", "laterality", "pathologic_stage", "histologic_grade", "tumor_size"}
                and field.get("status") != "present"
            ):
                continue
            known += 1
            mentioned += int(mentions_fact(text, name, field, tolerance))
        nums = numbers_in_text(text)
        unsup = sum(1 for num in nums if not _number_supported(num, case["text"]))
        rows.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "facts_known": known,
                "facts_mentioned": mentioned,
                "numbers_total": len(nums),
                "numbers_unsupported": unsup,
            }
        )
    return rows


def _bootstrap_summary_pairs(
    cases: list[dict[str, Any]],
    systems: dict[str, dict[str, str]],
    pairs: list[tuple[str, str]],
    tolerance: float,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute patient-clustered paired bootstrap CIs for summary system pairs."""
    per_system = {
        name: _per_case_summary_counts(cases, lookup, tolerance)
        for name, lookup in systems.items()
    }
    comparisons: list[dict[str, Any]] = []
    for sys_a, sys_b in pairs:
        if sys_a not in per_system or sys_b not in per_system:
            continue
        rows_a = per_system[sys_a]
        rows_b = per_system[sys_b]
        cov_rows = [
            (ra["patient_id"], ra["facts_mentioned"], ra["facts_known"], rb["facts_mentioned"], rb["facts_known"])
            for ra, rb in zip(rows_a, rows_b)
        ]
        unsup_rows = [
            (ra["patient_id"], ra["numbers_unsupported"], ra["numbers_total"], rb["numbers_unsupported"], rb["numbers_total"])
            for ra, rb in zip(rows_a, rows_b)
        ]
        comparisons.append(
            paired_bootstrap_ratio_diff(
                cov_rows,
                metric_name="fact_coverage",
                system_a=sys_a,
                system_b=sys_b,
                seed=seed,
            ).model_dump(mode="json")
        )
        comparisons.append(
            paired_bootstrap_ratio_diff(
                unsup_rows,
                metric_name="unsupported_number_rate",
                system_a=sys_a,
                system_b=sys_b,
                seed=seed,
            ).model_dump(mode="json")
        )
    return comparisons


def audit_fit_sequences_truncation(train_jsonl: Path) -> dict[str, Any]:
    """Quantify truncated training rows whose completion retains numbers absent from prompt."""
    if not train_jsonl.exists():
        return {"present": False, "path": str(train_jsonl)}
    total = 0
    truncated = 0
    truncated_with_missing_nums = 0
    by_task: dict[str, dict[str, int]] = {}
    for row in iter_jsonl(train_jsonl):
        total += 1
        task = str(row.get("task") or "unknown")
        bucket = by_task.setdefault(task, {"total": 0, "truncated": 0, "truncated_missing_numbers": 0})
        bucket["total"] += 1
        if row.get("prompt_fit") != "truncated":
            continue
        truncated += 1
        bucket["truncated"] += 1
        prompt = row.get("prompt") or ""
        completion = row.get("completion") or ""
        comp_nums = numbers_in_text(completion)
        if any(not _number_supported(num, prompt) for num in comp_nums):
            truncated_with_missing_nums += 1
            bucket["truncated_missing_numbers"] += 1
    return {
        "present": True,
        "path": str(train_jsonl),
        "total_rows": total,
        "truncated_rows": truncated,
        "truncated_with_completion_numbers_absent_from_prompt": truncated_with_missing_nums,
        "rate_among_truncated": round(truncated_with_missing_nums / truncated, 4) if truncated else 0.0,
        "by_task": by_task,
    }


def _load_internal_test_cases(prompts_path: Path) -> list[dict[str, Any]]:
    cases = []
    for record in iter_jsonl(prompts_path):
        extraction = (record.get("reference") or {}).get("extraction") or {}
        gold = {}
        for name in SUMMARY_FIELDS:
            field = extraction.get(name) or {}
            gold[name] = {"status": field.get("status"), "value": field.get("value")}
        cases.append(
            {
                "report_id": record.get("report_id"),
                "patient_id": record.get("patient_id"),
                "text": record.get("text") or "",
                "gold": gold,
            }
        )
    return cases


def _reproduce_hancock(config_path: Path, pred_dir: Path) -> dict[str, Any]:
    hancock_cfg = load_config(config_path)
    cases = load_hancock_cases(hancock_cfg)
    rule_preds = {
        case["patient_id"]: apply_grade(case["text"], rule_grade(case["text"]), None)
        for case in cases
    }
    out: dict[str, Any] = {
        "label_kind": "hospital_table",
        "n_notes": len(cases),
        "rules": score_grades(cases, rule_preds),
        "systems": {},
    }
    for name, fname in (
        ("gemma_base", "hancock_grade_gemma_base.jsonl"),
        ("gemma_sft", "hancock_grade_gemma_sft.jsonl"),
        ("gemma_choice", "hancock_grade_gemma_choice.jsonl"),
    ):
        pred_path = pred_dir / fname
        if not pred_path.exists():
            out["systems"][name] = {"missing": str(pred_path)}
            continue
        outputs = {rec.get("report_id"): rec.get("output") or "" for rec in iter_jsonl(pred_path)}
        preds = {}
        for case in cases:
            rules = rule_grade(case["text"])
            output = outputs.get(case["patient_id"])
            if output is None:
                preds[case["patient_id"]] = apply_grade(case["text"], rules, None)
                continue
            candidates = hancock_grade_candidates(case["text"])
            choice = parse_size_choice(output, len(candidates))
            picked = None if choice is None else {"status": "present", "value": candidates[choice]["value"]}
            preds[case["patient_id"]] = apply_grade(case["text"], rules, picked)
        out["systems"][name] = score_grades(cases, preds)
    return out


def run_stage0_audit(
    *,
    split_path: Path,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Reproduce all existing baselines across splits and document discrepancies."""
    split_data = load_tcga242_split(split_path)
    eval_cfg = load_config("configs/eval.yaml")
    tolerance = float(eval_cfg.get("size_tolerance_cm", 0.15))

    all_tcga_cases = load_tcga242_cases(eval_cfg)
    dev_cases = filter_cases_by_split(all_tcga_cases, split_data, "dev")
    final_cases = filter_cases_by_split(all_tcga_cases, split_data, "final")

    # 1. TCGA-242 deterministic extractor reproduction
    ext_full = _score_extractor_cases(all_tcga_cases, tolerance)
    ext_dev = _score_extractor_cases(dev_cases, tolerance)
    ext_final = _score_extractor_cases(final_cases, tolerance)

    saved_ext = json.loads(resolve_path("results/metrics/tcga242_extractor.json").read_text(encoding="utf-8"))
    saved_cond = json.loads(resolve_path("results/metrics/tcga242_conditional.json").read_text(encoding="utf-8"))
    max_ext_diff = max(
        abs(ext_full["macro_status_accuracy"] - float(saved_ext["macro_status_accuracy"])),
        abs(ext_full["macro_value_accuracy"] - float(saved_ext["macro_value_accuracy"])),
    )
    max_cond_diff = 0.0
    for field, saved_vals in (saved_cond.get("fields") or {}).items():
        repro = ext_full["per_field"].get(field) or {}
        for key in ("status_when_known", "value_when_known", "abstain_when_unknown"):
            if saved_vals.get(key) is not None and repro.get(key) is not None:
                max_cond_diff = max(max_cond_diff, abs(float(saved_vals[key]) - float(repro[key])))

    # 2. TCGA-242 saved summary baselines
    tcga_summary_systems: dict[str, dict[str, str]] = {
        "rules": {case["report_id"]: rule_summary(case["text"]) for case in all_tcga_cases}
    }
    for name, fname in (
        ("gemma_base", "tcga242_narrative_summary_gemma_base.jsonl"),
        ("gemma_sft", "tcga242_narrative_summary_gemma_sft.jsonl"),
        ("gemma_sft_ceoa", "tcga242_narrative_summary_gemma_sft_ceoa.jsonl"),
    ):
        path = resolve_path(f"results/predictions/{fname}")
        if path.exists():
            tcga_summary_systems[name] = load_summary_outputs(path)

    tcga_summary_scores: dict[str, Any] = {}
    for split_label, subset in (("full", all_tcga_cases), ("dev", dev_cases), ("final", final_cases)):
        tcga_summary_scores[split_label] = {
            "n_reports": len(subset),
            "n_patients": len({c.get("patient_id") for c in subset}),
            "systems": {
                name: score_summary_lookup(subset, lookup, tolerance)
                for name, lookup in tcga_summary_systems.items()
            },
            "paired_bootstrap_95ci": _bootstrap_summary_pairs(
                subset,
                tcga_summary_systems,
                [
                    ("gemma_base", "gemma_sft"),
                    ("gemma_base", "gemma_sft_ceoa"),
                    ("gemma_sft", "gemma_sft_ceoa"),
                ],
                tolerance,
                seed=seed,
            ),
        }

    # 3. Internal-test summaries reproduction (machine silver)
    internal_prompts = resolve_path("results/predictions/internal_test_summaries.jsonl")
    internal_cases = _load_internal_test_cases(internal_prompts)
    internal_systems: dict[str, dict[str, str]] = {}
    for name in ("gemma_base", "gemma_sft", "gemma_sft_ceoa"):
        p = resolve_path(f"results/predictions/internal_test_summaries_{name}.jsonl")
        if p.exists():
            internal_systems[name] = load_summary_outputs(p)
    internal_scores = {
        "label_kind": "machine_silver",
        "n_reports": len(internal_cases),
        "systems": {
            name: score_summary_lookup(internal_cases, lookup, tolerance)
            for name, lookup in internal_systems.items()
        },
        "paired_bootstrap_95ci": _bootstrap_summary_pairs(
            internal_cases,
            internal_systems,
            [
                ("gemma_base", "gemma_sft"),
                ("gemma_base", "gemma_sft_ceoa"),
                ("gemma_sft", "gemma_sft_ceoa"),
            ],
            tolerance,
            seed=seed,
        ),
    }

    # 4. HANCOCK external reproduction (hospital table)
    hancock_scores = _reproduce_hancock(Path("configs/hancock.yaml"), resolve_path("results/predictions"))

    # 5. Discrepancy & truncation root-cause audit
    trunc_audit = audit_fit_sequences_truncation(
        resolve_path("data/processed/mlx/multitask_gemma_ceoa_1024/train.jsonl")
    )
    ceoa_filter_saved = json.loads(resolve_path("results/metrics/ceoa_sft_filter.json").read_text(encoding="utf-8"))
    narrative_saved = json.loads(resolve_path("results/metrics/narrative_tasks.json").read_text(encoding="utf-8"))
    tcga_models_saved = json.loads(resolve_path("results/metrics/tcga242_models.json").read_text(encoding="utf-8"))

    discrepancies = {
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "extractor_reproduction_max_abs_diff": round(max_ext_diff, 8),
        "conditional_reproduction_max_abs_diff": round(max_cond_diff, 8),
        "ceoa_sft_filter_zero_drops": {
            "train_dropped": ceoa_filter_saved["splits"]["train"]["dropped_summaries"],
            "valid_dropped": ceoa_filter_saved["splits"]["valid"]["dropped_summaries"],
            "note": "All CEOA contradiction flags were restored by summary_matches_extractor(), so e1_gemma3_ceoa trained on 100% unfiltered summaries.",
        },
        "narrative_qa_parse_failures": {
            "gemma_base_parse_failures": narrative_saved["gemma_base"]["qa"]["parse_failures"],
            "gemma_sft_parse_failures": narrative_saved["gemma_sft"]["qa"]["parse_failures"],
            "note": "narrative_tasks.py bundles 6 questions into one nested JSON prompt while SFT trained single-question QA.",
        },
        "tcga242_models_stale_rules": {
            "tcga242_models_rules_lvi_known": tcga_models_saved["rules"]["fields"]["lymphovascular_invasion"]["value_when_known"],
            "current_rules_lvi_known": ext_full["per_field"]["lymphovascular_invasion"]["value_when_known"],
            "note": "tcga242_models.json rules block reflects pre-Dec 12 rules.",
        },
        "fit_sequences_truncation_number_loss": trunc_audit,
        "ceoa_synthetic_tcga242_overlap": split_data.get("ceoa_train_val_overlap_patients", {}),
        "tcga242_archive_anomalies": {
            "duplicate_gold_files": split_data.get("duplicate_gold_files", []),
            "skipped_gold_files": split_data.get("skipped_gold_files", []),
            "singleton_categories": split_data.get("singleton_categories", {}),
            "evidence_spans_present": split_data.get("evidence_spans_present", False),
        },
    }

    report = {
        "project_version": PROJECT_VERSION,
        "stage": "stage0_baseline_audit",
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "tcga242_split_counts": split_data["counts"],
        "tcga242_extractor": {
            "label_kind": "expert_human",
            "full": ext_full,
            "dev": ext_dev,
            "final": ext_final,
        },
        "tcga242_summaries": {
            "label_kind": "expert_human",
            **tcga_summary_scores,
        },
        "internal_test_summaries": internal_scores,
        "hancock_external": hancock_scores,
        "discrepancies": discrepancies,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "baseline_audit.json"
    write_json(audit_path, report)

    manifest = create_run_manifest(
        run_id="stage0_baseline_audit",
        stage="stage0",
        data_version="v1_existing_baselines",
        split="tcga242_split_v1 + internal_test + hancock",
        output_dir=out_dir,
        config_path="configs/eval.yaml",
        resolved_config={"size_tolerance_cm": tolerance, "seed": seed},
        seed=seed,
        reproduction_command="PYTHONPATH=src .venv/bin/python -m evaluation.stage0_baseline_audit",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    LOGGER.info("Wrote Stage 0 audit to %s", audit_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce baselines and audit Stage 0 discrepancies.")
    parser.add_argument("--split", default="data/splits/tcga242_split_v1.json")
    parser.add_argument("--out-dir", default="results/v2/stage0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run_stage0_audit(
        split_path=resolve_path(args.split),
        out_dir=resolve_path(args.out_dir),
        seed=args.seed,
    )
    summary = {
        "extractor_full": {
            "macro_status": report["tcga242_extractor"]["full"]["macro_status_accuracy"],
            "macro_value": report["tcga242_extractor"]["full"]["macro_value_accuracy"],
        },
        "extractor_dev": {
            "macro_status": report["tcga242_extractor"]["dev"]["macro_status_accuracy"],
            "macro_value": report["tcga242_extractor"]["dev"]["macro_value_accuracy"],
        },
        "extractor_final": {
            "macro_status": report["tcga242_extractor"]["final"]["macro_status_accuracy"],
            "macro_value": report["tcga242_extractor"]["final"]["macro_value_accuracy"],
        },
        "max_ext_diff": report["discrepancies"]["extractor_reproduction_max_abs_diff"],
        "max_cond_diff": report["discrepancies"]["conditional_reproduction_max_abs_diff"],
        "truncation_audit": report["discrepancies"]["fit_sequences_truncation_number_loss"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
