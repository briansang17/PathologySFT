"""Stage 5 Final Evaluation on frozen TCGA-242 final half, HANCOCK external, and internal test.

This module is the SOLE evaluator that scores the TCGA-242 `final` half (`n=119`
reports / `116` patients). It runs ONLY after all rules, retrieval, verifier,
filter, task-mix, and adapter choices are frozen on `dev`.

Produces `results/v2/final_eval/final_metrics.json`, audit CSVs, and `run_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from data.extract import extract_report
from data.extract_v2 import extract_report_v2, to_v1_payload
from data.generate_qa import QUESTIONS
from data.prompts import extraction_prompt, qa_prompt, summary_prompt, uncertainty_prompt
from evaluation.benchmark import _status_match, _value_match
from evaluation.bootstrap import paired_bootstrap_ratio_diff
from evaluation.ceoa_audit import load_summary_outputs
from evaluation.compare_extractors import SCORED_FIELDS
from evaluation.eval_adapters import (
    UNCERTAINTY_FIELDS,
    score_qa_prompts,
    score_summary_prompts,
    score_uncertainty_prompts,
)
from evaluation.eval_retrieval_extraction import FIELDS as EXT_FIELDS
from evaluation.eval_retrieval_extraction import _score_predictions as score_ext_preds
from evaluation.eval_retrieval_extraction import extraction_v2_prompt
from evaluation.hancock_external import (
    apply_grade,
    hancock_grade_candidates,
    load_cases as load_hancock_cases,
    parse_size_choice,
    rule_grade,
    score_grades,
)
from evaluation.narrative_tasks import QA_FIELDS, load_cases as load_tcga242_cases
from evaluation.stage0_baseline_audit import _load_internal_test_cases
from evaluation.tcga242_split import PRIOR_EXPOSURE_NOTE, filter_cases_by_split, load_tcga242_split
from filtering.quality_scorer import score_summary_quality, summarize_quality_records, write_audit_csv
from interfaces.manifest import create_run_manifest, write_run_manifest
from retrieval.bm25 import build_retrieved_context
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION


def build_final_half_prompts(
    *,
    split_path: Path,
    eval_cfg_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build identical evaluation prompt files on frozen TCGA-242 `final` half."""
    split_data = load_tcga242_split(split_path)
    eval_cfg = load_config(eval_cfg_path)
    final_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "final")
    out_dir.mkdir(parents=True, exist_ok=True)

    ext_rows = []
    sum_rows = []
    qa_rows = []
    unc_rows = []
    for idx, c in enumerate(final_cases):
        rid = str(c["report_id"])
        pid = str(c.get("patient_id") or rid)
        ctx, _ = build_retrieved_context(c["text"], EXT_FIELDS, top_k_per_field=3, max_total_chars=2600)
        ext_rows.append({"report_id": rid, "patient_id": pid, "task": "extraction", "prompt": extraction_prompt(ctx)})
        sum_rows.append({"report_id": rid, "patient_id": pid, "task": "summarization", "prompt": summary_prompt(ctx)})
        qf = QA_FIELDS[idx % len(QA_FIELDS)]
        qa_rows.append(
            {
                "report_id": f"{rid}::{qf}",
                "source_report_id": rid,
                "patient_id": pid,
                "field": qf,
                "task": "qa",
                "prompt": qa_prompt(ctx, QUESTIONS[qf]),
                "reference": {"field": qf},
            }
        )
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

    write_jsonl(out_dir / "final_ext_prompts.jsonl", iter(ext_rows))
    write_jsonl(out_dir / "final_sum_prompts.jsonl", iter(sum_rows))
    write_jsonl(out_dir / "final_qa_prompts.jsonl", iter(qa_rows))
    write_jsonl(out_dir / "final_unc_prompts.jsonl", iter(unc_rows))
    return {
        "n_final_reports": len(final_cases),
        "ext_prompts": len(ext_rows),
        "sum_prompts": len(sum_rows),
        "qa_prompts": len(qa_rows),
        "unc_prompts": len(unc_rows),
    }


def score_rules_on_final(final_cases: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
    """Score deterministic rules v1 vs v2 on frozen TCGA-242 final half (aggregate + CIs)."""
    per_sys: dict[str, dict[str, Any]] = {}
    rows_by_sys: dict[str, list[dict[str, Any]]] = {"v1": [], "v2": []}
    for case in final_cases:
        pid = str(case.get("patient_id") or case["report_id"])
        p1 = extract_report(case["text"])[0].model_dump(mode="json")
        p2 = to_v1_payload(extract_report_v2(case["text"], report_id=case["report_id"]))
        for name, pred in (("v1", p1), ("v2", p2)):
            r = {"patient_id": pid, "fields": {}}
            for f in SCORED_FIELDS:
                g = case["gold"][f]
                pf = pred[f]
                r["fields"][f] = {
                    "known": int(g.get("status") in {"present", "absent"}),
                    "unknown": int(g.get("status") == "unknown"),
                    "status_ok": int(_status_match(g, pf)),
                    "value_ok": int(_value_match(f, g, pf, tolerance)),
                    "abstain_ok": int(g.get("status") == "unknown" and pf.get("status") == "unknown"),
                }
            rows_by_sys[name].append(r)

    for name in ("v1", "v2"):
        fields_out = {}
        for f in SCORED_FIELDS:
            items = [r["fields"][f] for r in rows_by_sys[name]]
            known = [x for x in items if x["known"]]
            unk = [x for x in items if x["unknown"]]
            fields_out[f] = {
                "n": len(items),
                "gold_known": len(known),
                "gold_unknown": len(unk),
                "low_n_warning": len(known) < 20,
                "status_accuracy": round(sum(x["status_ok"] for x in items) / len(items), 4),
                "value_accuracy": round(sum(x["value_ok"] for x in items) / len(items), 4),
                "value_when_known": round(sum(x["value_ok"] for x in known) / len(known), 4) if known else None,
                "abstain_when_unknown": round(sum(x["abstain_ok"] for x in unk) / len(unk), 4) if unk else None,
            }
        non_hist = [v for k, v in fields_out.items() if k != "histology"]
        known_vals = [v["value_when_known"] for k, v in fields_out.items() if k != "histology" and v["value_when_known"] is not None]
        per_sys[name] = {
            "macro_status_accuracy": round(sum(v["status_accuracy"] for v in fields_out.values()) / len(SCORED_FIELDS), 4),
            "macro_value_accuracy": round(sum(v["value_accuracy"] for v in fields_out.values()) / len(SCORED_FIELDS), 4),
            "macro_value_accuracy_excl_histology": round(sum(v["value_accuracy"] for v in non_hist) / len(non_hist), 4),
            "macro_value_when_known_excl_histology": round(sum(known_vals) / len(known_vals), 4),
            "fields": fields_out,
        }

    non_hist_fields = [f for f in SCORED_FIELDS if f != "histology"]
    cis = [
        paired_bootstrap_ratio_diff(
            [
                (
                    r1["patient_id"],
                    sum(r1["fields"][f]["status_ok"] for f in SCORED_FIELDS),
                    len(SCORED_FIELDS),
                    sum(r2["fields"][f]["status_ok"] for f in SCORED_FIELDS),
                    len(SCORED_FIELDS),
                )
                for r1, r2 in zip(rows_by_sys["v1"], rows_by_sys["v2"])
            ],
            metric_name="macro_status_accuracy",
            system_a="v1",
            system_b="v2",
            seed=42,
        ).model_dump(mode="json"),
        paired_bootstrap_ratio_diff(
            [
                (
                    r1["patient_id"],
                    sum(r1["fields"][f]["value_ok"] for f in non_hist_fields if r1["fields"][f]["known"]),
                    sum(r1["fields"][f]["known"] for f in non_hist_fields),
                    sum(r2["fields"][f]["value_ok"] for f in non_hist_fields if r2["fields"][f]["known"]),
                    sum(r2["fields"][f]["known"] for f in non_hist_fields),
                )
                for r1, r2 in zip(rows_by_sys["v1"], rows_by_sys["v2"])
            ],
            metric_name="micro_value_when_known_excl_histology",
            system_a="v1",
            system_b="v2",
            seed=42,
        ).model_dump(mode="json"),
    ]
    return {"label_kind": "expert_human", "systems": per_sys, "paired_bootstrap_95ci": cis}


def score_hancock_v2_rules(config_path: Path) -> dict[str, Any]:
    """Check v2 rules on HANCOCK external hospital table (explicit grades only; no differentiation mapping)."""
    cfg = load_config(config_path)
    cases = load_hancock_cases(cfg)
    preds = {}
    for c in cases:
        v2 = extract_report_v2(c["text"])
        gr = v2.fields["histologic_grade"]
        if gr.status.value == "present" and str(gr.normalized_value) in {"1", "2", "3", "4"}:
            preds[c["patient_id"]] = {"status": "present", "value": str(gr.normalized_value)}
        else:
            preds[c["patient_id"]] = {"status": gr.status.value, "value": None}
    return {
        "label_kind": "hospital_table",
        "n_notes": len(cases),
        "rules_v2": score_grades(cases, preds),
    }


def build_internal_test_slice(
    *,
    source_prompts_path: Path,
    out_path: Path,
    n_samples: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Select a fixed-seed reproducible slice from internal test summary prompts."""
    rows = list(iter_jsonl(source_prompts_path))
    rng = random.Random(int(seed))
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    chosen_idx = sorted(indices[: min(int(n_samples), len(rows))])
    chosen = [rows[i] for i in chosen_idx]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, iter(chosen))
    return {
        "source_total": len(rows),
        "slice_n": len(chosen),
        "seed": seed,
        "out_path": str(out_path),
    }


def _mean_sd(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "sd": None, "n_seeds": 0}
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return {"mean": round(mean, 4), "sd": 0.0, "n_seeds": 1}
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
    return {"mean": round(mean, 4), "sd": round(math.sqrt(var), 4), "n_seeds": len(vals)}


def score_internal_test_slice(
    *,
    prompts_path: Path,
    preds_map: dict[str, Path],
    tolerance: float = 0.15,
) -> dict[str, Any]:
    """Score internal test summaries against machine silver rules + deterministic claim checker."""
    from evaluation.internal_test_summaries import silver_gold
    from evaluation.narrative_tasks import score_summary_lookup

    prompts = list(iter_jsonl(prompts_path))
    cases = [
        {
            "report_id": str(r.get("report_id")),
            "patient_id": str(r.get("patient_id") or r.get("report_id")),
            "text": str(r.get("text") or ""),
            "gold": silver_gold((r.get("reference") or {}).get("extraction") or {}),
        }
        for r in prompts
    ]
    systems_out: dict[str, Any] = {}
    for name, ppath in preds_map.items():
        if not ppath.exists():
            continue
        by_id = load_summary_outputs(ppath)
        silver = score_summary_lookup(cases, by_id, tolerance)
        q_recs = [
            score_summary_quality(
                report_id=f"internal::{name}::{c['report_id']}",
                patient_id=c["patient_id"],
                report_text=c["text"],
                summary=by_id.get(c["report_id"], ""),
                target_kind="generated_summary",
            )
            for c in cases
        ]
        systems_out[name] = {
            "silver_metrics": silver,
            "quality_scorer": summarize_quality_records(q_recs),
        }
    return {
        "label_kind": "machine_silver",
        "clinical_validity": False,
        "note": "Consistency with repaired v1/v2 machine silver labels only; not human gold.",
        "n_reports": len(cases),
        "systems": systems_out,
    }


def score_final_suite(
    *,
    split_path: Path,
    eval_cfg_path: Path,
    hancock_cfg_path: Path,
    filter_cfg_path: Path,
    out_dir: Path,
    stage2_synth_path: Path,
    seeds: tuple[int, ...] = (42, 137, 2026),
) -> dict[str, Any]:
    """Run complete Stage 5 aggregation over frozen TCGA-242 final half + HANCOCK + internal test."""
    from evaluation.stage4_runner import _task_bootstrap_pairs

    split_data = load_tcga242_split(split_path)
    eval_cfg = load_config(eval_cfg_path)
    filter_cfg = load_config(filter_cfg_path)
    final_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "final")
    tolerance = float(eval_cfg.get("size_tolerance_cm", 0.15))

    rules_res = score_rules_on_final(final_cases, tolerance)

    # Discover generated final-half predictions
    systems_paths: dict[str, dict[str, str]] = {}
    base_names = ["gemma_base", "e1_gemma3_ceoa"]
    for s in seeds:
        base_names.append(f"v2_multitask_seed{s}")
        base_names.append(f"v2_routed_seed{s}")
    for name in base_names:
        cand = {
            "extraction": str(out_dir / f"final_ext_{name}.jsonl"),
            "qa": str(out_dir / f"final_qa_{name}.jsonl"),
            "summarization": str(out_dir / f"final_sum_{name}.jsonl"),
            "uncertainty": str(out_dir / f"final_unc_{name}.jsonl"),
        }
        if any(Path(v).exists() for v in cand.values()):
            systems_paths[name] = cand

    # Temporarily evaluate via final cases using stage4 helper logic adapted to final split
    cases_by_id = {str(c["report_id"]): c for c in final_cases}
    sys_scores: dict[str, Any] = {}
    per_case_by_sys: dict[str, Any] = {}
    all_audit_records = []
    ceoa_final_path = out_dir / "ceoa_final_summaries.jsonl"
    ceoa_by_sys_id: dict[tuple[str, str], dict[str, Any]] = {}
    if ceoa_final_path.exists():
        for rec in iter_jsonl(ceoa_final_path):
            ceoa_by_sys_id[(str(rec.get("system")), str(rec.get("report_id")))] = rec

    penalties = filter_cfg.get("penalties") or {}
    min_score = float(filter_cfg.get("min_score", -6.0))
    overlap_patients = set(
        (split_data.get("ceoa_train_val_overlap_patients") or {}).get("train_pairs.parquet", [])
        + (split_data.get("ceoa_train_val_overlap_patients") or {}).get("val_pairs.parquet", [])
    )

    ceoa_sensitivity: dict[str, Any] = {}
    for sys_name, paths in systems_paths.items():
        sres: dict[str, Any] = {}
        scases: dict[str, Any] = {}
        if Path(paths["extraction"]).exists():
            ext_sum, ext_cases = score_ext_preds(final_cases, Path(paths["extraction"]), "bm25", tolerance)
            sres["extraction"] = ext_sum
            scases["extraction"] = ext_cases
        if Path(paths["qa"]).exists():
            qa_sum, qa_cases = score_qa_prompts(cases_by_id, Path(paths["qa"]), tolerance)
            sres["qa"] = qa_sum
            scases["qa"] = qa_cases
        if Path(paths["summarization"]).exists():
            sum_path = Path(paths["summarization"])
            sum_res, sum_cases = score_summary_prompts(final_cases, sum_path, tolerance)
            by_id = load_summary_outputs(sum_path)
            q_recs = [
                score_summary_quality(
                    report_id=f"{sys_name}::{c['report_id']}",
                    patient_id=c.get("patient_id"),
                    report_text=c["text"],
                    summary=by_id.get(str(c["report_id"]), ""),
                    target_kind="generated_summary",
                    ceoa_audit=ceoa_by_sys_id.get((sys_name, str(c["report_id"]))),
                    penalties_config=penalties,
                    min_score=min_score,
                )
                for c in final_cases
            ]
            all_audit_records.extend(q_recs)
            sres["summarization"] = {**sum_res, "quality_audit": summarize_quality_records(q_recs)}
            scases["summarization"] = sum_cases
            # 16-patient CEOA overlap sensitivity check
            no_ov = [q for q in q_recs if str(q.patient_id or "") not in overlap_patients]
            ceoa_sensitivity[sys_name] = {
                "all_final_n": len(q_recs),
                "all_final": summarize_quality_records(q_recs),
                "excluding_ceoa_overlap_n": len(no_ov),
                "excluding_ceoa_overlap": summarize_quality_records(no_ov),
            }
        if Path(paths["uncertainty"]).exists():
            unc_sum, unc_cases = score_uncertainty_prompts(Path(paths["uncertainty"]))
            sres["uncertainty"] = unc_sum
            scases["uncertainty"] = unc_cases
        sys_scores[sys_name] = sres
        per_case_by_sys[sys_name] = scases

    # Multi-seed mean +/- SD summaries
    multiseed_summary: dict[str, Any] = {}
    for family in ("v2_multitask", "v2_routed"):
        ext_vals = [sys_scores[f"{family}_seed{s}"]["extraction"]["post_verifier"]["accuracy_when_known"] for s in seeds if f"{family}_seed{s}" in sys_scores and "extraction" in sys_scores[f"{family}_seed{s}"]]
        qa_vals = [sys_scores[f"{family}_seed{s}"]["qa"]["correct_when_known"] for s in seeds if f"{family}_seed{s}" in sys_scores and "qa" in sys_scores[f"{family}_seed{s}"]]
        sum_cov = [sys_scores[f"{family}_seed{s}"]["summarization"]["gold_metrics"]["fact_coverage"] for s in seeds if f"{family}_seed{s}" in sys_scores and "summarization" in sys_scores[f"{family}_seed{s}"]]
        sum_uns = [sys_scores[f"{family}_seed{s}"]["summarization"]["gold_metrics"]["unsupported_number_rate"] for s in seeds if f"{family}_seed{s}" in sys_scores and "summarization" in sys_scores[f"{family}_seed{s}"]]
        unc_vals = [sys_scores[f"{family}_seed{s}"]["uncertainty"]["appropriate_abstention"] for s in seeds if f"{family}_seed{s}" in sys_scores and "uncertainty" in sys_scores[f"{family}_seed{s}"]]
        multiseed_summary[family] = {
            "extraction_verified_acc_when_known": _mean_sd(ext_vals),
            "qa_correct_when_known": _mean_sd(qa_vals),
            "summary_fact_coverage": _mean_sd(sum_cov),
            "summary_unsupported_number_rate": _mean_sd(sum_uns),
            "uncertainty_appropriate_abstention": _mean_sd(unc_vals),
        }

    # Paired bootstrap 95% CIs on seed 42 vs baselines
    cis: list[dict[str, Any]] = []
    for a, b in (
        ("gemma_base", "v2_multitask_seed42"),
        ("e1_gemma3_ceoa", "v2_multitask_seed42"),
        ("e1_gemma3_ceoa", "v2_routed_seed42"),
        ("v2_multitask_seed42", "v2_routed_seed42"),
    ):
        if a in per_case_by_sys and b in per_case_by_sys:
            cis.extend(_task_bootstrap_pairs(per_case_by_sys[a], per_case_by_sys[b], a, b))

    # HANCOCK external check (read-only on legacy metrics dir; results stored in final_metrics.json)
    hancock_out: dict[str, Any] = score_hancock_v2_rules(hancock_cfg_path)
    hcfg = load_config(hancock_cfg_path)
    hancock_cases = load_hancock_cases(hcfg)
    for model_tag in ("gemma_base", "e1_gemma3_ceoa", "v2_multitask_seed42"):
        p_han = out_dir / f"hancock_grade_{model_tag}.jsonl"
        if not p_han.exists():
            continue
        outputs = {str(r.get("report_id")): str(r.get("output") or "") for r in iter_jsonl(p_han)}
        preds_h = {}
        failures_h = 0
        for hc in hancock_cases:
            rules_h = rule_grade(hc["text"])
            out_h = outputs.get(hc["patient_id"])
            if out_h is None:
                preds_h[hc["patient_id"]] = apply_grade(hc["text"], rules_h, None)
                continue
            cands_h = hancock_grade_candidates(hc["text"])
            ch = parse_size_choice(out_h, len(cands_h))
            picked = None if ch is None else {"status": "present", "value": cands_h[ch]["value"]}
            preds_h[hc["patient_id"]] = apply_grade(hc["text"], rules_h, picked)
            if not out_h.strip():
                failures_h += 1
        h_summary = score_grades(hancock_cases, preds_h)
        h_summary["generation_failures"] = failures_h
        h_summary["n_notes"] = len(hancock_cases)
        hancock_out[model_tag] = h_summary

    # Internal test slice (machine_silver)
    int_prompts = out_dir / "internal_test_prompts_300.jsonl"
    internal_out: dict[str, Any] = {}
    if int_prompts.exists():
        int_preds = {
            name: out_dir / f"internal_sum_{name}.jsonl"
            for name in ("gemma_base", "e1_gemma3_ceoa", "v2_multitask_seed42", "v2_routed_seed42")
        }
        internal_out = score_internal_test_slice(prompts_path=int_prompts, preds_map=int_preds, tolerance=tolerance)

    synth_data = json.loads(stage2_synth_path.read_text(encoding="utf-8")) if stage2_synth_path.exists() else {}

    out_dir.mkdir(parents=True, exist_ok=True)
    if all_audit_records:
        write_audit_csv(all_audit_records, out_dir / "audit_final_summaries.csv")

    report = {
        "project_version": PROJECT_VERSION,
        "stage": "stage5_final_evaluation",
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "evidence_spans_present": False,
        "seeds_used": list(seeds),
        "tcga242_final_expert_human": {
            "label_kind": "expert_human",
            "n_reports": len(final_cases),
            "rules_v1_vs_v2": rules_res,
            "models": sys_scores,
            "multiseed_mean_sd": multiseed_summary,
            "paired_bootstrap_95ci": cis,
            "ceoa_16_patient_overlap_sensitivity": ceoa_sensitivity,
        },
        "hancock_external_hospital_table": hancock_out,
        "internal_test_machine_silver": internal_out,
        "stage2_synthetic_verifier": synth_data,
    }
    write_json(out_dir / "final_metrics.json", report)
    manifest = create_run_manifest(
        run_id="stage5_final_evaluation",
        stage="stage5",
        data_version="v2_final",
        split="tcga242_final + hancock + internal_test_slice300",
        output_dir=out_dir,
        seed=42,
        reproduction_command="PYTHONPATH=src .venv/bin/python -m evaluation.final_eval --score-final",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 final evaluation helper.")
    parser.add_argument("--split", default="data/splits/tcga242_split_v1.json")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--hancock-config", default="configs/hancock.yaml")
    parser.add_argument("--filter-config", default="configs/v2/quality_filter.yaml")
    parser.add_argument("--out-dir", default="results/v2/final_eval")
    parser.add_argument("--build-final", action="store_true")
    parser.add_argument("--build-internal-slice", action="store_true")
    parser.add_argument("--score-final", action="store_true")
    args = parser.parse_args()
    out_dir = resolve_path(args.out_dir)
    if args.build_internal_slice:
        print(
            json.dumps(
                build_internal_test_slice(
                    source_prompts_path=resolve_path("results/predictions/internal_test_summaries.jsonl"),
                    out_path=out_dir / "internal_test_prompts_300.jsonl",
                    n_samples=300,
                    seed=42,
                ),
                indent=2,
            )
        )
    if args.build_final:
        print(
            json.dumps(
                build_final_half_prompts(
                    split_path=resolve_path(args.split),
                    eval_cfg_path=resolve_path(args.eval_config),
                    out_dir=out_dir,
                ),
                indent=2,
            )
        )
    if args.score_final:
        print(
            json.dumps(
                score_final_suite(
                    split_path=resolve_path(args.split),
                    eval_cfg_path=resolve_path(args.eval_config),
                    hancock_cfg_path=resolve_path(args.hancock_config),
                    filter_cfg_path=resolve_path(args.filter_config),
                    out_dir=out_dir,
                    stage2_synth_path=resolve_path("results/v2/stage2/synthetic_verifier.json"),
                ).get("tcga242_final_expert_human", {}).get("multiseed_mean_sd", {}),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
