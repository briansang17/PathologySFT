"""Stage 4 dataset preparation, SFT config builder, and dev evaluation scorer.

Handles:
1. Building truncation-safe filtered datasets for `40/25/20/15` and per-task splits
   of the winning mix.
2. Generating reproducible YAML configs for `multitask_40_25_20_15` and Budget A / Budget B
   task-specific adapters.
3. Scoring all Stage 4 systems on TCGA-242 `dev` across Extraction, QA, Summarization,
   and Abstention, computing negative transfer and paired bootstrap 95% CIs, and writing
   `task_mix_comparison.json`, `adapter_comparison.json`, and `router_config.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from data.build_dataset import TASKS
from evaluation.bootstrap import paired_bootstrap_ratio_diff
from evaluation.eval_adapters import (
    score_qa_prompts,
    score_summary_prompts,
    score_uncertainty_prompts,
)
from evaluation.eval_retrieval_extraction import _score_predictions as score_ext_preds
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import PRIOR_EXPOSURE_NOTE, filter_cases_by_split, load_tcga242_split
from filtering.filter_v2 import fit_row_truncation_safe
from filtering.quality_scorer import score_summary_quality
from interfaces.manifest import create_run_manifest, write_run_manifest
from training.router import TaskAdapterRouter
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION


def prepare_filtered_mix_datasets(
    *,
    source_mix_dir: Path,
    dest_dir: Path,
    manifest_path: Path,
    filter_cfg_path: Path,
    apply_weighted_filter: bool = True,
) -> dict[str, Any]:
    """Fit and filter multitask + per-task splits for Stage 4."""
    from transformers import AutoTokenizer

    filter_cfg = load_config(filter_cfg_path)
    tokenizer = AutoTokenizer.from_pretrained(filter_cfg["model"], local_files_only=True)
    limit = int(filter_cfg.get("max_seq_length", 1024))
    penalties = filter_cfg.get("penalties") or {}
    min_score = float(filter_cfg.get("min_score", -6.0))
    reports = {row["report_id"]: row["text_normalized"] for row in iter_jsonl(manifest_path)}

    ceoa_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    cache_path = resolve_path(filter_cfg["ceoa_cache_path"])
    if cache_path.exists():
        for rec in iter_jsonl(cache_path):
            ceoa_by_key[(str(rec["split"]), str(rec["report_id"]))] = rec

    dest_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"splits": {}}

    for split_name in ("train", "valid", "test"):
        src = source_mix_dir / "multitask" / f"{split_name}.jsonl"
        kept_rows: list[dict[str, Any]] = []
        dropped = 0
        for row in iter_jsonl(src):
            fitted, _st = fit_row_truncation_safe(row, tokenizer, limit)
            if fitted is None:
                continue
            if apply_weighted_filter and split_name in {"train", "valid"} and fitted.get("task") == "summarization":
                rid = str(fitted["report_id"])
                q_rec = score_summary_quality(
                    report_id=rid,
                    patient_id=fitted.get("patient_id"),
                    report_text=reports[rid],
                    summary=fitted["completion"],
                    target_kind="training_target",
                    ceoa_audit=ceoa_by_key.get((split_name, rid)),
                    penalties_config=penalties,
                    min_score=min_score,
                )
                if q_rec.decision == "reject":
                    dropped += 1
                    continue
            kept_rows.append(fitted)

        write_jsonl(dest_dir / "multitask" / f"{split_name}.jsonl", iter(kept_rows))
        for task in TASKS:
            t_rows = [r for r in kept_rows if r.get("task") == task]
            write_jsonl(dest_dir / task / f"{split_name}.jsonl", iter(t_rows))
        summary["splits"][split_name] = {"multitask": len(kept_rows), "dropped_summaries": dropped}

    write_json(dest_dir / "prep_summary.json", summary)
    return summary


def write_stage4_sft_configs(
    *,
    winning_mix: str,
    mix_data_root: Path,
    total_budget: int = 240,
    seed: int = 42,
) -> dict[str, str]:
    """Write reproducible SFT YAML configs for 40/25/20/15 multitask and Budget A/B task adapters."""
    proportions = (
        {"extraction": 0.30, "qa": 0.20, "summarization": 0.35, "uncertainty": 0.15}
        if winning_mix == "30_20_35_15"
        else {"extraction": 0.40, "qa": 0.25, "summarization": 0.20, "uncertainty": 0.15}
    )

    def _base_cfg(exp: str, data_path: Path, adapter_path: Path, max_iters: int) -> dict[str, Any]:
        return {
            "experiment": exp,
            "stage": "stage4",
            "data_version": f"v2_stage4_{winning_mix}",
            "model": "mlx-community/gemma-3-1b-it-qat-4bit",
            "data": str(data_path),
            "adapter_path": str(adapter_path),
            "result_dir": f"results/v2/stage4/runs/{exp}",
            "epochs": 1,
            "max_iters": max_iters,
            "mlx": {
                "train": True,
                "fine_tune_type": "lora",
                "optimizer": "adamw",
                "mask_prompt": True,
                "num_layers": 8,
                "batch_size": 1,
                "learning_rate": 3.0e-5,
                "grad_accumulation_steps": 4,
                "max_seq_length": 1024,
                "grad_checkpoint": True,
                "clear_cache_threshold": 2147483648,
                "steps_per_report": 10,
                "steps_per_eval": max_iters,
                "save_every": max_iters,
                "val_batches": 10,
                "seed": seed,
                "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 20.0},
            },
        }

    written: dict[str, str] = {}
    cfg_dir = resolve_path("configs/v2")
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # 40_25_20_15 multitask config
    p_mix = cfg_dir / "sft_stage4_multitask_40_25_20_15.yaml"
    p_mix.write_text(
        yaml.safe_dump(
            _base_cfg(
                "v2_stage4_multitask_40_25_20_15",
                Path("data/processed/v2/stage4_mix_40_25_20_15/multitask"),
                Path("adapters/v2/stage4_multitask_40_25_20_15"),
                total_budget,
            ),
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    written["multitask_40_25_20_15"] = str(p_mix)

    # Budget A & Budget B per-task configs
    for task in TASKS:
        iters_a = max(1, int(round(proportions[task] * total_budget)))
        exp_a = f"v2_stage4_{task}_budget_a"
        pa = cfg_dir / f"sft_stage4_{task}_budget_a.yaml"
        pa.write_text(
            yaml.safe_dump(
                _base_cfg(exp_a, mix_data_root / task, Path(f"adapters/v2/stage4_{task}_budget_a"), iters_a),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        written[f"{task}_budget_a"] = str(pa)

        exp_b = f"v2_stage4_{task}_budget_b"
        pb = cfg_dir / f"sft_stage4_{task}_budget_b.yaml"
        pb.write_text(
            yaml.safe_dump(
                _base_cfg(exp_b, mix_data_root / task, Path(f"adapters/v2/stage4_{task}_budget_b"), total_budget),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        written[f"{task}_budget_b"] = str(pb)

    return written


def score_stage4_systems(
    *,
    systems: dict[str, dict[str, str]],
    split_path: Path,
    eval_cfg_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Score any set of Stage 4 systems on TCGA-242 dev across all 4 tasks."""
    split_data = load_tcga242_split(split_path)
    eval_cfg = load_config(eval_cfg_path)
    dev_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "dev")
    cases_by_id = {str(c["report_id"]): c for c in dev_cases}
    tolerance = float(eval_cfg.get("size_tolerance_cm", 0.15))

    results: dict[str, Any] = {}
    per_case_by_sys: dict[str, dict[str, Any]] = {}
    for sys_name, paths in systems.items():
        sys_res: dict[str, Any] = {}
        sys_cases: dict[str, Any] = {}
        if "extraction" in paths and Path(paths["extraction"]).exists():
            ext_sum, ext_cases = score_ext_preds(dev_cases, Path(paths["extraction"]), "bm25", tolerance)
            sys_res["extraction"] = ext_sum
            sys_cases["extraction"] = ext_cases
        if "qa" in paths and Path(paths["qa"]).exists():
            qa_sum, qa_cases = score_qa_prompts(cases_by_id, Path(paths["qa"]), tolerance)
            sys_res["qa"] = qa_sum
            sys_cases["qa"] = qa_cases
        if "summarization" in paths and Path(paths["summarization"]).exists():
            sum_res, sum_cases = score_summary_prompts(dev_cases, Path(paths["summarization"]), tolerance)
            sys_res["summarization"] = sum_res
            sys_cases["summarization"] = sum_cases
        if "uncertainty" in paths and Path(paths["uncertainty"]).exists():
            unc_res, unc_cases = score_uncertainty_prompts(Path(paths["uncertainty"]))
            sys_res["uncertainty"] = unc_res
            sys_cases["uncertainty"] = unc_cases
        results[sys_name] = sys_res
        per_case_by_sys[sys_name] = sys_cases

    return {
        "project_version": PROJECT_VERSION,
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "label_kind": "expert_human",
        "split": "tcga242_dev",
        "n_reports": len(dev_cases),
        "systems": results,
        "_per_case": per_case_by_sys,
    }


def _task_bootstrap_pairs(
    per_case_a: dict[str, Any],
    per_case_b: dict[str, Any],
    sys_a: str,
    sys_b: str,
) -> list[dict[str, Any]]:
    """Compute per-task paired bootstrap 95% CIs between `sys_a` and `sys_b`."""
    cis: list[dict[str, Any]] = []
    if "extraction" in per_case_a and "extraction" in per_case_b:
        ea, eb = per_case_a["extraction"], per_case_b["extraction"]
        cis.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["ver_known_ok"], a["known"], b["ver_known_ok"], b["known"]) for a, b in zip(ea, eb)],
                metric_name="extraction_verified_accuracy_when_known",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
        cis.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["raw_unsup"], a["raw_claims"], b["raw_unsup"], b["raw_claims"]) for a, b in zip(ea, eb)],
                metric_name="extraction_raw_unsupported_rate",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
    if "qa" in per_case_a and "qa" in per_case_b:
        qa, qb = per_case_a["qa"], per_case_b["qa"]
        cis.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["correct"], a["known"], b["correct"], b["known"]) for a, b in zip(qa, qb)],
                metric_name="qa_correct_when_known",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
    if "summarization" in per_case_a and "summarization" in per_case_b:
        sa, sb = per_case_a["summarization"], per_case_b["summarization"]
        cis.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["facts_mentioned"], a["facts_known"], b["facts_mentioned"], b["facts_known"]) for a, b in zip(sa, sb)],
                metric_name="summary_fact_coverage",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
        cis.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["numbers_unsupported"], a["numbers_total"], b["numbers_unsupported"], b["numbers_total"]) for a, b in zip(sa, sb)],
                metric_name="summary_unsupported_number_rate",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
    if "uncertainty" in per_case_a and "uncertainty" in per_case_b:
        ua, ub = per_case_a["uncertainty"], per_case_b["uncertainty"]
        cis.append(
            paired_bootstrap_ratio_diff(
                [(a["patient_id"], a["abstained"], a["is_unknown"], b["abstained"], b["is_unknown"]) for a, b in zip(ua, ub)],
                metric_name="uncertainty_appropriate_abstention",
                system_a=sys_a,
                system_b=sys_b,
                seed=42,
            ).model_dump(mode="json")
        )
    return cis


def _tokens_from_manifest(exp_name: str, runs_dir: Path) -> int | None:
    mpath = runs_dir / exp_name / "run_manifest.json"
    if not mpath.exists():
        return None
    data = json.loads(mpath.read_text(encoding="utf-8"))
    return data.get("tokens_processed")


def score_task_mix_comparison(
    *,
    mix_30_paths: dict[str, str],
    mix_40_paths: dict[str, str],
    split_path: Path,
    eval_cfg_path: Path,
    out_dir: Path,
    base_paths: dict[str, str] | None = None,
    legacy_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compare 30/20/35/15 vs 40/25/20/15 on identical repaired v2 data and pick winning mix."""
    systems: dict[str, dict[str, str]] = {
        "mix_30_20_35_15": mix_30_paths,
        "mix_40_25_20_15": mix_40_paths,
    }
    if base_paths:
        systems["gemma_base"] = base_paths
    if legacy_paths:
        systems["e1_gemma3_ceoa"] = legacy_paths

    scored = score_stage4_systems(systems=systems, split_path=split_path, eval_cfg_path=eval_cfg_path, out_dir=out_dir)
    pc = scored.pop("_per_case")
    cis = _task_bootstrap_pairs(pc["mix_30_20_35_15"], pc["mix_40_25_20_15"], "mix_30_20_35_15", "mix_40_25_20_15")

    def _avg_score(res: dict[str, Any]) -> float:
        ext = (res.get("extraction") or {}).get("post_verifier", {}).get("accuracy_when_known", 0.0)
        qa = (res.get("qa") or {}).get("correct_when_known", 0.0)
        cov = (res.get("summarization") or {}).get("gold_metrics", {}).get("fact_coverage", 0.0)
        unc = (res.get("uncertainty") or {}).get("appropriate_abstention", 0.0)
        return round((ext + qa + cov + unc) / 4.0, 4)

    score_30 = _avg_score(scored["systems"]["mix_30_20_35_15"])
    score_40 = _avg_score(scored["systems"]["mix_40_25_20_15"])
    winning_mix = "30_20_35_15" if score_30 >= score_40 else "40_25_20_15"
    out = {
        **scored,
        "stage": "stage4_task_mix_comparison",
        "paired_bootstrap_95ci": cis,
        "macro_4task_score": {"30_20_35_15": score_30, "40_25_20_15": score_40},
        "winning_mix": winning_mix,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "task_mix_comparison.json", out)
    return out


def score_stage4_adapter_comparison(
    *,
    winning_mix: str,
    winning_multitask_adapter: str,
    multitask_paths: dict[str, str],
    budget_a_paths: dict[str, str],
    budget_b_paths: dict[str, str],
    base_paths: dict[str, str],
    legacy_paths: dict[str, str],
    split_path: Path,
    eval_cfg_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Evaluate Budget A & Budget B per-task adapters vs winning multitask, compute negative transfer & router."""
    systems = {
        "gemma_base": base_paths,
        "e1_gemma3_ceoa": legacy_paths,
        "v2_multitask": multitask_paths,
        "budget_a_per_task": budget_a_paths,
        "budget_b_per_task": budget_b_paths,
    }
    scored = score_stage4_systems(systems=systems, split_path=split_path, eval_cfg_path=eval_cfg_path, out_dir=out_dir)
    pc = scored.pop("_per_case")

    cis = (
        _task_bootstrap_pairs(pc["v2_multitask"], pc["budget_a_per_task"], "v2_multitask", "budget_a_per_task")
        + _task_bootstrap_pairs(pc["v2_multitask"], pc["budget_b_per_task"], "v2_multitask", "budget_b_per_task")
        + _task_bootstrap_pairs(pc["e1_gemma3_ceoa"], pc["v2_multitask"], "e1_gemma3_ceoa", "v2_multitask")
    )

    def _primary_metric(sys_res: dict[str, Any], task: str) -> float:
        if task == "extraction":
            return float((sys_res.get("extraction") or {}).get("post_verifier", {}).get("accuracy_when_known", 0.0))
        if task == "qa":
            return float((sys_res.get("qa") or {}).get("correct_when_known", 0.0))
        if task == "summarization":
            return float((sys_res.get("summarization") or {}).get("gold_metrics", {}).get("fact_coverage", 0.0))
        return float((sys_res.get("uncertainty") or {}).get("appropriate_abstention", 0.0))

    runs_dir = out_dir / "runs"
    negative_transfer: dict[str, Any] = {}
    selected_adapters: dict[str, str | None] = {}
    selection_rationale: dict[str, dict[str, Any]] = {}

    for task in TASKS:
        mt_score = _primary_metric(scored["systems"]["v2_multitask"], task)
        a_score = _primary_metric(scored["systems"]["budget_a_per_task"], task)
        b_score = _primary_metric(scored["systems"]["budget_b_per_task"], task)
        candidates = [
            ("v2_multitask", mt_score, winning_multitask_adapter),
            (f"{task}_budget_a", a_score, f"adapters/v2/stage4_{task}_budget_a"),
            (f"{task}_budget_b", b_score, f"adapters/v2/stage4_{task}_budget_b"),
        ]
        # Prefer multitask on ties to avoid unnecessary adapter switching
        best_name, best_score, best_path = max(candidates, key=lambda x: (round(x[1], 4), 1 if x[0] == "v2_multitask" else 0))
        selected_adapters[task] = best_path
        selection_rationale[task] = {
            "selected": best_name,
            "adapter_path": best_path,
            "scores": {"v2_multitask": mt_score, "budget_a": a_score, "budget_b": b_score},
        }
        negative_transfer[task] = {
            "multitask": mt_score,
            "budget_a": a_score,
            "budget_a_minus_multitask": round(a_score - mt_score, 4),
            "budget_b": b_score,
            "budget_b_minus_multitask": round(b_score - mt_score, 4),
            "tokens_budget_a": _tokens_from_manifest(f"v2_stage4_{task}_budget_a", runs_dir),
            "tokens_budget_b": _tokens_from_manifest(f"v2_stage4_{task}_budget_b", runs_dir),
        }

    router = TaskAdapterRouter(selected_adapters)
    out = {
        **scored,
        "stage": "stage4_adapter_comparison",
        "winning_mix": winning_mix,
        "negative_transfer": negative_transfer,
        "selection_rationale": selection_rationale,
        "paired_bootstrap_95ci": cis,
        "router": router.to_dict(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "adapter_comparison.json", out)
    write_json(out_dir / "router_config.json", router.to_dict())
    manifest = create_run_manifest(
        run_id="stage4_adapter_comparison",
        stage="stage4",
        data_version=f"v2_stage4_{winning_mix}",
        split="tcga242_dev",
        output_dir=out_dir,
        seed=42,
        reproduction_command="PYTHONPATH=src .venv/bin/python -m evaluation.stage4_runner --score-adapters ...",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 preparation and evaluation.")
    parser.add_argument("--prep-40-25", action="store_true")
    parser.add_argument("--prep-winning-tasks", default="")
    parser.add_argument("--winning-mix", default="30_20_35_15")
    parser.add_argument("--apply-filter", action="store_true")
    args = parser.parse_args()

    if args.prep_40_25:
        res = prepare_filtered_mix_datasets(
            source_mix_dir=resolve_path("data/processed/v2/mix_40_25_20_15/mlx"),
            dest_dir=resolve_path("data/processed/v2/stage4_mix_40_25_20_15"),
            manifest_path=resolve_path("data/processed/manifest.jsonl"),
            filter_cfg_path=resolve_path("configs/v2/quality_filter.yaml"),
            apply_weighted_filter=args.apply_filter,
        )
        print(json.dumps(res, indent=2))
    if args.prep_winning_tasks:
        mix = args.winning_mix
        if mix == "30_20_35_15":
            # Split Stage 3 dataset into per-task dirs
            src_root = resolve_path(args.prep_winning_tasks)
            dst_root = resolve_path("data/processed/v2/stage4_winning_tasks")
            for sp in ("train", "valid", "test"):
                rows = list(iter_jsonl(src_root / f"{sp}.jsonl"))
                for t in TASKS:
                    write_jsonl(dst_root / t / f"{sp}.jsonl", iter(r for r in rows if r.get("task") == t))
            cfgs = write_stage4_sft_configs(winning_mix=mix, mix_data_root=Path("data/processed/v2/stage4_winning_tasks"))
        else:
            cfgs = write_stage4_sft_configs(winning_mix=mix, mix_data_root=Path("data/processed/v2/stage4_mix_40_25_20_15"))
        print(json.dumps(cfgs, indent=2))


if __name__ == "__main__":
    main()
