"""Reproducible local MLX runner for LLMExtractor baselines (E3-E6) on TCGA-242.

Runs standalone LLMExtractor experiments using locally cached MLX weights
(no network download required if weights are already in Hugging Face cache):
- E3_qwen25_15b_zeroshot: mlx-community/Qwen2.5-1.5B-Instruct-4bit
- E4_llama32_1b_zeroshot: mlx-community/Llama-3.2-1B-Instruct-4bit
- E5_gemma3_1b_zeroshot:  mlx-community/gemma-3-1b-it-qat-4bit
- E6_qwen25_3b_zeroshot:  mlx-community/Qwen2.5-3B-Instruct-4bit

Optionally runs a fine-tuned LoRA adapter if --adapter is passed.
Writes results to flagit_pathology/experiments/text_to_structured/results/llm_baselines.json
without modifying the CPU benchmark_summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.extraction.llm_extractor import LLMExtractor
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.pipelines.benchmark import (
    TCGA242_GOLD_VARS,
    _evaluate_predictions,
    load_tcga242_gold,
)

DEFAULT_BASELINES: list[tuple[str, str]] = [
    ("E3_qwen25_15b_zeroshot", "mlx-community/Qwen2.5-1.5B-Instruct-4bit"),
    ("E4_llama32_1b_zeroshot", "mlx-community/Llama-3.2-1B-Instruct-4bit"),
    ("E5_gemma3_1b_zeroshot", "mlx-community/gemma-3-1b-it-qat-4bit"),
    ("E6_qwen25_3b_zeroshot", "mlx-community/Qwen2.5-3B-Instruct-4bit"),
]


def _parse_models(spec: list[str] | None) -> list[tuple[str, str]]:
    if not spec:
        return DEFAULT_BASELINES
    parsed: list[tuple[str, str]] = []
    for item in spec:
        if "=" in item:
            exp_id, model_name = item.split("=", 1)
            parsed.append((exp_id.strip(), model_name.strip()))
        else:
            slug = item.split("/")[-1].replace("-", "_").lower()
            parsed.append((slug, item.strip()))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E3-E6 LLMExtractor baselines on TCGA-242 (MLX).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional list of exp_id=model_name entries (defaults to E3-E6 cached MLX models).",
    )
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path applied to a single model run.")
    parser.add_argument("--limit", type=int, default=20, help="Number of TCGA-242 reports to score (0 = all 242).")
    parser.add_argument(
        "--stratified-holdout",
        type=int,
        default=0,
        help="If >0, select N unseen stratified TCGA-242 gold reports (excluding first 5 dev reports) across major cancers.",
    )
    parser.add_argument("--include-regex", action="store_true", help="Also evaluate E0_regex on the exact same slice.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (>0 enables MLX sampler).")
    parser.add_argument("--prompt-voting", action="store_true", help="Run 3-prompt verifier-weighted majority voting.")
    parser.add_argument("--evidence-agent", action="store_true", help="Run 2-stage Qwen Evidence Finder + 3-prompt voting.")
    parser.add_argument("--rules-voter", action="store_true", help="Include E0_regex as an extra voter in prompt voting.")
    parser.add_argument("--output", default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    reports, golds, slices = load_tcga242_gold(repo_root / "data" / "raw" / "tcga242.zip")
    selected_ids: list[str] = []
    if args.stratified_holdout > 0:
        dev_ids = {r.report_id for r in reports[:5]}
        major_cats = ["breast", "colorectal", "esophagus", "liver", "stomach"]
        buckets: dict[str, list[int]] = {c: [] for c in major_cats}
        for i, r in enumerate(reports):
            if r.report_id not in dev_ids and r.cancer_type in buckets:
                buckets[r.cancer_type].append(i)
        picked: list[int] = []
        round_idx = 0
        while len(picked) < args.stratified_holdout:
            added = False
            for c in major_cats:
                if round_idx < len(buckets[c]) and len(picked) < args.stratified_holdout:
                    picked.append(buckets[c][round_idx])
                    added = True
            if not added:
                break
            round_idx += 1
        reports = [reports[i] for i in picked]
        golds = [golds[i] for i in picked]
        slices = [slices[i] for i in picked]
        selected_ids = [r.report_id for r in reports]
        print(f"Selected stratified holdout n={len(reports)}: {[(r.report_id, r.cancer_type) for r in reports]}", flush=True)
    elif args.limit > 0:
        reports = reports[: args.limit]
        golds = golds[: args.limit]
        slices = slices[: args.limit]
        selected_ids = [r.report_id for r in reports]

    schema = load_ontology("common")
    baselines = _parse_models(args.models)
    results: dict[str, Any] = {}

    if args.include_regex:
        rx = RegexExtractor()
        t0 = time.perf_counter()
        rx_preds = [rx.extract(r, schema) for r in reports]
        dt = time.perf_counter() - t0
        rx_metrics = _evaluate_predictions(
            "E0_regex",
            reports,
            golds,
            rx_preds,
            slices,
            TCGA242_GOLD_VARS,
            schema,
            validate_and_route=True,
            latency_s=dt,
        )
        results["E0_regex"] = rx_metrics
        agg = rx_metrics["extraction"]["aggregate"]
        print(
            f"\n=== E0_regex (same n={len(reports)}) ===\n"
            f"  EM={agg['exact_match']:.4f} StatusAcc={agg['status_accuracy']:.4f} "
            f"MacroF1={agg['macro_f1_mean']:.4f} EvPrec={rx_metrics['evidence']['evidence_precision']} "
            f"ECE={rx_metrics['calibration']['ece']} ms/rpt={rx_metrics['latency_ms_per_report']:.2f}",
            flush=True,
        )

    out_path = Path(args.output) if args.output else (
        repo_root / "flagit_pathology" / "experiments" / "text_to_structured" / "results" / "llm_baselines.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    regex_ext = RegexExtractor() if args.rules_voter else None

    for exp_id, model_name in baselines:
        if args.evidence_agent:
            run_label = f"{exp_id}_ev_agent_vote3"
        elif args.prompt_voting:
            run_label = f"{exp_id}_vote3"
        else:
            run_label = exp_id
        if args.rules_voter and (args.prompt_voting or args.evidence_agent):
            run_label += "_plus_rules"
        print(f"\n=== Running {run_label} ({model_name}) on n={len(reports)} (temp={args.temperature}) ===", flush=True)
        llm = LLMExtractor(
            model_name=model_name,
            backend="mlx",
            adapter_path=args.adapter,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        t0 = time.perf_counter()
        try:
            preds = []
            vote_stats: list[dict[str, Any]] = []
            for idx, r in enumerate(reports, 1):
                rt0 = time.perf_counter()
                if args.evidence_agent:
                    extras = [regex_ext.extract(r, schema)] if regex_ext is not None else None
                    p, st = llm.extract_with_evidence_agent_voting(
                        r,
                        schema,
                        target_variables=TCGA242_GOLD_VARS,
                        extra_voters=extras,
                    )
                    preds.append(p)
                    vote_stats.append(st)
                    print(
                        f"  [{idx}/{len(reports)}] {r.report_id} ({time.perf_counter() - rt0:.1f}s) "
                        f"ev_vars={st['evidence_vars_found']}/{len(TCGA242_GOLD_VARS)} valid_voters={st['valid_json_voters']}/{st['n_prompt_voters']}",
                        flush=True,
                    )
                elif args.prompt_voting:
                    extras = [regex_ext.extract(r, schema)] if regex_ext is not None else None
                    p, st = llm.extract_with_prompt_voting(
                        r,
                        schema,
                        target_variables=TCGA242_GOLD_VARS,
                        extra_voters=extras,
                    )
                    preds.append(p)
                    vote_stats.append(st)
                    print(
                        f"  [{idx}/{len(reports)}] {r.report_id} ({time.perf_counter() - rt0:.1f}s) "
                        f"valid_voters={st['valid_json_voters']}/{st['n_prompt_voters']}",
                        flush=True,
                    )
                else:
                    preds.append(llm.extract_fields(r, schema, target_variables=TCGA242_GOLD_VARS))
                    print(f"  [{idx}/{len(reports)}] {r.report_id} ({time.perf_counter() - rt0:.1f}s)", flush=True)
            dt = time.perf_counter() - t0
            metrics = _evaluate_predictions(
                run_label,
                reports,
                golds,
                preds,
                slices,
                TCGA242_GOLD_VARS,
                schema,
                validate_and_route=True,
                latency_s=dt,
            )
            if vote_stats:
                metrics["vote_stats"] = vote_stats
            results[run_label] = metrics
            agg = metrics["extraction"]["aggregate"]
            print(
                f"  EM={agg['exact_match']:.4f} "
                f"StatusAcc={agg['status_accuracy']:.4f} "
                f"MacroF1={agg['macro_f1_mean']:.4f} "
                f"EvPrec={metrics['evidence']['evidence_precision']} "
                f"ECE={metrics['calibration']['ece']} "
                f"ms/rpt={metrics['latency_ms_per_report']:.1f}",
                flush=True,
            )
        except Exception as exc:  # pragma: no cover - runtime safety for missing weights/OOM
            print(f"  ERROR: {type(exc).__name__}: {exc}", flush=True)
            results[run_label] = {"experiment": run_label, "model_name": model_name, "error": f"{type(exc).__name__}: {exc}"}

        # Save incrementally after each model finishes
        payload = {
            "n_reports": len(reports),
            "selected_ids": selected_ids,
            "limit_arg": args.limit,
            "stratified_holdout": args.stratified_holdout,
            "max_tokens": args.max_tokens,
            "adapter": args.adapter,
            "variables": TCGA242_GOLD_VARS,
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
