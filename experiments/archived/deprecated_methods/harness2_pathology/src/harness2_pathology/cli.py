"""CLI runner for 100% local SLM Harness2 experiments on pathology reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.contracts import PreprocessedReport
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.pipelines.benchmark import load_internal_split_subset, load_tcga242_gold
from harness2_pathology.evaluator import evaluate_harness
from harness2_pathology.harness_ops import load_harness
from harness2_pathology.improver import run_propose_probe_compose
from harness2_pathology.slm_backend import LocalMLXBackend


def _build_silver_labels(reports: list[PreprocessedReport], schema) -> list[dict[str, dict[str, Any]]]:
    rx = RegexExtractor()
    labels: list[dict[str, dict[str, Any]]] = []
    for rep in reports:
        preds = rx.extract(rep, schema)
        labels.append(
            {
                var: {
                    "value": p.value,
                    "status": p.status.value,
                }
                for var, p in preds.items()
            }
        )
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="100% local SLM Harness2 experiment")
    parser.add_argument(
        "--executor-model",
        default="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        help="Local cached MLX model for extraction",
    )
    parser.add_argument(
        "--editor-model",
        default="mlx-community/Qwen2.5-3B-Instruct-4bit",
        help="Local cached MLX model for Propose step (can equal executor-model)",
    )
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter for executor")
    parser.add_argument("--seed-harness", default=None, help="Path to seed harness YAML")
    parser.add_argument("--output-dir", default="harness2_pathology/runs/local_slm", help="Output directory")
    parser.add_argument("--k", type=int, default=2, help="Number of Propose-Probe-Compose steps")
    parser.add_argument("--candidates", type=int, default=2, help="Candidate edits proposed per step")
    parser.add_argument("--probe-size", type=int, default=8, help="Internal dev reports per probe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=["label_free", "internal_silver"],
        default="label_free",
        help="Scoring mode during Propose-Probe-Compose (never uses TCGA-242)",
    )
    parser.add_argument(
        "--eval-tcga242",
        action="store_true",
        help="After locking best harness, evaluate frozen seed vs best on TCGA-242 gold",
    )
    parser.add_argument("--tcga242-limit", type=int, default=0, help="Optional cap on TCGA-242 eval (0=all 242)")
    args = parser.parse_args()

    repo_root = Path.cwd()
    manifest_path = repo_root / "data" / "processed" / "manifest.jsonl"
    splits_path = repo_root / "data" / "processed" / "splits.jsonl"
    schema = load_ontology("common")
    seed_h = load_harness(Path(args.seed_harness) if args.seed_harness else None)

    splits = load_internal_split_subset(
        manifest_path,
        splits_path,
        max_train=max(args.probe_size, 10),
        max_test=max(args.probe_size, 10),
        max_heldout=10,
        seed=args.seed,
    )
    probe_reports = splits["train"][: args.probe_size]
    probe_labels = _build_silver_labels(probe_reports, schema) if args.mode == "internal_silver" else None
    label_source = "internal_silver" if args.mode == "internal_silver" else None

    executor = LocalMLXBackend(args.executor_model, adapter_path=args.adapter_path)
    editor = (
        executor
        if args.editor_model == args.executor_model and not args.adapter_path
        else LocalMLXBackend(args.editor_model)
    )

    out_dir = Path(args.output_dir)
    summary = run_propose_probe_compose(
        seed_h,
        probe_reports,
        schema,
        executor,
        editor,
        output_dir=out_dir,
        k_steps=args.k,
        n_candidates=args.candidates,
        probe_labels=probe_labels,
        label_source=label_source,
        split_name="internal_train_probe",
    )

    if args.eval_tcga242:
        zip_path = repo_root / "data" / "raw" / "tcga242.zip"
        gold_reports, gold_labels, _ = load_tcga242_gold(zip_path)
        if args.tcga242_limit > 0:
            gold_reports = gold_reports[: args.tcga242_limit]
            gold_labels = gold_labels[: args.tcga242_limit]
        best_h = load_harness(out_dir / "best_harness.yaml")
        seed_gold = evaluate_harness(
            seed_h,
            gold_reports,
            schema,
            executor,
            split_name="tcga242_gold_external",
            labels=gold_labels,
            label_source="tcga242_gold",
        )
        best_gold = evaluate_harness(
            best_h,
            gold_reports,
            schema,
            executor,
            split_name="tcga242_gold_external",
            labels=gold_labels,
            label_source="tcga242_gold",
        )
        summary["tcga242_eval"] = {
            "n_reports": len(gold_reports),
            "seed": seed_gold.metrics.model_dump(),
            "best": best_gold.metrics.model_dump(),
            "exact_match_delta": round(
                (best_gold.metrics.exact_match_rate or 0.0) - (seed_gold.metrics.exact_match_rate or 0.0), 4
            ),
            "composite_delta": round(best_gold.metrics.composite_score - seed_gold.metrics.composite_score, 4),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
