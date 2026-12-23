"""CLI for gold-label-only Harness2 tuning (TCGA-242 dev) + external eval (TCGA-242 test + HANCOCK)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flagit_pathology.categorization.ontology import load_ontology
from harness2_pathology.evaluator import evaluate_harness
from harness2_pathology.gold_eval import (
    evaluate_regex_on_gold,
    load_hancock_gold,
    split_tcga242_gold,
)
from harness2_pathology.harness_ops import load_harness
from harness2_pathology.improver import run_propose_probe_compose
from harness2_pathology.slm_backend import LocalMLXBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="Gold-label-only Harness2 benchmark (TCGA-242 + HANCOCK)")
    parser.add_argument("--executor-model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--editor-model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--dev-size", type=int, default=6, help="TCGA-242 gold dev size for Harness2 tuning")
    parser.add_argument("--test-limit", type=int, default=12, help="Held-out TCGA-242 gold test size (0=all remaining)")
    parser.add_argument("--hancock-limit", type=int, default=12, help="External HANCOCK eval size (0=all)")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-harness", default=None)
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip Propose-Probe-Compose and compare --seed-harness vs --best-harness directly",
    )
    parser.add_argument("--best-harness", default=None, help="Pre-tuned harness YAML when using --skip-tuning")
    parser.add_argument("--output-dir", default="harness2_pathology/runs/gold_eval")
    args = parser.parse_args()

    repo_root = Path.cwd()
    schema = load_ontology("common")
    seed_h = load_harness(Path(args.seed_harness) if args.seed_harness else None)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (dev_reports, dev_golds), (test_reports, test_golds) = split_tcga242_gold(
        repo_root / "data" / "raw" / "tcga242.zip",
        dev_size=args.dev_size,
        test_limit=args.test_limit,
        seed=args.seed,
    )
    hancock_reports, hancock_golds = load_hancock_gold(
        repo_root,
        limit=args.hancock_limit,
        seed=args.seed,
    )

    executor = LocalMLXBackend(args.executor_model, adapter_path=args.adapter_path)

    tuning_summary = None
    if args.skip_tuning:
        best_h = load_harness(Path(args.best_harness)) if args.best_harness else seed_h
    else:
        editor = (
            executor
            if args.editor_model == args.executor_model and not args.adapter_path
            else LocalMLXBackend(args.editor_model)
        )
        tuning_summary = run_propose_probe_compose(
            seed_h,
            dev_reports,
            schema,
            executor,
            editor,
            output_dir=out_dir / "tuning",
            k_steps=args.k,
            n_candidates=args.candidates,
            probe_labels=dev_golds,
            label_source="tcga242_gold",
            split_name="tcga242_gold_dev",
        )
        best_h = load_harness(out_dir / "tuning" / "best_harness.yaml")

    def eval_split(name: str, reports, golds) -> dict:
        regex_res = evaluate_regex_on_gold(
            reports,
            golds,
            schema,
            seed_h.target_variables,
            split_name=name,
        )
        seed_res = evaluate_harness(
            seed_h,
            reports,
            schema,
            executor,
            split_name=name,
            labels=golds,
            label_source="tcga242_gold",
        ).metrics.model_dump()
        best_res = (
            seed_res
            if best_h.harness_id == seed_h.harness_id
            else evaluate_harness(
                best_h,
                reports,
                schema,
                executor,
                split_name=name,
                labels=golds,
                label_source="tcga242_gold",
            ).metrics.model_dump()
        )
        return {
            "n_reports": len(reports),
            "regex": regex_res,
            "slm_seed": seed_res,
            "slm_best": best_res,
        }

    report = {
        "executor_model": args.executor_model,
        "editor_model": None if args.skip_tuning else args.editor_model,
        "adapter_path": args.adapter_path,
        "seed_harness_id": seed_h.harness_id,
        "best_harness_id": best_h.harness_id,
        "tuning_summary": tuning_summary,
        "tcga242_gold_test": eval_split("tcga242_gold_test", test_reports, test_golds),
        "hancock_external_gold": eval_split("hancock_external_gold", hancock_reports, hancock_golds),
    }
    (out_dir / "gold_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
