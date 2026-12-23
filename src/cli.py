"""Command line for the PathologySFT research pipeline.

Example:
    python -m cli inspect-env
    python -m cli pipeline --config configs/data.yaml
"""

import argparse
import json

from data.audit import audit_datasets
from data.build_dataset import generate_datasets
from data.generate_preferences import generate_preferences
from data.overlap import compute_overlap
from data.parse_reports import ingest_reports
from data.schema import export_json_schema
from data.split_reports import split_reports
from evaluation.benchmark import score_extractor_on_benchmark
from training.mlx_capabilities import probe
from training.train_dpo import cache_reference, train_dpo
from training.train_sft import train_sft
from utils.config import ROOT, load_config
from utils.logging import write_json


def _print(payload: dict) -> None:
    print(json.dumps(payload, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="PathologySFT local research pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect-env", help="Record hardware and MLX-LM capabilities.")
    inspect.add_argument("--output", default="results/environment.json")

    for name in ("ingest", "overlap", "split", "generate", "preferences", "audit", "pipeline"):
        command = sub.add_parser(name)
        command.add_argument("--config", default="configs/data.yaml")

    external = sub.add_parser("evaluate-external")
    external.add_argument("--config", default="configs/eval.yaml")

    sft = sub.add_parser("train-sft")
    sft.add_argument("--config", required=True)
    sft.add_argument("--execute", action="store_true")

    dpo = sub.add_parser("train-dpo", help="[DEPRECATED] Archived DPO trainer; see experiments/archived/dpo/WHY_NOT_USED.md.")
    dpo.add_argument("--config", default="experiments/archived/dpo/dpo.yaml")
    dpo.add_argument("--phase", choices=["cache-reference", "train"], required=True)
    dpo.add_argument("--execute", action="store_true")

    schema = sub.add_parser("export-schema")
    schema.add_argument("--output", default="data/schemas/pathology_extraction.schema.json")

    args = parser.parse_args()
    if args.command == "inspect-env":
        info = probe()
        write_json(ROOT / args.output, info)
        _print({"native_dpo": info["native_dpo"], "mlx_lm_version": info["mlx_lm_version"], "error": info["error"]})
        return
    if args.command == "export-schema":
        export_json_schema(ROOT / args.output)
        print(args.output)
        return
    if args.command == "train-sft":
        status = train_sft(load_config(args.config), execute=args.execute)
        _print({"executed": status["executed"], "reason": status.get("reason"), "returncode": status.get("returncode")})
        return
    if args.command == "train-dpo":
        config = load_config(args.config)
        if args.phase == "cache-reference":
            status = cache_reference(config, execute=args.execute)
        else:
            status = train_dpo(config, execute=args.execute)
        _print({"executed": status["executed"], "reason": status.get("reason"), "phase": args.phase})
        return
    if args.command == "evaluate-external":
        summary = score_extractor_on_benchmark(load_config(args.config))
        _print(
            {
                "macro_status_accuracy": summary["macro_status_accuracy"],
                "macro_value_accuracy": summary["macro_value_accuracy"],
                "n_scored": summary["n_scored"],
                "model_was_used": False,
            }
        )
        return

    config = load_config(args.config)
    if args.command == "ingest":
        _print(ingest_reports(config)["counts"])
    elif args.command == "overlap":
        summary = compute_overlap(config)
        _print({key: summary[key] for key in ("n_benchmark_reports_checked", "n_overlapping_patients", "n_hash_matches")})
    elif args.command == "split":
        _print(split_reports(config)["report_counts"])
    elif args.command == "generate":
        summary = generate_datasets(config)
        _print({"train_allocation": summary["train_allocation"], "rejected": summary["rejected"]})
    elif args.command == "preferences":
        _print(generate_preferences(config)["counts"])
    elif args.command == "audit":
        _print(audit_datasets(config))
    elif args.command == "pipeline":
        ingest = ingest_reports(config)
        overlap = compute_overlap(config)
        splits = split_reports(config)
        datasets = generate_datasets(config)
        preferences = generate_preferences(config)
        audit = audit_datasets(config)
        export_json_schema(ROOT / "data/schemas/pathology_extraction.schema.json")
        _print(
            {
                "ingest": ingest["counts"],
                "overlap_patients": overlap["n_overlapping_patients"],
                "splits": splits["report_counts"],
                "train_allocation": datasets["train_allocation"],
                "preference_counts": preferences["counts"],
                "audit_errors": audit["errors"],
            }
        )


if __name__ == "__main__":
    main()
