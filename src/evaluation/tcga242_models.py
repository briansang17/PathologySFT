"""Score extraction models on the human TCGA-242 annotations.

TCGA-242 is an exam, not a training source. Prompts are written under
results/ and are never passed to the dataset builder.

Example:
    python -m evaluation.tcga242_models --config configs/eval.yaml --build
    python -m evaluation.tcga242_models --config configs/eval.yaml \\
        --generate --name gemma_base --model mlx-community/gemma-3-1b-it-qat-4bit
    python -m evaluation.tcga242_models --config configs/eval.yaml \\
        --score results/predictions/tcga242_gemma_base.jsonl --name gemma_base
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from data.extract import extract_report
from data.overlap import iter_benchmark_reports
from data.prompts import extraction_prompt
from evaluation.benchmark import _gold_files, _status_match, _value_match, map_gold
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

FIELDS = [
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
]


def build_benchmark_prompts(config: dict, output_path: Path) -> dict:
    """Write one extraction prompt per TCGA-242 report that has gold JSON."""
    archive_path = resolve_path(config["benchmark_zip"])
    reports = {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive_path)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    import zipfile

    with zipfile.ZipFile(archive_path) as archive, output_path.open("w", encoding="utf-8") as handle:
        gold = _gold_files(archive)
        for filename, payload in tqdm(gold.items(), desc="Building TCGA-242 prompts", unit="report"):
            mapped = map_gold(payload)
            report = reports.get(filename)
            if mapped is None or report is None:
                skipped += 1
                continue
            handle.write(
                json.dumps(
                    {
                        "report_id": filename,
                        "task": "extraction",
                        "patient_id": report["patient_id"],
                        "prompt": extraction_prompt(report["text_normalized"]),
                        "reference": json.dumps(mapped, ensure_ascii=False),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    summary = {
        "written": written,
        "skipped": skipped,
        "output": str(output_path),
        "training_use": False,
    }
    write_json(output_path.with_suffix(".status.json"), summary)
    return summary


def _blank_field() -> dict:
    return {"status": "unknown", "value": None}


def parse_extraction_output(text: str) -> dict:
    """Pull a JSON object out of a model completion. A failed parse is all unknown."""
    predicted = {name: _blank_field() for name in FIELDS}
    if not text:
        return predicted
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return predicted
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return predicted
    if not isinstance(payload, dict):
        return predicted
    for name in FIELDS:
        field = payload.get(name)
        if isinstance(field, dict) and field.get("status"):
            predicted[name] = {"status": field.get("status"), "value": field.get("value")}
    return predicted


def _new_stats() -> dict:
    return {
        "status_correct": 0,
        "value_correct": 0,
        "n": 0,
        "known": 0,
        "status_when_known": 0,
        "value_when_known": 0,
        "gold_unknown": 0,
        "abstain_when_unknown": 0,
    }


def score_named_predictions(config: dict, predictions_path: Path, name: str) -> dict:
    """Compare one prediction file with TCGA-242 gold, including known-only accuracy."""
    archive_path = resolve_path(config["benchmark_zip"])
    tolerance = float(config.get("size_tolerance_cm", 0.15))
    by_id = {}
    failures = 0
    for record in iter_jsonl(predictions_path):
        if record.get("error"):
            failures += 1
        by_id[record.get("report_id")] = parse_extraction_output(record.get("output") or "")
    return _score_lookup(config, archive_path, by_id, name, tolerance, failures, str(predictions_path))


def score_rules(config: dict) -> dict:
    """Score the current extractor on the same known-only definition as the models."""
    archive_path = resolve_path(config["benchmark_zip"])
    reports = {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive_path)}
    lookup = {}
    for filename, report in reports.items():
        extraction, _rules = extract_report(report["text_normalized"])
        payload = extraction.model_dump(mode="json")
        lookup[filename] = {name: payload[name] for name in FIELDS}
    return _score_lookup(
        config,
        archive_path,
        lookup,
        "rules",
        float(config.get("size_tolerance_cm", 0.15)),
        0,
        "extractor",
    )


def _score_lookup(config, archive_path, lookup, name, tolerance, failures, source) -> dict:
    """Accumulate status and value matches, with a separate score when gold is known."""
    import zipfile

    stats = {field: _new_stats() for field in FIELDS}
    scored = 0
    with zipfile.ZipFile(archive_path) as archive:
        gold = _gold_files(archive)
        for filename, payload in tqdm(gold.items(), desc=f"Scoring {name}", unit="report"):
            mapped = map_gold(payload)
            predicted = lookup.get(filename)
            if mapped is None or predicted is None:
                continue
            scored += 1
            for field in FIELDS:
                gold_field = mapped[field]
                pred_field = predicted.get(field) or _blank_field()
                bucket = stats[field]
                bucket["n"] += 1
                bucket["status_correct"] += int(_status_match(gold_field, pred_field))
                bucket["value_correct"] += int(_value_match(field, gold_field, pred_field, tolerance))
                if gold_field.get("status") == "unknown":
                    bucket["gold_unknown"] += 1
                    bucket["abstain_when_unknown"] += int(pred_field.get("status") == "unknown")
                else:
                    bucket["known"] += 1
                    bucket["status_when_known"] += int(_status_match(gold_field, pred_field))
                    bucket["value_when_known"] += int(_value_match(field, gold_field, pred_field, tolerance))
    fields = {}
    for field, bucket in stats.items():
        known = bucket["known"]
        unknown = bucket["gold_unknown"]
        fields[field] = {
            "n": bucket["n"],
            "status_accuracy": _ratio(bucket["status_correct"], bucket["n"]),
            "value_accuracy": _ratio(bucket["value_correct"], bucket["n"]),
            "gold_known": known,
            "status_when_known": _ratio(bucket["status_when_known"], known),
            "value_when_known": _ratio(bucket["value_when_known"], known),
            "gold_unknown": unknown,
            "abstain_when_unknown": _ratio(bucket["abstain_when_unknown"], unknown),
        }
    summary = {
        "name": name,
        "source": source,
        "n_scored": scored,
        "generation_failures": failures,
        "macro_value_when_known": _mean(fields, "value_when_known"),
        "fields": fields,
        "size_unit_assumption": "TCGA-242 tumor_size is treated as millimeters and divided by 10.",
    }
    _store(config, name, summary)
    return summary


def _ratio(numerator: int, denominator: int):
    if not denominator:
        return None
    return round(numerator / denominator, 3)


def _mean(fields: dict, key: str) -> float:
    values = [item[key] for item in fields.values() if item[key] is not None]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 3)


def _store(config: dict, name: str, summary: dict) -> None:
    """Keep every named exam in one JSON file so later runs can be compared."""
    metrics_dir = resolve_path(config.get("metrics_dir", "results/metrics"))
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / "tcga242_models.json"
    payload = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    payload[name] = summary
    write_json(path, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score models on TCGA-242 gold extraction.")
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--prompts", default="results/predictions/tcga242_prompts.jsonl")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", default="")
    parser.add_argument("--score-rules", action="store_true")
    parser.add_argument("--name", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    prompts = resolve_path(args.prompts)
    if args.build:
        print(json.dumps(build_benchmark_prompts(config, prompts)))
    if args.score_rules:
        summary = score_rules(config)
        print(json.dumps({"name": "rules", "macro_value_when_known": summary["macro_value_when_known"], "n": summary["n_scored"]}))
    if args.generate:
        if not args.name or not args.model:
            raise SystemExit("--generate needs --name and --model")
        from training.inference import generate_records

        output = resolve_path(f"results/predictions/tcga242_{args.name}.jsonl")
        run_config = dict(config)
        run_config["model"] = args.model
        status = generate_records(
            run_config,
            prompts,
            output,
            limit=1000,
            execute=args.execute,
            adapter_path=args.adapter or None,
        )
        print(json.dumps({"name": args.name, "executed": status.get("executed"), "written": status.get("written"), "failures": status.get("failures")}))
    if args.score:
        if not args.name:
            raise SystemExit("--score needs --name")
        summary = score_named_predictions(config, resolve_path(args.score), args.name)
        print(json.dumps({"name": args.name, "macro_value_when_known": summary["macro_value_when_known"], "n": summary["n_scored"]}))


if __name__ == "__main__":
    main()
