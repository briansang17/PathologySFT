"""Compare summary systems on the internal test split.

The test references come from the repaired rule extractor. They are machine
labels, not clinician gold. TCGA-242 patients are already excluded from this
split. CEOA scoring, when requested later, is a separate process.

Example:
    python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --build
    python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --generate --execute --name gemma_base
    python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from tqdm import tqdm

from evaluation.ceoa_audit import extract_report_from_prompt, load_summary_outputs
from evaluation.narrative_tasks import SUMMARY_FIELDS, score_summary_lookup
from evaluation.summarization import score_summary_records
from training.inference import generate_records
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("internal_test_summaries")


def silver_gold(extraction: dict) -> dict:
    """Keep the status and value fields used by the narrative summary scorer."""
    gold = {}
    for name in SUMMARY_FIELDS:
        field = extraction.get(name) or {}
        gold[name] = {"status": field.get("status"), "value": field.get("value")}
    return gold


def build_prompts(config: dict) -> dict:
    """Write one internal-test summary prompt per test summarization row."""
    source = resolve_path(config["source_jsonl"])
    destination = resolve_path(config["prompts_path"])
    rows = []
    for record in tqdm(iter_jsonl(source), desc="Building internal-test summaries", unit="row"):
        if record.get("task") != "summarization":
            continue
        prompt = record.get("prompt") or ""
        rows.append(
            {
                "report_id": record.get("report_id"),
                "patient_id": record.get("patient_id"),
                "task": "summarization",
                "prompt": prompt,
                "reference": record.get("reference") or {},
                "text": extract_report_from_prompt(prompt),
            }
        )
    write_jsonl(destination, rows)
    snapshot = {key: value for key, value in config.items() if key != "_config_path"}
    snapshot_path = resolve_path(config.get("config_snapshot", "results/internal_test_summaries_resolved_config.yaml"))
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    LOGGER.info("Wrote %s internal-test summary prompts", len(rows))
    return {"prompts": len(rows), "path": str(destination), "training_use": False}


def load_cases(config: dict) -> list[dict]:
    """Load saved internal-test summary prompts and repaired rule references."""
    path = resolve_path(config["prompts_path"])
    cases = []
    for record in iter_jsonl(path):
        extraction = (record.get("reference") or {}).get("extraction") or {}
        cases.append(
            {
                "report_id": record.get("report_id"),
                "patient_id": record.get("patient_id"),
                "text": record.get("text") or extract_report_from_prompt(record.get("prompt") or ""),
                "gold": silver_gold(extraction),
                "reference": record.get("reference") or {},
                "prompt": record.get("prompt") or "",
            }
        )
    return cases


def prediction_path(config: dict, name: str) -> Path:
    """Return the prediction file for one named system."""
    return resolve_path(config["predictions_dir"]) / f"internal_test_summaries_{name}.jsonl"


def generate_system(config: dict, name: str, execute: bool, limit: int) -> dict:
    """Generate summaries for one configured system."""
    systems = {item["name"]: item for item in config.get("systems") or []}
    if name not in systems:
        raise ValueError(f"Unknown system: {name}")
    spec = systems[name]
    runtime = {
        "model": spec.get("model") or config["model"],
        "temperature": float(config.get("temperature", 0.0)),
        "max_tokens": int(config.get("summary_max_tokens", 160)),
    }
    return generate_records(
        runtime,
        resolve_path(config["prompts_path"]),
        prediction_path(config, name),
        limit=limit,
        execute=execute,
        adapter_path=spec.get("adapter_path"),
    )


def score_systems(config: dict) -> dict:
    """Score every saved system against the repaired rule references."""
    cases = load_cases(config)
    tolerance = float(config.get("size_tolerance_cm", 0.15))
    reports = {case["report_id"]: case["text"] for case in cases}
    stored = {
        "project_version": PROJECT_VERSION,
        "evaluation_kind": "repaired_rule_silver",
        "clinical_validity": False,
        "n_reports": len(cases),
        "notes": (
            "Internal-test summary references are repaired rule labels. "
            "They are not clinician gold and are not TCGA-242 expert labels."
        ),
        "systems": {},
    }
    for spec in config.get("systems") or []:
        name = spec["name"]
        path = prediction_path(config, name)
        if not path.exists():
            stored["systems"][name] = {"missing": str(path)}
            continue
        summaries = load_summary_outputs(path)
        records = []
        for case in cases:
            records.append(
                {
                    "report_id": case["report_id"],
                    "output": summaries.get(case["report_id"], ""),
                    "reference": case["reference"],
                }
            )
        stored["systems"][name] = {
            "silver_fact_coverage": score_summary_lookup(cases, summaries, tolerance),
            "reference_overlap": score_summary_records(records, reports),
            "prediction_path": str(path),
        }
    metrics_path = resolve_path(config["metrics_path"])
    write_json(metrics_path, stored)
    LOGGER.info("Wrote %s", metrics_path)
    return stored


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare internal-test summaries.")
    parser.add_argument("--config", default="configs/internal_test_summaries.yaml")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--name", default="gemma_base")
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.build:
        print(json.dumps(build_prompts(config)))
    if args.generate:
        status = generate_system(config, args.name, args.execute, args.limit)
        print(json.dumps({"name": args.name, "written": status.get("written"), "failures": status.get("failures"), "reason": status.get("reason")}))
    if args.score:
        summary = score_systems(config)
        compact = {
            name: {
                "fact_coverage": (payload.get("silver_fact_coverage") or {}).get("fact_coverage"),
                "rouge_l": (payload.get("reference_overlap") or {}).get("rouge_l"),
            }
            for name, payload in summary["systems"].items()
        }
        print(json.dumps(compact))


if __name__ == "__main__":
    main()
