"""Score margin and invasion lines on TCGA-242.

These fields were not in the choice-format training set. The model picks a
line that is already in the report, or NONE. A phrase list is scored too.
TCGA-242 is an exam and is not used for training.

Example:
    python -m evaluation.polarity_tasks --config configs/llm_tasks.yaml --baseline
    python -m evaluation.polarity_tasks --config configs/llm_tasks.yaml --build
    python -m evaluation.polarity_tasks --config configs/llm_tasks.yaml --generate --execute --name gemma_choice --adapter adapters/e1_gemma3_choice
    python -m evaluation.polarity_tasks --config configs/llm_tasks.yaml --score --name gemma_choice
"""

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from data.extract import (
    LVI_INDETERMINATE,
    LVI_NEGATIVE,
    LVI_POSITIVE,
    MARGIN_INDETERMINATE,
    MARGIN_NEGATIVE,
    MARGIN_POSITIVE,
    PNI_INDETERMINATE,
    PNI_NEGATIVE,
    PNI_POSITIVE,
    extract_report,
)
from data.overlap import iter_benchmark_reports
from evaluation.benchmark import map_gold
from evaluation.llm_repair import parse_size_choice
from evaluation.tcga242_models import _gold_files
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

TASKS = ("margins", "lymphovascular_invasion", "perineural_invasion")
PATTERNS = {
    "margins": (
        ("present", MARGIN_POSITIVE),
        ("absent", MARGIN_NEGATIVE),
        ("indeterminate", MARGIN_INDETERMINATE),
    ),
    "lymphovascular_invasion": (
        ("present", LVI_POSITIVE),
        ("absent", LVI_NEGATIVE),
        ("indeterminate", LVI_INDETERMINATE),
    ),
    "perineural_invasion": (
        ("present", PNI_POSITIVE),
        ("absent", PNI_NEGATIVE),
        ("indeterminate", PNI_INDETERMINATE),
    ),
}
QUESTIONS = {
    "margins": "Which line is the resection margin result?",
    "lymphovascular_invasion": "Which line is the lymphovascular invasion result?",
    "perineural_invasion": "Which line is the perineural invasion result?",
}


def _collapse(text: str) -> str:
    return " ".join(text.split())


def polarity_candidates(task: str, report: str, limit: int = 6) -> list[dict]:
    """List explicit margin or invasion spans already in the report."""
    found = []
    for status, patterns in PATTERNS[task]:
        for pattern in patterns:
            for match in pattern.finditer(report):
                found.append({"status": status, "quotation": _collapse(match.group(0)), "start": match.start()})
    found.sort(key=lambda item: item["start"])
    unique = []
    seen = set()
    for item in found:
        if item["quotation"] in seen:
            continue
        seen.add(item["quotation"])
        unique.append({"status": item["status"], "quotation": item["quotation"]})
    return unique[:limit]


def phrase_polarity(task: str, report: str) -> dict:
    """Use one status when every listed span agrees. A conflict stays unknown."""
    statuses = {item["status"] for item in polarity_candidates(task, report, limit=12)}
    if len(statuses) == 1:
        status = next(iter(statuses))
        value = "involved" if task == "margins" and status == "present" else ("present" if status == "present" else None)
        return {"status": status, "value": value}
    return {"status": "unknown", "value": None}


def polarity_prompt(task: str, candidates: list[dict]) -> str:
    """Ask for one line number. The status is read from that line later."""
    lines = [f"{index}. {item['quotation']}" for index, item in enumerate(candidates, start=1)]
    if not lines:
        lines = ["No candidate."]
    return QUESTIONS[task] + "\nReply with one number, or NONE. Do not explain.\n" + "\n".join(lines)


def _prediction_from_status(task: str, status: str) -> dict:
    if status == "present" and task == "margins":
        return {"status": "present", "value": "involved"}
    if status == "present":
        return {"status": "present", "value": "present"}
    if status == "absent":
        return {"status": "absent", "value": None}
    return {"status": "unknown", "value": None}


def _reports(config: dict) -> dict:
    archive = resolve_path(config["benchmark_zip"])
    return {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive)}


def _rule_status(task: str, report: str) -> dict:
    extraction, _rules = extract_report(report)
    field = extraction.model_dump(mode="json")[task]
    return {"status": field["status"], "value": field.get("value")}


def score_predictions(config: dict, lookup: dict[str, dict], name: str) -> dict:
    """Score margin and invasion status against the TCGA-242 gold files."""
    import zipfile

    reports = _reports(config)
    stats = {task: {"n": 0, "known": 0, "known_correct": 0, "unknown": 0, "abstain": 0} for task in TASKS}
    scored = 0
    with zipfile.ZipFile(resolve_path(config["benchmark_zip"])) as archive:
        for filename, payload in tqdm(_gold_files(archive).items(), desc=f"Scoring {name}", unit="report"):
            gold = map_gold(payload)
            if gold is None or filename not in reports:
                continue
            scored += 1
            predicted = lookup.get(filename) or {}
            for task in TASKS:
                gold_field = gold[task]
                pred_field = predicted.get(task) or {"status": "unknown", "value": None}
                bucket = stats[task]
                bucket["n"] += 1
                if gold_field.get("status") == "unknown":
                    bucket["unknown"] += 1
                    bucket["abstain"] += int(pred_field.get("status") == "unknown")
                elif gold_field.get("status") in {"present", "absent"}:
                    bucket["known"] += 1
                    bucket["known_correct"] += int(pred_field.get("status") == gold_field.get("status"))
    fields = {}
    for task, bucket in stats.items():
        fields[task] = {
            "n": bucket["n"],
            "gold_known": bucket["known"],
            "status_when_known": _ratio(bucket["known_correct"], bucket["known"]),
            "gold_unknown": bucket["unknown"],
            "abstain_when_unknown": _ratio(bucket["abstain"], bucket["unknown"]),
        }
    summary = {"name": name, "n_scored": scored, "fields": fields}
    _store(config, name, summary)
    return summary


def _ratio(numerator: int, denominator: int):
    if not denominator:
        return None
    return round(numerator / denominator, 3)


def _store(config: dict, name: str, summary: dict) -> None:
    path = resolve_path(config.get("metrics_dir", "results/metrics")) / "polarity_tasks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing[name] = summary
    write_json(path, existing)


def baseline(config: dict) -> dict:
    """Score the current rules and the phrase list on the three polarity fields."""
    reports = _reports(config)
    rules = {}
    phrases = {}
    for filename, report in tqdm(reports.items(), desc="Scoring rules and phrases", unit="report"):
        text = report["text_normalized"]
        rules[filename] = {task: _rule_status(task, text) for task in TASKS}
        phrases[filename] = {task: phrase_polarity(task, text) for task in TASKS}
    rule_summary = score_predictions(config, rules, "rules")
    phrase_summary = score_predictions(config, phrases, "phrase")
    return {"rules": rule_summary["fields"], "phrase": phrase_summary["fields"]}


def build_prompts(config: dict, output_path: Path) -> dict:
    """Write one prompt per report and field that has at least one span."""
    reports = _reports(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for filename, report in tqdm(reports.items(), desc="Building polarity prompts", unit="report"):
            text = report["text_normalized"]
            for task in TASKS:
                candidates = polarity_candidates(task, text)
                if not candidates:
                    continue
                handle.write(
                    json.dumps(
                        {
                            "report_id": f"{filename}::{task}",
                            "task": task,
                            "filename": filename,
                            "patient_id": report.get("patient_id"),
                            "prompt": polarity_prompt(task, candidates),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
    return {"written": written, "output": str(output_path), "training_use": False}


def score_name(config: dict, predictions_path: Path, name: str) -> dict:
    """Apply model line choices. NONE and a missing prompt leave the field unknown."""
    reports = _reports(config)
    outputs = {}
    for record in iter_jsonl(predictions_path):
        outputs[record.get("report_id")] = record.get("output") or ""
    lookup = {}
    for filename, report in tqdm(reports.items(), desc=f"Applying {name}", unit="report"):
        text = report["text_normalized"]
        predicted = {}
        for task in TASKS:
            candidates = polarity_candidates(task, text)
            output = outputs.get(f"{filename}::{task}")
            if not candidates or output is None:
                predicted[task] = {"status": "unknown", "value": None}
                continue
            choice = parse_size_choice(output, len(candidates))
            if choice is None:
                predicted[task] = {"status": "unknown", "value": None}
            else:
                predicted[task] = _prediction_from_status(task, candidates[choice]["status"])
        lookup[filename] = predicted
    return score_predictions(config, lookup, name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score margin and invasion choices on TCGA-242.")
    parser.add_argument("--config", default="configs/llm_tasks.yaml")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--name", default="gemma_choice")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--limit", type=int, default=2000)
    args = parser.parse_args()
    config = load_config(args.config)
    directory = resolve_path(config.get("prompts_dir", "results/predictions"))
    prompts = directory / "tcga242_polarity_choice.jsonl"
    predictions = directory / f"tcga242_polarity_{args.name}.jsonl"
    if args.baseline:
        print(json.dumps(baseline(config)))
    if args.build:
        print(json.dumps(build_prompts(config, prompts)))
    if args.generate:
        from training.inference import generate_records

        status = generate_records(
            config,
            prompts,
            predictions,
            limit=args.limit,
            execute=args.execute,
            adapter_path=args.adapter or None,
        )
        print(json.dumps({"name": args.name, "written": status.get("written"), "failures": status.get("failures")}))
    if args.score:
        print(json.dumps(score_name(config, predictions, args.name)["fields"]))


if __name__ == "__main__":
    main()
