"""Score the choice adapter on the internal test split.

The test patients were not in train or validation. The target line is the same
rule used to build the training rows, so this checks whether that habit
generalizes. It is not a human exam. TCGA-242 is not read here.

Example:
    python -m evaluation.choice_heldout --config configs/choice_heldout.yaml --build
    python -m evaluation.choice_heldout --config configs/choice_heldout.yaml --generate --execute
    python -m evaluation.choice_heldout --config configs/choice_heldout.yaml --score
"""

import argparse
import json
import re

from tqdm import tqdm

from data.choice_sft import TASKS, choice_example
from evaluation.llm_repair import parse_size_choice
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json


def build_split_prompts(config: dict) -> dict:
    """Write one choice prompt per test report and task. This file is not for training."""
    split_name = config.get("split", "test")
    split_of = {row["report_id"]: row["split"] for row in iter_jsonl(resolve_path(config["splits_path"]))}
    output_path = resolve_path(config["prompts_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    reports = 0
    by_task = {task: 0 for task in TASKS}
    with output_path.open("w", encoding="utf-8") as handle:
        for report in tqdm(iter_jsonl(resolve_path(config["manifest_path"])), desc="Building test choice rows", unit="report"):
            if split_of.get(report["report_id"]) != split_name:
                continue
            reports += 1
            text = report["text_normalized"]
            for task in TASKS:
                example = choice_example(task, text)
                if example is None:
                    continue
                example["report_id"] = f"{report['report_id']}::{task}"
                example["patient_id"] = report.get("patient_id")
                example["split"] = split_name
                example["n_lines"] = sum(1 for line in example["prompt"].splitlines() if re.match(r"\d+\. ", line))
                handle.write(json.dumps(example, ensure_ascii=False) + "\n")
                written += 1
                by_task[task] += 1
    summary = {
        "reports": reports,
        "rows": written,
        "tasks": by_task,
        "split": split_name,
        "output": str(output_path),
        "training_use": False,
    }
    write_json(output_path.with_suffix(".status.json"), summary)
    return summary


def _reply(output: str, n_lines: int) -> str:
    first = (output or "").strip().splitlines()
    head = first[0] if first else ""
    if re.search(r"\bNONE\b", head, re.I):
        return "NONE"
    choice = parse_size_choice(output or "", n_lines)
    if choice is None:
        return "INVALID"
    return str(choice + 1)


def _ratio(numerator: int, denominator: int):
    if not denominator:
        return None
    return round(numerator / denominator, 3)


def score_predictions(config: dict) -> dict:
    """Compare each reply with the rule line number, plus an always-line-1 baseline."""
    prompts = {row["report_id"]: row for row in iter_jsonl(resolve_path(config["prompts_path"]))}
    predictions = resolve_path(config["predictions_path"])
    buckets = {
        task: {"n": 0, "match": 0, "always_one": 0, "invalid": 0, "single_line": 0}
        for task in TASKS
    }
    failures = 0
    seen = 0
    for record in tqdm(iter_jsonl(predictions), desc="Scoring test choices", unit="row"):
        row = prompts.get(record.get("report_id"))
        if row is None:
            continue
        seen += 1
        if record.get("error"):
            failures += 1
        task = row["task"]
        bucket = buckets[task]
        bucket["n"] += 1
        n_lines = int(row.get("n_lines") or 1)
        bucket["single_line"] += int(n_lines == 1)
        bucket["always_one"] += int(row["completion"] == "1")
        reply = _reply(record.get("output") or "", n_lines)
        bucket["invalid"] += int(reply == "INVALID")
        bucket["match"] += int(reply == row["completion"])
    fields = {}
    for task, bucket in buckets.items():
        fields[task] = {
            "n": bucket["n"],
            "line_match": _ratio(bucket["match"], bucket["n"]),
            "always_line_1": _ratio(bucket["always_one"], bucket["n"]),
            "single_line_share": _ratio(bucket["single_line"], bucket["n"]),
            "invalid": bucket["invalid"],
        }
    total = sum(bucket["n"] for bucket in buckets.values())
    matched = sum(bucket["match"] for bucket in buckets.values())
    summary = {
        "split": config.get("split", "test"),
        "rows_scored": seen,
        "generation_failures": failures,
        "line_match": _ratio(matched, total),
        "fields": fields,
        "target": "rule line number on reports held out of training",
        "adapter_path": config.get("adapter_path"),
    }
    path = resolve_path(config["metrics_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score choice lines on the internal test split.")
    parser.add_argument("--config", default="configs/choice_heldout.yaml")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int, default=20000)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.build:
        print(json.dumps(build_split_prompts(config)))
    if args.generate:
        from training.inference import generate_records

        status = generate_records(
            config,
            resolve_path(config["prompts_path"]),
            resolve_path(config["predictions_path"]),
            limit=args.limit,
            execute=args.execute,
            adapter_path=config.get("adapter_path"),
        )
        print(json.dumps({"written": status.get("written"), "failures": status.get("failures")}))
    if args.score:
        print(json.dumps(score_predictions(config)))


if __name__ == "__main__":
    main()
