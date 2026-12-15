"""Choice tasks where a small model may help, scored against TCGA-242 gold.

Grade and node counts are often a list of spans, and the rules leave them unknown
when the spans disagree. The model only picks a line. A phrase baseline is scored
too, so a fine-tune is not credited for a lookup a pattern can do.

Example:
    python -m evaluation.llm_tasks --config configs/llm_tasks.yaml --task grade --baseline
    python -m evaluation.llm_tasks --config configs/llm_tasks.yaml --task grade --build
    python -m evaluation.llm_tasks --config configs/llm_tasks.yaml --task grade --generate --execute --name gemma_base
    python -m evaluation.llm_tasks --config configs/llm_tasks.yaml --task grade --generate --execute --name gemma_sft --adapter adapters/e1_gemma3
    python -m evaluation.llm_tasks --config configs/llm_tasks.yaml --task grade --score --name gemma_base
"""

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from data.extract import _grades, extract_report
from data.overlap import iter_benchmark_reports
from evaluation.benchmark import map_gold
from evaluation.llm_repair import _candidate_rank, parse_size_choice, size_candidates
from evaluation.tcga242_models import FIELDS, _gold_files, _score_lookup
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl

DIFF_GRADES = (
    ("3", re.compile(r"poorly\s+differentiated", re.I)),
    ("2", re.compile(r"moderately\s+differentiated", re.I)),
    ("1", re.compile(r"well[\s-]differentiated", re.I)),
)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def grade_candidates(report: str, limit: int = 6) -> list[dict]:
    """List grade spans, including differentiation words the numeric rules skip."""
    found = []
    for value, quote in _grades(report):
        found.append({"value": value, "quotation": _collapse(quote)})
    for value, pattern in DIFF_GRADES:
        for match in pattern.finditer(report):
            quote = _collapse(report[max(0, match.start() - 40) : match.end() + 30])
            found.append({"value": value, "quotation": quote})
    unique = []
    seen = set()
    for item in found:
        key = (item["value"], item["quotation"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    if len(unique) <= limit:
        return unique
    return unique[:limit]


def node_candidates(report: str, limit: int = 6) -> list[dict]:
    """List lymph-node counts, including 'N lymph nodes are negative'."""
    found = []
    patterns = (
        re.compile(r"(\d+)\s+of\s+(\d+)\s+lymph\s+nodes?[^.\n]{0,24}", re.I),
        re.compile(r"lymph\s+nodes?\s+(\d+)\s+of\s+(\d+)[^.\n]{0,24}", re.I),
        re.compile(r"(\d+)\s+lymph\s+nodes?\s+(?:are\s+|were\s+)?negative\b[^.\n]{0,24}", re.I),
    )
    for index, pattern in enumerate(patterns):
        for match in pattern.finditer(report):
            if index == 2:
                positive = 0
                examined = int(match.group(1))
            else:
                positive = int(match.group(1))
                examined = int(match.group(2))
            if examined < positive or examined > 80:
                continue
            status = "absent" if positive == 0 else "present"
            found.append(
                {
                    "status": status,
                    "value": 0 if positive == 0 else positive,
                    "examined": examined,
                    "quotation": _collapse(match.group(0)),
                }
            )
    unique = []
    seen = set()
    for item in found:
        if item["quotation"] in seen:
            continue
        seen.add(item["quotation"])
        unique.append(item)
    return unique[:limit]


def phrase_grade(report: str) -> dict | None:
    """Prefer one explicit grade, otherwise one differentiation phrase."""
    numeric = {value for value, _quote in _grades(report)}
    labeled = [
        value
        for value, quote in _grades(report)
        if re.search(r"nottingham|histologic|bloom|figo", quote, re.I)
    ]
    if len(set(labeled)) == 1:
        return {"status": "present", "value": labeled[0]}
    if len(numeric) == 1:
        return {"status": "present", "value": next(iter(numeric))}
    diffs = [value for value, pattern in DIFF_GRADES if pattern.search(report)]
    if not numeric and len(set(diffs)) == 1:
        return {"status": "present", "value": diffs[0]}
    return None


def phrase_nodes(report: str) -> dict | None:
    """Prefer the lymph-node line that examined the most nodes."""
    found = node_candidates(report, limit=12)
    if not found:
        return None
    best = max(found, key=lambda item: item["examined"])
    return {"status": best["status"], "value": best["value"]}


def phrase_size(report: str) -> dict | None:
    """Prefer a measurement whose nearby words name the tumor."""
    found = size_candidates(report)
    if not found:
        return None
    best = max(range(len(found)), key=lambda index: (_candidate_rank(found[index]["quotation"]), -index))
    return {"status": "present", "value": found[best]["value"]}


def choice_prompt(task: str, candidates: list[dict]) -> str:
    """Ask for the line number of one field. The value is read from that line later."""
    question = {
        "grade": "Which line is the histologic grade of the invasive tumor?",
        "nodes": "Which line is the total lymph-node result for the resection?",
        "size": "Which line is the tumor's own greatest size?",
    }[task]
    lines = [f"{index}. {item['quotation']}" for index, item in enumerate(candidates, start=1)]
    if not lines:
        lines = ["No candidate."]
    return question + "\nReply with one number, or NONE. Do not explain.\n" + "\n".join(lines)


def _rule_lookup(reports: dict) -> dict:
    lookup = {}
    for filename, report in reports.items():
        extraction, _rules = extract_report(report["text_normalized"])
        payload = extraction.model_dump(mode="json")
        lookup[filename] = {
            name: {"status": payload[name]["status"], "value": payload[name].get("value")} for name in FIELDS
        }
    return lookup


def apply_phrase(task: str, rules: dict, report: str) -> dict:
    """Fill a blank rule field from the phrase baseline. A present rule value stays."""
    predicted = {name: dict(rules[name]) for name in FIELDS}
    field = {"grade": "histologic_grade", "nodes": "lymph_nodes_positive", "size": "tumor_size"}[task]
    if predicted[field]["status"] == "present":
        return predicted
    picked = {"grade": phrase_grade, "nodes": phrase_nodes, "size": phrase_size}[task](report)
    if picked is not None:
        predicted[field] = picked
    return predicted


def apply_choice(task: str, rules: dict, report: str, output: str) -> dict:
    """Fill a blank rule field with the candidate the model selected."""
    predicted = {name: dict(rules[name]) for name in FIELDS}
    field = {"grade": "histologic_grade", "nodes": "lymph_nodes_positive", "size": "tumor_size"}[task]
    if predicted[field]["status"] == "present":
        return predicted
    candidates = {"grade": grade_candidates, "nodes": node_candidates, "size": size_candidates}[task](report)
    choice = parse_size_choice(output, len(candidates))
    if choice is None:
        return predicted
    picked = candidates[choice]
    predicted[field] = {"status": picked.get("status", "present"), "value": picked["value"]}
    return predicted


def _reports(config: dict) -> dict:
    archive = resolve_path(config["benchmark_zip"])
    return {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive)}


def score_lookup(config: dict, lookup: dict, name: str) -> dict:
    """Score one answer map on the human TCGA-242 annotations."""
    return _score_lookup(
        config,
        resolve_path(config["benchmark_zip"]),
        lookup,
        name,
        float(config.get("size_tolerance_cm", 0.15)),
        0,
        name,
    )


def baseline_lookup(config: dict, task: str) -> dict:
    """Apply the phrase baseline on top of the current rules."""
    reports = _reports(config)
    rules = _rule_lookup(reports)
    return {
        filename: apply_phrase(task, rules[filename], report["text_normalized"])
        for filename, report in reports.items()
    }


def choice_lookup(config: dict, task: str, predictions: Path) -> dict:
    """Apply model choices on top of the current rules."""
    reports = _reports(config)
    rules = _rule_lookup(reports)
    lookup = {}
    for record in iter_jsonl(predictions):
        report = reports.get(record.get("report_id"))
        if report is None or record["report_id"] not in rules:
            continue
        lookup[record["report_id"]] = apply_choice(
            task, rules[record["report_id"]], report["text_normalized"], record.get("output") or ""
        )
    return lookup


def build_choice_prompts(config: dict, task: str, output_path: Path) -> dict:
    """Write one short choice prompt per TCGA-242 report."""
    import zipfile

    reports = _reports(config)
    maker = {"grade": grade_candidates, "nodes": node_candidates, "size": size_candidates}[task]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(resolve_path(config["benchmark_zip"])) as archive, output_path.open("w", encoding="utf-8") as handle:
        for filename, payload in tqdm(_gold_files(archive).items(), desc=f"Building {task} prompts", unit="report"):
            report = reports.get(filename)
            if map_gold(payload) is None or report is None:
                continue
            text = report["text_normalized"]
            handle.write(
                json.dumps(
                    {
                        "report_id": filename,
                        "task": task,
                        "patient_id": report["patient_id"],
                        "prompt": choice_prompt(task, maker(text)),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    return {"written": written, "output": str(output_path), "training_use": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score small-model choice tasks on TCGA-242.")
    parser.add_argument("--config", default="configs/llm_tasks.yaml")
    parser.add_argument("--task", choices=["grade", "nodes", "size"], required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--name", default="gemma_base")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    config = load_config(args.config)
    directory = resolve_path(config.get("prompts_dir", "results/predictions"))
    prompts = directory / f"tcga242_{args.task}_choice.jsonl"
    predictions = directory / f"tcga242_{args.task}_{args.name}.jsonl"
    field = {"grade": "histologic_grade", "nodes": "lymph_nodes_positive", "size": "tumor_size"}[args.task]
    if args.baseline:
        summary = score_lookup(config, baseline_lookup(config, args.task), f"phrase_{args.task}")
        print(json.dumps({field: summary["fields"][field]["value_when_known"], "abstain": summary["fields"][field]["abstain_when_unknown"]}))
    if args.build:
        print(json.dumps(build_choice_prompts(config, args.task, prompts)))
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
        summary = score_lookup(config, choice_lookup(config, args.task, predictions), f"{args.task}_{args.name}")
        print(json.dumps({field: summary["fields"][field]["value_when_known"], "abstain": summary["fields"][field]["abstain_when_unknown"]}))


if __name__ == "__main__":
    main()
