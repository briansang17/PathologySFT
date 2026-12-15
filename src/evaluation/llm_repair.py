"""Ask Gemma to correct rule misses, and keep a correction only with a real quote.

The model may fill a field the rules left unknown. It may not replace a field
the rules already marked present or absent. TCGA-242 is scored, never trained on.

Example:
    python -m evaluation.llm_repair --config configs/llm_repair.yaml --build
    python -m evaluation.llm_repair --config configs/llm_repair.yaml --generate --execute --limit 3
    python -m evaluation.llm_repair --config configs/llm_repair.yaml --generate --execute
    python -m evaluation.llm_repair --config configs/llm_repair.yaml --score
"""

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from data.extract import extract_report
from data.overlap import iter_benchmark_reports
from evaluation.benchmark import map_gold
from evaluation.tcga242_models import (
    FIELDS,
    _blank_field,
    _gold_files,
    _score_lookup,
)
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

REPAIR_FIELDS = (
    "tumor_size",
    "histologic_grade",
    "lymphovascular_invasion",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
)


def size_candidates(report_text: str, limit: int = 6) -> list[dict]:
    """List measurement spans the rules can miss when a report has several sizes."""
    pattern = re.compile(
        r"(\d+(?:\.\d+)?(?:\s*[x×]\s*\d+(?:\.\d+)?){0,2})\s*\.?\s*(cm|mm)\b",
        re.I,
    )
    found = []
    for match in pattern.finditer(report_text):
        before = report_text[max(0, match.start() - 40) : match.start()]
        if re.search(r"margin", before, re.I):
            continue
        unit = match.group(2).lower()
        dims = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", match.group(1))]
        if not dims:
            continue
        cm = round((max(dims) / 10.0) if unit == "mm" else max(dims), 2)
        quote = _collapse(report_text[max(0, match.start() - 50) : match.end() + 40])
        found.append({"value": cm, "quotation": quote})
    if len(found) <= limit:
        return found
    ranked = sorted(range(len(found)), key=lambda index: _candidate_rank(found[index]["quotation"]), reverse=True)
    chosen = sorted(ranked[:limit])
    return [found[index] for index in chosen]


def _candidate_rank(quote: str) -> int:
    """Prefer a span that talks about the tumor over a specimen or margin span."""
    score = 0
    if re.search(r"greatest|tumor size|tumour size|invasive component|size\s*[:=]", quote, re.I):
        score += 3
    if re.search(r"mass|tumor|tumour|carcinoma", quote, re.I):
        score += 1
    if re.search(r"aggregate|skin ellipse|fatty|mastectomy measuring|from the", quote, re.I):
        score -= 2
    return score


def repair_prompt(report_text: str, rule_payload: dict) -> str:
    """Ask Gemma to pick the tumor measurement from spans that are already in the report."""
    del rule_payload
    lines = [f"{index}. {item['quotation']}" for index, item in enumerate(size_candidates(report_text), start=1)]
    if not lines:
        lines = ["NONE"]
    return (
        "Which line is the tumor's own greatest size?\n"
        "Reply with one number, or NONE. Do not explain.\n"
        + "\n".join(lines)
    )


def parse_size_choice(text: str, count: int) -> int | None:
    """Read a 1-based choice from the first line. Out of range and NONE are rejected."""
    if not text or count < 1:
        return None
    first = text.strip().splitlines()[0]
    if re.search(r"\bNONE\b", first, re.I):
        return None
    match = re.search(r"\b(\d+)\b", first)
    if match is None:
        return None
    choice = int(match.group(1))
    if 1 <= choice <= count:
        return choice - 1
    return None


def build_repair_prompts(config: dict, output_path: Path) -> dict:
    """Write one repair prompt per TCGA-242 report that has gold JSON."""
    import zipfile

    archive_path = resolve_path(config["benchmark_zip"])
    reports = {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive_path)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with zipfile.ZipFile(archive_path) as archive, output_path.open("w", encoding="utf-8") as handle:
        for filename, payload in tqdm(_gold_files(archive).items(), desc="Building repair prompts", unit="report"):
            report = reports.get(filename)
            if map_gold(payload) is None or report is None:
                skipped += 1
                continue
            extraction, _rules = extract_report(report["text_normalized"])
            rule_payload = extraction.model_dump(mode="json")
            handle.write(
                json.dumps(
                    {
                        "report_id": filename,
                        "task": "repair",
                        "patient_id": report["patient_id"],
                        "prompt": repair_prompt(report["text_normalized"], rule_payload),
                        "reference": json.dumps(
                            {name: rule_payload[name] for name in REPAIR_FIELDS},
                            ensure_ascii=False,
                        ),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    summary = {"written": written, "skipped": skipped, "output": str(output_path), "training_use": False}
    write_json(output_path.with_suffix(".status.json"), summary)
    return summary


def _collapse(text: str) -> str:
    return " ".join(text.split())


def quote_in_report(report: str, quote: str) -> str | None:
    """Return the quotation when its words appear, in order, in the report."""
    if not isinstance(quote, str):
        return None
    cleaned = _collapse(quote.strip().strip('"'))
    if len(cleaned) < 6:
        return None
    if cleaned in report or cleaned in _collapse(report):
        return cleaned
    return None


def _number_in(value, quote: str) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    token = str(int(number)) if float(number).is_integer() else str(number)
    return re.search(rf"(?<!\d){re.escape(token)}(?!\d)", quote) is not None


def _grade_from_quote(quote: str, value) -> str | None:
    """Read a grade number from a quotation that already contains the word grade."""
    from data.extract import _grades

    found = _grades(quote)
    if len({item[0] for item in found}) == 1:
        return found[0][0]
    if _number_in(value, quote):
        try:
            number = int(float(value))
        except (TypeError, ValueError):
            return None
        if number in {1, 2, 3, 4}:
            return str(number)
    return None


def _size_from_quote(quote: str, value) -> float | None:
    """Read centimeters from a quotation. Aggregates and margin distances are ignored."""
    if re.search(r"in\s+aggregate|margin", quote, re.I):
        return None
    found = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*\.?\s*(cm|mm)\b", quote, re.I):
        number = float(match.group(1))
        cm = number / 10.0 if match.group(2).lower() == "mm" else number
        found.append(round(cm, 2))
    if not found:
        return None
    if value is not None:
        try:
            target = float(value)
        except (TypeError, ValueError):
            target = None
        if target is not None:
            for cm in found:
                if abs(cm - target) <= 0.15 or abs(cm - (target / 10.0)) <= 0.15:
                    return cm
    return max(found)


def grounded_field(report: str, field: str, proposed: dict) -> dict | None:
    """Keep a model field only when the quotation is in the report and supports it."""
    if not isinstance(proposed, dict):
        return None
    quote = quote_in_report(report, proposed.get("quotation") or proposed.get("evidence") or "")
    if quote is None:
        return None
    extracted, _rules = extract_report(quote)
    parsed = extracted.model_dump(mode="json")[field]
    if parsed["status"] in {"present", "absent"}:
        return {"status": parsed["status"], "value": parsed.get("value")}
    if proposed.get("status") != "present":
        return None
    if field == "tumor_size":
        size = _size_from_quote(quote, proposed.get("value"))
        if size is None:
            return None
        return {"status": "present", "value": size}
    if field == "histologic_grade" and re.search(r"grade", quote, re.I):
        grade = _grade_from_quote(quote, proposed.get("value"))
        if grade is None:
            return None
        return {"status": "present", "value": grade}
    if field in {"lymph_nodes_positive", "lymph_nodes_examined"} and _number_in(proposed.get("value"), quote):
        return {"status": "present", "value": int(float(proposed.get("value")))}
    if field == "lymphovascular_invasion" and re.search(r"invasion", quote, re.I):
        return {"status": "present", "value": "present"}
    return None


def parse_repair_output(text: str) -> dict:
    """Read five 'field: span' lines. JSON is accepted when the model returns that instead."""
    parsed = {name: {} for name in REPAIR_FIELDS}
    if not text:
        return parsed
    for name in REPAIR_FIELDS:
        match = re.search(rf"(?m)^{name}\s*:\s*(.+)$", text, re.I)
        if match is None:
            continue
        span = match.group(1).strip().strip('"').strip("'")
        if not span or span.upper() == "NONE" or span.lower() == "unknown":
            parsed[name] = {"status": "unknown", "quotation": None}
        else:
            parsed[name] = {"status": "present", "value": None, "quotation": span}
    if any(parsed[name].get("quotation") for name in REPAIR_FIELDS):
        return parsed
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return parsed
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return parsed
    if not isinstance(payload, dict):
        return parsed
    for name in REPAIR_FIELDS:
        field = payload.get(name)
        if isinstance(field, dict):
            parsed[name] = field
    return parsed


def merge_repair(rule_payload: dict, proposed: dict, report: str) -> dict:
    """Fill unknown rule fields with a grounded model answer. Committed rule fields stay."""
    merged = {name: {"status": rule_payload[name]["status"], "value": rule_payload[name].get("value")} for name in FIELDS}
    for name in REPAIR_FIELDS:
        if merged[name]["status"] in {"present", "absent"}:
            continue
        grounded = grounded_field(report, name, proposed.get(name) or {})
        if grounded is not None:
            merged[name] = grounded
    return merged


def llm_only(proposed: dict, report: str) -> dict:
    """Score the model by itself. Ungrounded fields are unknown, not the rule answer."""
    predicted = {name: _blank_field() for name in FIELDS}
    for name in REPAIR_FIELDS:
        grounded = grounded_field(report, name, proposed.get(name) or {})
        if grounded is not None:
            predicted[name] = grounded
    return predicted


def apply_size_choice(rule_payload: dict, report: str, output: str, override_present: bool) -> dict:
    """Replace tumor size with the measurement Gemma picked from the report's own spans."""
    predicted = {
        name: {"status": rule_payload[name]["status"], "value": rule_payload[name].get("value")}
        for name in FIELDS
    }
    if not override_present and predicted["tumor_size"]["status"] == "present":
        return predicted
    candidates = size_candidates(report)
    choice = parse_size_choice(output, len(candidates))
    if choice is None:
        return predicted
    predicted["tumor_size"] = {"status": "present", "value": candidates[choice]["value"]}
    return predicted


def score_repair(config: dict, predictions_path: Path) -> dict:
    """Score Gemma's size choice against TCGA-242, with and without overriding a rule size."""
    archive_path = resolve_path(config["benchmark_zip"])
    tolerance = float(config.get("size_tolerance_cm", 0.15))
    reports = {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive_path)}
    override = {}
    fill_only = {}
    failures = 0
    for record in iter_jsonl(predictions_path):
        if record.get("error"):
            failures += 1
        report = reports.get(record.get("report_id"))
        if report is None:
            continue
        extraction, _rules = extract_report(report["text_normalized"])
        rule_payload = extraction.model_dump(mode="json")
        text = report["text_normalized"]
        output = record.get("output") or ""
        override[record["report_id"]] = apply_size_choice(rule_payload, text, output, True)
        fill_only[record["report_id"]] = apply_size_choice(rule_payload, text, output, False)
    replaced = _score_lookup(
        config, archive_path, override, "gemma_size_choice", tolerance, failures, str(predictions_path)
    )
    filled = _score_lookup(
        config, archive_path, fill_only, "gemma_fills_unknown_size", tolerance, failures, str(predictions_path)
    )
    return {"gemma_size_choice": replaced, "gemma_fills_unknown_size": filled}


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair rule misses with a grounded Gemma pass.")
    parser.add_argument("--config", default="configs/llm_repair.yaml")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    config = load_config(args.config)
    prompts = resolve_path(config["prompts_path"])
    predictions = resolve_path(config["predictions_path"])
    if args.build:
        print(json.dumps(build_repair_prompts(config, prompts)))
    if args.generate:
        from training.inference import generate_records

        status = generate_records(
            config,
            prompts,
            predictions,
            limit=args.limit,
            execute=args.execute,
            adapter_path=None,
        )
        print(json.dumps({"executed": status.get("executed"), "written": status.get("written"), "failures": status.get("failures")}))
    if args.score:
        summary = score_repair(config, predictions)
        focus = {}
        for name, payload in summary.items():
            focus[name] = {
                field: payload["fields"][field]["value_when_known"]
                for field in REPAIR_FIELDS
            }
        print(json.dumps(focus))


if __name__ == "__main__":
    main()
