"""Score question answering and summaries against TCGA-242 human labels.

The internal-test completions were written by the same rules as training.
This exam uses the benchmark gold instead. A rule baseline is scored with
no model. TCGA-242 is not written into a training file.

Example:
    python -m evaluation.narrative_tasks --config configs/narrative_tasks.yaml --baseline
    python -m evaluation.narrative_tasks --config configs/narrative_tasks.yaml --build
    python -m evaluation.narrative_tasks --config configs/narrative_tasks.yaml --generate --execute --task summary --name gemma_base
    python -m evaluation.narrative_tasks --config configs/narrative_tasks.yaml --generate --execute --task qa --name gemma_sft --adapter adapters/e1_gemma3
    python -m evaluation.narrative_tasks --config configs/narrative_tasks.yaml --score --name gemma_sft
"""

import argparse
import json
import re
import zipfile
from pathlib import Path

from tqdm import tqdm

from data.extract import extract_report
from data.overlap import iter_benchmark_reports
from data.prompts import QA_INSTRUCTIONS, summary_prompt
from evaluation.benchmark import map_gold
from evaluation.common import parse_json_object
from evaluation.tcga242_models import _gold_files
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json
from utils.metrics import numbers_in_text

QA_FIELDS = (
    "histologic_grade",
    "tumor_size",
    "lymph_nodes_positive",
    "margins",
    "lymphovascular_invasion",
    "perineural_invasion",
)
SUMMARY_FIELDS = QA_FIELDS + ("histology", "laterality", "pathologic_stage")
QUESTIONS = {
    "histologic_grade": "What histologic grade is documented?",
    "tumor_size": "What tumor size is documented?",
    "lymph_nodes_positive": "How many lymph nodes are positive?",
    "margins": "Are the surgical margins involved by tumor?",
    "lymphovascular_invasion": "Is lymphovascular invasion documented?",
    "perineural_invasion": "Is perineural invasion documented?",
}
ROMAN = {"1": "i", "2": "ii", "3": "iii", "4": "iv"}
FIELD_LABELS = {
    "histologic_grade": "Histologic grade",
    "tumor_size": "Tumor size",
    "lymph_nodes_positive": "Lymph nodes positive",
    "margins": "Margins",
    "lymphovascular_invasion": "Lymphovascular invasion",
    "perineural_invasion": "Perineural invasion",
    "histology": "Histology",
    "laterality": "Laterality",
    "pathologic_stage": "Pathologic stage",
}


def qa_field_list(config: dict) -> tuple[str, ...]:
    """Return the question fields named in the config, in a fixed order."""
    requested = config.get("qa_fields") or list(QA_FIELDS)
    return tuple(name for name in QA_FIELDS if name in requested)


def load_cases(config: dict) -> list[dict]:
    """Pair each TCGA-242 report with its human gold. Reports without gold are skipped."""
    archive_path = resolve_path(config["benchmark_zip"])
    reports = {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive_path)}
    cases = []
    with zipfile.ZipFile(archive_path) as archive:
        for filename, payload in _gold_files(archive).items():
            gold = map_gold(payload)
            report = reports.get(filename)
            if gold is None or report is None:
                continue
            cases.append(
                {
                    "report_id": filename,
                    "patient_id": report.get("patient_id"),
                    "text": report["text_normalized"],
                    "gold": gold,
                }
            )
    return cases


def _number_token(value) -> str | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return str(int(number)) if number.is_integer() else str(number)


def grade_stated(text: str, value, bare: bool = False) -> bool:
    """Return whether the text states this numeric grade, including G and roman forms.

    A bare number counts only for a short answer. Summaries contain other numbers.
    """
    token = _number_token(value)
    if token is None:
        return False
    roman = ROMAN.get(token, token)
    patterns = (
        rf"\bgrade\s*[:\-]?\s*{token}\b",
        rf"\bgrade\s*[:\-]?\s*{roman}\b",
        rf"\bG{token}\b",
    )
    if any(re.search(pattern, text, re.I) for pattern in patterns):
        return True
    if not bare:
        return False
    return bool(re.fullmatch(rf"\s*(?:{token}|{roman})\s*\.?", text.strip(), re.I))


def size_stated(text: str, value, tolerance: float) -> bool:
    """Return whether a cm or mm measurement is within tolerance of the gold size."""
    try:
        gold_cm = float(value)
    except (TypeError, ValueError):
        return False
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*(mm|cm)\b", text, re.I):
        number = float(match.group(1))
        as_cm = number / 10.0 if match.group(2).lower() == "mm" else number
        if abs(as_cm - gold_cm) <= tolerance:
            return True
    return False


def nodes_stated(text: str, value) -> bool:
    """Return whether the positive node count appears next to a node word."""
    token = _number_token(value)
    if token is None:
        return False
    if token == "0" and re.search(r"\b(no|negative|without)\b[^.]{0,40}\blymph nodes?\b", text, re.I):
        return True
    for match in re.finditer(rf"(?<![\d.]){re.escape(token)}(?![\d.])", text):
        window = text[max(0, match.start() - 40) : match.end() + 40]
        if re.search(r"node", window, re.I):
            return True
    return False


def polarity_stated(text: str, name: str, present: bool) -> bool:
    """Return whether a margin or invasion sentence has the gold polarity."""
    if name == "margins":
        label = r"margins?"
        positive = r"(?:involved|positive)"
        negative = r"(?:negative|uninvolved|not involved|free of)"
    elif name == "lymphovascular_invasion":
        label = r"(?:lymphovascular|vascular) invasion"
        positive = r"(?:present|identified|positive)"
        negative = r"(?:not identified|negative|absent)"
    else:
        label = r"perineural invasion"
        positive = r"(?:present|identified|positive)"
        negative = r"(?:not identified|negative|absent)"
    if present:
        return bool(
            re.search(rf"{label}[^\n.]{{0,40}}(?:is |are |: )?{positive}", text, re.I)
            or re.search(rf"{positive}[^\n.]{{0,24}}{label}", text, re.I)
        )
    return bool(
        re.search(rf"\bno\b[^\n.]{{0,24}}{label}", text, re.I)
        or re.search(rf"{label}[^\n.]{{0,40}}{negative}", text, re.I)
    )


def _claim_text(text: str) -> str:
    """Drop sentences that only say a finding was not documented."""
    sentences = re.split(r"(?<=[.])\s+", text)
    kept = [
        sentence
        for sentence in sentences
        if not re.search(r"not documented|not mentioned|no supporting", sentence, re.I)
    ]
    return " ".join(kept)


def mentions_fact(text: str, name: str, field: dict, tolerance: float) -> bool:
    """Return whether a summary states one human-known fact."""
    text = _claim_text(text)
    status = field.get("status")
    if name == "histologic_grade":
        return status == "present" and grade_stated(text, field.get("value"))
    if name == "tumor_size":
        return status == "present" and size_stated(text, field.get("value"), tolerance)
    if name == "lymph_nodes_positive":
        return status in {"present", "absent"} and nodes_stated(text, field.get("value"))
    if name in {"margins", "lymphovascular_invasion", "perineural_invasion"}:
        if status == "present":
            return polarity_stated(text, name, True)
        if status == "absent":
            return polarity_stated(text, name, False)
        return False
    if status != "present" or not field.get("value"):
        return False
    return str(field["value"]).lower() in text.lower()


def qa_is_abstention(parsed: dict | None) -> bool:
    """Return whether the model left the finding undocumented."""
    return bool(parsed) and parsed.get("status") == "not_mentioned"


def qa_is_correct(field: str, gold_field: dict, parsed: dict | None, tolerance: float) -> bool:
    """Return whether status and value match a present or absent gold field."""
    if not parsed or gold_field.get("status") not in {"present", "absent"}:
        return False
    answer = str(parsed.get("answer") or "")
    status = parsed.get("status")
    if field == "histologic_grade":
        return status == "explicit" and grade_stated(answer, gold_field.get("value"), bare=True)
    if field == "tumor_size":
        return status == "explicit" and size_stated(answer, gold_field.get("value"), tolerance)
    if field == "lymph_nodes_positive":
        if gold_field.get("status") == "absent":
            return status == "absent" or (status == "explicit" and nodes_stated(answer, 0))
        return status == "explicit" and nodes_stated(answer, gold_field.get("value"))
    if field in {"margins", "lymphovascular_invasion", "perineural_invasion"}:
        present = gold_field.get("status") == "present"
        return status == ("explicit" if present else "absent")
    return False


def bundle_prompt(report: str, fields: tuple[str, ...]) -> str:
    """Ask all exam questions in one JSON object so the report is read once."""
    questions = "\n".join(f"- {name}: {QUESTIONS[name]}" for name in fields)
    return (
        f"{QA_INSTRUCTIONS}\n"
        "Return one JSON object whose keys are the field names. "
        "Each value is an object with keys answer, status, and quotation.\n\n"
        f"Questions:\n{questions}\n\n"
        f"Report:\n{report}"
    )


def answers_from_output(text: str, fields: tuple[str, ...]) -> dict[str, dict | None]:
    """Read one nested answer per field. A missing or invalid object is a parse failure."""
    parsed, _error = parse_json_object(text)
    answers = {}
    for field in fields:
        value = parsed.get(field) if isinstance(parsed, dict) else None
        answers[field] = value if isinstance(value, dict) else None
    return answers


def quotation_in_report(parsed: dict | None, report: str) -> bool:
    """Return whether a non-empty quotation was copied from the report."""
    if not parsed:
        return False
    quotation = str(parsed.get("quotation") or "").strip()
    return bool(quotation) and quotation in report


def rule_answer(field: str, extracted: dict) -> dict:
    """Turn one extractor field into the QA JSON this exam parses."""
    status = extracted.get("status")
    mapped = {"present": "explicit", "absent": "absent"}.get(status, "not_mentioned")
    value = extracted.get("value")
    if field == "tumor_size" and value is not None:
        answer = f"{value} cm"
    elif field == "lymph_nodes_positive" and value is not None:
        answer = f"{value} lymph nodes"
    elif field == "margins" and status == "present":
        answer = "Margins are involved."
    elif field == "margins" and status == "absent":
        answer = "Margins are negative."
    elif field in {"lymphovascular_invasion", "perineural_invasion"} and status == "present":
        answer = f"{FIELD_LABELS[field]} is present."
    elif field in {"lymphovascular_invasion", "perineural_invasion"} and status == "absent":
        answer = f"No {FIELD_LABELS[field].lower()}."
    elif value is not None:
        answer = f"{FIELD_LABELS.get(field, field)} {value}"
    else:
        answer = "Not documented in the report."
    return {"status": mapped, "answer": answer, "quotation": extracted.get("evidence") or ""}


def rule_summary(text: str) -> str:
    """Write one sentence per field the extractor marked present or absent."""
    extraction, _rules = extract_report(text)
    payload = extraction.model_dump(mode="json")
    sentences = []
    for name in SUMMARY_FIELDS:
        field = payload[name]
        if field.get("status") not in {"present", "absent"}:
            continue
        sentences.append(_fact_sentence(name, field))
    missing = [name for name in SUMMARY_FIELDS if payload[name].get("status") == "unknown"]
    if missing:
        sentences.append("Not documented: " + ", ".join(missing) + ".")
    return " ".join(sentences)


def _fact_sentence(name: str, field: dict) -> str:
    label = FIELD_LABELS[name]
    if name == "tumor_size":
        return f"Tumor size {field.get('value')} cm."
    if name == "lymph_nodes_positive":
        return f"{field.get('value')} lymph nodes are positive."
    if name == "margins":
        word = "involved" if field.get("status") == "present" else "negative"
        return f"Margins are {word}."
    if name in {"lymphovascular_invasion", "perineural_invasion"}:
        word = "present" if field.get("status") == "present" else "absent"
        if word == "absent":
            return f"No {label.lower()}."
        return f"{label} is present."
    if field.get("status") == "absent":
        return f"{label} is absent."
    return f"{label} {field.get('value')}."


def _ratio(numerator: int, denominator: int):
    if not denominator:
        return None
    return round(numerator / denominator, 3)


def _new_bucket() -> dict:
    return {"n": 0, "known": 0, "correct": 0, "grounded": 0, "unknown": 0, "abstain": 0}


def score_qa_lookup(cases: list[dict], lookup: dict[str, dict], fields: tuple[str, ...], tolerance: float) -> dict:
    """Score QA JSON against human gold. A parse failure is neither correct nor an abstention."""
    stats = {field: _new_bucket() for field in fields}
    parse_failures = 0
    for case in cases:
        for field in fields:
            parsed = lookup.get(f"{case['report_id']}::{field}")
            if parsed is None:
                parse_failures += 1
                parsed = {}
            gold_field = case["gold"][field]
            bucket = stats[field]
            bucket["n"] += 1
            if gold_field.get("status") == "unknown":
                bucket["unknown"] += 1
                bucket["abstain"] += int(qa_is_abstention(parsed))
            elif gold_field.get("status") in {"present", "absent"}:
                bucket["known"] += 1
                correct = qa_is_correct(field, gold_field, parsed, tolerance)
                bucket["correct"] += int(correct)
                bucket["grounded"] += int(correct and quotation_in_report(parsed, case["text"]))
    return {"fields": _pack(stats), "parse_failures": parse_failures, "n_reports": len(cases)}


def score_summary_lookup(cases: list[dict], summaries: dict[str, str], tolerance: float) -> dict:
    """Score which human-known facts a summary states, and which numbers are not in the report."""
    stats = {field: {"known": 0, "mentioned": 0} for field in SUMMARY_FIELDS}
    unsupported = 0
    number_total = 0
    for case in cases:
        text = summaries.get(case["report_id"]) or ""
        for name in SUMMARY_FIELDS:
            field = case["gold"][name]
            if field.get("status") not in {"present", "absent"}:
                continue
            if name in {"histology", "laterality", "pathologic_stage", "histologic_grade", "tumor_size"} and field.get("status") != "present":
                continue
            stats[name]["known"] += 1
            stats[name]["mentioned"] += int(mentions_fact(text, name, field, tolerance))
        for number in numbers_in_text(text):
            number_total += 1
            if _number_supported(number, case["text"]):
                continue
            unsupported += 1
    fields = {
        name: {
            "gold_known": bucket["known"],
            "coverage": _ratio(bucket["mentioned"], bucket["known"]),
        }
        for name, bucket in stats.items()
    }
    known = sum(bucket["known"] for bucket in stats.values())
    mentioned = sum(bucket["mentioned"] for bucket in stats.values())
    return {
        "n_reports": len(cases),
        "fact_coverage": _ratio(mentioned, known),
        "facts_known": known,
        "unsupported_number_rate": _ratio(unsupported, number_total),
        "fields": fields,
    }


def _number_supported(number: str, report: str) -> bool:
    if number in report:
        return True
    try:
        as_mm = str(round(float(number) * 10, 2)).rstrip("0").rstrip(".")
        as_cm = str(round(float(number) / 10, 2)).rstrip("0").rstrip(".")
    except ValueError:
        return False
    return as_mm in report or as_cm in report


def _pack(stats: dict) -> dict:
    packed = {}
    for field, bucket in stats.items():
        packed[field] = {
            "n": bucket["n"],
            "gold_known": bucket["known"],
            "correct_when_known": _ratio(bucket["correct"], bucket["known"]),
            "grounded_when_known": _ratio(bucket["grounded"], bucket["known"]),
            "gold_unknown": bucket["unknown"],
            "abstain_when_unknown": _ratio(bucket["abstain"], bucket["unknown"]),
        }
    return packed


def _store(config: dict, name: str, summary: dict) -> None:
    path = resolve_path(config.get("metrics_dir", "results/metrics")) / "narrative_tasks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing[name] = summary
    write_json(path, existing)


def baseline(config: dict) -> dict:
    """Score extractor answers and a sentence list built from those answers."""
    cases = load_cases(config)
    fields = qa_field_list(config)
    tolerance = float(config.get("size_tolerance_cm", 0.15))
    qa_lookup = {}
    summaries = {}
    for case in tqdm(cases, desc="Scoring rule baseline", unit="report"):
        extraction, _rules = extract_report(case["text"])
        payload = extraction.model_dump(mode="json")
        for field in fields:
            qa_lookup[f"{case['report_id']}::{field}"] = rule_answer(field, payload[field])
        summaries[case["report_id"]] = rule_summary(case["text"])
    qa_scores = score_qa_lookup(cases, qa_lookup, fields, tolerance)
    summary_scores = score_summary_lookup(cases, summaries, tolerance)
    stored = {"qa": qa_scores, "summary": summary_scores}
    _store(config, "rules", stored)
    return stored


def build_prompts(config: dict) -> dict:
    """Write one summary prompt and one six-question prompt per report."""
    cases = load_cases(config)
    fields = qa_field_list(config)
    directory = resolve_path(config.get("prompts_dir", "results/predictions"))
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "tcga242_narrative_summary.jsonl"
    qa_path = directory / "tcga242_narrative_qa.jsonl"
    with summary_path.open("w", encoding="utf-8") as summary_handle, qa_path.open("w", encoding="utf-8") as qa_handle:
        for case in tqdm(cases, desc="Building narrative prompts", unit="report"):
            summary_handle.write(
                json.dumps(
                    {
                        "report_id": case["report_id"],
                        "task": "summarization",
                        "patient_id": case["patient_id"],
                        "prompt": summary_prompt(case["text"]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            qa_handle.write(
                json.dumps(
                    {
                        "report_id": case["report_id"],
                        "task": "qa",
                        "patient_id": case["patient_id"],
                        "prompt": bundle_prompt(case["text"], fields),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return {
        "reports": len(cases),
        "summary_prompts": len(cases),
        "qa_prompts": len(cases),
        "training_use": False,
    }


def score_name(config: dict, name: str) -> dict:
    """Parse saved generations for one model and score them against the human gold."""
    cases = load_cases(config)
    fields = qa_field_list(config)
    tolerance = float(config.get("size_tolerance_cm", 0.15))
    directory = resolve_path(config.get("prompts_dir", "results/predictions"))
    qa_lookup = {}
    qa_failures = 0
    for record in iter_jsonl(directory / f"tcga242_narrative_qa_{name}.jsonl"):
        if record.get("error"):
            qa_failures += 1
        report_id = record.get("report_id")
        for field, parsed in answers_from_output(record.get("output") or "", fields).items():
            qa_lookup[f"{report_id}::{field}"] = parsed
    summaries = {}
    summary_failures = 0
    for record in iter_jsonl(directory / f"tcga242_narrative_summary_{name}.jsonl"):
        if record.get("error"):
            summary_failures += 1
        summaries[record.get("report_id")] = record.get("output") or ""
    stored = {
        "qa": score_qa_lookup(cases, qa_lookup, fields, tolerance),
        "summary": score_summary_lookup(cases, summaries, tolerance),
        "generation_failures": {"qa": qa_failures, "summary": summary_failures},
    }
    _store(config, name, stored)
    return stored


def generate_task(config: dict, task: str, name: str, adapter: str | None, execute: bool, limit: int) -> dict:
    """Generate one task file. Summary and QA use separate token caps."""
    from training.inference import generate_records

    directory = resolve_path(config.get("prompts_dir", "results/predictions"))
    prompts = directory / f"tcga242_narrative_{task}.jsonl"
    predictions = directory / f"tcga242_narrative_{task}_{name}.jsonl"
    runtime = dict(config)
    runtime["max_tokens"] = int(config["summary_max_tokens"] if task == "summary" else config["qa_max_tokens"])
    runtime["model"] = config["model"]
    return generate_records(runtime, prompts, predictions, limit=limit, execute=execute, adapter_path=adapter)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score QA and summaries on TCGA-242 human labels.")
    parser.add_argument("--config", default="configs/narrative_tasks.yaml")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--task", choices=("summary", "qa"), default="summary")
    parser.add_argument("--name", default="gemma_base")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.baseline:
        print(json.dumps(baseline(config)))
    if args.build:
        print(json.dumps(build_prompts(config)))
    if args.generate:
        status = generate_task(config, args.task, args.name, args.adapter or None, args.execute, args.limit)
        print(json.dumps({"name": args.name, "task": args.task, "written": status.get("written"), "failures": status.get("failures")}))
    if args.score:
        print(json.dumps(score_name(config, args.name)))


if __name__ == "__main__":
    main()
