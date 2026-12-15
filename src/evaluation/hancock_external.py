"""Score grade reading on HANCOCK, a head-and-neck cohort outside TCGA.

The text is the English surgery note plus the English history. The grade column
is the hospital pathology table. Many notes never state that grade, and the
table's node totals are not written as resection counts in the note. Agreement
is reported on every graded patient and again only where the note states the grade.

Example:
    python -m evaluation.hancock_external --config configs/hancock.yaml --baseline
    python -m evaluation.hancock_external --config configs/hancock.yaml --build
    python -m evaluation.hancock_external --config configs/hancock.yaml --generate --execute --name gemma_base
    python -m evaluation.hancock_external --config configs/hancock.yaml --generate --execute --name gemma_sft --adapter adapters/e1_gemma3
    python -m evaluation.hancock_external --config configs/hancock.yaml --score --name gemma_base
"""

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from data.extract import extract_report
from evaluation.llm_repair import parse_size_choice
from evaluation.llm_tasks import choice_prompt, grade_candidates, node_candidates
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

G_CODE = re.compile(r"\bG([1-3])\b")


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _norm_grade(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    roman = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}
    if text in roman:
        return roman[text]
    if text in {"1", "2", "3", "4"}:
        return text
    return None


def hancock_grade_candidates(report: str, limit: int = 6) -> list[dict]:
    """List grade spans, including the G1/G2/G3 codes used in these notes."""
    found = list(grade_candidates(report, limit=limit))
    for match in G_CODE.finditer(report):
        quote = _collapse(report[max(0, match.start() - 40) : match.end() + 30])
        found.append({"value": match.group(1), "quotation": quote})
    unique = []
    seen = set()
    for item in found:
        key = (str(item["value"]), item["quotation"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique[:limit]


def phrase_grade_hancock(report: str) -> dict | None:
    """Use one grade when every span in the note names that same grade."""
    values = {_norm_grade(item["value"]) for item in hancock_grade_candidates(report, limit=12)}
    values.discard(None)
    if len(values) == 1:
        return {"status": "present", "value": next(iter(values))}
    return None


def load_cases(config: dict) -> list[dict]:
    """Pair each pathology row with its English surgery note and history."""
    table = json.loads(resolve_path(config["structured_json"]).read_text(encoding="utf-8"))
    reports_dir = resolve_path(config["reports_dir"])
    histories_dir = resolve_path(config["histories_dir"])
    cases = []
    for row in tqdm(table, desc="Loading HANCOCK", unit="patient"):
        patient_id = str(row["patient_id"])
        report_path = reports_dir / f"SurgeryReport_{patient_id}.txt"
        if not report_path.exists():
            continue
        history_path = histories_dir / f"SurgeryReport_History_{patient_id}.txt"
        history = history_path.read_text(encoding="utf-8", errors="replace") if history_path.exists() else ""
        text = report_path.read_text(encoding="utf-8", errors="replace")
        if history:
            text = text + "\n" + history
        grading = row.get("grading")
        gold = _norm_grade(grading[-1]) if grading in {"G1", "G2", "G3"} else None
        cases.append(
            {
                "patient_id": patient_id,
                "text": text,
                "gold_grade": gold,
                "positive_nodes": row.get("number_of_positive_lymph_nodes"),
                "examined_nodes": row.get("number_of_resected_lymph_nodes"),
                "infiltration_depth_mm": row.get("infiltration_depth_in_mm"),
            }
        )
    return cases


def note_states_grade(report: str, gold: str | None) -> bool:
    """Return whether a listed span already equals the table grade."""
    if gold is None:
        return False
    return any(_norm_grade(item["value"]) == gold for item in hancock_grade_candidates(report, limit=12))


def rule_grade(report: str) -> dict:
    """Read the histologic grade the TCGA rules would commit to."""
    extraction, _rules = extract_report(report)
    field = extraction.model_dump(mode="json")["histologic_grade"]
    return {"status": field["status"], "value": field.get("value")}


def apply_grade(report: str, rules: dict, picked: dict | None) -> dict:
    """Fill a blank rule grade. A grade the rules already marked present stays."""
    if rules["status"] == "present":
        return {"status": rules["status"], "value": _norm_grade(rules.get("value"))}
    if picked is None:
        return {"status": rules["status"], "value": _norm_grade(rules.get("value"))}
    return {"status": picked.get("status", "present"), "value": _norm_grade(picked.get("value"))}


def score_grades(cases: list[dict], predictions: dict[str, dict]) -> dict:
    """Score table agreement, stated-note agreement, and abstention when the note omits the grade."""
    known = stated = stated_correct = unstated = unstated_abstain = correct = 0
    majority = {}
    for case in cases:
        gold = case["gold_grade"]
        if gold is None:
            continue
        known += 1
        majority[gold] = majority.get(gold, 0) + 1
        predicted = predictions.get(case["patient_id"]) or {"status": "unknown", "value": None}
        match = predicted.get("status") == "present" and _norm_grade(predicted.get("value")) == gold
        correct += int(match)
        if note_states_grade(case["text"], gold):
            stated += 1
            stated_correct += int(match)
        else:
            unstated += 1
            unstated_abstain += int(predicted.get("status") != "present")
    top = max(majority.values()) if majority else 0
    return {
        "gold_known": known,
        "value_when_table_known": _ratio(correct, known),
        "majority_grade_rate": _ratio(top, known),
        "note_states_gold": stated,
        "value_when_note_states_gold": _ratio(stated_correct, stated),
        "note_omits_gold": unstated,
        "abstain_when_note_omits_gold": _ratio(unstated_abstain, unstated),
    }


def survey_other_fields(cases: list[dict]) -> dict:
    """Count whether the note states the table's node total or infiltration depth."""
    node_known = node_exact = depth_known = depth_token = depth_sentence = 0
    for case in tqdm(cases, desc="Surveying nodes and depth", unit="note"):
        text = case["text"]
        positive = case["positive_nodes"]
        examined = case["examined_nodes"]
        if isinstance(positive, int) and isinstance(examined, int):
            node_known += 1
            for item in node_candidates(text, limit=12):
                if item["value"] == (0 if positive == 0 else positive) and item["examined"] == examined:
                    node_exact += 1
                    break
        depth = case["infiltration_depth_mm"]
        if isinstance(depth, (int, float)):
            depth_known += 1
            shown = str(int(depth)) if float(depth).is_integer() else str(depth)
            match = re.search(rf".{{0,50}}\b{re.escape(shown)}(?:\.0)?\s*mm\b.{{0,50}}", text, re.I)
            if match:
                depth_token += 1
                if re.search(r"depth|infiltration|penetration", match.group(0), re.I):
                    depth_sentence += 1
    return {
        "node_table_known": node_known,
        "node_count_stated_in_note": node_exact,
        "depth_table_known": depth_known,
        "depth_mm_token_in_note": depth_token,
        "depth_mm_in_a_depth_sentence": depth_sentence,
        "why_nodes_and_size_were_not_generated": (
            "The surgery note does not state the pathology table's node total, "
            "and a matching millimeter is almost always a tube or a margin, not tumor size."
        ),
    }


def _ratio(numerator: int, denominator: int):
    if not denominator:
        return None
    return round(numerator / denominator, 3)


def _store(config: dict, name: str, summary: dict) -> None:
    path = resolve_path(config["metrics_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing[name] = summary
    write_json(path, existing)


def baseline(config: dict) -> dict:
    """Score the rules and the phrase list, and record why nodes and size are not the same exam."""
    cases = load_cases(config)
    rules = {}
    phrases = {}
    for case in tqdm(cases, desc="Scoring rules and phrases", unit="note"):
        rules[case["patient_id"]] = apply_grade(case["text"], rule_grade(case["text"]), None)
        phrases[case["patient_id"]] = apply_grade(
            case["text"], rules[case["patient_id"]], phrase_grade_hancock(case["text"])
        )
    summary = {
        "dataset": "HANCOCK",
        "citation": "Dörrich et al., Nature Communications 16:7163 (2025)",
        "n_notes": len(cases),
        "rules": score_grades(cases, rules),
        "phrase_grade": score_grades(cases, phrases),
        "other_fields": survey_other_fields(cases),
    }
    _store(config, "baseline", summary)
    return summary


def build_prompts(config: dict, output_path: Path) -> dict:
    """Write a grade choice prompt for every note that contains at least one grade span."""
    cases = load_cases(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for case in tqdm(cases, desc="Building grade prompts", unit="note"):
            candidates = hancock_grade_candidates(case["text"])
            if not candidates:
                continue
            handle.write(
                json.dumps(
                    {
                        "report_id": case["patient_id"],
                        "task": "grade",
                        "patient_id": case["patient_id"],
                        "prompt": choice_prompt("grade", candidates),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    return {"written": written, "output": str(output_path), "training_use": False}


def score_name(config: dict, predictions_path: Path, name: str) -> dict:
    """Apply model choices on top of the rules and score them against the pathology table."""
    cases = load_cases(config)
    outputs = {record.get("report_id"): record.get("output") or "" for record in iter_jsonl(predictions_path)}
    predictions = {}
    failures = 0
    for case in tqdm(cases, desc=f"Scoring {name}", unit="note"):
        rules = rule_grade(case["text"])
        output = outputs.get(case["patient_id"])
        if output is None:
            predictions[case["patient_id"]] = apply_grade(case["text"], rules, None)
            continue
        candidates = hancock_grade_candidates(case["text"])
        choice = parse_size_choice(output, len(candidates))
        picked = None if choice is None else {"status": "present", "value": candidates[choice]["value"]}
        predictions[case["patient_id"]] = apply_grade(case["text"], rules, picked)
        if not output.strip():
            failures += 1
    summary = score_grades(cases, predictions)
    summary["name"] = name
    summary["source"] = str(predictions_path)
    summary["generation_failures"] = failures
    summary["n_notes"] = len(cases)
    _store(config, name, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score grade reading on the HANCOCK cohort.")
    parser.add_argument("--config", default="configs/hancock.yaml")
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
    prompts = directory / "hancock_grade_choice.jsonl"
    predictions = directory / f"hancock_grade_{args.name}.jsonl"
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
        print(json.dumps(score_name(config, predictions, args.name)))


if __name__ == "__main__":
    main()
