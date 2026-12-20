"""Build summary preference pairs that punish false not-documented lists.

Chosen completions are repaired rule summaries. Rejected completions keep the
same text except that documented fields are rewritten as not documented.
Pairs come from the training and validation splits only. TCGA-242 is unused.

Example:
    python -m data.generate_summary_preferences --config configs/data_repaired.yaml
"""

from __future__ import annotations

import hashlib
import json
import random

from tqdm import tqdm

from data.examples import provenance
from data.extract import extract_report
from data.generate_summaries import render_summary
from data.prompts import summary_prompt
from data.schema import evidence_supported
from data.summary_consistency import summary_omits_documented_field
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.seed import set_seed
from utils.version import PROJECT_VERSION

LOGGER = get_logger("generate_summary_preferences")
PUNISH_FIELDS = (
    "lymphovascular_invasion",
    "lymph_nodes_positive",
    "margins",
    "histologic_grade",
    "tumor_size",
    "laterality",
)


def _ordered_punish_fields(report_id: str, seed: int) -> list[str]:
    """Deterministically vary which documented field is selected for omission."""
    digest = hashlib.sha256(f"{seed}:{report_id}".encode("utf-8")).digest()
    local_rng = random.Random(int.from_bytes(digest[:8], "big"))
    fields = list(PUNISH_FIELDS)
    local_rng.shuffle(fields)
    return fields


def rejected_summary(chosen: str, field: str) -> str | None:
    """Rewrite a chosen summary so one documented field is added to Not documented."""
    lines = [line for line in chosen.splitlines() if line.strip()]
    kept = []
    removed = False
    existing_missing: list[str] = []
    prefixes = {
        "lymphovascular_invasion": "Lymphovascular invasion:",
        "lymph_nodes_positive": "Lymph nodes:",
        "margins": "Margins:",
        "histologic_grade": "Histologic grade:",
        "tumor_size": "Tumor size:",
        "laterality": "Laterality:",
    }
    prefix = prefixes[field]
    for line in lines:
        if line.startswith("Not documented:"):
            tail = line.split("Not documented:", 1)[1].strip().rstrip(".")
            for token in tail.split(","):
                cleaned = token.strip()
                if cleaned and cleaned not in existing_missing:
                    existing_missing.append(cleaned)
            continue
        if line.startswith(prefix):
            removed = True
            continue
        kept.append(line)
    if not removed:
        return None
    missing = list(existing_missing)
    if field not in missing:
        missing.append(field)
    kept.append("Not documented: " + ", ".join(missing) + ".")
    return "\n".join(kept)


def rejected_numeric_hallucination(chosen: str, report_text: str, payload: dict) -> tuple[str, str] | None:
    """Corrupt one documented numeric field in chosen without matching report_text."""
    lowered = report_text.lower()
    lines = chosen.splitlines()

    size = payload.get("tumor_size") or {}
    if size.get("status") == "present" and size.get("value") is not None:
        orig_val = float(size["value"])
        unit = size.get("unit") or "cm"
        fake_val = round(orig_val + 1.2, 1)
        fake_str = f"{fake_val:g}"
        old_line = f"Tumor size: {size['value']} {unit}."
        new_line = f"Tumor size: {fake_str} {unit}."
        if fake_str not in lowered and any(line == old_line for line in lines):
            return "\n".join(new_line if line == old_line else line for line in lines), "tumor_size"

    positive = payload.get("lymph_nodes_positive") or {}
    examined = payload.get("lymph_nodes_examined") or {}
    if positive.get("status") in {"present", "absent"} and examined.get("status") == "present":
        orig_pos = 0 if positive["status"] == "absent" else int(positive["value"])
        orig_exam = int(examined["value"])
        old_line = f"Lymph nodes: {orig_pos} positive out of {orig_exam} examined."
        if orig_pos == 0 and orig_exam >= 2:
            fake_pos, fake_exam = 2, orig_exam
        elif orig_pos + 1 <= orig_exam:
            fake_pos, fake_exam = orig_pos + 1, orig_exam
        else:
            fake_pos, fake_exam = orig_pos + 1, orig_exam + 1
        new_line = f"Lymph nodes: {fake_pos} positive out of {fake_exam} examined."
        if f"{fake_pos}/{fake_exam}" not in lowered and f"{fake_pos} of {fake_exam}" not in lowered and any(line == old_line for line in lines):
            return "\n".join(new_line if line == old_line else line for line in lines), "lymph_nodes_positive"

    grade = payload.get("histologic_grade") or {}
    if grade.get("status") == "present" and str(grade.get("value")) in {"1", "2", "3"}:
        orig_grade = str(grade["value"])
        fake_grade = {"1": "3", "2": "3", "3": "1"}[orig_grade]
        old_line = f"Histologic grade: {orig_grade}."
        new_line = f"Histologic grade: {fake_grade}."
        if f"grade {fake_grade}" not in lowered and any(line == old_line for line in lines):
            return "\n".join(new_line if line == old_line else line for line in lines), "histologic_grade"

    return None


def preference_records(report: dict, seed: int) -> tuple[list[dict], dict | None]:
    """Create omission and numeric-hallucination summary preference pairs for one report."""
    extraction, rules = extract_report(report["text_normalized"])
    unsupported = evidence_supported(extraction, report["text_normalized"])
    if unsupported:
        return [], {"report_id": report["report_id"], "reason": "evidence_not_in_report", "fields": unsupported}
    payload = extraction.model_dump(mode="json")
    chosen = render_summary(payload)
    if summary_omits_documented_field(report["text_normalized"], chosen):
        return [], {"report_id": report["report_id"], "reason": "chosen_still_omits_documented_field"}

    prompt = summary_prompt(report["text_normalized"])
    records: list[dict] = []

    for field in _ordered_punish_fields(str(report["report_id"]), seed):
        if payload[field]["status"] not in {"present", "absent"}:
            continue
        candidate = rejected_summary(chosen, field)
        if candidate and candidate != chosen:
            records.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": candidate,
                    "perturbation": f"false_not_documented:{field}",
                    "report_id": report["report_id"],
                    "patient_id": report["patient_id"],
                    "text_sha256": report["text_sha256"],
                    "task": "summarization",
                    "provenance": provenance("generate_summary_preferences", rules + [f"omit.{field}"], report, seed),
                    "project_version": PROJECT_VERSION,
                    "annotation_status": "machine_generated_unverified",
                }
            )
            break

    numeric_corrupt = rejected_numeric_hallucination(chosen, report["text_normalized"], payload)
    if numeric_corrupt is not None:
        bad_summary, bad_field = numeric_corrupt
        records.append(
            {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": bad_summary,
                "perturbation": f"unsupported_number:{bad_field}",
                "report_id": report["report_id"],
                "patient_id": report["patient_id"],
                "text_sha256": report["text_sha256"],
                "task": "summarization",
                "provenance": provenance("generate_summary_preferences", rules + [f"hallucinate.{bad_field}"], report, seed),
                "project_version": PROJECT_VERSION,
                "annotation_status": "machine_generated_unverified",
            }
        )

    if not records:
        return [], {"report_id": report["report_id"], "reason": "no_documented_field_to_corrupt"}
    return records, None


def preference_record(report: dict, seed: int) -> tuple[dict | None, dict | None]:
    """Create one audited summary preference pair."""
    extraction, rules = extract_report(report["text_normalized"])
    unsupported = evidence_supported(extraction, report["text_normalized"])
    if unsupported:
        return None, {"report_id": report["report_id"], "reason": "evidence_not_in_report", "fields": unsupported}
    payload = extraction.model_dump(mode="json")
    chosen = render_summary(payload)
    if summary_omits_documented_field(report["text_normalized"], chosen):
        return None, {"report_id": report["report_id"], "reason": "chosen_still_omits_documented_field"}
    rejected = None
    used = None
    for field in _ordered_punish_fields(str(report["report_id"]), seed):
        if payload[field]["status"] not in {"present", "absent"}:
            continue
        candidate = rejected_summary(chosen, field)
        if candidate and candidate != chosen:
            rejected = candidate
            used = field
            break
    if rejected is None:
        return None, {"report_id": report["report_id"], "reason": "no_documented_field_to_omit"}
    record = {
        "prompt": summary_prompt(report["text_normalized"]),
        "chosen": chosen,
        "rejected": rejected,
        "perturbation": f"false_not_documented:{used}",
        "report_id": report["report_id"],
        "patient_id": report["patient_id"],
        "text_sha256": report["text_sha256"],
        "task": "summarization",
        "provenance": provenance("generate_summary_preferences", rules + [f"omit.{used}"], report, seed),
        "project_version": PROJECT_VERSION,
        "annotation_status": "machine_generated_unverified",
    }
    return record, None


def generate_summary_preferences(config: dict) -> dict:
    """Write train and validation summary preference pairs."""
    set_seed(int(config.get("seed", 42)))
    rng = random.Random(int(config.get("seed", 42)))
    manifest = {row["report_id"]: row for row in iter_jsonl(resolve_path(config["manifest_path"]))}
    splits = [row for row in iter_jsonl(resolve_path(config["splits_path"])) if row["split"] in {"train", "validation"}]
    rng.shuffle(splits)
    cap = int(config.get("max_preference_pairs", 2000))
    max_validation = max(1, int(round(cap * 0.15)))
    max_train = max(1, cap - max_validation)
    out_dir = resolve_path(config.get("summary_preference_dir", "data/preferences_v2_summary"))
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        "train": (out_dir / "train.jsonl").open("w", encoding="utf-8"),
        "validation": (out_dir / "valid.jsonl").open("w", encoding="utf-8"),
    }
    counts = {"train": 0, "validation": 0, "rejected": 0}
    reject_path = out_dir / "rejected.jsonl"
    try:
        with reject_path.open("w", encoding="utf-8") as reject_handle:
            for split_row in tqdm(splits, desc="Building summary preference pairs", unit="report"):
                if counts["train"] >= max_train and counts["validation"] >= max_validation:
                    break
                split_name = "validation" if split_row["split"] == "validation" else "train"
                if split_name == "train" and counts["train"] >= max_train:
                    continue
                if split_name == "validation" and counts["validation"] >= max_validation:
                    continue
                report = manifest.get(split_row["report_id"])
                if report is None:
                    counts["rejected"] += 1
                    reject_handle.write(json.dumps({"report_id": split_row["report_id"], "reason": "missing_manifest"}) + "\n")
                    continue
                records, reject = preference_records(report, int(config.get("seed", 42)))
                if not records:
                    counts["rejected"] += 1
                    reject_handle.write(json.dumps(reject) + "\n")
                    continue
                for record in records:
                    if split_name == "train" and counts["train"] >= max_train:
                        break
                    if split_name == "validation" and counts["validation"] >= max_validation:
                        break
                    handles[split_name].write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[split_name] += 1
    finally:
        for handle in handles.values():
            handle.close()
    summary = {"project_version": PROJECT_VERSION, "counts": counts, "output_dir": str(out_dir)}
    write_json(out_dir / "summary.json", summary)
    LOGGER.info("Summary preference counts: %s", counts)
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate summary omission preference pairs.")
    parser.add_argument("--config", default="configs/data_repaired.yaml")
    parser.add_argument("--output-dir", default=None, help="Override summary_preference_dir to write to a new directory.")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir:
        config["summary_preference_dir"] = args.output_dir
    print(json.dumps(generate_summary_preferences(config)["counts"]))


if __name__ == "__main__":
    main()
