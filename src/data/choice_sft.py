"""Build line-number training rows for the choice exam.

Each prompt is the numbered span list used at test time. The completion is the
line number when every span names the same value, and NONE when the spans
disagree. Rows come from the train and validation splits only. TCGA-242 and
HANCOCK stay out because those patients are not in those splits.

Example:
    python -m data.choice_sft --config configs/data.yaml --output data/processed/mlx/choice_gemma
    python -m data.choice_sft --config configs/data.yaml --output data/processed/mlx/choice_gemma_curated --curate
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from evaluation.hancock_external import _norm_grade, hancock_grade_candidates
from evaluation.llm_repair import size_candidates
from evaluation.llm_tasks import choice_prompt, node_candidates
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

TASKS = ("grade", "nodes", "size")
MAKERS = {
    "grade": hancock_grade_candidates,
    "nodes": node_candidates,
    "size": size_candidates,
}
SPLIT_FILES = {"train": "train.jsonl", "validation": "valid.jsonl"}
SIZE_KEEP = re.compile(r"tumor|tumour|mass|greatest|dimension|diameter", re.I)
SIZE_DROP = re.compile(r"margin|aggregate|specimen|lymph|fragment|container|cassette|ureter|adipose", re.I)
GRADE_BLOCK = re.compile(r"section code|\bG\d\s*:|\bblock\b", re.I)


def span_value(task: str, item: dict):
    """Return the comparable value of one listed span."""
    if task == "grade":
        return _norm_grade(item.get("value"))
    if task == "nodes":
        value = item.get("value")
        examined = item.get("examined")
        if value is None or examined is None:
            return None
        return (int(value), int(examined))
    value = item.get("value")
    if value is None:
        return None
    return round(float(value), 2)


def _sentence_before(report: str, quote: str) -> str:
    """Return this quote's sentence, stopping at the previous period."""
    needle = quote.lower()[:24]
    start = report.lower().find(needle) if needle else -1
    if start < 0:
        return quote
    previous = report.rfind(".", 0, start)
    return report[previous + 1 : start + len(quote)]


def _size_sentence(quote: str, value) -> str:
    """Keep the sentence that holds this measurement, so the previous size cannot leak in."""
    try:
        cm = float(value)
    except (TypeError, ValueError):
        return quote
    tokens = {f"{cm:g}", f"{cm * 10:g}"}
    for part in re.split(r"(?<!\d)\.(?!\d)|\n", quote):
        for token in tokens:
            if re.search(rf"(?<![\d.]){re.escape(token)}(?![\d.])\s*(?:cm|mm)\b", part, re.I):
                return part
    return quote


def _keep_span(task: str, report: str, item: dict) -> bool:
    """Drop specimen sizes and cassette-letter grades. Other spans stay."""
    quote = item.get("quotation") or ""
    if task == "size":
        sentence = _size_sentence(quote, item.get("value"))
        return bool(SIZE_KEEP.search(sentence)) and not SIZE_DROP.search(sentence)
    if task == "grade":
        return GRADE_BLOCK.search(quote) is None
    return True


def _drop_smaller_sentinel(report: str, items: list[dict]) -> list[dict]:
    """Drop a sentinel count when another line examined more nodes."""
    sentinel = [item for item in items if re.search(r"sentinel", _sentence_before(report, item.get("quotation") or ""), re.I)]
    other = [item for item in items if item not in sentinel]
    if not sentinel or not other:
        return items
    if max(int(item["examined"]) for item in other) > max(int(item["examined"]) for item in sentinel):
        return other
    return items


def choice_example(task: str, report: str, curate: bool = False) -> dict | None:
    """Return a prompt and a one-token completion, or None when no span is listed.

    With curate, specimen sizes and block-letter grades are removed first, and a
    smaller sentinel count is removed when the resection count is also listed.
    The line numbers are the surviving lines, in report order.
    """
    usable = []
    for item in MAKERS[task](report):
        if span_value(task, item) is None:
            continue
        if curate and not _keep_span(task, report, item):
            continue
        if curate and task == "size":
            item = dict(item)
            item["quotation"] = _size_sentence(item["quotation"], item["value"]).strip()
        usable.append(item)
    if curate and task == "nodes":
        usable = _drop_smaller_sentinel(report, usable)
    if not usable:
        return None
    values = [span_value(task, item) for item in usable]
    completion = "1" if len(set(values)) == 1 else "NONE"
    return {
        "prompt": choice_prompt(task, usable),
        "completion": completion,
        "task": task,
        "target": "agree" if completion == "1" else "conflict",
    }


def _cap_conflicts(rows: list[dict], rng: random.Random) -> list[dict]:
    """Keep every agreement. Conflicts for one task may not outnumber its agreements."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["target"])].append(row)
    kept = []
    for task in TASKS:
        agreements = grouped[(task, "agree")]
        conflicts = grouped[(task, "conflict")]
        rng.shuffle(conflicts)
        kept.extend(agreements)
        kept.extend(conflicts[: len(agreements)])
    rng.shuffle(kept)
    return kept


def _counts(rows: list[dict], reports: int) -> dict:
    bucket = {"reports": reports, "agree": 0, "conflict": 0, "tasks": {task: 0 for task in TASKS}}
    for row in rows:
        bucket[row["target"]] += 1
        bucket["tasks"][row["task"]] += 1
    return bucket


def build_choice_rows(config: dict, output_dir: Path, curate: bool = False) -> dict:
    """Write train and validation choice rows from the manifest splits."""
    split_of = {row["report_id"]: row["split"] for row in iter_jsonl(resolve_path(config["splits_path"]))}
    raw = {split: [] for split in SPLIT_FILES}
    report_counts = {split: 0 for split in SPLIT_FILES}
    for report in tqdm(iter_jsonl(resolve_path(config["manifest_path"])), desc="Building choice rows", unit="report"):
        split = split_of.get(report["report_id"])
        if split not in SPLIT_FILES:
            continue
        report_counts[split] += 1
        text = report["text_normalized"]
        for task in TASKS:
            example = choice_example(task, text, curate=curate)
            if example is None:
                continue
            example["report_id"] = report["report_id"]
            example["patient_id"] = report.get("patient_id")
            example["split"] = split
            raw[split].append(example)
    rng = random.Random(int(config.get("seed", 42)))
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, filename in SPLIT_FILES.items():
        kept = _cap_conflicts(raw[split], rng)
        with (output_dir / filename).open("w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = _counts(kept, report_counts[split])
        counts[split]["before_cap"] = len(raw[split])
    summary = {
        "output_dir": str(output_dir),
        "splits_used": ["train", "validation"],
        "excluded_splits": ["test", "cancer_heldout", "external_reserved"],
        "curate": curate,
        "curation": (
            "size lines must name the tumor and must not name a specimen or margin; "
            "grade lines drop section codes and block letters; "
            "a smaller sentinel node count is dropped when a larger count is listed"
            if curate
            else "none"
        ),
        "completion": "line number when every listed span agrees; NONE when they disagree",
        "conflict_cap": "conflicts per task are limited to the number of agreements for that task",
        "counts": counts,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build line-number choice rows for LoRA.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--output", default="data/processed/mlx/choice_gemma")
    parser.add_argument("--curate", action="store_true")
    args = parser.parse_args()
    summary = build_choice_rows(load_config(args.config), resolve_path(args.output), curate=args.curate)
    print(json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
