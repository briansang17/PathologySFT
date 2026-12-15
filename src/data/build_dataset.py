"""Generate the four task datasets and the MLX-LM JSONL splits.

Example:
    python -m data.build_dataset --config configs/data.yaml
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from data.generate_extraction import extraction_example
from data.generate_qa import qa_examples
from data.generate_summaries import summary_example
from data.generate_uncertainty import uncertainty_examples
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.seed import set_seed
from utils.version import PROJECT_VERSION

LOGGER = get_logger("build_dataset")
TASKS = ("extraction", "qa", "summarization", "uncertainty")
TRAIN_SPLITS = {"train": "train", "validation": "valid", "test": "test"}


def _allocate(target: int, proportions: dict[str, float], available: dict[str, int]) -> dict[str, int]:
    """Largest-remainder allocation that never asks for more examples than exist."""
    names = list(proportions)
    raw = {name: target * float(proportions[name]) for name in names}
    counts = {name: min(available[name], int(raw[name])) for name in names}
    remainder = target - sum(counts.values())
    fractions = sorted(names, key=lambda name: raw[name] - int(raw[name]), reverse=True)
    while remainder > 0:
        progressed = False
        for name in fractions:
            spare = available[name] - counts[name]
            if spare > 0:
                counts[name] += 1
                remainder -= 1
                progressed = True
                if remainder == 0:
                    break
        if not progressed:
            break
    return counts


def _sample(records: list[dict], count: int, rng: random.Random) -> list[dict]:
    if count >= len(records):
        return list(records)
    chosen = list(records)
    rng.shuffle(chosen)
    return chosen[:count]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_datasets(config: dict) -> dict:
    """Create task pools, downsample training data, and write MLX-LM directories."""
    manifest_path = resolve_path(config["manifest_path"])
    splits_path = resolve_path(config["splits_path"])
    if not manifest_path.exists() or not splits_path.exists():
        raise PipelineError("Manifest and splits are required before task generation.")
    set_seed(int(config.get("seed", 42)))
    rng = random.Random(int(config.get("seed", 42)))
    split_of = {row["report_id"]: row["split"] for row in iter_jsonl(splits_path)}
    max_questions = int(config.get("max_questions_per_report", 4))
    seed = int(config.get("seed", 42))
    pools: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    rejects = []
    kept_reports = 0
    for report in tqdm(iter_jsonl(manifest_path), desc="Generating tasks", unit="report"):
        split = split_of.get(report["report_id"])
        if split not in {"train", "validation", "test", "cancer_heldout"}:
            continue
        kept_reports += 1
        generators = (
            ("extraction", extraction_example(report, split, seed)),
            ("summarization", summary_example(report, split, seed)),
        )
        for task, (example, reject) in generators:
            if reject:
                rejects.append(reject)
            elif example is not None:
                pools[split][task].append(example.to_record())
        qa, qa_reject = qa_examples(report, split, seed, max_questions)
        if qa_reject:
            rejects.append(qa_reject)
        pools[split]["qa"].extend(item.to_record() for item in qa)
        uncertain, uncertain_reject = uncertainty_examples(report, split, seed, max_questions)
        if uncertain_reject:
            rejects.append(uncertain_reject)
        pools[split]["uncertainty"].extend(item.to_record() for item in uncertain)

    output_dir = resolve_path(config["output_dir"])
    mlx_root = output_dir / "mlx"
    multitask_name = str(config.get("mlx_multitask_dir", "multitask"))
    proportions = config["task_proportions"]
    target = min(int(config.get("target_train_examples", 4000)), int(config.get("max_examples_cap", 10000)))
    available = {task: len(pools["train"][task]) for task in TASKS}
    allocation = _allocate(min(target, sum(available.values())), proportions, available)
    train_records = []
    for task in TASKS:
        train_records.extend(_sample(pools["train"][task], allocation[task], rng))
    rng.shuffle(train_records)

    written = {}
    for split, filename in TRAIN_SPLITS.items():
        if split == "train":
            records = train_records
        else:
            records = [item for task in TASKS for item in pools[split][task]]
        path = mlx_root / multitask_name / f"{filename}.jsonl"
        _write_jsonl(path, records)
        written[f"multitask_{filename}"] = len(records)
        if multitask_name == "multitask":
            for task in TASKS:
                task_records = [item for item in records if item["task"] == task]
                task_path = mlx_root / task / f"{filename}.jsonl"
                _write_jsonl(task_path, task_records)
                written[f"{task}_{filename}"] = len(task_records)
        else:
            for task in TASKS:
                task_records = [item for item in records if item["task"] == task]
                task_path = mlx_root / f"{task}_{multitask_name}" / f"{filename}.jsonl"
                _write_jsonl(task_path, task_records)
                written[f"{task}_{multitask_name}_{filename}"] = len(task_records)
    heldout = [item for task in TASKS for item in pools["cancer_heldout"][task]]
    heldout_dir = "cancer_heldout" if multitask_name == "multitask" else f"cancer_heldout_{multitask_name}"
    _write_jsonl(mlx_root / heldout_dir / "all.jsonl", heldout)
    written["cancer_heldout"] = len(heldout)

    reject_name = "rejected.jsonl" if multitask_name == "multitask" else f"rejected_{multitask_name}.jsonl"
    reject_path = output_dir / "audit" / reject_name
    _write_jsonl(reject_path, rejects)
    summary = {
        "project_version": PROJECT_VERSION,
        "seed": seed,
        "reports_considered": kept_reports,
        "target_train_examples": target,
        "train_allocation": allocation,
        "available_train": available,
        "written": written,
        "rejected": len(rejects),
        "annotation_status": "machine_generated_unverified",
        "ground_truth": False,
    }
    summary_name = "dataset_summary.json" if multitask_name == "multitask" else f"dataset_summary_{multitask_name}.json"
    write_json(output_dir / summary_name, summary)
    LOGGER.info("Wrote training examples: %s", allocation)
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate pathology SFT datasets.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    summary = generate_datasets(load_config(args.config))
    print(json.dumps({"train_allocation": summary["train_allocation"], "rejected": summary["rejected"]}))


if __name__ == "__main__":
    main()
