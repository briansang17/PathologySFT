"""Score base and fine-tuned models on the same internal-test sample.

Generation is greedy. Metrics are deterministic string and label checks.
This does not use another model as a judge.

Example:
    python -m evaluation.compare_models --config configs/model_comparison.yaml
    python -m evaluation.compare_models --config configs/model_comparison.yaml --execute
"""

import gc
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from evaluation.extraction import score_extraction_records
from evaluation.hallucination import score_uncertainty_records
from evaluation.qa import score_qa_records
from evaluation.summarization import score_summary_records
from training.inference import generate_records
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("compare_models")
TASKS = ("extraction", "qa", "summarization", "uncertainty")


def report_text(prompt: str) -> str:
    """Return the report body stored after the last Report marker."""
    marker = "\nReport:\n"
    index = prompt.rfind(marker)
    if index < 0:
        return prompt
    body = prompt[index + len(marker) :]
    closing = "\n\nReturn the JSON object now."
    if body.endswith(closing):
        body = body[: -len(closing)]
    return body


def sample_rows(source: Path, per_task: int, seed: int) -> list[dict]:
    """Draw a fixed number of rows from each task, in task order."""
    grouped = defaultdict(list)
    for row in iter_jsonl(source):
        grouped[row["task"]].append(row)
    picker = random.Random(seed)
    chosen = []
    for task in TASKS:
        pool = grouped.get(task, [])
        if len(pool) < per_task:
            raise ValueError(f"{task} has {len(pool)} rows, fewer than the requested {per_task}")
        chosen.extend(picker.sample(pool, per_task))
    return chosen


def write_sample(path: Path, rows: list[dict]) -> None:
    """Write the comparison sample as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_sample(path: Path) -> list[dict]:
    """Read a previously written comparison sample."""
    return list(iter_jsonl(path))


def score_run(rows: list[dict]) -> dict:
    """Score one prediction file separately for each of the four tasks."""
    by_task = defaultdict(list)
    for row in rows:
        by_task[row.get("task")].append(row)
    reports = {row.get("report_id"): report_text(row.get("prompt") or "") for row in rows}
    extraction = score_extraction_records(by_task["extraction"])
    qa = score_qa_records(by_task["qa"], reports)
    summary = score_summary_records(by_task["summarization"], reports)
    uncertainty = score_uncertainty_records(by_task["uncertainty"])
    for payload in (extraction, qa, uncertainty):
        failures = payload.pop("failures", [])
        payload["n_failures"] = len(failures)
    return {
        "extraction": extraction,
        "qa": qa,
        "summarization": summary,
        "uncertainty": uncertainty,
    }


def _series(summary: dict, key_path: tuple[str, str]) -> list[float]:
    task, metric = key_path
    values = []
    for run in summary["runs"]:
        values.append(float(run["scores"][task][metric]))
    return values


def plot_comparison(summary: dict, path: Path) -> None:
    """Save grouped bars for the headline metric of each task."""
    names = [run["name"] for run in summary["runs"]]
    metrics = [
        ("Extraction status F1", ("extraction", "macro_f1")),
        ("QA status accuracy", ("qa", "answer_accuracy")),
        ("Summary fact coverage", ("summarization", "clinical_fact_coverage")),
        ("Uncertainty state F1", ("uncertainty", "macro_f1")),
    ]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    import numpy as np

    positions = np.arange(len(names))
    width = 0.18
    for index, (label, key_path) in enumerate(metrics):
        offset = (index - 1.5) * width
        axis.bar(positions + offset, _series(summary, key_path), width, label=label)
    axis.set_xticks(positions, names, rotation=15)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Internal test sample, greedy decoding")
    axis.legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def compare_models(config: dict, execute: bool) -> dict:
    """Sample the test split, generate with each configured model, and score."""
    sample_path = resolve_path(config["sample_path"])
    per_task = int(config["per_task"])
    expected = per_task * len(TASKS)
    if sample_path.exists() and sum(1 for _ in iter_jsonl(sample_path)) == expected:
        rows = load_sample(sample_path)
        LOGGER.info("Reusing %s comparison rows at %s", len(rows), sample_path)
    else:
        rows = sample_rows(resolve_path(config["source"]), per_task, int(config["seed"]))
        write_sample(sample_path, rows)
        LOGGER.info("Wrote %s comparison rows to %s", len(rows), sample_path)
    summary = {
        "project_version": PROJECT_VERSION,
        "executed": False,
        "seed": int(config["seed"]),
        "per_task": per_task,
        "n": len(rows),
        "sample_path": str(sample_path),
        "temperature": float(config.get("temperature", 0.0)),
        "max_tokens": int(config.get("max_tokens", 512)),
        "runs": [],
    }
    if not execute:
        summary["reason"] = "dry_run"
        return summary

    predictions_dir = resolve_path(config["predictions_dir"])
    metrics_dir = resolve_path(config["metrics_dir"])
    predictions_dir.mkdir(parents=True, exist_ok=True)
    gen_config = {
        "temperature": float(config.get("temperature", 0.0)),
        "max_tokens": int(config.get("max_tokens", 512)),
    }
    for run in tqdm(config["runs"], desc="Models", unit="model"):
        name = run["name"]
        output = predictions_dir / f"{name}.jsonl"
        gen_config["model"] = run["model"]
        LOGGER.info("Generating %s", name)
        status = generate_records(
            gen_config,
            sample_path,
            output,
            limit=len(rows),
            execute=True,
            adapter_path=run.get("adapter_path"),
        )
        scored = score_run(load_sample(output))
        summary["runs"].append(
            {
                "name": name,
                "model": run["model"],
                "adapter_path": run.get("adapter_path"),
                "generation": {
                    "written": status.get("written"),
                    "failures": status.get("failures"),
                    "peak_memory_gb": status.get("peak_memory_gb"),
                },
                "scores": scored,
            }
        )
        gc.collect()
        try:
            import mlx.core as mx

            mx.metal.clear_cache()
        except Exception:
            LOGGER.info("MLX cache was not cleared after %s", name)
    summary["executed"] = all(run["generation"]["failures"] == 0 for run in summary["runs"])
    summary["reason"] = "completed" if summary["executed"] else "generation_failures"
    write_json(metrics_dir / "model_comparison.json", summary)
    plot_comparison(summary, metrics_dir / "model_comparison.png")
    LOGGER.info("Wrote %s", metrics_dir / "model_comparison.json")
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Compare base and SFT models on one test sample.")
    parser.add_argument("--config", default="configs/model_comparison.yaml")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    summary = compare_models(load_config(args.config), execute=args.execute)
    print(
        json.dumps(
            {
                "executed": summary["executed"],
                "reason": summary.get("reason"),
                "n": summary["n"],
                "runs": [run["name"] for run in summary["runs"]],
            }
        )
    )


if __name__ == "__main__":
    main()
