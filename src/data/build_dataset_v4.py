"""Build v4 format-robust SFT data: CueTrim + compact targets + paraphrases + line-choice replay.

Addresses the two failure modes observed on HANCOCK (`gemma_sft` 0.101 vs `gemma_choice` 1.000):
  1. Prompt-format overfitting -> mixes paraphrased instructions (`prompts_v4.py`) with
     canonical v3 instructions (40% canonical / 60% paraphrased).
  2. Loss of candidate-selection / general instruction-following -> mixes curated
     numbered line-choice rows (`choice_sft.choice_example`) into the multitask pool so
     the model answers "Which line is...? Reply with one number, or NONE." accurately
     instead of emitting memorized summary boilerplate.
  3. Retains all v3 anti-abstention fixes: balanced documentation states (40/25/30/5),
     `drop_noisy_not_mentioned: true`, and verbatim quote masking.

Usage:
    PYTHONPATH=src .venv/bin/python -m data.build_dataset_v4 --config configs/training/data_v4_robust.yaml
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from data.build_dataset_v3 import (
    _token_filter,
    _write,
    build_report_rows,
    sample_balanced,
)
from data.choice_sft import TASKS as CHOICE_TASKS
from data.choice_sft import _cap_conflicts, choice_example
from data.extract import normalize_report_text
from data.prompts_v4 import (
    EXTRACTION_TEMPLATES,
    QA_TEMPLATES,
    SUMMARY_TEMPLATES,
    UNCERTAINTY_TEMPLATES,
    pick_template,
)
from evaluation.tcga242_split import load_tcga242_split
from interfaces.manifest import create_run_manifest, write_run_manifest
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION

TASKS_V4 = ("extraction", "qa", "summarization", "uncertainty", "choice")

_TASK_TO_TEMPLATES = {
    "extraction": EXTRACTION_TEMPLATES,
    "qa": QA_TEMPLATES,
    "summarization": SUMMARY_TEMPLATES,
    "uncertainty": UNCERTAINTY_TEMPLATES,
}


def paraphrase_row_prompt(row: dict[str, Any], rng: random.Random, canonical_prob: float = 0.4) -> dict[str, Any]:
    """Replace the leading canonical instruction block in a v3 row with a v4 paraphrase."""
    task = row.get("task")
    templates = _TASK_TO_TEMPLATES.get(str(task))
    if not templates:
        return row
    canonical = templates[0]
    prompt = str(row.get("prompt", ""))
    if not prompt.startswith(canonical):
        return row
    chosen = pick_template(templates, rng, canonical_prob=canonical_prob)
    if chosen == canonical:
        return row
    updated = dict(row)
    updated["prompt"] = chosen + prompt[len(canonical) :]
    updated["prompt_variant"] = "paraphrase_v4"
    return updated


def build_dataset_v4(cfg: dict[str, Any], limit_reports: int | None = None) -> dict[str, Any]:
    """Build v4 multitask + line-choice replay JSONL splits from patient-safe internal splits."""
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    canonical_prob = float(cfg.get("canonical_prompt_prob", 0.4))
    curate_choice = bool(cfg.get("curate_choice", True))

    split_of = {row["report_id"]: row["split"] for row in iter_jsonl(resolve_path(cfg["splits_path"]))}
    tcga = load_tcga242_split(cfg["tcga242_split_path"])
    forbidden = {str(p).upper() for p in tcga.get("dev_patient_ids", []) + tcga.get("final_patient_ids", [])}
    wanted = {"train": "train", "validation": "valid"}

    pools: dict[str, dict[str, list[dict[str, Any]]]] = {s: defaultdict(list) for s in wanted.values()}
    choice_raw: dict[str, list[dict[str, Any]]] = {"train": [], "valid": []}
    stats: Counter = Counter()
    n_seen = 0

    for report in tqdm(iter_jsonl(resolve_path(cfg["manifest_path"])), desc="Building v4 rows", unit="report"):
        split = split_of.get(report["report_id"])
        if split not in wanted:
            continue
        if str(report["patient_id"]).upper() in forbidden:
            raise PipelineError(f"TCGA-242 patient leaked into internal split: {report['patient_id']}")
        if limit_reports is not None and n_seen >= limit_reports:
            break
        n_seen += 1
        out_split = wanted[split]
        report = dict(report, _split=out_split)

        # Core 4 v3 tasks (CueTrim, compact targets, quote masking, noisy not_mentioned dropped)
        rows = build_report_rows(report, cfg, rng, stats)
        if rows is not None:
            for task, items in rows.items():
                pools[out_split][task].extend(
                    paraphrase_row_prompt(r, rng, canonical_prob=canonical_prob) for r in items
                )

        # Curated line-choice replay (grade / nodes / size)
        norm_text = normalize_report_text(report["text_normalized"])
        for ctask in CHOICE_TASKS:
            ex = choice_example(ctask, norm_text, curate=curate_choice)
            if ex is not None:
                choice_raw[out_split].append(
                    {
                        "task": "choice",
                        "choice_subtask": ctask,
                        "report_id": report["report_id"],
                        "patient_id": report["patient_id"],
                        "split": out_split,
                        "prompt": ex["prompt"],
                        "completion": ex["completion"],
                        "target": ex["target"],
                    }
                )

    for out_split in ("train", "valid"):
        # _cap_conflicts groups by row["task"] expecting grade/nodes/size, so map temporarily.
        mapped = [dict(r, task=r["choice_subtask"]) for r in choice_raw[out_split]]
        capped = _cap_conflicts(mapped, rng)
        pools[out_split]["choice"] = [dict(r, task="choice") for r in capped]

    mix = cfg["task_proportions"]
    ratios = cfg.get("state_ratios") or {}
    outputs: dict[str, list[dict[str, Any]]] = {}

    for split_name, target_key in (("train", "target_train_examples"), ("valid", "target_valid_examples")):
        target = int(cfg[target_key])
        out: list[dict[str, Any]] = []
        for task in TASKS_V4:
            frac = float(mix.get(task, 0.0))
            if frac <= 0:
                continue
            n = int(round(target * frac))
            pool = pools[split_name][task]
            if task in {"qa", "uncertainty"} and ratios:
                out.extend(sample_balanced(pool, n, ratios, rng))
            else:
                items = list(pool)
                rng.shuffle(items)
                out.extend(items[:n])
        out = _token_filter(out, cfg, stats)
        rng.shuffle(out)
        outputs[split_name] = out

    out_dir = resolve_path(cfg["output_dir"])
    for split_name, rows in outputs.items():
        _write(out_dir / f"{split_name}.jsonl", rows)
        for task in TASKS_V4:
            _write(out_dir / "by_task" / task / f"{split_name}.jsonl", [r for r in rows if r["task"] == task])

    def _dist(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
        return dict(Counter(r.get(key) for r in rows))

    summary = {
        "project_version": PROJECT_VERSION,
        "data_version": cfg.get("data_version", "v4_robust_multitask"),
        "seed": seed,
        "canonical_prompt_prob": canonical_prob,
        "curate_choice": curate_choice,
        "reports_processed": n_seen,
        "written": {k: len(v) for k, v in outputs.items()},
        "task_counts": {k: _dist(v, "task") for k, v in outputs.items()},
        "qa_state_counts_train": _dist([r for r in outputs["train"] if r["task"] == "qa"], "state"),
        "uncertainty_state_counts_train": _dist([r for r in outputs["train"] if r["task"] == "uncertainty"], "state"),
        "choice_subtask_counts_train": _dist([r for r in outputs["train"] if r["task"] == "choice"], "choice_subtask"),
        "available_pool_train": {t: len(v) for t, v in pools["train"].items()},
        "stats": dict(stats),
        "annotation_status": "machine_generated_unverified",
    }
    write_json(out_dir / "dataset_summary.json", summary)
    manifest = create_run_manifest(
        run_id=f"build_{cfg.get('data_version', 'v4_robust_multitask')}",
        stage="v4_data",
        data_version=str(cfg.get("data_version", "v4_robust_multitask")),
        split="train + validation",
        output_dir=out_dir,
        config_path=cfg.get("_config_path"),
        resolved_config={k: v for k, v in cfg.items() if k != "_config_path"},
        seed=seed,
        reproduction_command=f"PYTHONPATH=src .venv/bin/python -m data.build_dataset_v4 --config {cfg.get('_config_path')}",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v4 format-robust SFT dataset with paraphrasing & choice replay.")
    parser.add_argument("--config", default="configs/training/data_v4_robust.yaml")
    parser.add_argument("--limit-reports", type=int, default=None)
    args = parser.parse_args()
    summary = build_dataset_v4(load_config(args.config), args.limit_reports)
    print(json.dumps({k: summary[k] for k in ("written", "task_counts", "choice_subtask_counts_train")}, indent=2))


if __name__ == "__main__":
    main()
