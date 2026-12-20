"""Build DCLM-style data variants of the v3 SFT set (same recipe, different data).

Every variant is a subset of the same v3 train.jsonl and shares the SAME valid.jsonl, so a
training run on any two variants differs only in which rows were kept. Filtering is done per
task (keep the top fraction within extraction, QA, summarization, uncertainty separately), so
the task mix stays fixed and only label quality changes.

Row quality scores:
  label_quality : classifier probability that the silver label agrees with an expert
                  (QA/uncertainty: that field; extraction/summary: mean over the 10 scored fields)
  heuristic     : hand-written rules (the non-learned control DCLM compares against)
  random        : uniform random (the size-matched control)

Example:
    PYTHONPATH=src .venv/bin/python -m data.make_data_variants --config configs/v3/data_variants.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from evaluation.eval_retrieval_extraction import FIELDS
from retrieval.cue_trim import FIELD_CUES
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json

CUE_RE = {f: re.compile("|".join(p), re.I) for f, p in FIELD_CUES.items()}


def load_field_scores(path: Path) -> dict[str, dict]:
    """report_id -> {'scores': {field: p}, 'silver_status': {field: status}}."""
    return {r["report_id"]: r for r in iter_jsonl(path)}


def lq_score(row: dict, fs: dict[str, dict], agg: str) -> float | None:
    """Label-quality score of one SFT row (None if the report was not scored)."""
    rec = fs.get(row["report_id"])
    if rec is None:
        return None
    s = rec["scores"]
    if row["task"] in {"qa", "uncertainty"}:
        f = (row.get("reference") or {}).get("field")
        if f in s:
            return float(s[f])
    vals = [float(s[f]) for f in FIELDS if f in s]
    return float(min(vals) if agg == "min" else np.mean(vals))


def heuristic_score(row: dict, fs: dict[str, dict]) -> float:
    """Hand-written label-quality rules (no learning), mirroring common silver-label clean-up."""
    ctx = row["prompt"].split("Report:\n", 1)[-1]
    ref = row.get("reference") or {}
    score = 1.0
    if row["task"] in {"qa", "uncertainty"}:
        f, state = ref.get("field"), ref.get("state") or row.get("state")
        if state == "conflicting":
            score -= 0.8
        if state == "not_mentioned" and f in CUE_RE and CUE_RE[f].search(ctx):
            score -= 0.6
    else:
        statuses = (fs.get(row["report_id"]) or {}).get("silver_status", {})
        score -= 0.15 * sum(1 for v in statuses.values() if v == "indeterminate")
        score -= 0.10 * len(ref.get("masked_fields") or [])
        score -= 0.05 * sum(1 for f, v in statuses.items() if v == "unknown" and f in CUE_RE and CUE_RE[f].search(ctx))
    return score


def select(rows: list[dict], scores: list[float], keep_fraction: float, rng: random.Random) -> list[dict]:
    """Keep the top `keep_fraction` rows of each task by score (random tie-break), in original order."""
    by_task: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_task[r["task"]].append(i)
    keep: set[int] = set()
    for task, idx in by_task.items():
        jitter = {i: rng.random() * 1e-6 for i in idx}
        ranked = sorted(idx, key=lambda i: -(scores[i] + jitter[i]))
        keep |= set(ranked[: int(round(len(idx) * keep_fraction))])
    return [r for i, r in enumerate(rows) if i in keep]


def describe(rows: list[dict], lq: list[float | None]) -> dict:
    """Task mix, QA/uncertainty state mix, and mean label-quality score of a variant."""
    vals = [v for v in lq if v is not None]
    return {
        "n": len(rows),
        "tasks": dict(Counter(r["task"] for r in rows)),
        "qa_unc_states": dict(Counter((r.get("reference") or {}).get("state") or r.get("state") for r in rows if r["task"] in {"qa", "uncertainty"})),
        "mean_label_quality": round(float(np.mean(vals)), 4) if vals else None,
    }


def build_variants(cfg: dict) -> dict:
    """Write data/processed/v3/variants/<name>/{train,valid}.jsonl for every configured variant."""
    src = resolve_path(cfg["source_dir"])
    out_root = resolve_path(cfg["out_dir"])
    rows = list(iter_jsonl(src / "train.jsonl"))
    fs = load_field_scores(resolve_path(cfg["field_scores"]))
    agg = cfg.get("aggregate", "mean")
    lq_all = [lq_score(r, fs, agg) for r in tqdm(rows, desc="Scoring rows", unit="row")]
    fill = float(np.nanmedian([v for v in lq_all if v is not None]))
    lq_filled = [fill if v is None else v for v in lq_all]
    heur = [heuristic_score(r, fs) for r in rows]
    summary = {"source": describe(rows, lq_all), "unscored_rows": sum(v is None for v in lq_all), "variants": {}}
    for name, spec in tqdm(cfg["variants"].items(), desc="Writing variants", unit="variant"):
        rng = random.Random(int(cfg.get("seed", 42)))
        kind, frac = spec["kind"], float(spec.get("keep_fraction", 1.0))
        if kind == "copy":
            kept = rows
        elif kind == "random":
            kept = select(rows, [rng.random() for _ in rows], frac, rng)
        elif kind == "heuristic":
            kept = select(rows, heur, frac, rng)
        elif kind == "label_quality":
            kept = select(rows, lq_filled, frac, rng)
        else:
            raise ValueError(f"unknown variant kind: {kind}")
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        with (d / "train.jsonl").open("w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        shutil.copy(src / "valid.jsonl", d / "valid.jsonl")
        kept_ids = {id(r) for r in kept}
        summary["variants"][name] = describe(kept, [lq_all[i] for i, r in enumerate(rows) if id(r) in kept_ids]) | {"spec": spec}
    write_json(out_root / "variants_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DCLM-style data variants of the v3 SFT set.")
    parser.add_argument("--config", default="configs/v3/data_variants.yaml")
    args = parser.parse_args()
    s = build_variants(load_config(args.config))
    for name, v in s["variants"].items():
        print(f"{name:14s} n={v['n']:5d} mean_lq={v['mean_label_quality']} states={v['qa_unc_states']}")


if __name__ == "__main__":
    main()
