"""Build v3 SFT data: CueTrim contexts, compact targets, balanced documentation states.

What changes vs v2 (each one fixes a measured v2 failure):
  1. Context = CueTrim (same function used at eval)  -> removes v2 train/test mismatch
     (v2 trained on full truncated reports but was evaluated on BM25 snippets).
  2. Extraction target = compact lines (~142 tokens) -> v2 JSON (~542 tokens, every
     quote 3x) made the 1B model loop; json_validity was 0.00-0.03.
  3. Context-consistent targets: a field whose quote was trimmed away is masked to
     `unknown`, so the model is never taught to quote text it cannot see.
  4. QA/uncertainty sampled to target state ratios (explicit/absent/not_mentioned)
     -> v1/v2 over-abstained (margins answered not_mentioned 20/20 times).
  5. No boilerplate keys ("explanation" was a constant string = wasted tokens).

Example:
    PYTHONPATH=src .venv/bin/python -m data.build_dataset_v3 --config configs/v3/data_v3.yaml
    PYTHONPATH=src .venv/bin/python -m data.build_dataset_v3 --config configs/v3/data_v3.yaml --limit-reports 200
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from data.build_dataset_v2 import _check_v2_spans, render_summary_v2
from data.compact_targets import render_compact
from data.examples import provenance
from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2, to_v1_payload
from data.generate_qa import QUESTIONS, STATUS_TO_QA
from data.generate_uncertainty import TARGETS as UNCERTAINTY_TARGETS
from data.prompts_v3 import (
    build_context,
    extraction_prompt_v3,
    qa_prompt_v3,
    summary_prompt_v3,
    uncertainty_prompt_v3,
)
from data.schema import FIELD_NAMES, FindingStatus
from evaluation.eval_retrieval_extraction import FIELDS as CONTEXT_FIELDS
from evaluation.tcga242_split import load_tcga242_split
from interfaces.manifest import create_run_manifest, write_run_manifest
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("data.build_dataset_v3")
TASKS = ("extraction", "qa", "summarization", "uncertainty")
STATES = ("explicit", "absent", "not_mentioned", "conflicting", "indeterminate")

# A silver "not_mentioned" label is suspicious when its field is visibly named in the
# context (the rule extractor missed the sentence). Training on those rows teaches
# abstention on documented findings, the main v1/v2 QA failure.
STRICT_CUES = {
    "margins": re.compile(r"\bmargins?\b", re.I),
    "lymphovascular_invasion": re.compile(r"lympho[\s-]?vascular|angiolymphatic|vascular invasion|lymphatic invasion|\bLVI\b", re.I),
    "perineural_invasion": re.compile(r"perineural|\bPNI\b", re.I),
    "histologic_grade": re.compile(r"\bgrade\b|differentiated|nottingham|fuhrman|gleason", re.I),
    "tumor_size": re.compile(r"tumou?r size|greatest dimension", re.I),
    "lymph_nodes_positive": re.compile(r"lymph nodes?", re.I),
    "lymph_nodes_examined": re.compile(r"lymph nodes?", re.I),
    "pathologic_stage": re.compile(r"\bp[TN][0-4X]|\bstage\b", re.I),
}


def noisy_not_mentioned(name: str, context: str) -> bool:
    """True when a not_mentioned label contradicts a strict field cue in the context."""
    rx = STRICT_CUES.get(name)
    return bool(rx and rx.search(context))


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def quote_in_context(quote: str | None, context: str) -> bool:
    """Case/whitespace-insensitive check that a target quote is visible in the context."""
    return bool(quote) and _squash(quote) in _squash(context)


def mask_payload(v1: dict[str, Any], context: str) -> tuple[dict[str, Any], list[str]]:
    """Set fields whose evidence was trimmed away to unknown (context-consistent target)."""
    out = json.loads(json.dumps(v1))
    masked: list[str] = []
    for name in FIELD_NAMES:
        f = out.get(name) or {}
        if f.get("status") in {"present", "absent", "indeterminate"} and not quote_in_context(f.get("evidence"), context):
            out[name] = {"status": "unknown", "value": None, "evidence": None}
            masked.append(name)
    out["missing_fields"] = [n for n in FIELD_NAMES if (out.get(n) or {}).get("status") == "unknown"]
    return out, masked


def mask_result(result, masked: list[str]):
    """Return a copy of an ExtractionV2Result with `masked` fields set to unknown."""
    if not masked:
        return result
    fields = dict(result.fields)
    for name in masked:
        fields[name] = fields[name].model_copy(
            update={"status": FindingStatus.unknown, "normalized_value": None, "original_value": None, "evidence": [], "qualifier": None}
        )
    missing = list(dict.fromkeys(list(result.missing_fields) + masked))
    return result.model_copy(update={"fields": fields, "missing_fields": missing})


def _qa_answer(name: str, field: dict[str, Any], state: str) -> str:
    """Short answer text for one QA target (same semantics as v2, no filler)."""
    if state == "not_mentioned":
        return "Not documented in the report."
    if state in {"indeterminate", "conflicting"}:
        return "Ambiguous or conflicting statements."
    if state == "absent":
        if name == "lymph_nodes_positive":
            return "0 lymph nodes are positive."
        if name == "margins":
            return "Margins are negative (uninvolved)."
        return "Explicitly absent."
    if name == "tumor_size":
        return f"{field.get('value')} {field.get('unit') or 'cm'}"
    return str(field.get("value"))


def _field_state(name: str, field: dict[str, Any], result) -> str:
    if result.fields[name].validation_status == "conflict":
        return "conflicting"
    return STATUS_TO_QA.get(str(field.get("status")), "indeterminate")


def _row(task: str, report: dict, split: str, prompt: str, completion: str, reference: dict, rules: list[str], seed: int, extra: dict | None = None) -> dict:
    rec = {
        "task": task,
        "report_id": report["report_id"],
        "patient_id": report["patient_id"],
        "split": split,
        "text_sha256": report["text_sha256"],
        "prompt": prompt,
        "completion": completion,
        "reference": reference,
        "provenance": provenance(f"build_dataset_v3.{task}", rules, report, seed),
    }
    if extra:
        rec.update(extra)
    return rec


def build_report_rows(report: dict, cfg: dict, rng: random.Random, stats: Counter) -> dict[str, list[dict]] | None:
    """Build all candidate v3 rows (4 tasks) for one report; None if the report is rejected."""
    norm = normalize_report_text(report["text_normalized"])
    try:
        result = extract_report_v2(norm, report_id=report["report_id"])
    except Exception:
        stats["reject_extract_error"] += 1
        return None
    if _check_v2_spans(norm, result):
        stats["reject_span_mismatch"] += 1
        return None
    v1 = to_v1_payload(result)
    rules = list(result.rules_fired)
    seed = int(cfg.get("seed", 42))
    split = report["_split"]
    ctx_cfg = cfg["context"]
    max_chars = int(ctx_cfg.get("max_chars", 2200))
    cov_k = int(ctx_cfg.get("field_coverage_k", 1))
    quote_chars = int(cfg.get("max_quote_chars", 110))

    rows: dict[str, list[dict]] = defaultdict(list)
    ctx_all = build_context(norm, CONTEXT_FIELDS, max_chars=max_chars, field_coverage_k=cov_k)
    stats["ctx_chars_total"] += len(ctx_all)
    stats["report_chars_total"] += len(norm)

    # Task A: extraction (compact target, masked to what the context shows)
    ext_payload, masked = mask_payload(v1, ctx_all)
    stats["fields_masked_by_trim"] += len(masked)
    stats["fields_known_before_mask"] += sum(1 for n in FIELD_NAMES if v1[n]["status"] in {"present", "absent", "indeterminate"})
    rows["extraction"].append(
        _row("extraction", report, split, extraction_prompt_v3(ctx_all), render_compact(ext_payload, max_quote_chars=quote_chars),
             {"extraction": ext_payload, "masked_fields": masked}, rules, seed, {"target_format": "compact_v3"})
    )

    # Task C: summarization (rendered from the masked v2 result)
    summary = render_summary_v2(mask_result(result, masked))
    rows["summarization"].append(
        _row("summarization", report, split, summary_prompt_v3(ctx_all), summary, {"extraction": ext_payload, "summary": summary}, rules, seed)
    )

    # Tasks B/D: per-field question prompts with focus-aware contexts; keep state diversity.
    per_report = int(cfg.get("max_questions_per_report", 4))
    qa_fields = list(QUESTIONS)
    rng.shuffle(qa_fields)
    unc_fields = [n for n, _q in UNCERTAINTY_TARGETS]
    unc_q = dict(UNCERTAINTY_TARGETS)
    ctx_cache: dict[str, str] = {}

    def focus_ctx(name: str) -> str:
        if name not in ctx_cache:
            ctx_cache[name] = build_context(norm, CONTEXT_FIELDS, focus=[name], max_chars=max_chars, field_coverage_k=cov_k)
        return ctx_cache[name]

    def pick_diverse(fields: list[str]) -> list[str]:
        by_state: dict[str, list[str]] = defaultdict(list)
        for n in fields:
            by_state[_field_state(n, v1[n], result)].append(n)
        chosen: list[str] = []
        while len(chosen) < per_report and any(by_state.values()):
            for st in STATES:
                if by_state[st] and len(chosen) < per_report:
                    chosen.append(by_state[st].pop(0))
        return chosen

    drop_noisy = bool(cfg.get("drop_noisy_not_mentioned", True))
    for name in pick_diverse(qa_fields):
        ctx = focus_ctx(name)
        payload, _m = mask_payload(v1, ctx)
        field = payload[name]
        state = _field_state(name, field, result) if field["status"] != "unknown" else "not_mentioned"
        if drop_noisy and state == "not_mentioned" and noisy_not_mentioned(name, ctx):
            stats["dropped_noisy_not_mentioned_qa"] += 1
            continue
        comp = {"answer": _qa_answer(name, field, state), "status": state, "quotation": field.get("evidence") or ""}
        rows["qa"].append(
            _row("qa", report, split, qa_prompt_v3(ctx, QUESTIONS[name]), json.dumps(comp, ensure_ascii=False),
                 {"field": name, "state": state, **comp}, rules + [f"question.{name}"], seed, {"state": state})
        )

    for name in pick_diverse(unc_fields):
        ctx = focus_ctx(name)
        payload, _m = mask_payload(v1, ctx)
        field = payload[name]
        state = _field_state(name, field, result) if field["status"] != "unknown" else "not_mentioned"
        if drop_noisy and state == "not_mentioned" and noisy_not_mentioned(name, ctx):
            stats["dropped_noisy_not_mentioned_unc"] += 1
            continue
        comp = {"finding": name, "documentation_state": state, "quotation": field.get("evidence") or ""}
        rows["uncertainty"].append(
            _row("uncertainty", report, split, uncertainty_prompt_v3(ctx, unc_q[name]), json.dumps(comp, ensure_ascii=False),
                 {"field": name, "documentation_state": state, **comp}, rules + [f"uncertainty.{name}"], seed, {"state": state})
        )
    return rows


def sample_balanced(rows: list[dict], count: int, ratios: dict[str, float], rng: random.Random) -> list[dict]:
    """Sample `count` rows matching state `ratios`; deficits are refilled from the remaining pool."""
    by_state: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_state[r.get("state", "other")].append(r)
    for v in by_state.values():
        rng.shuffle(v)
    chosen: list[dict] = []
    for st, frac in ratios.items():
        take = min(len(by_state[st]), int(round(count * float(frac))))
        chosen.extend(by_state[st][:take])
        by_state[st] = by_state[st][take:]
    rest = [r for v in by_state.values() for r in v]
    rng.shuffle(rest)
    chosen.extend(rest[: max(0, count - len(chosen))])
    rng.shuffle(chosen)
    return chosen[:count]


def _token_filter(rows: list[dict], cfg: dict, stats: Counter) -> list[dict]:
    """Drop rows whose prompt+completion exceed max_seq_length (no silent truncation)."""
    tcfg = cfg.get("token_check") or {}
    if not tcfg.get("enabled", True):
        return rows
    try:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tcfg.get("tokenizer", "mlx-community/gemma-3-1b-it-qat-4bit"))
    except Exception as exc:  # tokenizer not cached: skip rather than fail the build
        LOGGER.warning("Token check skipped (%s)", exc)
        stats["token_check_skipped"] = 1
        return rows
    limit = int(tcfg.get("max_seq_length", 1024)) - int(tcfg.get("template_overhead", 24))
    kept = []
    for r in tqdm(rows, desc="Token-length check", unit="row"):
        n_p = len(tok(r["prompt"]).input_ids)
        n_c = len(tok(r["completion"]).input_ids)
        r["n_tokens"] = {"prompt": n_p, "completion": n_c}
        if n_p + n_c <= limit:
            kept.append(r)
        else:
            stats[f"dropped_too_long_{r['task']}"] += 1
    return kept


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_dataset_v3(cfg: dict, limit_reports: int | None = None) -> dict:
    """Main entry: iterate patient-safe splits, build rows, sample the task mix, write JSONL."""
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    split_of = {row["report_id"]: row["split"] for row in iter_jsonl(resolve_path(cfg["splits_path"]))}
    tcga = load_tcga242_split(cfg["tcga242_split_path"])
    forbidden = {str(p).upper() for p in tcga.get("dev_patient_ids", []) + tcga.get("final_patient_ids", [])}
    wanted = {"train": "train", "validation": "valid"}

    pools: dict[str, dict[str, list[dict]]] = {s: defaultdict(list) for s in wanted.values()}
    stats: Counter = Counter()
    n_seen = 0
    for report in tqdm(iter_jsonl(resolve_path(cfg["manifest_path"])), desc="Building v3 rows", unit="report"):
        split = split_of.get(report["report_id"])
        if split not in wanted:
            continue
        if str(report["patient_id"]).upper() in forbidden:
            raise PipelineError(f"TCGA-242 patient leaked into internal split: {report['patient_id']}")
        if limit_reports is not None and n_seen >= limit_reports:
            break
        n_seen += 1
        report = dict(report, _split=wanted[split])
        rows = build_report_rows(report, cfg, rng, stats)
        if rows is None:
            continue
        for task, items in rows.items():
            pools[wanted[split]][task].extend(items)

    mix = cfg["task_proportions"]
    ratios = cfg.get("state_ratios") or {}
    outputs: dict[str, list[dict]] = {}
    for split_name, target_key in (("train", "target_train_examples"), ("valid", "target_valid_examples")):
        target = int(cfg[target_key])
        out: list[dict] = []
        for task in TASKS:
            n = int(round(target * float(mix[task])))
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
        for task in TASKS:
            _write(out_dir / "by_task" / task / f"{split_name}.jsonl", [r for r in rows if r["task"] == task])

    def dist(rows: list[dict], key: str) -> dict:
        return dict(Counter(r.get(key) for r in rows))

    known = max(1, stats["fields_known_before_mask"])
    summary = {
        "project_version": PROJECT_VERSION,
        "data_version": cfg.get("data_version", "v3"),
        "seed": seed,
        "reports_processed": n_seen,
        "written": {k: len(v) for k, v in outputs.items()},
        "task_counts": {k: dist(v, "task") for k, v in outputs.items()},
        "qa_state_counts_train": dict(Counter(r["state"] for r in outputs["train"] if r["task"] == "qa")),
        "uncertainty_state_counts_train": dict(Counter(r["state"] for r in outputs["train"] if r["task"] == "uncertainty")),
        "available_pool_train": {t: len(v) for t, v in pools["train"].items()},
        "context_compression_ratio": round(stats["ctx_chars_total"] / max(1, stats["report_chars_total"]), 3),
        "fields_masked_by_trim_rate": round(stats["fields_masked_by_trim"] / known, 4),
        "stats": dict(stats),
        "annotation_status": "machine_generated_unverified",
    }
    write_json(out_dir / "dataset_summary.json", summary)
    manifest = create_run_manifest(
        run_id=f"build_{cfg.get('data_version', 'v3')}",
        stage="v3_data",
        data_version=str(cfg.get("data_version", "v3")),
        split="train + validation",
        output_dir=out_dir,
        config_path=cfg.get("_config_path"),
        resolved_config={k: v for k, v in cfg.items() if k != "_config_path"},
        seed=seed,
        reproduction_command=f"PYTHONPATH=src .venv/bin/python -m data.build_dataset_v3 --config {cfg.get('_config_path')}",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v3 CueTrim + compact-target SFT data.")
    parser.add_argument("--config", default="configs/v3/data_v3.yaml")
    parser.add_argument("--limit-reports", type=int, default=None, help="Debug: stop after N reports.")
    args = parser.parse_args()
    summary = build_dataset_v3(load_config(args.config), args.limit_reports)
    print(json.dumps({k: summary[k] for k in ("written", "task_counts", "qa_state_counts_train", "uncertainty_state_counts_train", "context_compression_ratio", "fields_masked_by_trim_rate")}, indent=2))


if __name__ == "__main__":
    main()
