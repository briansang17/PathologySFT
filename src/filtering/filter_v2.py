"""Stage 3 truncation-safe sequence fitter, CEOA caching, and 3-way filtering builder.

Compares three filters on identical v2 data (`30/20/35/15`) and identical SFT budget:
1. `none`: unfiltered v2 data (100% retention)
2. `current_ceoa`: legacy `ceoa_summary_filter.py` logic
3. `weighted`: new Stage 3 unified quality scorer (CEOA omissions + deterministic claim checker)

Example:
    HF_HUB_OFFLINE=1 PYTHONPATH=src clinical-evidence-omission-auditor/.venv/bin/python \
        -m filtering.filter_v2 --cache-ceoa
    PYTHONPATH=src .venv/bin/python -m filtering.filter_v2 --build-datasets
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

from data.ceoa_summary_filter import _import_ceoa, critical_drop_reason
from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2
from data.summary_consistency import summary_omits_documented_field
from evaluation.narrative_tasks import _number_supported
from filtering.ceoa_fast_cpu import run_fast_ceoa_pipeline
from filtering.quality_scorer import score_summary_quality, summarize_quality_records, write_audit_csv
from interfaces.contracts import QualityScoreRecord
from interfaces.manifest import create_run_manifest, write_run_manifest
from retrieval.bm25 import build_retrieved_context
from retrieval.chunker import chunk_report
from training.fit_sequences import chat_lengths, split_report
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import get_logger, write_json
from utils.metrics import numbers_in_text

LOGGER = get_logger("filtering.filter_v2")

EVIDENCE_FIELDS = (
    "histologic_grade",
    "tumor_size",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
    "margins",
    "lymphovascular_invasion",
    "perineural_invasion",
    "pathologic_stage",
    "laterality",
    "histology",
)


def _compact_preserving_evidence(
    body: str,
    completion: str,
    tokenizer,
    room: int,
    reference: Optional[dict[str, Any]] = None,
) -> str:
    """Compact report body using section/evidence-aware chunks so completion numbers stay in prompt."""
    body_ids = tokenizer.encode(body, add_special_tokens=False)
    if len(body_ids) <= room:
        return body

    norm = normalize_report_text(body)
    chunks = chunk_report(norm, max_chars=420, overlap_chars=60)
    comp_nums = numbers_in_text(completion)

    # Collect target evidence quotes from reference if present
    ev_quotes: list[str] = []
    ext_v2 = (reference or {}).get("extraction_v2") or {}
    fields_map = ext_v2.get("fields") or {}
    for fdict in fields_map.values():
        for ev in fdict.get("evidence") or []:
            q = str(ev.get("quote") or "").strip()
            if q:
                ev_quotes.append(q)
    if not ev_quotes and isinstance((reference or {}).get("evidence"), dict):
        ev_quotes.extend(str(v) for v in reference["evidence"].values() if v)
    if (reference or {}).get("quotation"):
        ev_quotes.append(str(reference["quotation"]))

    # Score chunks by: contains evidence quote > contains completion number > authoritative section > BM25
    scored: list[tuple[float, int, str]] = []
    _ctx, _by_f = build_retrieved_context(norm, EVIDENCE_FIELDS, max_chars_per_chunk=420, overlap_chars=60, top_k_per_field=2, max_total_chars=3000)
    bm25_ids = {ch.chunk_id: ch.score for chs in _by_f.values() for ch in chs}

    for idx, ch in enumerate(chunks):
        s = bm25_ids.get(ch.chunk_id, 0.0)
        if any(q in ch.text for q in ev_quotes):
            s += 100.0
        if any(num in ch.text for num in comp_nums):
            s += 40.0
        if ch.source_section in {"addendum", "final_diagnosis", "synoptic", "pathologic_staging"}:
            s += 20.0
        elif ch.source_section == "microscopic":
            s += 10.0
        scored.append((s, idx, ch.text))

    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    kept_indices: list[int] = []
    used_tokens = 0
    for _score, idx, txt in scored:
        toks = len(tokenizer.encode(txt, add_special_tokens=False)) + 3
        if kept_indices and used_tokens + toks > room:
            continue
        if not kept_indices and toks > room:
            # Trim single oversized chunk
            ids = tokenizer.encode(txt, add_special_tokens=False)
            return tokenizer.decode(ids[:room]).strip()
        kept_indices.append(idx)
        used_tokens += toks

    kept_indices.sort()
    merged = "\n...\n".join(chunks[i].text for i in kept_indices)
    merged_ids = tokenizer.encode(merged, add_special_tokens=False)
    if len(merged_ids) > room:
        return tokenizer.decode(merged_ids[:room]).strip()
    return merged


def fit_row_truncation_safe(
    row: dict[str, Any], tokenizer, limit: int
) -> tuple[dict[str, Any] | None, str]:
    """Fit one SFT row to `limit` tokens while verifying completion numbers remain in prompt."""
    prompt = row["prompt"]
    completion = row["completion"]
    if len(prompt) + len(completion) <= 1200:
        return dict(row, prompt_fit="kept"), "kept"

    full_len, prompt_len = chat_lengths(tokenizer, prompt, completion)
    if full_len <= limit and prompt_len < limit:
        return dict(row, prompt_fit="kept"), "kept"

    completion_len = max(1, full_len - prompt_len)
    budget = limit - completion_len
    if budget < 16:
        return None, "completion_too_long"

    prefix, body, suffix = split_report(prompt)
    _, overhead = chat_lengths(tokenizer, prefix + suffix, completion)
    room = budget - overhead
    if room < 1:
        return None, "instructions_too_long"

    cand_body = _compact_preserving_evidence(body, completion, tokenizer, room, row.get("reference"))
    candidate = prefix + cand_body + suffix
    for _ in range(6):
        f_len, p_len = chat_lengths(tokenizer, candidate, completion)
        if f_len <= limit and p_len < limit:
            # Verify no numeric hallucination was introduced by truncation
            comp_nums = numbers_in_text(completion)
            if any(not _number_supported(num, candidate) for num in comp_nums):
                return None, "truncation_dropped_completion_number"
            fitted = dict(row)
            fitted["prompt"] = candidate
            fitted["prompt_fit"] = "truncated_evidence_safe"
            return fitted, "truncated"
        overflow = max(f_len - limit, p_len - (limit - 1), 1)
        room = max(1, room - overflow - 1)
        cand_body = _compact_preserving_evidence(body, completion, tokenizer, room, row.get("reference"))
        candidate = prefix + cand_body + suffix
    return None, "could_not_fit"


def cache_ceoa_on_summaries(cfg: dict[str, Any], limit: int = 0) -> dict[str, Any]:
    """Run CPU-only 3-phase CEOA over train & valid summarization targets and cache scores."""
    source_dir = resolve_path(cfg["source_v2_dir"])
    reports = {row["report_id"]: row["text_normalized"] for row in iter_jsonl(resolve_path(cfg["manifest_path"]))}
    cache_path = resolve_path(cfg["ceoa_cache_path"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for split_name in ("train", "valid"):
        rows = [r for r in iter_jsonl(source_dir / f"{split_name}.jsonl") if r.get("task") == "summarization"]
        if limit > 0:
            rows = rows[:limit]
        counts[split_name] = len(rows)
        for r in rows:
            pairs.append(
                {
                    "report_id": r["report_id"],
                    "split": split_name,
                    "report_text": reports[r["report_id"]],
                    "summary": r["completion"],
                }
            )

    run_fast_ceoa_pipeline(
        pairs=pairs,
        out_path=cache_path,
        ceoa_root=resolve_path(cfg["ceoa_root"]),
        ceoa_config=resolve_path(cfg["ceoa_config"]),
        tmp_dir=cache_path.parent / "_ceoa_tmp_cache",
        ceoa_python=Path(sys.executable),
        batch_size=int(cfg.get("ceoa_batch_size", 64)),
        num_threads=int(cfg.get("ceoa_cpu_threads", 4)),
    )
    return {"cached": len(pairs), "counts": counts, "cache_path": str(cache_path)}


def audit_generated_summaries(
    cfg: dict[str, Any],
    preds_map: dict[str, Path],
    split_name: str,
    out_path: Path,
) -> dict[str, Any]:
    """Run CPU-only 3-phase CEOA over generated summary JSONLs for Stage 3 or Stage 5."""
    from evaluation.narrative_tasks import load_cases as load_tcga242_cases
    from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split

    split_data = load_tcga242_split(resolve_path(cfg["split_path"]))
    eval_cfg = load_config(resolve_path(cfg["eval_config"]))
    cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, split_name)

    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for sys_name, ppath in preds_map.items():
        if not ppath.exists():
            continue
        by_id = {str(r.get("report_id")): str(r.get("output") or "") for r in iter_jsonl(ppath)}
        for c in cases:
            pairs.append(
                {
                    "system": sys_name,
                    "report_id": str(c["report_id"]),
                    "patient_id": str(c.get("patient_id") or c["report_id"]),
                    "report_text": c["text"],
                    "summary": by_id.get(str(c["report_id"]), ""),
                }
            )
        counts[sys_name] = len(cases)

    run_fast_ceoa_pipeline(
        pairs=pairs,
        out_path=out_path,
        ceoa_root=resolve_path(cfg["ceoa_root"]),
        ceoa_config=resolve_path(cfg["ceoa_config"]),
        tmp_dir=out_path.parent / f"_ceoa_tmp_{split_name}",
        ceoa_python=Path(sys.executable),
        batch_size=int(cfg.get("ceoa_batch_size", 64)),
        num_threads=int(cfg.get("ceoa_cpu_threads", 4)),
    )
    return {"split": split_name, "systems": counts, "total_records": len(pairs), "out_path": str(out_path)}


def build_stage3_datasets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build truncation-safe unfiltered, current-CEOA, and weighted-filter MLX datasets."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    limit = int(cfg.get("max_seq_length", 1024))
    source_dir = resolve_path(cfg["source_v2_dir"])
    reports = {row["report_id"]: row["text_normalized"] for row in iter_jsonl(resolve_path(cfg["manifest_path"]))}
    cache_path = resolve_path(cfg["ceoa_cache_path"])
    ceoa_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if cache_path.exists():
        for rec in iter_jsonl(cache_path):
            ceoa_by_key[(str(rec["split"]), str(rec["report_id"]))] = rec

    legacy_ceoa_cfg = {
        "drop_if_contradicted": True,
        "critical_finding_types": [
            "Lymphovascular invasion",
            "Lymph node involvement",
            "Margin status",
            "Tumor grade",
            "Tumor size",
            "Diagnosis",
        ],
    }

    out_base = resolve_path("data/processed/v2")
    dirs = {
        "none": out_base / "stage3_filter_none",
        "current_ceoa": out_base / "stage3_filter_current_ceoa",
        "weighted": out_base / "stage3_filter_weighted",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    penalties_cfg = cfg.get("penalties") or {}
    min_score = float(cfg.get("min_score", -6.0))
    audit_records: list[QualityScoreRecord] = []
    stats: dict[str, Any] = {"splits": {}}

    for split_name in ("train", "valid", "test"):
        src_rows = list(iter_jsonl(source_dir / f"{split_name}.jsonl"))
        fitted_rows: list[dict[str, Any]] = []
        fit_counts = {"kept": 0, "truncated": 0, "dropped_fit": 0}
        for row in tqdm(src_rows, desc=f"Fit {split_name}", unit="row"):
            fitted, status = fit_row_truncation_safe(row, tokenizer, limit)
            if fitted is None:
                fit_counts["dropped_fit"] += 1
                continue
            fit_counts["kept" if status == "kept" else "truncated"] += 1
            fitted_rows.append(fitted)

        if split_name == "test":
            for d in dirs.values():
                write_jsonl(d / "test.jsonl", iter(fitted_rows))
            stats["splits"]["test"] = {"rows": len(fitted_rows), "fit_counts": fit_counts}
            continue

        kept_none = list(fitted_rows)
        kept_ceoa: list[dict[str, Any]] = []
        kept_weighted: list[dict[str, Any]] = []
        ceoa_dropped = 0
        weighted_dropped = 0
        sum_total = 0

        for row in fitted_rows:
            if row.get("task") != "summarization":
                kept_ceoa.append(row)
                kept_weighted.append(row)
                continue
            sum_total += 1
            rid = str(row["report_id"])
            rep_text = reports[rid]
            summary_txt = row["completion"]

            # Filter 2: Current CEOA filter
            drop_ceoa = False
            if summary_omits_documented_field(rep_text, summary_txt):
                drop_ceoa = True
            else:
                audit = ceoa_by_key.get((split_name, rid))
                if audit and critical_drop_reason(audit, summary_txt, legacy_ceoa_cfg, report_text=rep_text):
                    drop_ceoa = True
            if drop_ceoa:
                ceoa_dropped += 1
            else:
                kept_ceoa.append(row)

            # Filter 3: Unified weighted quality scorer
            q_rec = score_summary_quality(
                report_id=rid,
                patient_id=row.get("patient_id"),
                report_text=rep_text,
                summary=summary_txt,
                target_kind="training_target",
                ceoa_audit=ceoa_by_key.get((split_name, rid)),
                penalties_config=penalties_cfg,
                min_score=min_score,
            )
            audit_records.append(q_rec)
            if q_rec.decision == "keep":
                kept_weighted.append(row)
            else:
                weighted_dropped += 1

        write_jsonl(dirs["none"] / f"{split_name}.jsonl", iter(kept_none))
        write_jsonl(dirs["current_ceoa"] / f"{split_name}.jsonl", iter(kept_ceoa))
        write_jsonl(dirs["weighted"] / f"{split_name}.jsonl", iter(kept_weighted))
        stats["splits"][split_name] = {
            "fit_counts": fit_counts,
            "total_summaries": sum_total,
            "none_rows": len(kept_none),
            "current_ceoa_rows": len(kept_ceoa),
            "current_ceoa_dropped_summaries": ceoa_dropped,
            "weighted_rows": len(kept_weighted),
            "weighted_dropped_summaries": weighted_dropped,
            "weighted_summary_retention": round((sum_total - weighted_dropped) / sum_total, 4) if sum_total else 1.0,
        }

    out_dir = resolve_path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_audit_csv(audit_records, out_dir / "audit_training_targets.csv")
    stats["training_target_audit_before"] = summarize_quality_records(audit_records)
    stats["training_target_audit_after_weighted"] = summarize_quality_records(
        [r for r in audit_records if r.decision == "keep"]
    )
    write_json(out_dir / "filter_build_summary.json", stats)
    manifest = create_run_manifest(
        run_id="stage3_filter_build",
        stage="stage3",
        data_version="v2_stage3_filters",
        split="train + valid + test",
        output_dir=out_dir,
        model=cfg["model"],
        config_path=cfg.get("_config_path"),
        seed=int(cfg.get("seed", 42)),
        reproduction_command="PYTHONPATH=src .venv/bin/python -m filtering.filter_v2 --build-datasets",
    )
    write_run_manifest(manifest, out_dir / "filter_build_manifest.json")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 CEOA cache and weighted filtering builder.")
    parser.add_argument("--config", default="configs/v2/quality_filter.yaml")
    parser.add_argument("--cache-ceoa", action="store_true")
    parser.add_argument("--build-datasets", action="store_true")
    parser.add_argument("--audit-preds", nargs="*", default=None, help="Pairs of name=path JSONL summary predictions.")
    parser.add_argument("--audit-split", default="dev")
    parser.add_argument("--audit-output", default="results/v2/stage3/ceoa_dev_summaries.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.cache_ceoa:
        print(json.dumps(cache_ceoa_on_summaries(cfg, limit=args.limit), indent=2))
    if args.build_datasets:
        print(json.dumps(build_stage3_datasets(cfg), indent=2))
    if args.audit_preds:
        preds_map: dict[str, Path] = {}
        for item in args.audit_preds:
            if "=" not in item:
                raise ValueError(f"Expected name=path for --audit-preds, got {item}")
            k, v = item.split("=", 1)
            preds_map[k] = resolve_path(v)
        print(json.dumps(audit_generated_summaries(cfg, preds_map, args.audit_split, resolve_path(args.audit_output)), indent=2))


if __name__ == "__main__":
    main()
