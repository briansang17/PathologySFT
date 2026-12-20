"""Stage 2 evaluation: BM25 proxy Recall@5/@10 and Full-Report vs BM25 Gemma extraction.

Scores TCGA-242 `dev` half ONLY. Computes JSON validity, raw vs post-verifier
unsupported value rates, abstention, end-to-end accuracy, length stratification,
and retrieval-failure vs interpretation-failure attribution.

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.eval_retrieval_extraction --build
    PYTHONPATH=src .venv/bin/python -m training.inference --config configs/v2/retrieval_eval.yaml \
        --data results/v2/stage2/dev_prompts_full.jsonl --output results/v2/stage2/dev_preds_full.jsonl --limit 500 --execute
    PYTHONPATH=src .venv/bin/python -m training.inference --config configs/v2/retrieval_eval.yaml \
        --data results/v2/stage2/dev_prompts_bm25.jsonl --output results/v2/stage2/dev_preds_bm25.jsonl --limit 500 --execute
    PYTHONPATH=src .venv/bin/python -m evaluation.eval_retrieval_extraction --score
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from data.extract import normalize_report_text
from data.schema import FindingStatus
from evaluation.benchmark import _value_match
from evaluation.bootstrap import paired_bootstrap_ratio_diff
from evaluation.common import parse_json_object
from evaluation.narrative_tasks import grade_stated, nodes_stated, polarity_stated, size_stated
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import PRIOR_EXPOSURE_NOTE, filter_cases_by_split, load_tcga242_split
from interfaces.manifest import create_run_manifest, write_run_manifest
from retrieval.bm25 import build_retrieved_context, retrieve_field_chunks
from retrieval.chunker import chunk_report
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION
from verification.verifier import verify_extraction_bundle

LOGGER = get_logger("evaluation.eval_retrieval_extraction")

FIELDS = (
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

PROXY_RECALL_FIELDS = (
    "histologic_grade",
    "tumor_size",
    "lymph_nodes_positive",
    "margins",
    "lymphovascular_invasion",
    "perineural_invasion",
    "laterality",
    "pathologic_stage",
)


def extraction_v2_prompt(context_text: str) -> str:
    """Evidence-first extraction prompt requesting field, status, value, unit, evidence, source_section."""
    return (
        "Extract only explicitly documented pathology findings from the text below.\n"
        "Return one JSON object with keys: "
        + ", ".join(FIELDS)
        + ".\n"
        "Each value must be an object with keys: status (present, absent, unknown, indeterminate), "
        "value (null if absent or unknown), unit (cm/mm for tumor_size, else null), "
        "evidence (exact quotation copied from the text, or null if unknown), "
        "source_section (section name).\n"
        "Do not guess or report confidence.\n\n"
        f"Report:\n{context_text}\n\n"
        "Return the JSON object now."
    )


def _compact_full_report(text: str, max_chars: int) -> str:
    """Keep head + tail up to max_chars for fair full-report 1024-token comparison."""
    norm = normalize_report_text(text)
    if len(norm) <= max_chars:
        return norm
    head = max_chars // 3
    tail = max_chars - head - 7
    return norm[:head].rstrip() + "\n...\n" + norm[-tail:].lstrip()


def _proxy_match_in_passages(field: str, gold: dict[str, Any], text: str, tolerance: float = 0.15) -> bool:
    """Proxy check for whether the expert gold value/polarity appears in retrieved passages."""
    status = gold.get("status")
    val = gold.get("value")
    if status not in {"present", "absent"}:
        return False
    if field == "histologic_grade":
        return grade_stated(text, val, bare=False) or bool(
            re.search(r"\b(?:well|moderately|poorly)\s+differentiated\b", text, re.I)
        )
    if field == "tumor_size":
        return size_stated(text, val, tolerance)
    if field == "lymph_nodes_positive":
        return nodes_stated(text, val)
    if field in {"margins", "lymphovascular_invasion", "perineural_invasion"}:
        return polarity_stated(text, field, status == "present")
    if field in {"laterality", "pathologic_stage"}:
        return bool(val) and str(val).lower() in text.lower()
    return False


def compute_proxy_retrieval_recall(cases: list[dict[str, Any]], tolerance: float = 0.15) -> dict[str, Any]:
    """Estimate proxy Recall@5 and Recall@10 on fields where string/value matching is meaningful."""
    stats = {f: {"known": 0, "hit_5": 0, "hit_10": 0} for f in PROXY_RECALL_FIELDS}
    for c in cases:
        chunks = chunk_report(c["text"])
        for f in PROXY_RECALL_FIELDS:
            gold = c["gold"][f]
            if gold.get("status") not in {"present", "absent"}:
                continue
            if f in {"histologic_grade", "tumor_size", "laterality", "pathologic_stage"} and gold.get("status") != "present":
                continue
            stats[f]["known"] += 1
            ranked_10 = retrieve_field_chunks(chunks, f, top_k=10)
            txt_5 = "\n".join(ch.text for ch in ranked_10[:5])
            txt_10 = "\n".join(ch.text for ch in ranked_10)
            if _proxy_match_in_passages(f, gold, txt_5, tolerance):
                stats[f]["hit_5"] += 1
            if _proxy_match_in_passages(f, gold, txt_10, tolerance):
                stats[f]["hit_10"] += 1

    per_field: dict[str, Any] = {}
    tot_known = tot_5 = tot_10 = 0
    for f, b in stats.items():
        k = b["known"]
        tot_known += k
        tot_5 += b["hit_5"]
        tot_10 += b["hit_10"]
        per_field[f] = {
            "n_known": k,
            "low_n_warning": k < 20,
            "proxy_recall_at_5": round(b["hit_5"] / k, 4) if k else None,
            "proxy_recall_at_10": round(b["hit_10"] / k, 4) if k else None,
        }
    return {
        "evaluation_kind": "proxy_recall",
        "note": "Proxy Recall@5/@10 checks whether the expert gold value or differentiation phrase appears in retrieved passages.",
        "macro_items_known": tot_known,
        "micro_proxy_recall_at_5": round(tot_5 / tot_known, 4) if tot_known else 0.0,
        "micro_proxy_recall_at_10": round(tot_10 / tot_known, 4) if tot_known else 0.0,
        "per_field": per_field,
    }


def _length_bucket(text: str) -> str:
    n = len(normalize_report_text(text))
    if n < 1500:
        return "short_<1500"
    if n <= 4000:
        return "medium_1500_4000"
    return "long_>4000"


def build_stage2_prompts(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write identical-case full-report and BM25-retrieved prompt JSONLs on TCGA-242 dev."""
    split_data = load_tcga242_split(cfg["split_path"])
    eval_cfg = load_config(cfg["eval_config"])
    dev_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "dev")

    bm25_cfg = cfg["bm25"]
    full_max = int(cfg.get("full_report_max_chars", 2600))
    out_dir = resolve_path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    full_rows: list[dict[str, Any]] = []
    bm25_rows: list[dict[str, Any]] = []
    for c in dev_cases:
        rid = str(c["report_id"])
        pid = str(c.get("patient_id") or rid)
        text = c["text"]
        full_ctx = _compact_full_report(text, full_max)
        bm25_ctx, by_field = build_retrieved_context(
            text,
            FIELDS,
            max_chars_per_chunk=int(bm25_cfg["max_chars_per_chunk"]),
            overlap_chars=int(bm25_cfg["overlap_chars"]),
            top_k_per_field=int(bm25_cfg["top_k_per_field"]),
            max_total_chars=int(bm25_cfg["max_total_chars"]),
        )
        retrieved_ids = {f: [ch.chunk_id for ch in chs] for f, chs in by_field.items()}
        full_rows.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "task": "extraction_v2",
                "prompt": extraction_v2_prompt(full_ctx),
                "reference": {"mode": "full_report", "length_bucket": _length_bucket(text)},
            }
        )
        bm25_rows.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "task": "extraction_v2",
                "prompt": extraction_v2_prompt(bm25_ctx),
                "reference": {
                    "mode": "bm25",
                    "length_bucket": _length_bucket(text),
                    "retrieved_chunk_ids": retrieved_ids,
                },
            }
        )

    write_jsonl(out_dir / "dev_prompts_full.jsonl", iter(full_rows))
    write_jsonl(out_dir / "dev_prompts_bm25.jsonl", iter(bm25_rows))
    proxy_recall = compute_proxy_retrieval_recall(dev_cases, float(eval_cfg.get("size_tolerance_cm", 0.15)))
    write_json(out_dir / "proxy_retrieval_recall.json", proxy_recall)
    return {"n_dev": len(dev_cases), "proxy_recall": proxy_recall}


def _parse_extraction_json(output_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse JSON object or first dict element of a JSON array, normalizing whitespace/case keys."""
    raw = (output_text or "").strip()
    parsed, err = parse_json_object(raw)
    if isinstance(parsed, dict):
        return {str(k).strip().lower(): v for k, v in parsed.items()}, None
    # Handle JSON array of dicts (e.g. when model emits one dict per retrieved section)
    start = raw.find("[")
    if start >= 0:
        import json as _json

        snippet = raw[start:]
        for cand in (snippet, snippet.rstrip(", \n") + "}]", snippet.rstrip(", \n") + "]"):
            try:
                arr = _json.loads(cand)
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    merged: dict[str, Any] = {}
                    for item in arr:
                        if isinstance(item, dict):
                            for k, v in item.items():
                                kl = str(k).strip().lower()
                                if kl not in merged or merged[kl] in (None, "", "None", "unknown"):
                                    merged[kl] = v
                    return merged, None
            except Exception:
                continue
    return None, err or "invalid_json"


def _normalize_candidate(field: str, raw: Any) -> dict[str, Any]:
    if raw is None:
        return {"status": "unknown", "value": None, "unit": None, "evidence": None, "source_section": None}
    if not isinstance(raw, dict):
        # Model emitted flat scalar/string (common in zero-shot base Gemma); treat as unquoted claim
        txt = str(raw).strip()
        low = txt.lower()
        if not txt or low in {"none", "null", "unknown", "not mentioned", "not documented", "n/a", "na"}:
            return {"status": "unknown", "value": None, "unit": None, "evidence": None, "source_section": None}
        if low in {"negative", "absent", "not identified", "uninvolved", "free", "clear"}:
            return {"status": "absent", "value": 0 if field == "lymph_nodes_positive" else None, "unit": None, "evidence": None, "source_section": None}
        if low in {"positive", "present", "involved", "identified"}:
            val = "involved" if field == "margins" else ("present" if field in {"lymphovascular_invasion", "perineural_invasion"} else txt)
            return {"status": "present", "value": val, "unit": None, "evidence": None, "source_section": None}
        unit = "mm" if "mm" in low else ("cm" if "cm" in low else None)
        val_out: Any = txt
        if field == "tumor_size":
            m = re.search(r"(\d+(?:\.\d+)?)", txt)
            if m:
                num = float(m.group(1))
                val_out = round(num / 10.0, 2) if unit == "mm" else round(num, 2)
                unit = unit or "cm"
            else:
                val_out = None
        elif field in {"lymph_nodes_positive", "lymph_nodes_examined"}:
            m = re.search(r"(\d+)", txt)
            if m:
                val_out = int(m.group(1))
                if field == "lymph_nodes_positive" and val_out == 0:
                    return {"status": "absent", "value": 0, "unit": None, "evidence": None, "source_section": None}
            else:
                val_out = None
        return {"status": "present", "value": val_out, "unit": unit, "evidence": None, "source_section": None}
    status = str(raw.get("status") or "unknown").strip().lower()
    if status not in {"present", "absent", "unknown", "indeterminate", "not_applicable"}:
        status = "unknown"
    val = raw.get("value")
    unit = raw.get("unit")
    if field == "tumor_size" and status == "present" and val is not None:
        try:
            num = float(re.sub(r"[^0-9.]", "", str(val)))
            if str(unit or "").lower() == "mm":
                val = round(num / 10.0, 2)
                unit = "mm"
            else:
                val = round(num, 2)
                unit = "cm"
        except ValueError:
            val = None
    if field in {"lymph_nodes_positive", "lymph_nodes_examined"} and val is not None:
        try:
            val = int(float(val))
        except (TypeError, ValueError):
            val = None
    return {
        "status": status,
        "value": val,
        "unit": unit,
        "evidence": raw.get("evidence"),
        "source_section": raw.get("source_section"),
    }


def _score_predictions(
    cases: list[dict[str, Any]],
    preds_path: Path,
    mode: str,
    tolerance: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score raw and post-verifier extraction predictions on TCGA-242 dev."""
    by_id = {rec.get("report_id"): rec for rec in iter_jsonl(preds_path)}
    valid_json = 0
    raw_claims = raw_unsupported = raw_abstain = 0
    ver_claims = ver_unsupported = ver_abstain = 0
    verifier_counts: Counter[str] = Counter()
    retrieval_failures = 0
    interpretation_failures = 0

    raw_correct_all = ver_correct_all = total_items = 0
    raw_known_correct = ver_known_correct = total_known = 0
    length_stats: dict[str, dict[str, int]] = {}
    per_case_metrics: list[dict[str, Any]] = []

    for c in cases:
        rid = str(c["report_id"])
        pid = str(c.get("patient_id") or rid)
        bucket_name = _length_bucket(c["text"])
        lb = length_stats.setdefault(
            bucket_name,
            {"n_reports": 0, "known": 0, "raw_known_ok": 0, "ver_known_ok": 0, "raw_unsup": 0, "ver_unsup": 0},
        )
        lb["n_reports"] += 1

        rec = by_id.get(rid) or {}
        parsed, err = _parse_extraction_json(rec.get("output") or "")
        is_valid = err is None and isinstance(parsed, dict)
        valid_json += int(is_valid)

        ev_map = parsed.get("evidence") if (is_valid and isinstance(parsed.get("evidence"), dict)) else {}
        cands = {}
        for f in FIELDS:
            cand = _normalize_candidate(f, parsed.get(f) if is_valid else None)
            if cand.get("evidence") is None and f in ev_map and ev_map[f]:
                cand["evidence"] = str(ev_map[f])
            cands[f] = cand
        chunks = chunk_report(c["text"])
        chunks_by_f = {f: retrieve_field_chunks(chunks, f, top_k=3) for f in FIELDS} if mode == "bm25" else {}
        verified = verify_extraction_bundle(cands, c["text"], chunks_by_f)

        case_ver_ok = 0
        case_raw_ok = 0
        case_known = 0
        case_raw_unsup = 0
        case_ver_unsup = 0
        case_claims = 0

        for f in FIELDS:
            gold = c["gold"][f]
            cand = cands[f]
            v_res = verified[f]
            verifier_counts[v_res.verifier_status] += 1

            total_items += 1
            raw_is_abstain = cand["status"] == "unknown"
            raw_abstain += int(raw_is_abstain)
            if not raw_is_abstain:
                raw_claims += 1
                case_claims += 1
                if v_res.verifier_status == "rejected":
                    raw_unsupported += 1
                    case_raw_unsup += 1
                    lb["raw_unsup"] += 1

            # Post-verifier prediction abstains on rejected or unverifiable claims
            if v_res.verifier_status == "verified":
                post_pred = {"status": v_res.status.value, "value": v_res.value}
                ver_claims += 1
            else:
                post_pred = {"status": "unknown", "value": None}
                ver_abstain += 1

            raw_pred = {"status": cand["status"], "value": cand["value"]}
            raw_ok = _value_match(f, gold, raw_pred, tolerance)
            ver_ok = _value_match(f, gold, post_pred, tolerance)
            raw_correct_all += int(raw_ok)
            ver_correct_all += int(ver_ok)

            if gold.get("status") in {"present", "absent"}:
                total_known += 1
                case_known += 1
                lb["known"] += 1
                raw_known_correct += int(raw_ok)
                ver_known_correct += int(ver_ok)
                case_raw_ok += int(raw_ok)
                case_ver_ok += int(ver_ok)
                lb["raw_known_ok"] += int(raw_ok)
                lb["ver_known_ok"] += int(ver_ok)

                if mode == "bm25" and not ver_ok and f in PROXY_RECALL_FIELDS:
                    ctx_txt = "\n".join(ch.text for ch in chunks_by_f[f])
                    if _proxy_match_in_passages(f, gold, ctx_txt, tolerance):
                        interpretation_failures += 1
                    else:
                        retrieval_failures += 1

        per_case_metrics.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "known": case_known,
                "raw_known_ok": case_raw_ok,
                "ver_known_ok": case_ver_ok,
                "raw_claims": case_claims,
                "raw_unsup": case_raw_unsup,
                "ver_unsup": case_ver_unsup,
                "json_valid": int(is_valid),
            }
        )

    length_summary = {
        k: {
            "n_reports": v["n_reports"],
            "raw_accuracy_when_known": round(v["raw_known_ok"] / v["known"], 4) if v["known"] else None,
            "verified_accuracy_when_known": round(v["ver_known_ok"] / v["known"], 4) if v["known"] else None,
            "raw_unsupported_claims": v["raw_unsup"],
            "verified_unsupported_claims": v["ver_unsup"],
        }
        for k, v in sorted(length_stats.items())
    }
    summary = {
        "mode": mode,
        "n_reports": len(cases),
        "json_validity": round(valid_json / len(cases), 4) if cases else 0.0,
        "raw": {
            "overall_accuracy": round(raw_correct_all / total_items, 4) if total_items else 0.0,
            "accuracy_when_known": round(raw_known_correct / total_known, 4) if total_known else 0.0,
            "unsupported_value_rate": round(raw_unsupported / raw_claims, 4) if raw_claims else 0.0,
            "abstention_rate": round(raw_abstain / total_items, 4) if total_items else 0.0,
            "n_claims": raw_claims,
            "n_unsupported": raw_unsupported,
        },
        "post_verifier": {
            "overall_accuracy": round(ver_correct_all / total_items, 4) if total_items else 0.0,
            "accuracy_when_known": round(ver_known_correct / total_known, 4) if total_known else 0.0,
            "unsupported_value_rate": 0.0,
            "abstention_rate": round(ver_abstain / total_items, 4) if total_items else 0.0,
            "n_verified_claims": ver_claims,
        },
        "verifier_status_counts": dict(verifier_counts),
        "by_report_length": length_summary,
        "error_attribution": (
            {
                "retrieval_failures_proxy": retrieval_failures,
                "interpretation_failures_proxy": interpretation_failures,
            }
            if mode == "bm25"
            else None
        ),
    }
    return summary, per_case_metrics


def score_stage2(cfg: dict[str, Any]) -> dict[str, Any]:
    split_data = load_tcga242_split(cfg["split_path"])
    eval_cfg = load_config(cfg["eval_config"])
    dev_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "dev")
    tolerance = float(eval_cfg.get("size_tolerance_cm", 0.15))
    out_dir = resolve_path(cfg["out_dir"])

    full_summary, full_cases = _score_predictions(dev_cases, out_dir / "dev_preds_full.jsonl", "full", tolerance)
    bm25_summary, bm25_cases = _score_predictions(dev_cases, out_dir / "dev_preds_bm25.jsonl", "bm25", tolerance)

    comparisons = [
        paired_bootstrap_ratio_diff(
            [(a["patient_id"], a["json_valid"], 1.0, b["json_valid"], 1.0) for a, b in zip(full_cases, bm25_cases)],
            metric_name="json_validity",
            system_a="full_report",
            system_b="bm25_retrieval",
            seed=42,
        ).model_dump(mode="json"),
        paired_bootstrap_ratio_diff(
            [(a["patient_id"], a["raw_known_ok"], a["known"], b["raw_known_ok"], b["known"]) for a, b in zip(full_cases, bm25_cases)],
            metric_name="raw_accuracy_when_known",
            system_a="full_report",
            system_b="bm25_retrieval",
            seed=42,
        ).model_dump(mode="json"),
        paired_bootstrap_ratio_diff(
            [(a["patient_id"], a["ver_known_ok"], a["known"], b["ver_known_ok"], b["known"]) for a, b in zip(full_cases, bm25_cases)],
            metric_name="verified_accuracy_when_known",
            system_a="full_report",
            system_b="bm25_retrieval",
            seed=42,
        ).model_dump(mode="json"),
    ]

    proxy_path = out_dir / "proxy_retrieval_recall.json"
    proxy_recall = json.loads(proxy_path.read_text(encoding="utf-8")) if proxy_path.exists() else compute_proxy_retrieval_recall(dev_cases, tolerance)

    report = {
        "project_version": PROJECT_VERSION,
        "stage": "stage2_retrieval_and_verifier",
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "label_kind": "expert_human",
        "split": "tcga242_dev",
        "model": cfg["model"],
        "proxy_retrieval_recall": proxy_recall,
        "full_report": full_summary,
        "bm25_retrieval": bm25_summary,
        "paired_bootstrap_95ci": comparisons,
    }
    write_json(out_dir / "retrieval_eval.json", report)
    manifest = create_run_manifest(
        run_id="stage2_retrieval_eval",
        stage="stage2",
        data_version="tcga242_dev_bm25_vs_full",
        split="tcga242_dev",
        output_dir=out_dir,
        model=cfg["model"],
        config_path=cfg.get("_config_path"),
        resolved_config={k: v for k, v in cfg.items() if k != "_config_path"},
        seed=42,
        reproduction_command="PYTHONPATH=src .venv/bin/python -m evaluation.eval_retrieval_extraction --score",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 retrieval + verifier evaluation on TCGA-242 dev.")
    parser.add_argument("--config", default="configs/v2/retrieval_eval.yaml")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.build:
        res = build_stage2_prompts(cfg)
        print(json.dumps({"built": res["n_dev"], "micro_recall_5": res["proxy_recall"]["micro_proxy_recall_at_5"], "micro_recall_10": res["proxy_recall"]["micro_proxy_recall_at_10"]}, indent=2))
    if args.score:
        rep = score_stage2(cfg)
        print(json.dumps({"full": rep["full_report"], "bm25": rep["bm25_retrieval"], "ci": rep["paired_bootstrap_95ci"]}, indent=2))


if __name__ == "__main__":
    main()
