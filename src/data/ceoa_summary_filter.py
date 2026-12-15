"""Filter repaired summarization targets with CEOA silver coverage labels.

Only train and validation rows are eligible. TCGA-242 is not read. A row is
dropped when the summary lists a documented field as not documented, or when a
CEOA contradiction also disagrees with the repaired extractor label.

CEOA labels were trained on synthetic omissions. They are not clinician review.

Example:
    HF_HUB_OFFLINE=1 PYTHONPATH=src \\
      clinical-evidence-omission-auditor/.venv/bin/python -m data.ceoa_summary_filter \\
      --config configs/ceoa_sft_filter.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

from data.extract import extract_report
from data.summary_consistency import summary_omits_documented_field

FIELD_FOR_CATEGORY = {
    "Lymphovascular invasion": "lymphovascular_invasion",
    "Lymph node involvement": "lymph_nodes_positive",
    "Margin status": "margins",
    "Tumor grade": "histologic_grade",
    "Tumor size": "tumor_size",
    "Diagnosis": "histology",
}
from utils.config import ROOT, load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import get_logger, write_json

logger = get_logger("data.ceoa_summary_filter")


def _import_ceoa(ceoa_root: Path):
    """Import the local CEOA auditor from its repository root."""
    root = str(ceoa_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.inference.auditor import CEOAuditor

    return CEOAuditor


def save_snapshot(config: dict, path: Path) -> None:
    """Write the active filter parameters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {key: value for key, value in config.items() if key != "_config_path"}
    snapshot["_config_path"] = config.get("_config_path")
    path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")


def summary_matches_extractor(report_text: str, summary: str, category: str) -> bool:
    """Return whether the summary states the repaired extractor label for one field."""
    field = FIELD_FOR_CATEGORY.get(category)
    if field is None:
        return False
    payload = extract_report(report_text)[0].model_dump(mode="json")
    status = payload[field]["status"]
    text = summary or ""
    if category == "Lymphovascular invasion":
        expected = {
            "present": "Lymphovascular invasion: present.",
            "absent": "Lymphovascular invasion: explicitly absent.",
            "indeterminate": "Lymphovascular invasion: indeterminate.",
        }.get(status)
        return expected in text if expected else "Lymphovascular invasion:" not in text
    if category == "Diagnosis":
        if status == "present":
            return f"Diagnosis/histology: {payload['histology']['value']}." in text
        return "Diagnosis/histology:" not in text
    if category == "Tumor grade":
        if status == "present":
            return f"Histologic grade: {payload['histologic_grade']['value']}." in text
        if status == "indeterminate":
            return "Histologic grade: conflicting or ambiguous statements are present." in text
        return "Histologic grade:" not in text
    if category == "Tumor size":
        if status == "present":
            return f"Tumor size: {payload['tumor_size']['value']} {payload['tumor_size']['unit']}." in text
        return "Tumor size:" not in text
    if category == "Margin status":
        expected = {
            "present": "Margins: involved.",
            "absent": "Margins: explicitly uninvolved.",
            "indeterminate": "Margins: indeterminate.",
        }.get(status)
        return expected in text if expected else "Margins:" not in text
    positive = payload["lymph_nodes_positive"]
    examined = payload["lymph_nodes_examined"]
    if positive["status"] in {"present", "absent"} and examined["status"] == "present":
        value = 0 if positive["status"] == "absent" else positive["value"]
        return f"Lymph nodes: {value} positive out of {examined['value']} examined." in text
    if positive["status"] == "absent":
        return "Lymph nodes: explicitly negative." in text
    if positive["status"] == "present":
        return f"Lymph nodes: {positive['value']} positive." in text
    if positive["status"] == "indeterminate" or examined["status"] == "indeterminate":
        return "Lymph nodes: counts are conflicting or ambiguous." in text
    return "Lymph nodes:" not in text


def critical_drop_reason(audit: dict, summary: str, config: dict, report_text: str = "") -> str | None:
    """Return a drop reason, or None when the summary can stay in training.

    Documented fields listed as missing are rejected earlier by the extractor.
    A CEOA contradiction drops the row only when the summary also disagrees
    with the repaired extractor. CEOA contradiction labels are silver and can
    flag a summary that still states the source label.
    """
    if not config.get("drop_if_contradicted", True):
        return None
    critical = set(config.get("critical_finding_types") or [])
    for finding in audit.get("all_findings") or []:
        if not finding.get("is_salient"):
            continue
        category = str(finding.get("finding_category") or "")
        if category not in critical:
            continue
        if finding.get("predicted_coverage_category") != "Contradicted":
            continue
        if report_text and summary_matches_extractor(report_text, summary, category):
            continue
        return f"contradicted:{category}"
    return None


def filter_split(
    rows: list[dict],
    reports: dict[str, str],
    auditor,
    config: dict,
    split_name: str,
) -> tuple[list[dict], list[dict]]:
    """Keep non-summary rows and drop inconsistent summarization targets."""
    kept = []
    rejected = []
    summary_rows = [row for row in rows if row.get("task") == "summarization"]
    other_rows = [row for row in rows if row.get("task") != "summarization"]
    kept.extend(other_rows)
    limit = int(config.get("limit") or 0)
    unscored = []
    if limit > 0:
        unscored = summary_rows[limit:]
        summary_rows = summary_rows[:limit]
    pairs = []
    usable = []
    for row in summary_rows:
        report_text = reports.get(row.get("report_id") or "")
        if not report_text:
            rejected.append({"report_id": row.get("report_id"), "split": split_name, "reason": "missing_report"})
            continue
        lexical = summary_omits_documented_field(report_text, row.get("completion") or "")
        if lexical:
            rejected.append(
                {
                    "report_id": row.get("report_id"),
                    "split": split_name,
                    "reason": "extractor_documented_listed_missing",
                    "fields": lexical,
                }
            )
            continue
        pairs.append((report_text, row.get("completion") or ""))
        usable.append(row)
    kept.extend(unscored)
    if not usable:
        return kept, rejected
    batch_size = int(config.get("score_batch_reports") or 32)
    sal_thresh = float(auditor.cfg["salience_model"]["salience_threshold"])
    try:
        for start in tqdm(range(0, len(usable), batch_size), desc=f"{split_name} CEOA", unit="batch"):
            batch_rows = usable[start : start + batch_size]
            batch_pairs = pairs[start : start + batch_size]
            frames = [auditor.preprocess_report(report) for report, _summary in batch_pairs]
            sal_scores = auditor._score_frames_salience(frames, show_progress=False)
            auditor._release_salience_backend()
            cov_scores = auditor._score_frames_coverage(
                frames,
                [summary for _report, summary in batch_pairs],
                show_progress=False,
            )
            auditor._release_coverage_backend()
            for row, frame, sal, cov, (_report, summary) in zip(batch_rows, frames, sal_scores, cov_scores, batch_pairs):
                audit = auditor._assemble_audit(frame, sal, cov, summary, sal_thresh, 0.0)
                reason = critical_drop_reason(audit, summary, config, report_text=_report)
                if reason:
                    rejected.append({"report_id": row.get("report_id"), "split": split_name, "reason": reason})
                else:
                    kept.append(row)
    finally:
        auditor._release_salience_backend()
        auditor._release_coverage_backend()
    return kept, rejected


def run_filter(config: dict) -> dict:
    """Copy source splits, filter summarization targets, and write a new MLX directory."""
    source_dir = resolve_path(config["source_dir"])
    output_dir = resolve_path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_snapshot(config, resolve_path(config.get("config_snapshot", "results/ceoa_sft_filter_resolved_config.yaml")))
    reports = {row["report_id"]: row["text_normalized"] for row in iter_jsonl(resolve_path(config["manifest_path"]))}
    CEOAuditor = _import_ceoa(resolve_path(config["ceoa_root"]))
    auditor = CEOAuditor(config_path=resolve_path(config["ceoa_config"]), low_memory_mode=True)
    summary = {"splits": {}, "clinical_validity": False, "evaluation_kind": "automatic_silver"}
    rejected_all = []
    for split_name in config.get("splits") or ["train", "valid"]:
        source = source_dir / f"{split_name}.jsonl"
        if not source.exists():
            raise FileNotFoundError(f"Missing source split: {source}")
        rows = list(iter_jsonl(source))
        kept, rejected = filter_split(rows, reports, auditor, config, split_name)
        write_jsonl(output_dir / f"{split_name}.jsonl", iter(kept))
        rejected_all.extend(rejected)
        summary["splits"][split_name] = {
            "source_rows": len(rows),
            "kept_rows": len(kept),
            "rejected_summaries": len(rejected),
        }
        logger.info("%s kept %d / %d", split_name, len(kept), len(rows))
    test_source = source_dir / "test.jsonl"
    if test_source.exists():
        shutil.copyfile(test_source, output_dir / "test.jsonl")
        summary["splits"]["test"] = {"copied_unfiltered": True, "rows": sum(1 for _ in iter_jsonl(test_source))}
    write_jsonl(output_dir / "rejected.jsonl", iter(rejected_all))
    write_json(resolve_path(config.get("metrics_path", "results/metrics/ceoa_sft_filter.json")), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter summarization SFT targets with CEOA.")
    parser.add_argument("--config", default="configs/ceoa_sft_filter.yaml")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    config = load_config(args.config)
    if args.limit is not None:
        config["limit"] = args.limit
    print(json.dumps(run_filter(config), indent=2))


if __name__ == "__main__":
    main()
