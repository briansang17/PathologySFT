"""Evaluation-only CEOA audit of saved TCGA-242 narrative summaries.

This module loads existing summary JSONL files, optionally rebuilds the rule
baseline, and scores each `(report, summary)` pair with the local CEOA pipeline.
TCGA-242 is never written into a training file. CEOA coverage labels are model
predictions trained on synthetic omissions. They are not clinician-adjudicated
omission labels and are not clinical validity.

Example:
    HF_HUB_OFFLINE=1 PYTHONPATH=src \\
      clinical-evidence-omission-auditor/.venv/bin/python -m evaluation.ceoa_audit \\
      --config configs/ceoa_audit.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from evaluation.narrative_tasks import load_cases, rule_summary, score_summary_lookup
from utils.config import ROOT, load_config, resolve_path
from utils.io import iter_jsonl, write_jsonl
from utils.logging import get_logger, write_json

logger = get_logger("evaluation.ceoa_audit")

REPORT_MARKER = "Report:\n"
GOLD_FIELD_TO_FINDING = {
    "histologic_grade": "Tumor grade",
    "tumor_size": "Tumor size",
    "lymph_nodes_positive": "Lymph node involvement",
    "margins": "Margin status",
    "lymphovascular_invasion": "Lymphovascular invasion",
    "perineural_invasion": "Perineural invasion",
    "histology": "Diagnosis",
}
HIGH_SEVERITY = {"Critical", "High"}


def extract_report_from_prompt(prompt: str) -> str:
    """Return the source report text that follows the `Report:` marker."""
    text = prompt or ""
    if REPORT_MARKER in text:
        return text.split(REPORT_MARKER, 1)[1]
    marker = "Report:"
    if marker in text:
        return text.split(marker, 1)[1].lstrip()
    raise ValueError("Prompt is missing a Report: section")


def load_summary_outputs(path: Path) -> dict[str, str]:
    """Load generated summaries keyed by report_id. Empty or failed rows stay blank."""
    summaries = {}
    for record in iter_jsonl(path):
        report_id = record.get("report_id")
        if not report_id:
            continue
        if record.get("error"):
            summaries[str(report_id)] = ""
            continue
        summaries[str(report_id)] = str(record.get("output") or "")
    return summaries


def load_system_summaries(config: dict, cases: list[dict]) -> dict[str, dict[str, str]]:
    """Build one summary lookup per named system.

    The `rules` system is regenerated from the same extractor used by the
    narrative-task baseline. Model systems are read from saved JSONL files.
    """
    systems = {}
    for name, spec in (config.get("systems") or {}).items():
        source = spec.get("source")
        if source == "rules":
            systems[name] = {case["report_id"]: rule_summary(case["text"]) for case in cases}
            continue
        if source != "jsonl":
            raise ValueError(f"Unsupported summary source for {name}: {source}")
        path = resolve_path(spec["path"])
        if not path.exists():
            raise FileNotFoundError(f"Summary file missing for {name}: {path}")
        systems[name] = load_summary_outputs(path)
    return systems


def _ratio(numerator: float, denominator: float) -> float:
    """Return a rounded rate, treating a zero denominator as zero."""
    if denominator <= 0:
        return 0.0
    return round(float(numerator) / float(denominator), 4)


def gold_field_alignment(case: dict, findings: list[dict]) -> dict[str, Any]:
    """Compare CEOA finding coverage with TCGA-242 gold fields when a tag exists.

    A gold-known field is treated as CEOA-covered only when at least one salient
    source sentence of the matching finding type is Fully covered. This remains
    an automatic silver check, not a clinician omission label.
    """
    by_type: dict[str, list[dict]] = {}
    for finding in findings:
        if not finding.get("is_salient"):
            continue
        by_type.setdefault(str(finding.get("finding_category") or ""), []).append(finding)

    fields = {}
    known = 0
    tagged = 0
    covered = 0
    contradicted = 0
    for gold_name, finding_type in GOLD_FIELD_TO_FINDING.items():
        gold = (case.get("gold") or {}).get(gold_name) or {}
        status = gold.get("status")
        if gold_name in {"histology", "histologic_grade", "tumor_size"} and status != "present":
            continue
        if status not in {"present", "absent"}:
            continue
        known += 1
        matches = by_type.get(finding_type) or []
        field = {
            "gold_status": status,
            "finding_type": finding_type,
            "n_salient_source_sentences": len(matches),
            "ceoa_tagged": bool(matches),
            "fully_covered": False,
            "contradicted": False,
        }
        if matches:
            tagged += 1
            field["fully_covered"] = any(
                item.get("predicted_coverage_category") == "Fully covered" for item in matches
            )
            field["contradicted"] = any(
                item.get("predicted_coverage_category") == "Contradicted" for item in matches
            )
            covered += int(field["fully_covered"])
            contradicted += int(field["contradicted"])
        fields[gold_name] = field
    return {
        "gold_known_fields": known,
        "ceoa_tagged_fields": tagged,
        "fully_covered_fields": covered,
        "contradicted_fields": contradicted,
        "tagged_coverage": _ratio(covered, tagged),
        "fields": fields,
    }


def aggregate_system_metrics(
    name: str,
    audits: list[dict],
    gold_scores: dict[str, Any],
) -> dict[str, Any]:
    """Average CEOA overview rates and gold-aligned coverage for one system."""
    n = len(audits)
    salient = sum(int(item["overview"]["salient_findings"]) for item in audits)
    fully = sum(int(item["overview"]["fully_covered"]) for item in audits)
    partial = sum(int(item["overview"]["partially_covered"]) for item in audits)
    omitted = sum(int(item["overview"]["omissions"]) for item in audits)
    contradictions = sum(int(item["overview"]["contradictions"]) for item in audits)
    reports_with_omission = sum(
        1
        for item in audits
        if int(item["overview"]["omissions"]) + int(item["overview"]["partially_covered"]) > 0
    )
    reports_with_contradiction = sum(1 for item in audits if int(item["overview"]["contradictions"]) > 0)
    high_severity = 0
    ranked = 0
    gold_known = 0
    gold_tagged = 0
    gold_covered = 0
    gold_contra = 0
    for item in audits:
        omissions = item.get("ranked_omissions") or []
        ranked += len(omissions)
        high_severity += sum(1 for rec in omissions if str(rec.get("severity_category")) in HIGH_SEVERITY)
        alignment = item.get("gold_alignment") or {}
        gold_known += int(alignment.get("gold_known_fields") or 0)
        gold_tagged += int(alignment.get("ceoa_tagged_fields") or 0)
        gold_covered += int(alignment.get("fully_covered_fields") or 0)
        gold_contra += int(alignment.get("contradicted_fields") or 0)

    coverage_rates = [float(item["overview"]["coverage_rate"]) for item in audits]
    mean_coverage = round(sum(coverage_rates) / n, 4) if n else 0.0
    return {
        "system": name,
        "n_reports": n,
        "mean_sentence_coverage_rate": mean_coverage,
        "salient_findings": salient,
        "fully_covered": fully,
        "partially_covered": partial,
        "omissions": omitted,
        "contradictions": contradictions,
        "micro_coverage_rate": _ratio(fully, salient),
        "omission_or_partial_rate": _ratio(omitted + partial, salient),
        "contradiction_rate": _ratio(contradictions, salient),
        "reports_with_omission_or_partial": reports_with_omission,
        "report_omission_rate": _ratio(reports_with_omission, n),
        "reports_with_contradiction": reports_with_contradiction,
        "report_contradiction_rate": _ratio(reports_with_contradiction, n),
        "ranked_omissions": ranked,
        "high_severity_ranked_omissions": high_severity,
        "mean_ranked_omissions": _ratio(ranked, n),
        "gold_aligned": {
            "gold_known_fields": gold_known,
            "ceoa_tagged_fields": gold_tagged,
            "fully_covered_fields": gold_covered,
            "contradicted_fields": gold_contra,
            "tagged_coverage": _ratio(gold_covered, gold_tagged),
            "tagged_contradiction_rate": _ratio(gold_contra, gold_tagged),
        },
        "substring_gold_fact_coverage": gold_scores,
    }


def compact_audit(audit: dict, gold_alignment: dict, include_all_findings: bool) -> dict:
    """Drop bulky sentence tables unless the config asks to keep them."""
    payload = {
        "overview": audit["overview"],
        "ranked_omissions": audit.get("ranked_omissions") or [],
        "contradictions": audit.get("contradictions") or [],
        "covered_findings": (audit.get("covered_findings") or [])[:12],
        "gold_alignment": gold_alignment,
    }
    if include_all_findings:
        payload["all_findings"] = audit.get("all_findings") or []
    return payload


def _import_ceoa(ceoa_root: Path):
    """Import CEOA from its repository root without mixing it with PathologySFT packages."""
    root = str(ceoa_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.inference.auditor import CEOAuditor

    return CEOAuditor


def save_resolved_config(config: dict, path: Path) -> None:
    """Write the active audit parameters for reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {key: value for key, value in config.items() if key != "_config_path"}
    snapshot["_config_path"] = config.get("_config_path")
    path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")


def run_audit(config: dict) -> dict:
    """Audit every configured system and write per-report JSONL plus comparison metrics."""
    limit = int(config.get("limit") or 0)
    cases = load_cases(config)
    if limit > 0:
        cases = cases[:limit]
    systems = load_system_summaries(config, cases)
    include_all = bool(config.get("include_all_findings"))
    audits_dir = resolve_path(config.get("audits_dir", "results/predictions/ceoa_audit"))
    metrics_path = resolve_path(config.get("metrics_path", "results/metrics/ceoa_audit.json"))
    snapshot_path = resolve_path(config.get("config_snapshot", "results/ceoa_audit_resolved_config.yaml"))
    save_resolved_config(config, snapshot_path)

    ceoa_root = resolve_path(config["ceoa_root"])
    CEOAuditor = _import_ceoa(ceoa_root)
    ceoa_config = resolve_path(config["ceoa_config"])
    auditor = CEOAuditor(config_path=ceoa_config, low_memory_mode=True)
    salience_threshold = config.get("salience_threshold")
    sal_thresh = float(
        salience_threshold
        if salience_threshold is not None
        else auditor.cfg["salience_model"]["salience_threshold"]
    )

    logger.info("Preprocessing %d TCGA-242 reports", len(cases))
    frames = [
        auditor.preprocess_report(case["text"])
        for case in tqdm(cases, desc="CEOA preprocess", unit="report")
    ]
    try:
        salience_scores = auditor._score_frames_salience(frames, show_progress=True)
        auditor._release_salience_backend()

        stored = {
            "evaluation_kind": "automatic_silver",
            "clinical_validity": False,
            "n_reports": len(cases),
            "limit": limit,
            "notes": (
                "CEOA Model B coverage labels were trained on synthetic omissions and paraphrases. "
                "TCGA-242 gold fact coverage uses substring/polarity matching. Neither result is a "
                "clinician review of omitted findings."
            ),
            "systems": {},
        }
        tolerance = float(config.get("size_tolerance_cm", 0.15))
        for name, summaries in systems.items():
            logger.info("Auditing %s summaries", name)
            texts = [summaries.get(case["report_id"], "") for case in cases]
            coverage_scores = auditor._score_frames_coverage(frames, texts, show_progress=True)
            auditor._release_coverage_backend()
            audits = []
            records = []
            for case, frame, sal, cov, summary in zip(cases, frames, salience_scores, coverage_scores, texts):
                audit = auditor._assemble_audit(frame, sal, cov, summary, sal_thresh, 0.0)
                alignment = gold_field_alignment(case, audit.get("all_findings") or [])
                compact = compact_audit(audit, alignment, include_all)
                compact.update(
                    {
                        "report_id": case["report_id"],
                        "patient_id": case.get("patient_id"),
                        "system": name,
                        "summary": summary,
                    }
                )
                audits.append(compact)
                records.append(compact)
            audit_path = audits_dir / f"{name}.jsonl"
            write_jsonl(audit_path, iter(records))
            gold_scores = score_summary_lookup(cases, summaries, tolerance)
            stored["systems"][name] = aggregate_system_metrics(name, audits, gold_scores)
            stored["systems"][name]["audit_path"] = str(audit_path.relative_to(ROOT))
    finally:
        auditor._release_salience_backend()
        auditor._release_coverage_backend()

    write_json(metrics_path, stored)
    return stored


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit saved TCGA-242 summaries with CEOA.")
    parser.add_argument("--config", default="configs/ceoa_audit.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional report cap for a smoke test.")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    config = load_config(args.config)
    if args.limit is not None:
        config["limit"] = args.limit
    result = run_audit(config)
    print(json.dumps({"metrics_path": config.get("metrics_path"), "systems": list(result["systems"])}, indent=2))


if __name__ == "__main__":
    main()
