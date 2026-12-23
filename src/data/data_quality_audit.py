"""Comprehensive dataset, preprocessing, and split-leakage audit for PathologySFT.

Checks:
  1. Patient-level and normalized-text-hash leakage across all splits
     (train, validation, test, cancer_heldout, external_reserved, TCGA-242 dev/final).
  2. Multi-report / duplicate patient checks.
  3. Task balance, state balance, and per-field class distribution in v3 training data.
  4. Quote grounding rate in v3 extraction targets.
  5. CueTrim compression and truncation statistics.

Usage:
    PYTHONPATH=src .venv/bin/python -m data.data_quality_audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.compact_targets import looks_compact, parse_compact
from utils.config import resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_data_audit(
    manifest_path: str | Path = "data/processed/manifest.jsonl",
    splits_path: str | Path = "data/processed/splits.jsonl",
    tcga242_split_path: str | Path = "data/splits/tcga242_split_v1.json",
    v3_dir: str | Path = "data/processed/v3/cuetrim_compact",
    out_dir: str | Path = "evaluation/reports",
) -> dict[str, Any]:
    manifest_p = resolve_path(manifest_path)
    splits_p = resolve_path(splits_path)
    tcga_p = resolve_path(tcga242_split_path)
    v3_p = resolve_path(v3_dir)
    out_p = resolve_path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Split & patient leakage audit
    split_patients: dict[str, set[str]] = defaultdict(set)
    split_reports: Counter[str] = Counter()
    patient_report_counts: Counter[str] = Counter()
    cancer_by_split: dict[str, Counter[str]] = defaultdict(Counter)

    if splits_p.exists():
        for row in iter_jsonl(splits_p):
            sp = row["split"]
            pid = row["patient_id"]
            split_patients[sp].add(pid)
            split_reports[sp] += 1
            patient_report_counts[pid] += 1
            cancer_by_split[sp][row.get("cancer_type", "UNKNOWN")] += 1

    # Text-hash duplicate check across splits
    split_hashes: dict[str, set[str]] = defaultdict(set)
    report_to_split: dict[str, str] = {}
    if splits_p.exists():
        for row in iter_jsonl(splits_p):
            report_to_split[row["report_id"]] = row["split"]

    text_lengths: list[int] = []
    exact_hash_counts: Counter[str] = Counter()
    if manifest_p.exists():
        for row in iter_jsonl(manifest_p):
            txt = row.get("text_normalized") or row.get("text_original") or row.get("text") or ""
            text_lengths.append(len(txt))
            h = row.get("text_sha256") or _sha256(txt)
            exact_hash_counts[h] += 1
            sp = report_to_split.get(row["report_id"])
            if sp:
                split_hashes[sp].add(h)

    tcga_dev_pts: set[str] = set()
    tcga_final_pts: set[str] = set()
    ceoa_overlap: dict[str, Any] = {}
    if tcga_p.exists():
        tcga_meta = json.loads(tcga_p.read_text(encoding="utf-8"))
        for r in tcga_meta.get("reports", []):
            if r.get("split") == "dev":
                tcga_dev_pts.add(r["patient_id"])
            elif r.get("split") == "final":
                tcga_final_pts.add(r["patient_id"])
        ceoa_overlap = tcga_meta.get("ceoa_train_val_overlap_patients", {})

    split_names = sorted(split_patients.keys())
    pairwise_patient_overlap: dict[str, int] = {}
    pairwise_hash_overlap: dict[str, int] = {}
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            pairwise_patient_overlap[f"{s1}__vs__{s2}"] = len(split_patients[s1] & split_patients[s2])
            pairwise_hash_overlap[f"{s1}__vs__{s2}"] = len(split_hashes[s1] & split_hashes[s2])

    tcga_leakage = {
        "train_vs_tcga242_dev": len(split_patients.get("train", set()) & tcga_dev_pts),
        "train_vs_tcga242_final": len(split_patients.get("train", set()) & tcga_final_pts),
        "validation_vs_tcga242_dev": len(split_patients.get("validation", set()) & tcga_dev_pts),
        "validation_vs_tcga242_final": len(split_patients.get("validation", set()) & tcga_final_pts),
        "tcga242_dev_vs_final": len(tcga_dev_pts & tcga_final_pts),
    }

    # 2. v3 SFT training dataset quality audit
    v3_audit: dict[str, Any] = {"available": False}
    v3_train = v3_p / "train.jsonl"
    if v3_train.exists():
        v3_audit["available"] = True
        task_counts: Counter[str] = Counter()
        field_status_counts: dict[str, Counter[str]] = defaultdict(Counter)
        ext_rows = 0
        ext_parse_ok = 0
        quote_total = 0
        quote_grounded = 0
        prompt_lens: list[int] = []
        comp_lens: list[int] = []
        for row in iter_jsonl(v3_train):
            prompt = row.get("prompt", "")
            comp = row.get("completion", "")
            prompt_lens.append(len(prompt))
            comp_lens.append(len(comp))
            task = row.get("task")
            if not task:
                if looks_compact(comp):
                    task = "extraction"
                elif '"documentation_state"' in comp:
                    task = "uncertainty"
                elif '"answer"' in comp:
                    task = "qa"
                else:
                    task = "summarization"
            task_counts[task] += 1
            if task == "extraction":
                ext_rows += 1
                parsed, _diag = parse_compact(comp)
                if isinstance(parsed, dict):
                    ext_parse_ok += 1
                    norm_prompt = " ".join(prompt.lower().split())
                    for field, obj in parsed.items():
                        if not isinstance(obj, dict):
                            continue
                        st = obj.get("status", "unknown")
                        field_status_counts[field][st] += 1
                        ev = obj.get("evidence")
                        if ev:
                            quote_total += 1
                            if " ".join(str(ev).lower().split()) in norm_prompt:
                                quote_grounded += 1

        v3_audit.update(
            {
                "n_train_rows": sum(task_counts.values()),
                "task_counts": dict(task_counts),
                "extraction_rows": ext_rows,
                "extraction_parse_rate": round(ext_parse_ok / max(ext_rows, 1), 4),
                "quote_total": quote_total,
                "quote_grounded_in_prompt": quote_grounded,
                "quote_grounding_rate": round(quote_grounded / max(quote_total, 1), 4),
                "prompt_chars_median": sorted(prompt_lens)[len(prompt_lens) // 2] if prompt_lens else 0,
                "completion_chars_median": sorted(comp_lens)[len(comp_lens) // 2] if comp_lens else 0,
                "field_status_distribution": {f: dict(c) for f, c in sorted(field_status_counts.items())},
            }
        )

    v3_summary_file = v3_p / "dataset_summary.json"
    if v3_summary_file.exists():
        v3_audit["dataset_summary"] = json.loads(v3_summary_file.read_text(encoding="utf-8"))

    report = {
        "corpus": {
            "total_reports_in_splits": sum(split_reports.values()),
            "unique_patients": len(patient_report_counts),
            "patients_with_multiple_reports": sum(1 for c in patient_report_counts.values() if c > 1),
            "exact_duplicate_text_hashes_in_manifest": sum(1 for c in exact_hash_counts.values() if c > 1),
            "split_report_counts": dict(split_reports),
            "median_report_chars": sorted(text_lengths)[len(text_lengths) // 2] if text_lengths else 0,
            "p90_report_chars": sorted(text_lengths)[int(len(text_lengths) * 0.9)] if text_lengths else 0,
        },
        "leakage_checks": {
            "pairwise_patient_overlap": pairwise_patient_overlap,
            "pairwise_text_hash_overlap": pairwise_hash_overlap,
            "tcga242_leakage": tcga_leakage,
            "zero_patient_leakage": all(v == 0 for v in pairwise_patient_overlap.values())
            and all(v == 0 for v in tcga_leakage.values()),
            "ceoa_external_tool_overlap_note": {k: len(v) for k, v in ceoa_overlap.items()},
        },
        "v3_train_audit": v3_audit,
    }

    write_json(out_p / "data_quality_and_leakage_audit.json", report)
    _write_markdown_report(report, out_p / "data_quality_and_leakage_audit.md")
    return report


def _write_markdown_report(report: dict[str, Any], path: Path) -> None:
    c = report["corpus"]
    lk = report["leakage_checks"]
    v3 = report["v3_train_audit"]
    lines = [
        "# Data Quality, Preprocessing, and Split-Leakage Audit",
        "",
        "## 1. Corpus & Split Integrity",
        "",
        f"- **Total reports in splits:** `{c['total_reports_in_splits']}`",
        f"- **Unique patients:** `{c['unique_patients']}` (`{c['patients_with_multiple_reports']}` patients with >1 report)",
        f"- **Exact duplicate text hashes remaining in manifest:** `{c['exact_duplicate_text_hashes_in_manifest']}`",
        f"- **Median / P90 report length:** `{c['median_report_chars']}` / `{c['p90_report_chars']}` chars",
        f"- **Zero patient-level leakage across all splits & TCGA-242:** **`{lk['zero_patient_leakage']}`**",
        "",
        "| Split | Reports |",
        "| --- | ---: |",
    ]
    for k, v in sorted(c["split_report_counts"].items()):
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "### TCGA-242 Leakage Verification",
        "",
        "| Check | Overlapping Patients |",
        "| --- | ---: |",
    ]
    for k, v in lk["tcga242_leakage"].items():
        lines.append(f"| `{k}` | {v} |")

    if lk["ceoa_external_tool_overlap_note"]:
        lines += [
            "",
            "> **Note on CEOA external tool overlap:** `tcga242_split_v1.json` documents overlap between TCGA-242 and the companion `clinical-evidence-omission-auditor` training/val parquet files "
            f"(`{lk['ceoa_external_tool_overlap_note']}`). CEOA is excluded from the primary PathologySFT training pipeline.",
        ]

    if v3.get("available"):
        lines += [
            "",
            "## 2. Active v3 Training Dataset (`v3_cuetrim_compact`)",
            "",
            f"- **Training rows:** `{v3['n_train_rows']}` (`{v3['task_counts']}`)",
            f"- **Compact extraction parse rate:** `{v3['extraction_parse_rate']:.4f}` (`{v3['extraction_rows']}` rows)",
            f"- **Verbatim quote grounding in CueTrim prompt:** `{v3['quote_grounding_rate']:.4f}` (`{v3['quote_grounded_in_prompt']}/{v3['quote_total']}`)",
            f"- **Median prompt / completion length:** `{v3['prompt_chars_median']}` / `{v3['completion_chars_median']}` chars",
            "",
            "### Per-Field Status Distribution in v3 Extraction Targets (Class Imbalance Audit)",
            "",
            "| Field | `present` | `absent` | `unknown` | `indeterminate` | `not_applicable` |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for field, counts in v3["field_status_distribution"].items():
            lines.append(
                f"| `{field}` | {counts.get('present', 0)} | {counts.get('absent', 0)} | "
                f"{counts.get('unknown', 0)} | {counts.get('indeterminate', 0)} | {counts.get('not_applicable', 0)} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PathologySFT data quality and split-leakage audit.")
    parser.add_argument("--out-dir", default="evaluation/reports")
    args = parser.parse_args()
    report = run_data_audit(out_dir=args.out_dir)
    print(json.dumps({
        "total_reports": report["corpus"]["total_reports_in_splits"],
        "zero_patient_leakage": report["leakage_checks"]["zero_patient_leakage"],
        "v3_train_rows": report["v3_train_audit"].get("n_train_rows"),
        "v3_quote_grounding_rate": report["v3_train_audit"].get("quote_grounding_rate"),
    }, indent=2))


if __name__ == "__main__":
    main()
