"""Old-vs-new deterministic rule comparison on identical splits (TCGA-242 dev half + internal valid).

Never reads or inspects TCGA-242 `final` half error examples. Separates
vocabulary/unit/benchmark-null mismatches from real rule errors.

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.compare_extractors
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.extract import extract_report, normalize_report_text
from data.extract_v2 import extract_report_v2, to_v1_payload
from data.schema import FIELD_NAMES
from evaluation.benchmark import _status_match, _value_match
from evaluation.bootstrap import paired_bootstrap_ratio_diff
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import PRIOR_EXPOSURE_NOTE, filter_cases_by_split, load_tcga242_split
from interfaces.manifest import create_run_manifest, write_run_manifest
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("evaluation.compare_extractors")

SCORED_FIELDS = (
    "laterality",
    "histology",
    "tumor_size",
    "lymphovascular_invasion",
    "perineural_invasion",
    "margins",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
    "histologic_grade",
    "pathologic_stage",
)

DIFF_WORDS = {
    "well differentiated",
    "moderately differentiated",
    "poorly differentiated",
    "well to moderately differentiated",
    "moderately to poorly differentiated",
    "undifferentiated",
    "low grade",
    "intermediate grade",
    "high grade",
}


def _verify_v2_spans(text: str, v2_res) -> list[str]:
    normalized = normalize_report_text(text)
    bad = []
    for name, field in v2_res.fields.items():
        for ev in field.evidence:
            if normalized[ev.char_start : ev.char_end] != ev.quote:
                bad.append(name)
    return bad


def _score_tcga242_dev(dev_cases: list[dict[str, Any]], tolerance: float, seed: int) -> dict[str, Any]:
    """Compare v1 and v2 extractors on TCGA-242 dev half (expert human labels)."""
    per_system: dict[str, dict[str, Any]] = {}
    cm_by_sys: dict[str, dict[str, Counter[str]]] = {
        "v1": {f: Counter() for f in SCORED_FIELDS},
        "v2": {f: Counter() for f in SCORED_FIELDS},
    }
    case_rows: dict[str, list[dict[str, Any]]] = {"v1": [], "v2": []}
    v2_errors: dict[str, list[dict[str, Any]]] = {f: [] for f in SCORED_FIELDS}
    fixed_examples: dict[str, list[dict[str, Any]]] = {f: [] for f in SCORED_FIELDS}
    regressed_examples: dict[str, list[dict[str, Any]]] = {f: [] for f in SCORED_FIELDS}

    # Vocabulary & unit mismatch tracking
    vocab_mismatches = {
        "histology_present_lexical_mismatch": 0,
        "grade_word_terminology_vs_numeric_gold": 0,
        "tumor_size_unit_counts_v2": Counter(),
        "explicit_text_when_gold_unknown": Counter(),
        "span_grounding_failures": 0,
    }

    for case in dev_cases:
        rid = str(case["report_id"])
        pid = str(case.get("patient_id") or rid)
        text = case["text"]
        ext1, _ = extract_report(text)
        p1 = ext1.model_dump(mode="json")

        ext2 = extract_report_v2(text, report_id=rid)
        if _verify_v2_spans(text, ext2):
            vocab_mismatches["span_grounding_failures"] += 1
        p2 = to_v1_payload(ext2)

        if ext2.fields["tumor_size"].status.value == "present" and ext2.fields["tumor_size"].unit:
            vocab_mismatches["tumor_size_unit_counts_v2"][ext2.fields["tumor_size"].unit] += 1

        row_1: dict[str, Any] = {"patient_id": pid, "fields": {}}
        row_2: dict[str, Any] = {"patient_id": pid, "fields": {}}

        for f in SCORED_FIELDS:
            gold_f = case["gold"][f]
            for sys_name, pred_dict, row_out in (("v1", p1, row_1), ("v2", p2, row_2)):
                pf = pred_dict[f]
                s_ok = _status_match(gold_f, pf)
                v_ok = _value_match(f, gold_f, pf, tolerance)
                cm_by_sys[sys_name][f][f"{gold_f.get('status')}->{pf.get('status')}"] += 1
                row_out["fields"][f] = {
                    "gold_status": gold_f.get("status"),
                    "pred_status": pf.get("status"),
                    "status_ok": int(s_ok),
                    "value_ok": int(v_ok),
                    "known": int(gold_f.get("status") in {"present", "absent"}),
                    "unknown": int(gold_f.get("status") == "unknown"),
                    "fp": int(gold_f.get("status") == "unknown" and pf.get("status") in {"present", "absent"}),
                    "fn": int(gold_f.get("status") in {"present", "absent"} and pf.get("status") in {"unknown", "indeterminate"}),
                    "abstain_ok": int(gold_f.get("status") == "unknown" and pf.get("status") == "unknown"),
                }

            v1_ok = row_1["fields"][f]["value_ok"]
            v2_ok = row_2["fields"][f]["value_ok"]
            if gold_f.get("status") == "unknown" and p2[f].get("status") in {"present", "absent"}:
                vocab_mismatches["explicit_text_when_gold_unknown"][f] += 1
            if f == "histology" and gold_f.get("status") == "present" and p2[f].get("status") == "present" and not v2_ok:
                vocab_mismatches["histology_present_lexical_mismatch"] += 1
            if f == "histologic_grade" and gold_f.get("status") == "present" and p2[f].get("value") in DIFF_WORDS:
                vocab_mismatches["grade_word_terminology_vs_numeric_gold"] += 1

            if not v2_ok and len(v2_errors[f]) < 10:
                v2_errors[f].append(
                    {
                        "report_id": rid,
                        "gold": gold_f,
                        "v2_status": p2[f].get("status"),
                        "v2_value": p2[f].get("value"),
                        "v2_original": p2[f].get("original_value") or p2[f].get("raw"),
                        "v2_evidence": p2[f].get("evidence"),
                        "v2_reason_code": ext2.fields[f].reason_code,
                    }
                )
            if not v1_ok and v2_ok and len(fixed_examples[f]) < 8:
                fixed_examples[f].append(
                    {
                        "report_id": rid,
                        "gold": gold_f,
                        "v1": (p1[f].get("status"), p1[f].get("value")),
                        "v2": (p2[f].get("status"), p2[f].get("value"), p2[f].get("evidence")),
                    }
                )
            if v1_ok and not v2_ok and len(regressed_examples[f]) < 8:
                regressed_examples[f].append(
                    {
                        "report_id": rid,
                        "gold": gold_f,
                        "v1": (p1[f].get("status"), p1[f].get("value"), p1[f].get("evidence")),
                        "v2": (p2[f].get("status"), p2[f].get("value"), p2[f].get("evidence"), ext2.fields[f].reason_code),
                    }
                )
        case_rows["v1"].append(row_1)
        case_rows["v2"].append(row_2)

    for sys_name in ("v1", "v2"):
        fields_summary: dict[str, Any] = {}
        for f in SCORED_FIELDS:
            items = [r["fields"][f] for r in case_rows[sys_name]]
            n = len(items)
            known_items = [x for x in items if x["known"]]
            unk_items = [x for x in items if x["unknown"]]
            gk = len(known_items)
            gu = len(unk_items)
            fields_summary[f] = {
                "n": n,
                "gold_known": gk,
                "gold_unknown": gu,
                "low_n_warning": gk < 20,
                "status_accuracy": round(sum(x["status_ok"] for x in items) / n, 4),
                "value_accuracy": round(sum(x["value_ok"] for x in items) / n, 4),
                "status_when_known": round(sum(x["status_ok"] for x in known_items) / gk, 4) if gk else None,
                "value_when_known": round(sum(x["value_ok"] for x in known_items) / gk, 4) if gk else None,
                "abstain_when_unknown": round(sum(x["abstain_ok"] for x in unk_items) / gu, 4) if gu else None,
                "false_positives": sum(x["fp"] for x in items),
                "false_negatives": sum(x["fn"] for x in items),
                "confusion_matrix": dict(sorted(cm_by_sys[sys_name][f].items())),
            }
        macro_status = round(sum(v["status_accuracy"] for v in fields_summary.values()) / len(SCORED_FIELDS), 4)
        macro_value = round(sum(v["value_accuracy"] for v in fields_summary.values()) / len(SCORED_FIELDS), 4)
        non_hist = [v for k, v in fields_summary.items() if k != "histology"]
        macro_value_excl_hist = round(sum(v["value_accuracy"] for v in non_hist) / len(non_hist), 4)
        known_vals = [v["value_when_known"] for k, v in fields_summary.items() if k != "histology" and v["value_when_known"] is not None]
        macro_known_excl_hist = round(sum(known_vals) / len(known_vals), 4)
        per_system[sys_name] = {
            "macro_status_accuracy": macro_status,
            "macro_value_accuracy": macro_value,
            "macro_value_accuracy_excl_histology": macro_value_excl_hist,
            "macro_value_when_known_excl_histology": macro_known_excl_hist,
            "fields": fields_summary,
        }

    # Paired bootstrap CIs (v2 vs v1)
    boot_results: list[dict[str, Any]] = []
    macro_status_rows = [
        (
            r1["patient_id"],
            sum(r1["fields"][f]["status_ok"] for f in SCORED_FIELDS),
            len(SCORED_FIELDS),
            sum(r2["fields"][f]["status_ok"] for f in SCORED_FIELDS),
            len(SCORED_FIELDS),
        )
        for r1, r2 in zip(case_rows["v1"], case_rows["v2"])
    ]
    boot_results.append(
        paired_bootstrap_ratio_diff(
            macro_status_rows, metric_name="macro_status_accuracy", system_a="v1", system_b="v2", seed=seed
        ).model_dump(mode="json")
    )
    non_hist_fields = [f for f in SCORED_FIELDS if f != "histology"]
    macro_val_rows = [
        (
            r1["patient_id"],
            sum(r1["fields"][f]["value_ok"] for f in non_hist_fields),
            len(non_hist_fields),
            sum(r2["fields"][f]["value_ok"] for f in non_hist_fields),
            len(non_hist_fields),
        )
        for r1, r2 in zip(case_rows["v1"], case_rows["v2"])
    ]
    boot_results.append(
        paired_bootstrap_ratio_diff(
            macro_val_rows,
            metric_name="macro_value_accuracy_excl_histology",
            system_a="v1",
            system_b="v2",
            seed=seed,
        ).model_dump(mode="json")
    )
    known_excl_rows = [
        (
            r1["patient_id"],
            sum(r1["fields"][f]["value_ok"] for f in non_hist_fields if r1["fields"][f]["known"]),
            sum(r1["fields"][f]["known"] for f in non_hist_fields),
            sum(r2["fields"][f]["value_ok"] for f in non_hist_fields if r2["fields"][f]["known"]),
            sum(r2["fields"][f]["known"] for f in non_hist_fields),
        )
        for r1, r2 in zip(case_rows["v1"], case_rows["v2"])
    ]
    boot_results.append(
        paired_bootstrap_ratio_diff(
            known_excl_rows,
            metric_name="micro_value_when_known_excl_histology",
            system_a="v1",
            system_b="v2",
            seed=seed,
        ).model_dump(mode="json")
    )
    for f in SCORED_FIELDS:
        f_rows = [
            (r1["patient_id"], r1["fields"][f]["value_ok"], 1.0, r2["fields"][f]["value_ok"], 1.0)
            for r1, r2 in zip(case_rows["v1"], case_rows["v2"])
        ]
        boot_results.append(
            paired_bootstrap_ratio_diff(
                f_rows, metric_name=f"{f}.value_accuracy", system_a="v1", system_b="v2", seed=seed
            ).model_dump(mode="json")
        )
        fk_rows = [
            (r1["patient_id"], r1["fields"][f]["value_ok"], 1.0, r2["fields"][f]["value_ok"], 1.0)
            for r1, r2 in zip(case_rows["v1"], case_rows["v2"])
            if r1["fields"][f]["known"]
        ]
        if fk_rows:
            boot_results.append(
                paired_bootstrap_ratio_diff(
                    fk_rows, metric_name=f"{f}.value_when_known", system_a="v1", system_b="v2", seed=seed
                ).model_dump(mode="json")
            )

    vocab_mismatches["tumor_size_unit_counts_v2"] = dict(vocab_mismatches["tumor_size_unit_counts_v2"])
    vocab_mismatches["explicit_text_when_gold_unknown"] = dict(vocab_mismatches["explicit_text_when_gold_unknown"])
    return {
        "label_kind": "expert_human",
        "split": "tcga242_dev",
        "n_reports": len(dev_cases),
        "n_patients": len({str(c.get("patient_id")) for c in dev_cases}),
        "systems": per_system,
        "paired_bootstrap_95ci": boot_results,
        "vocabulary_and_unit_mismatches": vocab_mismatches,
        "fixed_examples_v1_to_v2": fixed_examples,
        "regressed_examples_v1_to_v2": regressed_examples,
        "remaining_v2_disagreements": v2_errors,
    }


def _score_internal_validation(manifest_path: Path, splits_path: Path) -> dict[str, Any]:
    """Check v1 vs v2 consistency and 100% span grounding on internal validation split."""
    valid_ids = {
        row["report_id"]
        for row in iter_jsonl(splits_path)
        if row.get("split") == "validation"
    }
    stats = {
        f: {
            "n": 0,
            "v1_documented": 0,
            "v2_documented": 0,
            "v1_indeterminate": 0,
            "v2_indeterminate": 0,
            "status_agree": 0,
            "value_agree": 0,
        }
        for f in FIELD_NAMES
    }
    n_reports = 0
    span_failures = 0
    for record in iter_jsonl(manifest_path):
        if record.get("report_id") not in valid_ids:
            continue
        n_reports += 1
        text = record["text_normalized"]
        p1 = extract_report(text)[0].model_dump(mode="json")
        ext2 = extract_report_v2(text, report_id=record.get("report_id"))
        if _verify_v2_spans(text, ext2):
            span_failures += 1
        p2 = to_v1_payload(ext2)
        for f in FIELD_NAMES:
            b = stats[f]
            b["n"] += 1
            s1, s2 = p1[f]["status"], p2[f]["status"]
            b["v1_documented"] += int(s1 in {"present", "absent"})
            b["v2_documented"] += int(s2 in {"present", "absent"})
            b["v1_indeterminate"] += int(s1 == "indeterminate")
            b["v2_indeterminate"] += int(s2 == "indeterminate")
            b["status_agree"] += int(s1 == s2)
            b["value_agree"] += int(s1 == s2 and p1[f].get("value") == p2[f].get("value"))

    per_field = {
        f: {
            "n": b["n"],
            "v1_documented_rate": round(b["v1_documented"] / b["n"], 4) if b["n"] else 0.0,
            "v2_documented_rate": round(b["v2_documented"] / b["n"], 4) if b["n"] else 0.0,
            "v1_indeterminate_rate": round(b["v1_indeterminate"] / b["n"], 4) if b["n"] else 0.0,
            "v2_indeterminate_rate": round(b["v2_indeterminate"] / b["n"], 4) if b["n"] else 0.0,
            "status_agreement": round(b["status_agree"] / b["n"], 4) if b["n"] else 0.0,
            "value_agreement": round(b["value_agree"] / b["n"], 4) if b["n"] else 0.0,
        }
        for f, b in stats.items()
    }
    return {
        "label_kind": "machine_silver",
        "split": "internal_validation",
        "n_reports": n_reports,
        "span_grounding_failures": span_failures,
        "per_field": per_field,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    dev = report["tcga242_dev"]
    v1 = dev["systems"]["v1"]
    v2 = dev["systems"]["v2"]
    lines = [
        "# Stage 1: Old-vs-New Extractor Comparison",
        "",
        f"> **Note:** {report['prior_exposure_note']}",
        "",
        f"## 1. TCGA-242 Development Half (`expert_human`, n={dev['n_reports']} reports / {dev['n_patients']} patients)",
        "",
        f"- Macro status accuracy: v1 `{v1['macro_status_accuracy']:.4f}` → v2 `{v2['macro_status_accuracy']:.4f}`",
        f"- Macro value accuracy (all 10): v1 `{v1['macro_value_accuracy']:.4f}` → v2 `{v2['macro_value_accuracy']:.4f}`",
        f"- Macro value accuracy (excl. histology): v1 `{v1['macro_value_accuracy_excl_histology']:.4f}` → v2 `{v2['macro_value_accuracy_excl_histology']:.4f}`",
        f"- Macro value-when-known (excl. histology): v1 `{v1['macro_value_when_known_excl_histology']:.4f}` → v2 `{v2['macro_value_when_known_excl_histology']:.4f}`",
        "",
        "### Per-Field Results (TCGA-242 Dev Half)",
        "",
        "| Field | n_known | v1 val (known) | v2 val (known) | v1 abstain | v2 abstain | v1 FP/FN | v2 FP/FN | Low-n |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for f in SCORED_FIELDS:
        f1 = v1["fields"][f]
        f2 = v2["fields"][f]
        lines.append(
            f"| `{f}` | {f2['gold_known']} | "
            f"{f1['value_accuracy']:.3f} ({f1['value_when_known']}) | "
            f"{f2['value_accuracy']:.3f} ({f2['value_when_known']}) | "
            f"{f1['abstain_when_unknown']} | {f2['abstain_when_unknown']} | "
            f"{f1['false_positives']}/{f1['false_negatives']} | "
            f"{f2['false_positives']}/{f2['false_negatives']} | "
            f"{'YES' if f2['low_n_warning'] else 'no'} |"
        )
    lines.extend(["", "### Paired Bootstrap 95% CIs (v2 - v1, 2000 resamples)", ""])
    for b in dev["paired_bootstrap_95ci"][:15]:
        lines.append(
            f"- `{b['metric_name']}`: {b['point_a']:.4f} → {b['point_b']:.4f} "
            f"(Δ `{b['delta']:+.4f}`, 95% CI `[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]`, n_clusters={b['n_clusters']})"
        )
    vm = dev["vocabulary_and_unit_mismatches"]
    lines.extend(
        [
            "",
            "### Vocabulary & Unit Mismatches (Reported Separately)",
            "",
            f"- `histology` lexical/code mismatches (both present, different strings): `{vm['histology_present_lexical_mismatch']}`",
            f"- `histologic_grade` differentiation-word terminology kept vs numeric TCGA gold: `{vm['grade_word_terminology_vs_numeric_gold']}`",
            f"- `tumor_size` v2 original units preserved: `{vm['tumor_size_unit_counts_v2']}`",
            f"- Explicit report text vs `unknown` gold: `{vm['explicit_text_when_gold_unknown']}`",
            f"- Span grounding failures: `{vm['span_grounding_failures']}`",
            "",
            f"## 2. Internal Validation Consistency (`machine_silver`, n={report['internal_validation']['n_reports']})",
            "",
            f"- Span grounding failures: `{report['internal_validation']['span_grounding_failures']}`",
            "",
            "| Field | v1 doc rate | v2 doc rate | v1 indet rate | v2 indet rate | Status agree | Value agree |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for f, vals in report["internal_validation"]["per_field"].items():
        lines.append(
            f"| `{f}` | {vals['v1_documented_rate']:.3f} | {vals['v2_documented_rate']:.3f} | "
            f"{vals['v1_indeterminate_rate']:.3f} | {vals['v2_indeterminate_rate']:.3f} | "
            f"{vals['status_agreement']:.3f} | {vals['value_agreement']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def run_comparison(
    *,
    split_path: Path,
    eval_cfg_path: Path,
    data_cfg_path: Path,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    eval_cfg = load_config(eval_cfg_path)
    data_cfg = load_config(data_cfg_path)
    split_data = load_tcga242_split(split_path)
    dev_cases = filter_cases_by_split(load_tcga242_cases(eval_cfg), split_data, "dev")
    tolerance = float(eval_cfg.get("size_tolerance_cm", 0.15))

    dev_report = _score_tcga242_dev(dev_cases, tolerance, seed)
    val_report = _score_internal_validation(
        resolve_path(data_cfg["manifest_path"]),
        resolve_path(data_cfg["splits_path"]),
    )

    report = {
        "project_version": PROJECT_VERSION,
        "stage": "stage1_extractor_comparison",
        "prior_exposure_note": PRIOR_EXPOSURE_NOTE,
        "tcga242_dev": dev_report,
        "internal_validation": val_report,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "extractor_comparison.json", report)
    (out_dir / "extractor_comparison.md").write_text(_render_markdown(report), encoding="utf-8")

    manifest = create_run_manifest(
        run_id="stage1_extractor_comparison",
        stage="stage1",
        data_version="extract_v2_vs_v1",
        split="tcga242_dev + internal_validation",
        output_dir=out_dir,
        config_path=eval_cfg_path,
        resolved_config={"size_tolerance_cm": tolerance, "seed": seed},
        seed=seed,
        reproduction_command="PYTHONPATH=src .venv/bin/python -m evaluation.compare_extractors",
    )
    write_run_manifest(manifest, out_dir / "run_manifest.json")
    LOGGER.info("Wrote Stage 1 comparison to %s", out_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare v1 vs v2 rules on TCGA-242 dev and internal validation.")
    parser.add_argument("--split", default="data/splits/tcga242_split_v1.json")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--data-config", default="configs/data_repaired.yaml")
    parser.add_argument("--out-dir", default="results/v2/stage1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run_comparison(
        split_path=resolve_path(args.split),
        eval_cfg_path=resolve_path(args.eval_config),
        data_cfg_path=resolve_path(args.data_config),
        out_dir=resolve_path(args.out_dir),
        seed=args.seed,
    )
    dev = report["tcga242_dev"]
    print(
        json.dumps(
            {
                "v1_macro_status": dev["systems"]["v1"]["macro_status_accuracy"],
                "v2_macro_status": dev["systems"]["v2"]["macro_status_accuracy"],
                "v1_macro_value_excl_hist": dev["systems"]["v1"]["macro_value_accuracy_excl_histology"],
                "v2_macro_value_excl_hist": dev["systems"]["v2"]["macro_value_accuracy_excl_histology"],
                "v1_known_excl_hist": dev["systems"]["v1"]["macro_value_when_known_excl_histology"],
                "v2_known_excl_hist": dev["systems"]["v2"]["macro_value_when_known_excl_histology"],
                "dev_span_failures": dev["vocabulary_and_unit_mismatches"]["span_grounding_failures"],
                "val_span_failures": report["internal_validation"]["span_grounding_failures"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
