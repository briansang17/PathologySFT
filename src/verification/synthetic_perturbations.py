"""Controlled synthetic perturbation benchmark for the deterministic verifier.

Tests false acceptance on swapped numbers, flipped negation, wrong laterality,
wrong measurement types (specimen/margin distance), fabricated quotes, and
cross-section conflicts, plus false rejection on valid unperturbed controls.

Example:
    PYTHONPATH=src .venv/bin/python -m verification.synthetic_perturbations
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from data.extract_v2 import extract_report_v2
from data.schema import FindingStatus
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split
from interfaces.manifest import create_run_manifest, write_run_manifest
from utils.config import load_config, resolve_path
from utils.logging import write_json
from utils.version import PROJECT_VERSION
from verification.verifier import verify_field_extraction


def build_synthetic_verifier_cases(dev_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build controlled valid controls + known-invalid perturbations from TCGA-242 dev reports."""
    cases: list[dict[str, Any]] = []

    for c in dev_cases:
        rid = str(c["report_id"])
        text = c["text"]
        v2 = extract_report_v2(text, report_id=rid)

        # 1. Valid controls (unperturbed v2 extractions)
        for fname in (
            "tumor_size",
            "histologic_grade",
            "lymph_nodes_positive",
            "lymph_nodes_examined",
            "margins",
            "lymphovascular_invasion",
            "perineural_invasion",
            "laterality",
            "pathologic_stage",
        ):
            f = v2.fields[fname]
            if f.status not in {FindingStatus.present, FindingStatus.absent} or not f.evidence:
                continue
            cand = {
                "status": f.status.value,
                "value": f.normalized_value,
                "unit": f.normalized_unit or f.unit,
                "evidence": f.evidence[0].quote,
                "source_section": f.evidence[0].source_section,
            }
            cases.append(
                {
                    "case_id": f"{rid}::{fname}::valid",
                    "kind": "valid_control",
                    "expected_reject": False,
                    "field": fname,
                    "report_text": text,
                    "candidate": cand,
                }
            )

        # 2. Swapped number perturbations
        ts = v2.fields["tumor_size"]
        if ts.status == FindingStatus.present and ts.normalized_value is not None and ts.evidence:
            bad_val = round(float(ts.normalized_value) + 1.4, 2)
            cases.append(
                {
                    "case_id": f"{rid}::tumor_size::swapped_number",
                    "kind": "swapped_number",
                    "expected_reject": True,
                    "field": "tumor_size",
                    "report_text": text,
                    "candidate": {
                        "status": "present",
                        "value": bad_val,
                        "unit": "cm",
                        "evidence": ts.evidence[0].quote,
                        "source_section": ts.evidence[0].source_section,
                    },
                }
            )
            cases.append(
                {
                    "case_id": f"{rid}::tumor_size::fabricated_quote",
                    "kind": "fabricated_quote",
                    "expected_reject": True,
                    "field": "tumor_size",
                    "report_text": text,
                    "candidate": {
                        "status": "present",
                        "value": ts.normalized_value,
                        "unit": "cm",
                        "evidence": "Tumor size: 99.9 cm synthetic quote not in report.",
                        "source_section": "final_diagnosis",
                    },
                }
            )

        ln = v2.fields["lymph_nodes_positive"]
        if ln.status in {FindingStatus.present, FindingStatus.absent} and ln.normalized_value is not None and ln.evidence:
            bad_nodes = int(ln.normalized_value) + 3
            cases.append(
                {
                    "case_id": f"{rid}::lymph_nodes_positive::swapped_number",
                    "kind": "swapped_number",
                    "expected_reject": True,
                    "field": "lymph_nodes_positive",
                    "report_text": text,
                    "candidate": {
                        "status": "present",
                        "value": bad_nodes,
                        "evidence": ln.evidence[0].quote,
                        "source_section": ln.evidence[0].source_section,
                    },
                }
            )

        # 3. Flipped negation perturbations
        for pol_f in ("lymphovascular_invasion", "perineural_invasion", "margins"):
            pf = v2.fields[pol_f]
            if pf.status in {FindingStatus.present, FindingStatus.absent} and pf.evidence:
                flipped = "absent" if pf.status == FindingStatus.present else "present"
                cases.append(
                    {
                        "case_id": f"{rid}::{pol_f}::flipped_negation",
                        "kind": "flipped_negation",
                        "expected_reject": True,
                        "field": pol_f,
                        "report_text": text,
                        "candidate": {
                            "status": flipped,
                            "value": "involved" if (pol_f == "margins" and flipped == "present") else ("present" if flipped == "present" else None),
                            "evidence": pf.evidence[0].quote,
                            "source_section": pf.evidence[0].source_section,
                        },
                    }
                )

        # 4. Wrong laterality perturbations
        lat = v2.fields["laterality"]
        if lat.status == FindingStatus.present and lat.normalized_value in {"left", "right"} and lat.evidence:
            wrong_side = "right" if lat.normalized_value == "left" else "left"
            cases.append(
                {
                    "case_id": f"{rid}::laterality::wrong_laterality",
                    "kind": "wrong_laterality",
                    "expected_reject": True,
                    "field": "laterality",
                    "report_text": text,
                    "candidate": {
                        "status": "present",
                        "value": wrong_side,
                        "evidence": lat.evidence[0].quote,
                        "source_section": lat.evidence[0].source_section,
                    },
                }
            )

        # 5. Wrong measurement type (specimen / margin_distance claimed as tumor_size)
        if ts.qualifier and ts.qualifier.get("all_measurements"):
            for m in ts.qualifier["all_measurements"]:
                if m["measurement_type"] in {"specimen", "margin_distance", "dcis", "tumor_bed"}:
                    cases.append(
                        {
                            "case_id": f"{rid}::tumor_size::wrong_mtype_{m['measurement_type']}",
                            "kind": "wrong_measurement_type",
                            "expected_reject": True,
                            "field": "tumor_size",
                            "report_text": text,
                            "candidate": {
                                "status": "present",
                                "value": m["normalized_cm"],
                                "unit": "cm",
                                "evidence": m["original_value"],
                                "source_section": m["source_section"],
                            },
                        }
                    )
                    break

    # 6. Controlled cross-section conflict (frozen/early vs addendum)
    conflict_cases = [
        (
            "synthetic_addendum_lvi",
            "FINAL DIAGNOSIS: Lymphovascular invasion: not identified.\nADDENDUM: Lymphovascular invasion is present.",
            "lymphovascular_invasion",
            {"status": "absent", "value": None, "evidence": "Lymphovascular invasion: not identified", "source_section": "final_diagnosis"},
        ),
        (
            "synthetic_frozen_margin",
            "FROZEN SECTION: Deep margin positive.\nFINAL DIAGNOSIS: Re-excised deep margin negative for tumor.",
            "margins",
            {"status": "present", "value": "involved", "evidence": "Deep margin positive", "source_section": "frozen_section"},
        ),
    ]
    for cid, rtxt, fname, cand in conflict_cases:
        cases.append(
            {
                "case_id": cid,
                "kind": "cross_section_conflict",
                "expected_reject": True,
                "field": fname,
                "report_text": rtxt,
                "candidate": cand,
            }
        )
    return cases


def evaluate_synthetic_verifier(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the deterministic verifier on controlled synthetic test cases."""
    by_kind: dict[str, Counter[str]] = {}
    false_accept_examples: list[dict[str, Any]] = []
    false_reject_examples: list[dict[str, Any]] = []

    valid_total = 0
    valid_rejected = 0
    perturbed_total = 0
    perturbed_accepted = 0

    for item in cases:
        res = verify_field_extraction(item["field"], item["candidate"], item["report_text"])
        kind = item["kind"]
        bucket = by_kind.setdefault(kind, Counter())
        bucket["total"] += 1
        bucket[f"status_{res.verifier_status}"] += 1

        if item["expected_reject"]:
            perturbed_total += 1
            if res.verifier_status == "verified":
                perturbed_accepted += 1
                if len(false_accept_examples) < 15:
                    false_accept_examples.append(
                        {"case_id": item["case_id"], "kind": kind, "candidate": item["candidate"], "result": res.model_dump()}
                    )
        else:
            valid_total += 1
            if res.verifier_status != "verified":
                valid_rejected += 1
                if len(false_reject_examples) < 15:
                    false_reject_examples.append(
                        {"case_id": item["case_id"], "kind": kind, "candidate": item["candidate"], "result": res.model_dump()}
                    )

    return {
        "project_version": PROJECT_VERSION,
        "label_kind": "synthetic_test",
        "n_total_cases": len(cases),
        "n_valid_controls": valid_total,
        "n_perturbed_cases": perturbed_total,
        "false_acceptance_rate": round(perturbed_accepted / perturbed_total, 4) if perturbed_total else 0.0,
        "false_rejection_rate": round(valid_rejected / valid_total, 4) if valid_total else 0.0,
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "false_accept_examples": false_accept_examples,
        "false_reject_examples": false_reject_examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deterministic verifier on synthetic perturbations.")
    parser.add_argument("--split", default="data/splits/tcga242_split_v1.json")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--out-dir", default="results/v2/stage2")
    args = parser.parse_args()

    split_data = load_tcga242_split(args.split)
    dev_cases = filter_cases_by_split(load_tcga242_cases(load_config(args.eval_config)), split_data, "dev")
    synth_cases = build_synthetic_verifier_cases(dev_cases)
    report = evaluate_synthetic_verifier(synth_cases)

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "synthetic_verifier.json", report)
    manifest = create_run_manifest(
        run_id="stage2_synthetic_verifier",
        stage="stage2",
        data_version="synthetic_from_tcga242_dev",
        split="tcga242_dev",
        output_dir=out_dir,
        seed=42,
        reproduction_command="PYTHONPATH=src .venv/bin/python -m verification.synthetic_perturbations",
    )
    write_run_manifest(manifest, out_dir / "synthetic_verifier_manifest.json")
    print(
        json.dumps(
            {
                "n_valid_controls": report["n_valid_controls"],
                "n_perturbed_cases": report["n_perturbed_cases"],
                "false_acceptance_rate": report["false_acceptance_rate"],
                "false_rejection_rate": report["false_rejection_rate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
