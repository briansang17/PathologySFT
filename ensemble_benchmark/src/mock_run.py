"""Phase 2 MOCK end-to-end smoke test & 20-report hand-check exporter.

WARNING: ALL MODEL PREDICTIONS GENERATED HERE ARE SYNTHETIC MOCKS
USED SOLELY TO VERIFY PIPELINE WIRING. NEVER REPORT AS FINDINGS.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ensemble_benchmark.src.metrics import compute_abstention_curve, score_predictions
from ensemble_benchmark.src.normalize import NormalizedField, normalize_gold_record, parse_strict_json
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from ensemble_benchmark.src.stats import (
    cochran_q_test,
    holm_correction,
    mcnemar_exact,
    paired_patient_permutation_and_bootstrap,
    preselect_one_report_per_patient,
)
from ensemble_benchmark.src.voting import pairwise_disagreement_matrix, vote_record
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split


def _make_mock_json(gold_norm: dict[str, NormalizedField], rng: np.random.Generator, acc_prob: float, invalid_prob: float = 0.02) -> str:
    """Create a synthetic strict-JSON generation (MOCK_ONLY)."""
    if rng.random() < invalid_prob:
        return "MOCK_INVALID_JSON {broken"
    obj = {}
    for f in SCORED_FIELDS:
        g = gold_norm[f]
        if rng.random() < acc_prob:
            obj[f] = {"status": g.status, "value": g.value, "unit": g.unit, "evidence": "mock_span" if g.status != "unknown" else None}
        else:
            # Flip to a plausible wrong status/value
            if g.status == "unknown":
                if f in ("lymphovascular_invasion", "perineural_invasion", "margins"):
                    obj[f] = {"status": "absent", "value": None, "unit": None, "evidence": "mock_wrong"}
                elif f == "tumor_size":
                    obj[f] = {"status": "present", "value": 2.5, "unit": "cm", "evidence": "mock_wrong"}
                elif f in ("lymph_nodes_positive", "lymph_nodes_examined"):
                    obj[f] = {"status": "present", "value": 1, "unit": None, "evidence": "mock_wrong"}
                elif f == "histologic_grade":
                    obj[f] = {"status": "present", "value": "2", "unit": None, "evidence": "mock_wrong"}
                elif f == "laterality":
                    obj[f] = {"status": "present", "value": "left", "unit": None, "evidence": "mock_wrong"}
                elif f == "pathologic_stage":
                    obj[f] = {"status": "present", "value": "IIA", "unit": None, "evidence": "mock_wrong"}
                else:
                    obj[f] = {"status": "present", "value": "adenocarcinoma", "unit": None, "evidence": "mock_wrong"}
            else:
                obj[f] = {"status": "unknown", "value": None, "unit": None, "evidence": None}
    return json.dumps(obj)


def _select_20_handcheck_cases(dev_cases: list[dict], split_meta: dict) -> list[dict]:
    """Deterministically select 20 dev reports covering all cancer types (unique patients)."""
    # Use report_id -> cancer_category if available, else prefix / round-robin
    by_prefix: dict[str, list[dict]] = defaultdict(list)
    seen_p = set()
    for c in sorted(dev_cases, key=lambda x: x["report_id"]):
        if c["patient_id"] in seen_p:
            continue
        seen_p.add(c["patient_id"])
        prefix = c["report_id"].split("_")[0]
        by_prefix[prefix].append(c)

    selected: list[dict] = []
    keys = sorted(by_prefix.keys())
    idx = 0
    while len(selected) < 20 and any(by_prefix.values()):
        k = keys[idx % len(keys)]
        if by_prefix[k]:
            selected.append(by_prefix[k].pop(0))
        idx += 1
    return selected


def main() -> None:
    out_dir = ROOT / "ensemble_benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    dev_cases = sorted(filter_cases_by_split(cases, split, "dev"), key=lambda x: x["report_id"])
    golds = [normalize_gold_record(c["gold"]) for c in dev_cases]
    patient_ids = [c["patient_id"] for c in dev_cases]
    report_ids = [c["report_id"] for c in dev_cases]

    rng = np.random.default_rng(42)
    member_names = ["MOCK_M1", "MOCK_M2", "MOCK_M3", "MOCK_M4", "MOCK_M5"]
    member_accs = [0.75, 0.72, 0.70, 0.68, 0.66]

    raw_by_member: list[list[str]] = []
    parsed_by_member: list[list[dict[str, NormalizedField]]] = []
    valid_by_member: list[list[bool]] = []
    for acc in member_accs:
        raws, pars, valids = [], [], []
        for g in golds:
            raw = _make_mock_json(g, rng, acc_prob=acc, invalid_prob=0.02)
            ok, nf_map, _ = parse_strict_json(raw)
            raws.append(raw)
            pars.append(nf_map)
            valids.append(ok)
        raw_by_member.append(raws)
        parsed_by_member.append(pars)
        valid_by_member.append(valids)

    vote_docs = [vote_record([parsed_by_member[m][i] for m in range(5)], primary_idx=0) for i in range(len(dev_cases))]
    ens_preds = [{f: vr[f].prediction for f in SCORED_FIELDS} for vr in vote_docs]

    m_single = score_predictions(parsed_by_member[0], golds, json_valid_flags=valid_by_member[0])
    m_ens = score_predictions(ens_preds, golds)
    abst = compute_abstention_curve(vote_docs, golds)
    disagree = pairwise_disagreement_matrix(parsed_by_member)

    # Report-level exact-match accuracy vectors for permutation/bootstrap smoke check
    acc_single = [float(np.mean([parsed_by_member[0][i][f].vote_key(f) == golds[i][f].vote_key(f) for f in SCORED_FIELDS])) for i in range(len(dev_cases))]
    acc_ens = [float(np.mean([ens_preds[i][f].vote_key(f) == golds[i][f].vote_key(f) for f in SCORED_FIELDS])) for i in range(len(dev_cases))]
    stat = paired_patient_permutation_and_bootstrap(
        patient_ids, acc_single, [acc_ens],
        comparison="MOCK_ENS vs MOCK_M1", metric_name="field_accuracy",
        n_permutations=1000, n_bootstrap=1000, seed=42,
    )

    pre_idx = preselect_one_report_per_patient(report_ids, patient_ids)
    bin_a = [int(acc_single[i] >= 0.7) for i in pre_idx]
    bin_b = [int(acc_ens[i] >= 0.7) for i in pre_idx]
    mc = mcnemar_exact(bin_a, bin_b)
    cq = cochran_q_test([[int(parsed_by_member[m][i]["margins"].status == golds[i]["margins"].status) for m in range(5)] for i in pre_idx])
    holm = holm_correction([stat.p_value, mc["p_value"], cq["p_value"]])

    mock_summary = {
        "WARNING": "MOCK_ONLY — synthetic predictions for pipeline verification. NEVER report as findings.",
        "n_dev_reports": len(dev_cases),
        "n_dev_patients": len(set(patient_ids)),
        "mock_single_macro_f1": m_single["macro_f1"],
        "mock_ensemble_macro_f1": m_ens["macro_f1"],
        "mock_single_json_validity": m_single["json_validity_rate"],
        "mock_single_hallucination_rate": m_single["hallucination_rate"],
        "mock_ensemble_hallucination_rate": m_ens["hallucination_rate"],
        "mock_abstention_curve": abst,
        "mock_pairwise_disagreement_mean": round(float(disagree[np.triu_indices(5, 1)].mean()), 4),
        "mock_patient_stat": stat.to_dict(),
        "mock_mcnemar_preselected": mc,
        "mock_cochran_q_margins_preselected": cq,
        "mock_holm_example": holm,
    }
    (out_dir / "MOCK_RUN_SUMMARY.json").write_text(json.dumps(mock_summary, indent=2) + "\n")

    # Export 20 real dev reports with gold + normalized fields for hand checking
    hc_cases = _select_20_handcheck_cases(dev_cases, split)
    jsonl_lines = []
    md_lines = [
        "# Phase 2 Hand-Check: 20 TCGA-242 `dev` Reports",
        "",
        "**Purpose:** Verify our deterministic normalization, status separation (`present` / `absent` / `unknown` / `indeterminate`), unit conversion (`mm -> cm`), and matching rules against the actual report text.",
        "*Note: `dev` split only (`final` test set untouched). No real model predictions yet.*",
        "",
    ]
    for rank, c in enumerate(hc_cases, start=1):
        gnorm = normalize_gold_record(c["gold"])
        jsonl_lines.append(json.dumps({
            "index": rank,
            "report_id": c["report_id"],
            "patient_id": c["patient_id"],
            "text": c["text"],
            "gold_raw": c["gold"],
            "gold_normalized": {f: gnorm[f].to_dict() for f in SCORED_FIELDS},
        }))
        md_lines.append(f"## {rank}. `{c['report_id']}` (patient `{c['patient_id']}`)")
        snippet = c["text"].strip().replace("\n", " ")
        if len(snippet) > 650:
            snippet = snippet[:650] + " ... [truncated; full text in handcheck_20_dev_reports.jsonl]"
        md_lines.append(f"> {snippet}")
        md_lines.append("")
        md_lines.append("| Field | Gold Raw | Normalized Status | Normalized Value | Unit |")
        md_lines.append("|---|---|---|---|---|")
        for f in SCORED_FIELDS:
            raw_v = c["gold"].get(f)
            nf = gnorm[f]
            md_lines.append(f"| `{f}` | `{json.dumps(raw_v)}` | `{nf.status}` | `{nf.value}` | `{nf.unit or ''}` |")
        md_lines.append("")

    (out_dir / "handcheck_20_dev_reports.jsonl").write_text("\n".join(jsonl_lines) + "\n")
    (out_dir / "handcheck_20_dev_reports.md").write_text("\n".join(md_lines) + "\n")

    print(f"MOCK_ONLY smoke test complete. Summary -> {out_dir / 'MOCK_RUN_SUMMARY.json'}")
    print(f"20 dev hand-check reports -> {out_dir / 'handcheck_20_dev_reports.md'}")
    print(json.dumps({k: mock_summary[k] for k in ["mock_single_macro_f1", "mock_ensemble_macro_f1", "mock_single_json_validity", "mock_pairwise_disagreement_mean"]}, indent=2))


if __name__ == "__main__":
    main()
