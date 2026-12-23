"""Unit tests for Phase 2 normalization, strict JSON parsing, voting, metrics, and stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ensemble_benchmark.src.metrics import (
    balanced_accuracy_from_labels,
    compute_abstention_curve,
    fields_match,
    macro_f1_from_labels,
    score_predictions,
)
from ensemble_benchmark.src.normalize import (
    NormalizedField,
    merge_multi_specimen,
    normalize_field_entry,
    normalize_grade,
    normalize_histology,
    normalize_laterality,
    normalize_stage,
    normalize_status,
    normalize_tumor_size_cm,
    parse_strict_json,
)
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from ensemble_benchmark.src.stats import (
    cochran_q_test,
    holm_correction,
    mcnemar_exact,
    paired_patient_permutation_and_bootstrap,
    preselect_one_report_per_patient,
    smallest_adequate_size,
)
from ensemble_benchmark.src.voting import (
    pairwise_disagreement_matrix,
    pairwise_error_correlation_matrix,
    vote_field,
)


def _valid_payload(**overrides):
    base = {
        f: {"status": "unknown", "value": None, "unit": None, "evidence": None}
        for f in SCORED_FIELDS
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- Normalization
def test_status_distinctness():
    assert normalize_status("positive") == "present"
    assert normalize_status("negative") == "absent"
    assert normalize_status("uninvolved") == "absent"
    assert normalize_status("not reported") == "unknown"
    assert normalize_status("not_mentioned") == "unknown"
    assert normalize_status(None) == "unknown"
    assert normalize_status("equivocal") == "indeterminate"
    assert normalize_status("conflicting") == "indeterminate"
    assert len({normalize_status("present"), normalize_status("absent"), normalize_status("unknown"), normalize_status("indeterminate")}) == 4


def test_tumor_size_unit_normalization():
    assert normalize_tumor_size_cm(17, "mm") == (1.7, "cm")
    assert normalize_tumor_size_cm("25 mm") == (2.5, "cm")
    assert normalize_tumor_size_cm("3.2 cm") == (3.2, "cm")
    assert normalize_tumor_size_cm(["1.5 cm", "22 mm"]) == (2.2, "cm")
    assert normalize_tumor_size_cm(None) == (None, None)


def test_synonyms_and_codes():
    assert normalize_histology("Invasive Ductal Carcinoma") == "invasive carcinoma no special type"
    assert normalize_histology("HCC") == "hepatocellular carcinoma"
    assert normalize_histology("SCC") == "squamous cell carcinoma"
    assert normalize_grade("Moderately differentiated") == "2"
    assert normalize_grade("Grade III") == "3"
    assert normalize_grade("well-to-moderately differentiated") == "2"
    assert normalize_laterality("Lt") == "left"
    assert normalize_laterality("left and right") == "bilateral"
    assert normalize_stage("stage iiia") == "IIIA"
    assert normalize_stage("pIIB") == "IIB"


def test_lymph_nodes_zero_is_absent():
    nf = normalize_field_entry("lymph_nodes_positive", {"status": "present", "value": 0})
    assert nf.status == "absent"
    assert nf.value == 0


def test_multi_specimen_rules():
    assert merge_multi_specimen("tumor_size", [NormalizedField("present", 1.2, "cm"), NormalizedField("present", 2.8, "cm")]).value == 2.8
    assert merge_multi_specimen("lymph_nodes_positive", [NormalizedField("present", 1), NormalizedField("present", 2)]).value == 3
    assert merge_multi_specimen("histologic_grade", [NormalizedField("present", "2"), NormalizedField("present", "3")]).value == "3"
    assert merge_multi_specimen("margins", [NormalizedField("absent", None), NormalizedField("indeterminate", None)]).status == "indeterminate"
    assert merge_multi_specimen("margins", [NormalizedField("indeterminate", None), NormalizedField("present", "present")]).status == "present"
    assert merge_multi_specimen("laterality", [NormalizedField("present", "left"), NormalizedField("present", "right")]).value == "bilateral"


def test_strict_json_parsing_valid_and_invalid():
    raw = json.dumps(_valid_payload(tumor_size={"status": "present", "value": 15, "unit": "mm", "evidence": "15 mm"}))
    ok, parsed, err = parse_strict_json(raw)
    assert ok and err is None
    assert parsed["tumor_size"].value == 1.5
    assert parsed["tumor_size"].unit == "cm"

    # Markdown fence rejected strictly
    ok2, parsed2, err2 = parse_strict_json(f"```json\n{raw}\n```")
    assert not ok2 and err2 == "not_pure_json_object"
    assert parsed2["tumor_size"].status == "invalid"

    # Missing key rejected
    bad = _valid_payload()
    del bad["margins"]
    ok3, _, err3 = parse_strict_json(json.dumps(bad))
    assert not ok3 and "missing_keys" in str(err3)


# --------------------------------------------------------------------------- Voting
def test_majority_vote_and_tie_break():
    # Clear majority
    vr = vote_field("margins", [
        NormalizedField("absent", None),
        NormalizedField("absent", None),
        NormalizedField("present", "present"),
    ])
    assert vr.prediction.status == "absent"
    assert not vr.tie_broken
    assert pytest.approx(vr.agreement, rel=1e-4) == 2 / 3

    # Tie broken by primary_idx=0
    vr_tie = vote_field("margins", [
        NormalizedField("unknown", None),
        NormalizedField("absent", None),
    ], primary_idx=0)
    assert vr_tie.tie_broken
    assert vr_tie.prediction.status == "unknown"

    # Equal weights, neither is primary -> conservative order (indeterminate > unknown > absent > present)
    vr_cons = vote_field("margins", [
        NormalizedField("present", "present"),
        NormalizedField("unknown", None),
        NormalizedField("absent", None),
        NormalizedField("indeterminate", None),
    ], weights=[1.0, 2.0, 2.0, 2.0], primary_idx=0)
    assert vr_cons.tie_broken
    assert vr_cons.prediction.status == "unknown" or vr_cons.prediction.status == "indeterminate"


def test_invalid_vote_reduces_agreement_and_all_invalid_errors():
    vr = vote_field("margins", [
        NormalizedField("absent", None),
        NormalizedField("invalid", None),
        NormalizedField("invalid", None),
    ])
    assert vr.prediction.status == "absent"
    assert pytest.approx(vr.agreement, rel=1e-4) == 1 / 3

    vr_all_bad = vote_field("margins", [NormalizedField("invalid", None), NormalizedField("invalid", None)])
    assert vr_all_bad.prediction.status == "invalid"


def test_weighted_vote_and_abstention():
    vr = vote_field(
        "margins",
        [NormalizedField("absent", None), NormalizedField("present", "present"), NormalizedField("present", "present")],
        weights=[3.0, 1.0, 1.0],
        abstain_threshold=0.8,
    )
    assert vr.prediction.status == "absent"
    assert vr.agreement == 0.6
    assert vr.abstained is True


def test_disagreement_and_error_correlation():
    m1 = [{"margins": NormalizedField("absent", None)}, {"margins": NormalizedField("present", "present")}]
    m2 = [{"margins": NormalizedField("absent", None)}, {"margins": NormalizedField("absent", None)}]
    dmat = pairwise_disagreement_matrix([m1, m2], fields=("margins",))
    assert dmat.shape == (2, 2)
    assert pytest.approx(dmat[0, 1], rel=1e-6) == 0.5
    cmat = pairwise_error_correlation_matrix([[1, 0, 1, 0], [1, 0, 1, 0]])
    assert pytest.approx(cmat[0, 1], rel=1e-6) == 1.0


# --------------------------------------------------------------------------- Metrics
def test_field_matching_numeric_tolerance():
    g = NormalizedField("present", 2.0, "cm")
    assert fields_match("tumor_size", NormalizedField("present", 2.08, "cm"), g)
    assert not fields_match("tumor_size", NormalizedField("present", 2.3, "cm"), g)
    assert not fields_match("tumor_size", NormalizedField("invalid", None), g)


def test_macro_f1_and_hallucination_rate():
    golds = [
        {f: NormalizedField("unknown", None) for f in SCORED_FIELDS},
        {f: NormalizedField("present", "present") if f == "margins" else NormalizedField("unknown", None) for f in SCORED_FIELDS},
    ]
    preds = [
        {f: NormalizedField("absent", None) if f == "margins" else NormalizedField("unknown", None) for f in SCORED_FIELDS},
        {f: NormalizedField("present", "present") if f == "margins" else NormalizedField("unknown", None) for f in SCORED_FIELDS},
    ]
    m = score_predictions(preds, golds)
    # 1 hallucination on margins (gold unknown -> pred absent) out of 19 gold unknowns
    assert m["hallucination_num"] == 1
    assert m["hallucination_den"] == 19
    assert 0.0 < m["macro_f1"] <= 1.0
    assert balanced_accuracy_from_labels(["a", "a", "b"], ["a", "b", "b"]) == 0.75
    assert macro_f1_from_labels(["a", "b"], ["a", "__INVALID__"]) == pytest.approx(0.5, rel=1e-4)


def test_abstention_curve():
    golds = [{"margins": NormalizedField("absent", None)}, {"margins": NormalizedField("present", "present")}]
    vr_docs = [
        {"margins": vote_field("margins", [NormalizedField("absent", None), NormalizedField("absent", None)])},
        {"margins": vote_field("margins", [NormalizedField("absent", None), NormalizedField("present", "present")])},
    ]
    curve = compute_abstention_curve(vr_docs, golds, thresholds=(0.0, 1.0), fields=("margins",))
    assert curve[0]["coverage"] == 1.0
    assert curve[1]["coverage"] == 0.5
    assert curve[1]["accuracy"] == 1.0


# --------------------------------------------------------------------------- Stats
def test_preselect_one_report_per_patient():
    rids = ["tcga5_89.txt", "tcga5_88.txt", "tcga1_1.txt"]
    pids = ["TCGA-DD-A4NE", "TCGA-DD-A4NE", "TCGA-A1-0001"]
    idxs = preselect_one_report_per_patient(rids, pids)
    assert len(idxs) == 2
    assert rids[idxs[1]] == "tcga5_88.txt"


def test_permutation_bootstrap_no_sample_inflation():
    pids = [f"P{i}" for i in range(40)]
    a = np.zeros(40)
    rng = np.random.default_rng(7)
    b_real = [rng.normal(0.15, 0.2, size=40) for _ in range(5)]
    res = paired_patient_permutation_and_bootstrap(
        pids, a, b_real,
        comparison="B vs A", metric_name="acc",
        n_permutations=2000, n_bootstrap=2000, seed=42,
    )
    assert res.n_patients == 40
    assert res.n_realizations_b == 5
    assert res.ci_low < res.delta_b_minus_a < res.ci_high
    assert res.p_value < 0.05

    # Non-significant wording check
    res_ns = paired_patient_permutation_and_bootstrap(
        pids, a, [np.zeros(40)],
        comparison="null", metric_name="acc",
        n_permutations=500, n_bootstrap=500, seed=42,
    )
    assert res_ns.finding_label == "not shown"


def test_holm_mcnemar_cochran_and_adequate_size():
    h = holm_correction([0.01, 0.04, 0.03], alpha=0.05)
    assert h[0]["p_holm"] == pytest.approx(0.03, rel=1e-4)
    assert h[0]["significant_holm"] is True
    assert h[2]["p_holm"] == pytest.approx(0.06, rel=1e-4)
    assert h[1]["p_holm"] == pytest.approx(0.06, rel=1e-4)
    assert h[1]["significant_holm"] is False
    assert h[1]["finding_label"] == "not shown"

    mc = mcnemar_exact([0, 0, 0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1])
    assert mc["p_value"] < 0.05

    mat = np.array([
        [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],
        [1, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1],
    ])
    cq = cochran_q_test(mat)
    assert cq["q_stat"] > 0 and cq["p_value"] < 0.05

    assert smallest_adequate_size({1: -0.05, 3: -0.008, 5: 0.0}) == 3
    assert smallest_adequate_size({1: -0.05, 3: -0.02, 5: 0.0}) == 5
