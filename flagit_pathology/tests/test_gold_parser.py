"""Regression tests locking down the TCGA-242 gold JSON parser.

Prevents silent metric shifts caused by schema/parser drift (as documented in
EXPERIMENTS.md, fixing grade and per-station lymph node parsing moved EM sharply).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from flagit_pathology.pipelines.benchmark import load_tcga242_gold


def _write_synthetic_tcga242(zip_path: Path, report_text: str, gold_obj: dict) -> None:
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("tcga/reports/1/tcga1_1.txt", report_text)
        z.writestr("tcga/annotations/gold/1/tcga1_1.json", json.dumps(gold_obj))


def test_load_tcga242_gold_parses_grade_size_margins_and_multistation_nodes(tmp_path: Path) -> None:
    zp = tmp_path / "tcga242_syn.zip"
    _write_synthetic_tcga242(
        zp,
        "Final Diagnosis:\nInvasive ductal carcinoma, 24 mm, grade 2.",
        {
            "cancer_category": "breast",
            "cancer_data": {
                "tumor_size": 24,
                "grade": 2,
                "margins": [{"margin_involved": False}, {"margin_involved": True}],
                "lymphovascular_invasion": True,
                "perineural_invasion": False,
                "pt_category": "T2",
                "pn_category": "N1",
                "pm_category": "M0",
                "regional_lymph_node": [
                    {"examined": 4, "involved": 1},
                    {"examined": 8, "involved": 2},
                ],
            },
        },
    )

    reports, golds, cats = load_tcga242_gold(zp)
    assert len(reports) == 1
    assert cats == ["breast"]
    g = golds[0]

    assert g["tumor_size"] == {"value": 2.4, "unit": "cm", "status": "reported"}
    assert g["tumor_grade"] == {"value": "G2", "status": "reported"}
    assert g["margin_status"] == {"value": "positive", "status": "reported"}
    assert g["lymphovascular_invasion"] == {"value": "present", "status": "reported"}
    assert g["perineural_invasion"] == {"value": "absent", "status": "explicitly_negative"}
    assert g["t_stage"]["value"] == "pT2"
    assert g["n_stage"]["value"] == "pN1"
    assert g["m_stage"]["value"] == "pM0"
    assert g["lymph_nodes_examined"] == {"value": 12, "unit": "count", "status": "reported"}
    assert g["lymph_nodes_positive"] == {"value": 3, "unit": "count", "status": "reported"}
    assert g["lymph_node_status"] == {"value": "positive", "status": "reported"}


def test_load_tcga242_gold_negative_nodes_and_missing_fields(tmp_path: Path) -> None:
    zp = tmp_path / "tcga242_neg.zip"
    _write_synthetic_tcga242(
        zp,
        "Final Diagnosis:\nNo residual carcinoma.",
        {
            "cancer_category": "colorectal",
            "cancer_data": {
                "regional_lymph_node": [{"examined": 14, "involved": 0}],
            },
        },
    )
    _, golds, _ = load_tcga242_gold(zp)
    g = golds[0]
    assert g["tumor_size"]["status"] == "not_reported"
    assert g["tumor_grade"]["status"] == "not_reported"
    assert g["margin_status"]["status"] == "not_reported"
    assert g["lymph_nodes_examined"] == {"value": 14, "unit": "count", "status": "reported"}
    assert g["lymph_nodes_positive"] == {"value": 0, "unit": "count", "status": "explicitly_negative"}
    assert g["lymph_node_status"] == {"value": "negative", "status": "explicitly_negative"}


def test_load_real_tcga242_counts_and_schema_integrity() -> None:
    real_zip = Path(__file__).resolve().parents[2] / "data" / "raw" / "tcga242.zip"
    if not real_zip.exists():
        return
    reports, golds, cats = load_tcga242_gold(real_zip)
    assert len(reports) == 242
    assert len(golds) == 242
    assert len(cats) == 242
    assert sum(1 for g in golds if g["tumor_grade"]["status"] == "reported") == 221
    assert sum(1 for g in golds if g["lymph_nodes_examined"]["status"] == "reported") == 197
    assert sum(1 for g in golds if g["lymph_nodes_positive"]["value"] is not None) == 198
