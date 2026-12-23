"""CPU-only unit tests for Stage 4/5 orchestration, internal slice, and Stage 3 CEAO helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from evaluation.final_eval import _mean_sd, build_internal_test_slice, score_internal_test_slice
from evaluation.run_v2_gpu_pipeline import _stage3_winner
from utils.io import write_jsonl


def test_build_and_score_internal_test_slice_reproducible(tmp_path):
    src = tmp_path / "src_internal.jsonl"
    rows = [
        {
            "report_id": f"r{i}",
            "patient_id": f"p{i}",
            "text": f"FINAL DIAGNOSIS: Invasive ductal carcinoma, grade 2, {1.5 + 0.1 * i:.1f} cm. No LVI.",
            "reference": {
                "extraction": {
                    "histology": {"status": "present", "value": "invasive ductal carcinoma"},
                    "histologic_grade": {"status": "present", "value": "2"},
                    "tumor_size": {"status": "present", "value": round(1.5 + 0.1 * i, 1), "unit": "cm"},
                    "lymphovascular_invasion": {"status": "absent", "value": None},
                }
            },
        }
        for i in range(10)
    ]
    write_jsonl(src, iter(rows))
    out1 = tmp_path / "slice1.jsonl"
    out2 = tmp_path / "slice2.jsonl"
    r1 = build_internal_test_slice(source_prompts_path=src, out_path=out1, n_samples=4, seed=42)
    r2 = build_internal_test_slice(source_prompts_path=src, out_path=out2, n_samples=4, seed=42)
    assert r1["slice_n"] == 4
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    # Score sample prediction JSONL on slice
    preds = tmp_path / "preds.jsonl"
    chosen = [json.loads(l) for l in out1.read_text(encoding="utf-8").splitlines() if l.strip()]
    write_jsonl(
        preds,
        iter(
            {
                "report_id": c["report_id"],
                "output": "Diagnosis/histology: invasive ductal carcinoma.\nLymphovascular invasion: explicitly absent.",
            }
            for c in chosen
        ),
    )
    scored = score_internal_test_slice(prompts_path=out1, preds_map={"demo": preds})
    assert scored["label_kind"] == "machine_silver"
    assert scored["clinical_validity"] is False
    assert scored["n_reports"] == 4
    assert scored["systems"]["demo"]["quality_scorer"]["n"] == 4


def test_mean_sd_and_gpu_pipeline_dry_run():
    assert _mean_sd([0.5]) == {"mean": 0.5, "sd": 0.0, "n_seeds": 1}
    assert _mean_sd([0.4, 0.6])["mean"] == 0.5
    assert _stage3_winner()[0] in {"filter_weighted", "filter_none"}

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "evaluation.run_v2_gpu_pipeline", "--stage", "all", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "STAGE 3" in proc.stdout
    assert "STAGE 4" in proc.stdout
    assert "STAGE 5" in proc.stdout
    assert "train_sft" in proc.stdout
