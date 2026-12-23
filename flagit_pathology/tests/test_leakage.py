from pathlib import Path

import pytest

from flagit_pathology.pipelines.benchmark import load_internal_split_subset


def test_no_patient_leakage_across_internal_splits():
    repo_root = Path(__file__).resolve().parents[2]
    manifest = repo_root / "data" / "processed" / "manifest.jsonl"
    splits = repo_root / "data" / "processed" / "splits.jsonl"
    if not manifest.exists() or not splits.exists():
        pytest.skip("PathologySFT processed manifest/splits not present")

    data = load_internal_split_subset(manifest, splits, max_train=100, max_test=50, max_heldout=50, seed=42)
    train_pts = {r.patient_id for r in data["train"]}
    test_pts = {r.patient_id for r in data["test"]}
    held_pts = {r.patient_id for r in data["cancer_heldout"]}

    assert not (train_pts & test_pts)
    assert not (train_pts & held_pts)
    assert not (test_pts & held_pts)
    assert all(r.cancer_type == "THCA" for r in data["cancer_heldout"])
