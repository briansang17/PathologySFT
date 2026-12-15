"""Unit and integration tests for Phase 2: synthetic summaries, transformations, and leakage checks."""

from __future__ import annotations

import random

import polars as pl

from src.config import load_config, resolve_path
from src.synthetic_data.transformations import COVERAGE_LABELS, transform_finding


def test_controlled_transformations_cover_all_four_classes():
    src = "No definite lymphovascular invasion is identified."
    rng = random.Random(7)

    full_txt, full_style = transform_finding(src, "Lymphovascular invasion", "Negative", "Fully covered", paraphrase_prob=1.0, rng=rng)
    assert full_txt is not None and len(full_txt) > 10
    assert full_style.startswith("paraphrase")

    part_txt, _ = transform_finding(src, "Lymphovascular invasion", "Negative", "Partially covered", rng=rng)
    assert part_txt is not None and len(part_txt) > 10

    omit_txt, omit_style = transform_finding(src, "Lymphovascular invasion", "Negative", "Not covered", rng=rng)
    assert omit_txt is None and omit_style == "omitted"

    contra_txt, contra_style = transform_finding(src, "Lymphovascular invasion", "Negative", "Contradicted", rng=rng)
    assert contra_txt is not None
    assert "contradiction" in contra_style
    assert any(k in contra_txt.lower() for k in ["present", "identified", "invasion"])


def test_phase2_synthetic_artifacts_and_zero_leakage():
    cfg = load_config()
    syn_dir = resolve_path(cfg, "synthetic_dir")

    train_df = pl.read_parquet(syn_dir / "train_pairs.parquet")
    val_df = pl.read_parquet(syn_dir / "val_pairs.parquet")
    test_df = pl.read_parquet(syn_dir / "test_pairs.parquet")
    gen_df = pl.read_parquet(syn_dir / "heldout_cancer_test_pairs.parquet")
    insp_df = pl.read_parquet(syn_dir / "inspectable_eval_250.parquet")

    # Verify all 4 coverage classes exist in train and test salient slices
    for df in [train_df, val_df, test_df, gen_df]:
        sal = df.filter(pl.col("is_salient") == 1)
        assert set(sal["coverage_label"].unique().to_list()) == set(COVERAGE_LABELS)

    # Zero patient leakage across all splits
    splits = [
        set(train_df["patient_id"].unique().to_list()),
        set(val_df["patient_id"].unique().to_list()),
        set(test_df["patient_id"].unique().to_list()),
        set(gen_df["patient_id"].unique().to_list()),
    ]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            assert len(splits[i] & splits[j]) == 0

    # Zero cancer type overlap between train and heldout_cancer_test
    train_ct = set(train_df["cancer_type"].unique().to_list())
    gen_ct = set(gen_df["cancer_type"].unique().to_list())
    assert len(train_ct & gen_ct) == 0

    # Inspectable eval set has at least 200 pairs
    assert insp_df.height >= 200
