"""Unit and integration tests for Phase 1: TCGA ingestion, preprocessing, tagging, and splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl

from src.annotation.finding_tagger import (
    FINDING_TYPES,
    POLARITY_LABELS,
    assign_patient_splits,
    classify_finding_type,
    classify_polarity,
)
from src.config import load_config, resolve_path
from src.preprocessing.cleaner import clean_pathology_text
from src.preprocessing.sectionizer import split_into_sections
from src.preprocessing.sentence_splitter import split_clinical_sentences


def test_clean_pathology_text_removes_ocr_artifacts_and_boilerplate():
    raw = (
        "Date of Recelpt: Page 1 / 2. Tubular adenocarcinoma of the. stomach. "
        "Greatest diameter is 2.4 cm. pNO. "
        "JATTEST THAT THE ABOVE DIAGNOSIS IS BASED UPON MY PERSONAL EXAMINATION OF THE SLIDES, "
        "AND THAT IHAVE REVIEWED AND APPROVED THIS REPORT."
    )
    cleaned = clean_pathology_text(raw)
    assert "of the stomach." in cleaned
    assert "2.4 cm" in cleaned
    assert "pN0" in cleaned
    assert "Page 1 / 2" not in cleaned
    assert "ATTEST THAT THE ABOVE" not in cleaned


def test_sectionizer_handles_structured_and_unstructured_reports():
    structured = (
        "CLINICAL HISTORY: Left renal mass. "
        "DIAGNOSIS: Renal cell carcinoma, clear cell type. "
        "GROSS DESCRIPTION: A 3.5 cm firm tan mass."
    )
    secs = split_into_sections(structured)
    names = [s.section for s in secs]
    assert "CLINICAL_HISTORY" in names
    assert "FINAL_DIAGNOSIS" in names
    assert "GROSS_DESCRIPTION" in names

    unstructured = "Invasive ductal carcinoma measuring 2.1 cm with clear margins."
    secs_u = split_into_sections(unstructured)
    assert len(secs_u) == 1
    assert secs_u[0].section == "UNSTRUCTURED"


def test_sentence_splitter_preserves_decimals_and_abbreviations():
    text = "Tumor Size: Greatest diameter is 2.4 cm. Margins are free of tumor. Dr. Smith reviewed slides."
    sents = split_clinical_sentences(text)
    assert any("2.4 cm" in s for s in sents)
    assert len(sents) == 3


def test_finding_type_and_polarity_tagging():
    cases = [
        ("No definite lymphovascular invasion is identified.", "Lymphovascular invasion", "Negative"),
        ("Perineural invasion is present.", "Perineural invasion", "Positive"),
        ("Surgical margins are free of tumor.", "Margin status", "Negative"),
        ("Metastatic carcinoma in 3 of 14 lymph nodes.", "Lymph node involvement", "Positive"),
        ("ER positive (90%), PR positive, HER2 negative.", "Biomarker status", "Positive"),
        ("Lymphatic invasion: Not specified.", "Lymphovascular invasion", "Uncertain"),
    ]
    for sent, expected_ft, expected_pol in cases:
        ft = classify_finding_type(sent)
        pol = classify_polarity(sent, ft)
        assert ft == expected_ft, f"Expected {expected_ft}, got {ft} for: {sent}"
        assert pol == expected_pol, f"Expected {expected_pol}, got {pol} for: {sent}"


def test_patient_splits_have_zero_leakage():
    df = pd.DataFrame(
        {
            "patient_id": [f"TCGA-AA-{i:04d}" for i in range(60)],
            "cancer_type": ["BRCA"] * 30 + ["LUAD"] * 20 + ["PAAD"] * 10,
        }
    )
    splits = assign_patient_splits(df, heldout_cancer_types=["PAAD"], seed=42)
    train_p = set(splits.loc[splits["split"] == "train", "patient_id"])
    val_p = set(splits.loc[splits["split"] == "val", "patient_id"])
    test_p = set(splits.loc[splits["split"] == "test", "patient_id"])
    assert len(train_p & val_p) == 0
    assert len(train_p & test_p) == 0
    assert len(val_p & test_p) == 0
    assert len(train_p) + len(val_p) + len(test_p) == 60


def test_phase1_parquet_artifacts_schema_and_disjointness():
    cfg = load_config()
    processed_dir = resolve_path(cfg, "processed_dir")
    sentences_path = processed_dir / "tcga_sentences.parquet"
    reports_path = processed_dir / "tcga_reports.parquet"
    assert sentences_path.exists(), "Run Phase 1 before verifying Parquet schema."
    assert reports_path.exists()

    sents = pl.read_parquet(sentences_path)
    required_cols = {
        "patient_id",
        "report_id",
        "cancer_type",
        "section",
        "sentence_id",
        "sentence",
        "finding_type",
        "polarity",
        "source",
        "split",
    }
    assert required_cols.issubset(set(sents.columns))
    assert set(sents["finding_type"].unique().to_list()).issubset(set(FINDING_TYPES))
    assert set(sents["polarity"].unique().to_list()).issubset(set(POLARITY_LABELS))

    train_p = set(sents.filter(pl.col("split") == "train")["patient_id"].unique().to_list())
    val_p = set(sents.filter(pl.col("split") == "val")["patient_id"].unique().to_list())
    test_p = set(sents.filter(pl.col("split") == "test")["patient_id"].unique().to_list())
    assert len(train_p & val_p) == 0
    assert len(train_p & test_p) == 0
    assert len(val_p & test_p) == 0
