import pytest

from flagit_pathology.categorization.normalization import (
    convert_length,
    normalize_grade,
    normalize_histology,
    normalize_margin,
    normalize_tnm,
)


def test_unit_conversion_mm_cm():
    assert convert_length(24, "mm", "cm") == 2.4
    assert convert_length(2.4, "cm", "mm") == 24.0
    assert convert_length(15.0, "mm", "mm") == 15.0
    with pytest.raises(ValueError):
        convert_length(10, "kg", "cm")


def test_grade_normalization():
    assert normalize_grade("Fuhrman Nuclear Grade: Nuclear grade II/IV") == "G2"
    assert normalize_grade("poorly differentiated") == "G3"
    assert normalize_grade("Grade 1 of 3") == "G1"
    assert normalize_grade("cannot be assessed") == "GX"
    assert normalize_grade(2) == "G2"
    assert normalize_grade("3") == "G3"
    assert normalize_grade("IV") == "G4"


def test_margin_and_histology_normalization():
    assert normalize_margin("Free of tumor") == "negative"
    assert normalize_margin("Tumor cells are present at deep margin") == "positive"
    assert normalize_margin("Close margin (< 1 mm)") == "close"
    assert normalize_histology("Invasive ductal carcinoma") == "invasive_ductal_carcinoma"
    assert normalize_histology("Renal cell carcinoma - Conventional (clear cell) type") == "clear_cell_renal_cell_carcinoma"


def test_tnm_normalization():
    assert normalize_tnm("pT1b", axis="T") == "pT1b"
    assert normalize_tnm("T2A", axis="T") == "pT2a"
    assert normalize_tnm("pN1mi", axis="N") == "pN1mi"
    assert normalize_tnm("pN0", axis="T") is None
