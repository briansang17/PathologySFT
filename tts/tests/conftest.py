"""Shared offline fixtures for Pathology-TTS unit tests.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m pytest tts/tests -q
"""

from __future__ import annotations

import json
import pytest

from tts.schemas import ExtractedField, ExtractionStatus, PathologyExample
from tts.tasks.pathology import SchemaSpec, load_schema_spec

SYNTHETIC_REPORT_BREAST = (
    "FINAL DIAGNOSIS:\n"
    "Left breast, modified radical mastectomy:\n"
    "- Invasive ductal carcinoma, moderately differentiated (Grade 2).\n"
    "- Tumor size: 24 mm in greatest dimension.\n"
    "- Surgical margins are free of tumor (closest posterior margin 5 mm).\n"
    "- Lymphovascular invasion: Present.\n"
    "- Perineural invasion: Not identified.\n"
    "- Regional lymph nodes: 2 of 14 axillary lymph nodes positive for macrometastasis (2/14).\n"
    "- Pathologic stage: Stage IIB (pT2 pN1a).\n"
)


@pytest.fixture()
def schema_spec() -> SchemaSpec:
    """Load the default YAML extraction schema specification."""
    return load_schema_spec()


@pytest.fixture()
def synthetic_example() -> PathologyExample:
    """Build a synthetic expert-gold PathologyExample covering PRESENT, ABSENT, and NOT_REPORTED."""
    gold = {
        "laterality": ExtractedField("laterality", status=ExtractionStatus.PRESENT, raw_value="left", normalized_value="left"),
        "histology": ExtractedField("histology", status=ExtractionStatus.PRESENT, raw_value="invasive_carcinoma_no_special_type", normalized_value="invasive_carcinoma_no_special_type"),
        "tumor_size": ExtractedField("tumor_size", status=ExtractionStatus.PRESENT, raw_value=2.4, normalized_value=2.4, unit="cm"),
        "lymphovascular_invasion": ExtractedField("lymphovascular_invasion", status=ExtractionStatus.PRESENT, raw_value="present", normalized_value="present"),
        "perineural_invasion": ExtractedField("perineural_invasion", status=ExtractionStatus.ABSENT, raw_value=None, normalized_value=None),
        "margins": ExtractedField("margins", status=ExtractionStatus.ABSENT, raw_value=None, normalized_value=None),
        "lymph_nodes_positive": ExtractedField("lymph_nodes_positive", status=ExtractionStatus.PRESENT, raw_value=2, normalized_value=2),
        "lymph_nodes_examined": ExtractedField("lymph_nodes_examined", status=ExtractionStatus.PRESENT, raw_value=14, normalized_value=14),
        "histologic_grade": ExtractedField("histologic_grade", status=ExtractionStatus.PRESENT, raw_value="2", normalized_value="2"),
        "pathologic_stage": ExtractedField("pathologic_stage", status=ExtractionStatus.PRESENT, raw_value="IIB", normalized_value="IIB"),
    }
    return PathologyExample(
        id="synthetic_breast_01.txt",
        patient_id="TCGA-XX-0001",
        report_text=SYNTHETIC_REPORT_BREAST,
        report_sha256="deadbeef01",
        cancer_category="breast",
        institution_tss="XX",
        report_format="synoptic",
        char_length=len(SYNTHETIC_REPORT_BREAST),
        prompt_tokens_est=320,
        prompt_version="v1",
        label_kind="expert_human",
        gold_fields=gold,
    )


def make_clean_json_payload() -> str:
    """Return a valid 13-key JSON string grounded in SYNTHETIC_REPORT_BREAST."""
    obj = {
        "cancer_type": {"status": "present", "value": "breast carcinoma", "evidence": "Invasive ductal carcinoma"},
        "primary_site": {"status": "present", "value": "breast", "evidence": "Left breast"},
        "laterality": {"status": "present", "value": "left", "evidence": "Left breast"},
        "histology": {"status": "present", "value": "invasive ductal carcinoma", "evidence": "Invasive ductal carcinoma"},
        "histologic_subtype": {"status": "unknown", "value": None, "evidence": None},
        "histologic_grade": {"status": "present", "value": "2", "evidence": "moderately differentiated (Grade 2)"},
        "tumor_size": {"status": "present", "value": 24, "unit": "mm", "evidence": "Tumor size: 24 mm in greatest dimension."},
        "lymphovascular_invasion": {"status": "present", "value": "present", "evidence": "Lymphovascular invasion: Present."},
        "perineural_invasion": {"status": "absent", "value": None, "evidence": "Perineural invasion: Not identified."},
        "margins": {"status": "absent", "value": None, "evidence": "Surgical margins are free of tumor"},
        "lymph_nodes_positive": {"status": "present", "value": 2, "evidence": "2 of 14 axillary lymph nodes positive"},
        "lymph_nodes_examined": {"status": "present", "value": 14, "evidence": "2 of 14 axillary lymph nodes positive"},
        "pathologic_stage": {"status": "present", "value": "Stage IIB", "evidence": "Pathologic stage: Stage IIB"},
    }
    return json.dumps(obj)
