"""Deterministic summary-to-report claim checker for Stage 3 quality scoring.

Checks numbers, polarity, laterality, anatomy, grade, and explicit stage against
the source report and `extract_report_v2`. Marks non-template clinical claims that
cannot be verified deterministically as `unverifiable_claims` and explicitly
documents what the checker cannot verify.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from data.extract import normalize_report_text
from data.extract_v2 import SITE_PATTERNS, extract_report_v2
from data.schema import FindingStatus
from data.summary_consistency import missing_tokens
from evaluation.narrative_tasks import _claim_text, _number_supported, grade_stated, nodes_stated, polarity_stated, size_stated
from interfaces.contracts import CRITICAL_FINDINGS, ExtractionV2Result, NONCRITICAL_FINDINGS
from utils.metrics import numbers_in_text

CANNOT_CHECK_LIMITATIONS: list[str] = [
    "Free-text clinical prose not matching structured field templates (e.g., surgical technique, biomarker assays, microscopic nuance) is marked unverifiable rather than verified.",
    "Lexical histology synonyms not in the deterministic lexicon cannot be verified or refuted deterministically.",
    "True clinician salience for unextracted findings relies on CEOA silver scores rather than human annotation.",
]

TEMPLATE_LINE_PREFIXES = (
    "Diagnosis/histology:",
    "Histologic subtype:",
    "Primary site:",
    "Laterality:",
    "Histologic grade:",
    "Tumor size:",
    "Lymphovascular invasion:",
    "Perineural invasion:",
    "Margins:",
    "Lymph nodes:",
    "Pathologic stage:",
    "Not documented:",
    "No standard synoptic findings were explicitly documented.",
)

FIELD_TO_SUMMARY_LINE = {
    "histology": "Diagnosis/histology:",
    "histologic_subtype": "Histologic subtype:",
    "primary_site": "Primary site:",
    "laterality": "Laterality:",
    "histologic_grade": "Histologic grade:",
    "tumor_size": "Tumor size:",
    "lymphovascular_invasion": "Lymphovascular invasion:",
    "perineural_invasion": "Perineural invasion:",
    "margins": "Margins:",
    "lymph_nodes_positive": "Lymph nodes:",
    "pathologic_stage": "Pathologic stage:",
}


def _extract_summary_line(summary: str, prefix: str) -> str:
    for line in (summary or "").splitlines():
        s = line.strip()
        if s.startswith(prefix) and not s.startswith("Not documented:"):
            return s
    return ""


def check_summary_claims(
    report_text: str,
    summary: str,
    *,
    extraction_v2: Optional[ExtractionV2Result] = None,
) -> dict[str, Any]:
    """Deterministically verify summary claims against `report_text` and `extract_report_v2`."""
    norm_report = normalize_report_text(report_text)
    v2 = extraction_v2 or extract_report_v2(norm_report)
    text = (summary or "").strip()
    claim_body = _claim_text(text)

    error_categories: list[str] = []
    details: list[str] = []
    unverifiable_claims: list[str] = []

    listed_missing = missing_tokens(text)
    abstention_count = len(listed_missing)

    # 1. Formatting checks
    if not text:
        error_categories.append("formatting_issue")
        details.append("empty_summary")
        return {
            "error_categories": error_categories,
            "details": details,
            "unverifiable_claims": unverifiable_claims,
            "abstention_count": abstention_count,
            "unsupported_numbers": [],
            "cannot_check": CANNOT_CHECK_LIMITATIONS,
        }

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    seen_prefixes: set[str] = set()
    for ln in lines:
        matched_pref = next((p for p in TEMPLATE_LINE_PREFIXES if ln.startswith(p)), None)
        if matched_pref is None:
            # Non-template sentence/line: check if it asserts clinical facts we cannot verify
            if len(ln.split()) >= 4:
                unverifiable_claims.append(ln[:160])
        else:
            if matched_pref in seen_prefixes:
                error_categories.append("formatting_issue")
                details.append(f"duplicate_line:{matched_pref}")
            seen_prefixes.add(matched_pref)

    # 2. Unsupported numbers anywhere in summary claim body
    unsupported_nums: list[str] = []
    for num in numbers_in_text(claim_body):
        if not _number_supported(num, norm_report):
            unsupported_nums.append(num)
    if unsupported_nums:
        error_categories.append("unsupported_number")
        details.append(f"unsupported_numbers:{','.join(unsupported_nums)}")

    # 3. Documented fields falsely listed in Not documented:
    for fname in CRITICAL_FINDINGS:
        f = v2.fields[fname]
        if f.status in {FindingStatus.present, FindingStatus.absent} and fname in listed_missing:
            error_categories.append("critical_omission")
            details.append(f"listed_missing:{fname}")
    for fname in NONCRITICAL_FINDINGS:
        f = v2.fields[fname]
        if f.status in {FindingStatus.present, FindingStatus.absent} and fname in listed_missing:
            error_categories.append("noncritical_omission")
            details.append(f"listed_missing:{fname}")

    # 4. Polarity checks on LVI, PNI, margins
    for pol_f in ("lymphovascular_invasion", "perineural_invasion", "margins"):
        f = v2.fields[pol_f]
        line = _extract_summary_line(text, FIELD_TO_SUMMARY_LINE[pol_f]) or claim_body
        if f.status == FindingStatus.present:
            if polarity_stated(line, pol_f, False) and not polarity_stated(line, pol_f, True):
                error_categories.append("wrong_polarity")
                details.append(f"wrong_polarity:{pol_f}:expected_present")
        elif f.status == FindingStatus.absent:
            if polarity_stated(line, pol_f, True) and not polarity_stated(line, pol_f, False):
                error_categories.append("wrong_polarity")
                details.append(f"wrong_polarity:{pol_f}:expected_absent")

    # 5. Lymph node polarity & numeric count checks
    ln_pos = v2.fields["lymph_nodes_positive"]
    ln_exam = v2.fields["lymph_nodes_examined"]
    ln_line = _extract_summary_line(text, "Lymph nodes:")
    if ln_pos.status == FindingStatus.absent and ln_line:
        # Summary claims >0 positive when source is explicitly negative
        m_pos = re.search(r"(\d+)\s+positive", ln_line, re.I)
        if m_pos and int(m_pos.group(1)) > 0:
            error_categories.append("wrong_polarity")
            details.append("wrong_polarity:lymph_nodes_positive:expected_0")
    elif ln_pos.status == FindingStatus.present and ln_pos.normalized_value is not None and ln_line:
        if re.search(r"explicitly\s+negative|0\s+positive", ln_line, re.I):
            error_categories.append("wrong_polarity")
            details.append("wrong_polarity:lymph_nodes_positive:expected_positive")
        elif not nodes_stated(ln_line, ln_pos.normalized_value):
            error_categories.append("critical_contradiction")
            details.append(f"wrong_count:lymph_nodes_positive:expected_{ln_pos.normalized_value}")
    if ln_exam.status == FindingStatus.present and ln_exam.normalized_value is not None and ln_line:
        m_ex = re.search(r"out\s+of\s+(\d+)\s+examined", ln_line, re.I)
        if m_ex and int(m_ex.group(1)) != int(ln_exam.normalized_value):
            error_categories.append("critical_contradiction")
            details.append(f"wrong_count:lymph_nodes_examined:expected_{ln_exam.normalized_value}")

    # 6. Tumor size numeric check
    ts = v2.fields["tumor_size"]
    ts_line = _extract_summary_line(text, "Tumor size:")
    if ts.status == FindingStatus.present and ts.normalized_value is not None and ts_line:
        if not size_stated(ts_line, ts.normalized_value, tolerance=0.15):
            error_categories.append("critical_contradiction")
            details.append(f"wrong_size:expected_{ts.normalized_value}_cm")

    # 7. Laterality check (both direct line and free-text lateralities)
    lat = v2.fields["laterality"]
    lat_line = _extract_summary_line(text, "Laterality:")
    if lat.status == FindingStatus.present and lat.normalized_value in {"left", "right"}:
        wrong_side = "right" if lat.normalized_value == "left" else "left"
        target_text = lat_line or claim_body
        if re.search(rf"\b{wrong_side}\b", target_text, re.I) and not re.search(rf"\b{lat.normalized_value}\b", target_text, re.I):
            error_categories.append("critical_contradiction")
            details.append(f"wrong_laterality:expected_{lat.normalized_value}")

    # 8. Anatomy / primary site check
    site = v2.fields["primary_site"]
    site_line = _extract_summary_line(text, "Primary site:")
    if site.status == FindingStatus.present and site.normalized_value and site_line:
        claimed_sites = {
            canon for canon, pat, _al in SITE_PATTERNS if re.search(pat, site_line, re.I)
        }
        if claimed_sites and site.normalized_value not in claimed_sites:
            error_categories.append("critical_contradiction")
            details.append(f"wrong_anatomy:expected_{site.normalized_value}")

    # 9. Grade check
    gr = v2.fields["histologic_grade"]
    gr_line = _extract_summary_line(text, "Histologic grade:")
    if gr.status == FindingStatus.present and gr.normalized_value and gr_line:
        val_str = str(gr.normalized_value)
        if val_str in {"1", "2", "3", "4"}:
            if not grade_stated(gr_line, val_str, bare=True) and val_str not in gr_line:
                error_categories.append("critical_contradiction")
                details.append(f"wrong_grade:expected_{val_str}")
        else:
            # Differentiation terminology: check if summary invented a different differentiation or wrong numeric grade
            if val_str.lower() not in re.sub(r"[\s\-]+", " ", gr_line.lower()):
                if re.search(r"differentiated|grade", gr_line, re.I):
                    error_categories.append("critical_contradiction")
                    details.append(f"wrong_grade_terminology:expected_{val_str}")

    # 10. Stage check
    st = v2.fields["pathologic_stage"]
    st_line = _extract_summary_line(text, "Pathologic stage:")
    if st.status == FindingStatus.present and st.normalized_value and st_line:
        if str(st.normalized_value).upper() not in st_line.upper():
            error_categories.append("critical_contradiction")
            details.append(f"wrong_stage:expected_{st.normalized_value}")
    elif st.status == FindingStatus.unknown and st_line and "not documented" not in st_line.lower():
        # Summary asserts a stage group when source report has no explicit stage group
        if re.search(r"\b(?:0|[1-4][abc]?|[iv]{1,3}[abc]?)\b", st_line, re.I):
            error_categories.append("critical_contradiction")
            details.append("unsupported_stage_group")

    return {
        "error_categories": error_categories,
        "details": details,
        "unverifiable_claims": unverifiable_claims,
        "abstention_count": abstention_count,
        "unsupported_numbers": unsupported_nums,
        "cannot_check": CANNOT_CHECK_LIMITATIONS,
    }
