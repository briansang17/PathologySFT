"""Comprehensive unit tests for PathologySFT v2 extraction rules."""

from __future__ import annotations

from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2, locate_sections, to_v1_payload
from data.schema import FindingStatus


def _assert_all_spans_exact(text: str, result) -> None:
    normalized = normalize_report_text(text)
    for name, field in result.fields.items():
        for ev in field.evidence:
            assert normalized[ev.char_start : ev.char_end] == ev.quote, (
                f"{name}: span {ev.char_start}:{ev.char_end} != {ev.quote!r}"
            )


def test_lossless_sectionizer_covers_all_text():
    report = (
        "CLINICAL HISTORY: Breast mass.\n"
        "GROSS DESCRIPTION: Specimen 10 x 8 x 3 cm.\n"
        "FINAL DIAGNOSIS: Invasive ductal carcinoma.\n"
        "ADDENDUM: Margins negative."
    )
    normalized = normalize_report_text(report)
    spans = locate_sections(normalized)
    assert "".join(s.text for s in spans) == normalized
    assert [s.name for s in spans] == [
        "clinical_history",
        "gross_description",
        "final_diagnosis",
        "addendum",
    ]
    # Fallback for unheaded reports discards nothing
    plain = "Invasive adenocarcinoma of colon. Tumor size: 3.1 cm."
    plain_spans = locate_sections(plain)
    assert len(plain_spans) == 1
    assert plain_spans[0].name == "body"
    assert plain_spans[0].text == plain


def test_grade_never_maps_differentiation_words_to_numbers():
    text = (
        "FINAL DIAGNOSIS: Breast, right: Invasive ductal carcinoma, "
        "moderately differentiated. Nottingham score: 6."
    )
    res = extract_report_v2(text)
    _assert_all_spans_exact(text, res)
    grade = res.fields["histologic_grade"]
    assert grade.status == FindingStatus.present
    assert grade.original_value.lower() == "moderately differentiated"
    assert grade.normalized_value == "moderately differentiated"
    assert grade.normalized_value != "2"
    assert grade.qualifier["explicit_numeric"] is False


def test_grade_explicit_with_terminology_and_ignores_dcis_or_section_code():
    text = (
        "SPECIMENS SUBMITTED: Section Code: G1: distal margin.\n"
        "FINAL DIAGNOSIS: Invasive ductal carcinoma. "
        "NOTTINGHAM GRADE: POORLY DIFFERENTIATED (G3). "
        "Ductal carcinoma in situ, nuclear grade 2."
    )
    res = extract_report_v2(text)
    _assert_all_spans_exact(text, res)
    grade = res.fields["histologic_grade"]
    assert grade.status == FindingStatus.present
    assert grade.normalized_value == "3"
    assert grade.qualifier["explicit_numeric"] is True
    assert grade.qualifier["terminology"] == "poorly differentiated"


def test_grade_conflict_sets_indeterminate_with_reason_code():
    text = "FINAL DIAGNOSIS: Area A shows histologic grade 2; Area B shows histologic grade 3."
    res = extract_report_v2(text)
    _assert_all_spans_exact(text, res)
    grade = res.fields["histologic_grade"]
    assert grade.status == FindingStatus.indeterminate
    assert grade.validation_status == "conflict"
    assert grade.reason_code == "conflicting_grades"


def test_tumor_size_separates_invasive_dcis_bed_specimen_and_margin():
    text = (
        "CLINICAL HISTORY: 2.5 cm right breast mass on mammogram.\n"
        "GROSS DESCRIPTION: Mastectomy specimen measuring 22.0 x 18.0 x 4.0 cm. "
        "Fibrous tumor bed measures 3.2 x 2.0 x 1.5 cm.\n"
        "FINAL DIAGNOSIS: Invasive ductal carcinoma.\n"
        "TUMOR SIZE (GREATEST DIMENSION OF INVASIVE COMPONENT): 17 mm.\n"
        "DCIS size: 2.8 cm.\n"
        "Distance of tumor from nearest margin is 4 mm."
    )
    res = extract_report_v2(text)
    _assert_all_spans_exact(text, res)
    size = res.fields["tumor_size"]
    assert size.status == FindingStatus.present
    assert size.unit == "mm"
    assert size.normalized_value == 1.7
    assert size.normalized_unit == "cm"
    assert "17 mm" in size.original_value
    mtypes = {m["measurement_type"] for m in size.qualifier["all_measurements"]}
    assert {"invasive_tumor", "dcis", "tumor_bed", "specimen", "margin_distance", "clinical_history"} <= mtypes


def test_tumor_size_multiple_conflicting_invasive_tumors():
    text = (
        "FINAL DIAGNOSIS: Two invasive foci. "
        "Tumor size: 1.5 cm. Second tumor size: 3.4 cm."
    )
    res = extract_report_v2(text)
    _assert_all_spans_exact(text, res)
    size = res.fields["tumor_size"]
    assert size.status == FindingStatus.indeterminate
    assert size.validation_status == "conflict"
    assert size.reason_code == "multiple_invasive_tumor_sizes"


def test_lymph_nodes_aggregate_vs_distinct_parts_vs_ambiguous():
    # Explicit aggregate alongside station breakdown should not double-count or conflict
    agg_text = (
        "FINAL DIAGNOSIS: "
        "A. Sentinel lymph node: 1 of 2 positive. "
        "C-E. Regional lymph nodes: 1 of 22 positive for tumor (Parts C-E)."
    )
    res_agg = extract_report_v2(agg_text)
    _assert_all_spans_exact(agg_text, res_agg)
    assert res_agg.fields["lymph_nodes_positive"].normalized_value == 1
    assert res_agg.fields["lymph_nodes_examined"].normalized_value == 22
    assert res_agg.fields["lymph_nodes_positive"].reason_code == "explicit_aggregate"

    # Distinct labeled parts with no aggregate line -> safe sum
    parts_text = (
        "FINAL DIAGNOSIS:\n"
        "B. LYMPH NODE, SENTINEL LYMPH NODE #1, BIOPSY: ONE (1) LYMPH NODE POSITIVE.\n"
        "C. LYMPH NODE, SENTINEL LYMPH NODE #2, BIOPSY: ONE (1) LYMPH NODE POSITIVE."
    )
    # Wait: test distinct paired counts
    parts_pair_text = (
        "FINAL DIAGNOSIS:\n"
        "B. LYMPH NODE, SENTINEL #1: 1 of 1 lymph node positive.\n"
        "C. LYMPH NODE, SENTINEL #2: 1 of 2 lymph nodes positive."
    )
    res_parts = extract_report_v2(parts_pair_text)
    _assert_all_spans_exact(parts_pair_text, res_parts)
    assert res_parts.fields["lymph_nodes_positive"].normalized_value == 2
    assert res_parts.fields["lymph_nodes_examined"].normalized_value == 3
    assert res_parts.fields["lymph_nodes_positive"].reason_code == "aggregated_distinct_parts"
    station_types = {s["station_type"] for s in res_parts.fields["lymph_nodes_positive"].qualifier["stations"]}
    assert "sentinel" in station_types

    # Conflicting unlabelled stations -> indeterminate
    ambig_text = (
        "FINAL DIAGNOSIS: 1 of 3 lymph nodes positive. "
        "Elsewhere 2 of 8 lymph nodes positive."
    )
    res_ambig = extract_report_v2(ambig_text)
    assert res_ambig.fields["lymph_nodes_positive"].status == FindingStatus.indeterminate
    assert res_ambig.fields["lymph_nodes_positive"].reason_code == "ambiguous_node_stations"


def test_margins_separates_site_distance_and_frozen_override():
    # Clear distance with negative margins
    clear_text = (
        "FROZEN SECTION: Deep margin positive.\n"
        "FINAL DIAGNOSIS: Invasive carcinoma. Re-excised deep margin negative. "
        "Distance of tumor from nearest margin is 0.4 cm."
    )
    res_clear = extract_report_v2(clear_text)
    _assert_all_spans_exact(clear_text, res_clear)
    assert res_clear.fields["margins"].status == FindingStatus.absent
    details = res_clear.fields["margins"].qualifier["margin_details"]
    assert any(d["distance_value"] == 0.4 and d["distance_unit"] == "cm" for d in details)

    # Specific positive margin + other negative margins -> overall involved (not conflict)
    inv_text = (
        "FINAL DIAGNOSIS: Anterior and medial margins negative. "
        "Deep surgical margin is positive for carcinoma."
    )
    res_inv = extract_report_v2(inv_text)
    _assert_all_spans_exact(inv_text, res_inv)
    assert res_inv.fields["margins"].status == FindingStatus.present
    assert res_inv.fields["margins"].normalized_value == "involved"
    assert "deep" in res_inv.fields["margins"].qualifier["involved_sites"]


def test_stage_explicit_only_no_tnm_inference_and_no_self_conflict():
    tnm_only = "FINAL DIAGNOSIS: Breast carcinoma. PATHOLOGIC STAGE: pT2 N1 MX."
    res_tnm = extract_report_v2(tnm_only)
    assert res_tnm.fields["pathologic_stage"].status == FindingStatus.unknown
    assert res_tnm.fields["pathologic_stage"].qualifier["tnm_statements"] == ["pT2 N1 MX"]

    both = "FINAL DIAGNOSIS: PATHOLOGIC TNM STAGE: T3 N2a, STAGE IIIA, G3."
    res_both = extract_report_v2(both)
    _assert_all_spans_exact(both, res_both)
    assert res_both.fields["pathologic_stage"].status == FindingStatus.present
    assert res_both.fields["pathologic_stage"].normalized_value == "IIIA"


def test_invasion_negation_conjoined_indeterminate_not_specified_and_addendum():
    conjoined = (
        "FINAL DIAGNOSIS: NEGATIVE FOR ANGIOLYMPHATIC AND PERINEURAL INVASION. "
        "Venous / lymphatic invasion: absent."
    )
    res_conj = extract_report_v2(conjoined)
    _assert_all_spans_exact(conjoined, res_conj)
    assert res_conj.fields["lymphovascular_invasion"].status == FindingStatus.absent
    assert res_conj.fields["perineural_invasion"].status == FindingStatus.absent

    not_spec = "FINAL DIAGNOSIS: Lymphatic invasion: Not specified. Perineural invasion: cannot be assessed."
    res_ns = extract_report_v2(not_spec)
    _assert_all_spans_exact(not_spec, res_ns)
    assert res_ns.fields["lymphovascular_invasion"].status == FindingStatus.unknown
    assert res_ns.fields["perineural_invasion"].status == FindingStatus.indeterminate

    addendum = (
        "FINAL DIAGNOSIS: Lymphovascular invasion: not identified.\n"
        "ADDENDUM: On deeper levels, lymphovascular invasion is present."
    )
    res_add = extract_report_v2(addendum)
    _assert_all_spans_exact(addendum, res_add)
    assert res_add.fields["lymphovascular_invasion"].status == FindingStatus.present
    assert res_add.fields["lymphovascular_invasion"].reason_code == "addendum_override"

    repeated = (
        "FINAL DIAGNOSIS: Perineural invasion by tumor is identified.\n"
        "SYNOPTIC: Perineural invasion: present."
    )
    res_rep = extract_report_v2(repeated)
    assert res_rep.fields["perineural_invasion"].status == FindingStatus.present

    v1_compat = to_v1_payload(res_rep)
    assert v1_compat["perineural_invasion"]["status"] == "present"
    assert v1_compat["evidence"]["perineural_invasion"]
