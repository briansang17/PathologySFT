import pytest

from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.contracts import MissingnessStatus
from flagit_pathology.extraction.llm_extractor import LLMExtractor, parse_llm_json
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.pipelines.run_pipeline import run_report_pipeline
from flagit_pathology.preprocessing.normalize import preprocess_report


SAMPLE_PROMPT_REPORT = (
    "Final Diagnosis:\n"
    "The invasive carcinoma measures 2.4 cm in greatest dimension. "
    "Tumor cells are present at the deep margin. "
    "No lymphovascular invasion is identified."
)


def test_prompt_example_extraction():
    _, rec = run_report_pipeline("r1", SAMPLE_PROMPT_REPORT)
    assert rec.predictions["tumor_size"].value == 2.4
    assert rec.predictions["tumor_size"].unit == "cm"
    assert rec.predictions["tumor_size"].status == MissingnessStatus.REPORTED
    assert rec.predictions["margin_status"].value == "positive"
    assert rec.predictions["margin_location"].value == "deep"
    assert rec.predictions["lymphovascular_invasion"].value == "absent"
    assert rec.predictions["lymphovascular_invasion"].status == MissingnessStatus.EXPLICITLY_NEGATIVE


def test_lymph_node_fraction_and_counts():
    text = "Final Diagnosis:\nInvasive ductal carcinoma. 3 of 12 lymph nodes positive for metastatic carcinoma."
    _, rec = run_report_pipeline("r2", text)
    assert rec.predictions["lymph_nodes_positive"].value == 3
    assert rec.predictions["lymph_nodes_examined"].value == 12
    assert rec.predictions["lymph_node_status"].value == "positive"


def test_multiple_specimens_and_synoptic_priority():
    text = (
        "Clinical History: 4.5 cm left breast mass.\n"
        "Gross Description: Specimen A shows a 3.2 x 2.1 x 1.8 cm firm mass. Specimen B is benign adipose tissue.\n"
        "Synoptic Report:\n"
        "Tumor Size: Greatest diameter is 2.1 cm.\n"
        "Surgical Margins: Free of tumor.\n"
        "Perineural Invasion: Not identified.\n"
    )
    _, rec = run_report_pipeline("r3", text)
    assert rec.predictions["tumor_size"].value == 2.1
    assert rec.predictions["tumor_size"].source_section == "synoptic_report"
    assert rec.predictions["margin_status"].value == "negative"
    assert rec.predictions["perineural_invasion"].status == MissingnessStatus.EXPLICITLY_NEGATIVE


def test_invalid_json_llm_fails_safely():
    parsed, err = parse_llm_json("Sorry, I cannot output JSON right now.")
    assert parsed is None
    assert err and err.startswith("invalid_json") or err == "invalid_json"

    schema = load_ontology("common")
    ext = LLMExtractor(generate_fn=lambda _: "not valid json {{{")
    report = preprocess_report("r4", SAMPLE_PROMPT_REPORT)
    preds = ext.extract(report, schema)
    assert preds["tumor_size"].status == MissingnessStatus.UNSUPPORTED
    assert preds["tumor_size"].confidence == 0.0


def test_cancer_specific_schema_inheritance():
    mel = load_ontology("melanoma")
    assert "tumor_size" in mel.variables
    assert "breslow_thickness" in mel.variables
    text = "Final Diagnosis:\nCutaneous melanoma. Breslow thickness: 1.8 mm. Clark level: IV. Ulceration: absent."
    _, rec = run_report_pipeline("r5", text, schema=mel)
    assert rec.predictions["breslow_thickness"].value == 1.8
    assert rec.predictions["breslow_thickness"].unit == "mm"
    assert rec.predictions["clark_level"].value == "IV"
    assert rec.predictions["ulceration"].value == "absent"


def test_multi_station_lymph_node_aggregation_and_citations():
    from flagit_pathology.contracts import CitationKind

    text = (
        "Final Diagnosis:\n"
        "Sentinel node #1: 1/4 lymph nodes positive.\n"
        "Axillary dissection: 2/8 lymph nodes positive."
    )
    _, rec = run_report_pipeline("r6", text)
    assert rec.predictions["lymph_nodes_positive"].value == 3
    assert rec.predictions["lymph_nodes_examined"].value == 12
    assert rec.predictions["lymph_node_status"].value == "positive"
    assert len(rec.predictions["lymph_nodes_positive"].citations) == 2
    assert all(c.kind == CitationKind.DERIVED_AGGREGATION for c in rec.predictions["lymph_nodes_positive"].citations)


def test_parenthetical_multi_station_and_duplicate_deduplication():
    # Parenthetical multi-station format with distinct stations (same 0/2 fraction on distinct lines)
    text_multi = (
        "Final Diagnosis:\n"
        "A. Lymph node, non-sentinel #1, biopsy: Two lymph nodes negative for malignancy (0/2).\n"
        "B. Lymph node, non-sentinel #2, biopsy: Two lymph nodes negative for malignancy (0/2).\n"
        "C. Lymph nodes, axillary (3/13)."
    )
    _, rec = run_report_pipeline("r6b", text_multi)
    assert rec.predictions["lymph_nodes_positive"].value == 3
    assert rec.predictions["lymph_nodes_examined"].value == 17
    assert rec.predictions["lymph_node_status"].value == "positive"

    # Same-line restatement: "Lymph nodes: 5/8 ... (Regional 5/8)" must NOT double-count
    text_same_line = "Final Diagnosis:\nLymph nodes: 5/8 positive for metastasis (Regional 5/8)."
    _, rec2 = run_report_pipeline("r6c", text_same_line)
    assert rec2.predictions["lymph_nodes_positive"].value == 5
    assert rec2.predictions["lymph_nodes_examined"].value == 8

    # Duplicate summary phrasing must NOT double-count
    text_dup = (
        "Final Diagnosis:\n"
        "Metastatic adenocarcinoma in 2 of 13 lymph nodes.\n"
        "Metastatic adenocarcinoma in 2 of 13 lymph nodes."
    )
    _, rec3 = run_report_pipeline("r6d", text_dup)
    assert rec3.predictions["lymph_nodes_positive"].value == 2
    assert rec3.predictions["lymph_nodes_examined"].value == 13


def test_concatenated_and_ocr_tnm_parsing():
    text = "Final Diagnosis:\nPathologic stage: pT2N0MX. Alternate note: pNO."
    _, rec = run_report_pipeline("r7", text)
    assert rec.predictions["t_stage"].value == "pT2"
    assert rec.predictions["n_stage"].value == "pN0"
    assert rec.predictions["m_stage"].value == "pMX"

    text2 = "Synoptic Report:\nDistant metastasis: cannot be assessed."
    _, rec2 = run_report_pipeline("r7b", text2)
    assert rec2.predictions["m_stage"].value == "pMX"


def test_per_margin_checklist_and_ocr_lvi():
    text = (
        "Synoptic Report:\n"
        "All surgical margins negative for tumor.\n"
        "Lyrnphovascular invasion:\nNot identified."
    )
    _, rec = run_report_pipeline("r8", text)
    assert rec.predictions["margin_status"].value == "negative"
    assert rec.predictions["lymphovascular_invasion"].value == "absent"
    assert rec.predictions["lymphovascular_invasion"].status == MissingnessStatus.EXPLICITLY_NEGATIVE


def test_surgical_slm_rescue_accepts_verified_and_rejects_paraphrased():
    import json
    from flagit_pathology.extraction.hybrid_extractor import HybridExtractor

    text = "Final Diagnosis:\nInvasive ductal carcinoma. Vascular channels show focal tumor emboli."
    schema = load_ontology("common")
    report = preprocess_report("r9", text)

    # 1) Verified verbatim rescue -> accepted
    good_llm = LLMExtractor(
        generate_fn=lambda _: json.dumps({
            "lymphovascular_invasion": {
                "value": "present",
                "status": "reported",
                "evidence": "Vascular channels show focal tumor emboli",
            }
        })
    )
    hybrid_good = HybridExtractor(llm_extractor=good_llm, surgical_rescue=True)
    preds_good = hybrid_good.extract(report, schema)
    assert preds_good["lymphovascular_invasion"].value == "present"
    assert preds_good["lymphovascular_invasion"].method == "hybrid_slm_rescue"
    assert hybrid_good.rescue_stats["accepted"] == 1

    # 2) Paraphrased unverified rescue -> REJECTED cleanly
    bad_llm = LLMExtractor(
        generate_fn=lambda _: json.dumps({
            "lymphovascular_invasion": {
                "value": "present",
                "status": "reported",
                "evidence": "tumor was definitely inside blood vessels",
            }
        })
    )
    hybrid_bad = HybridExtractor(llm_extractor=bad_llm, surgical_rescue=True)
    preds_bad = hybrid_bad.extract(report, schema)
    assert preds_bad["lymphovascular_invasion"].status == MissingnessStatus.NOT_REPORTED
    assert hybrid_bad.rescue_stats["rejected_unverified"] == 1


def test_normalize_value_numeric_with_unit_string():
    from flagit_pathology.categorization.normalization import normalize_value

    assert normalize_value("length_to_cm", "3.0 CM") == (3.0, "cm")
    assert normalize_value("length_to_cm", "25 mm") == (2.5, "cm")
    assert normalize_value("length_to_cm", "approx unknown") == (None, None)
    assert normalize_value("integer_count", "12") == (12, "count")


def test_diverse_prompt_majority_voting_weights_verified_quotes():
    import json
    from flagit_pathology.extraction.llm_extractor import LLMExtractor

    text = "Final Diagnosis:\nInvasive ductal carcinoma, 2.4 cm. Margin negative for tumor."
    schema = load_ontology("common")
    report = preprocess_report("rvote", text)

    outputs = [
        # Voter 1 (standard): verified 2.4 cm
        json.dumps({"tumor_size": {"value": "2.4 cm", "unit": "cm", "status": "reported", "evidence": "2.4 cm"}}),
        # Voter 2 (evidence-first reversed): HALLUCINATED 9.9 cm (quote not in text -> weight 0.0!)
        json.dumps({"tumor_size": {"evidence": "9.9 cm mass", "status": "reported", "value": 9.9, "unit": "cm"}}),
        # Voter 3 (missingness-strict rotated): verified 2.4 cm
        json.dumps({"tumor_size": {"value": 2.4, "unit": "cm", "status": "reported", "evidence": "2.4 cm"}}),
    ]
    idx = {"i": 0}

    def fake_gen(_: str) -> str:
        out = outputs[idx["i"]]
        idx["i"] += 1
        return out

    llm = LLMExtractor(generate_fn=fake_gen)
    merged, stats = llm.extract_with_prompt_voting(report, schema, target_variables=["tumor_size"])
    assert stats["n_prompt_voters"] == 3
    assert stats["valid_json_voters"] == 3
    assert merged["tumor_size"].value == 2.4
    assert merged["tumor_size"].method == "llm_prompt_vote"
    assert merged["tumor_size"].confidence == 1.0


def test_evidence_agent_voting_gates_hallucinated_quotes():
    import json
    from flagit_pathology.extraction.llm_extractor import LLMExtractor

    text = "Final Diagnosis:\nInvasive ductal carcinoma, 2.4 cm."
    schema = load_ontology("common")
    report = preprocess_report("revagent", text)

    outputs = [
        # Agent 1 (evidence finder): 1 real quote + 1 hallucinated quote
        json.dumps({"tumor_size": ["2.4 cm", "FAKE QUOTE 9.9 cm"]}),
        # Voter A (reads verified snippets only)
        json.dumps({"tumor_size": {"value": 2.4, "unit": "cm", "status": "reported", "evidence": "2.4 cm"}}),
        # Voter B (evidence-first reversed, reads verified snippets)
        json.dumps({"tumor_size": {"evidence": "2.4 cm", "status": "reported", "value": 2.4, "unit": "cm"}}),
        # Voter C (full report safety net)
        json.dumps({"tumor_size": {"value": 2.4, "unit": "cm", "status": "reported", "evidence": "2.4 cm"}}),
    ]
    seen_prompts: list[str] = []

    def fake_gen(prompt: str) -> str:
        seen_prompts.append(prompt)
        return outputs[len(seen_prompts) - 1]

    llm = LLMExtractor(generate_fn=fake_gen)
    merged, stats = llm.extract_with_evidence_agent_voting(report, schema, target_variables=["tumor_size"])
    assert stats["evidence_vars_found"] == 1
    assert stats["valid_json_voters"] == 3
    assert "FAKE QUOTE" not in seen_prompts[1]
    assert "2.4 cm" in seen_prompts[1]
    assert merged["tumor_size"].value == 2.4
    assert merged["tumor_size"].method == "llm_evidence_agent_vote"


def test_weighted_vote_unwraps_snippet_prefix_like_t_stage_pT3():
    import json
    from flagit_pathology.extraction.llm_extractor import LLMExtractor

    text = "Final Diagnosis:\nGastric adenocarcinoma, pT3, pN2."
    schema = load_ontology("common")
    report = preprocess_report("rtstage", text)

    outputs = [
        json.dumps({"t_stage": ["pT3"]}),
        # Voter A echoes snippet wrapper `t_stage: "pT3"`
        json.dumps({"t_stage": {"value": "pT3", "status": "reported", "evidence": 't_stage: "pT3"'}}),
        # Voter B echoes snippet wrapper `t_stage: "pT3"`
        json.dumps({"t_stage": {"evidence": 't_stage: "pT3"', "status": "reported", "value": "pT3"}}),
        # Voter C paraphrases -> gets weight 0.0
        json.dumps({"t_stage": {"value": "pT3", "status": "reported", "evidence": "invades subserosal tissue"}}),
    ]
    i = {"n": 0}

    def fake_gen(_: str) -> str:
        out = outputs[i["n"]]
        i["n"] += 1
        return out

    llm = LLMExtractor(generate_fn=fake_gen)
    merged, _ = llm.extract_with_evidence_agent_voting(report, schema, target_variables=["t_stage"])
    assert merged["t_stage"].value == "pT3"
    assert merged["t_stage"].evidence == "pT3"
    assert merged["t_stage"].status == MissingnessStatus.REPORTED
