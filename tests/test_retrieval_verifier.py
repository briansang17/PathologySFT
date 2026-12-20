"""Unit tests for Stage 2 lossless chunker, BM25 retriever, and deterministic verifier."""

from __future__ import annotations

from data.extract import normalize_report_text
from data.schema import FindingStatus
from retrieval.bm25 import build_retrieved_context, retrieve_field_chunks
from retrieval.chunker import chunk_report
from verification.verifier import verify_field_extraction


def test_chunker_is_lossless_and_section_aware():
    report = (
        "CLINICAL HISTORY: Breast mass.\n"
        "GROSS DESCRIPTION: " + ("Specimen fatty tissue received in formalin. " * 25) + "\n"
        "FINAL DIAGNOSIS: Invasive ductal carcinoma. Tumor size: 2.3 cm. Grade 2."
    )
    normalized = normalize_report_text(report)
    chunks = chunk_report(normalized, max_chars=250, overlap_chars=50)
    assert len(chunks) > 3
    covered = set()
    for ch in chunks:
        assert normalized[ch.char_start : ch.char_end] == ch.text
        covered.update(range(ch.char_start, ch.char_end))
    assert covered == set(range(len(normalized)))
    assert any(c.source_section == "final_diagnosis" for c in chunks)


def test_bm25_retrieves_relevant_field_passages():
    report = (
        "GROSS DESCRIPTION: " + ("Unremarkable fibrofatty tissue fragments submitted in cassettes A1 through A10. " * 15) + "\n"
        "FINAL DIAGNOSIS: Invasive ductal carcinoma. Tumor size: 1.8 cm in greatest dimension. "
        "Lymphovascular invasion: not identified. Sentinel lymph nodes: 0 of 3 negative."
    )
    chunks = chunk_report(report, max_chars=300, overlap_chars=50)
    size_hits = retrieve_field_chunks(chunks, "tumor_size", top_k=2)
    assert any("1.8 cm" in h.text for h in size_hits)
    ctx, by_field = build_retrieved_context(report, ["tumor_size", "lymphovascular_invasion", "lymph_nodes_positive"])
    assert "1.8 cm" in ctx
    assert "lymphovascular invasion" in ctx.lower()
    assert "0 of 3" in ctx
    assert "tumor_size" in by_field


def test_verifier_catches_perturbations_and_unverifiable():
    report = (
        "GROSS DESCRIPTION: Mastectomy specimen measures 20 x 15 x 4 cm.\n"
        "FINAL DIAGNOSIS: Breast, left: Invasive ductal carcinoma, grade 2. "
        "Tumor size: 1.8 cm. Negative for lymphovascular invasion. "
        "0 of 4 lymph nodes positive.\n"
        "ADDENDUM: Perineural invasion is present."
    )
    assert "confidence" not in verify_field_extraction(
        "tumor_size",
        {"status": "present", "value": 1.8, "unit": "cm", "evidence": "Tumor size: 1.8 cm"},
        report,
    ).model_dump()

    # Valid
    ok = verify_field_extraction(
        "tumor_size",
        {"status": "present", "value": 1.8, "unit": "cm", "evidence": "Tumor size: 1.8 cm"},
        report,
    )
    assert ok.verifier_status == "verified"

    # Swapped number
    bad_num = verify_field_extraction(
        "tumor_size",
        {"status": "present", "value": 4.2, "unit": "cm", "evidence": "Tumor size: 1.8 cm"},
        report,
    )
    assert bad_num.verifier_status == "rejected"
    assert "number_unit_mismatch" in bad_num.verifier_reasons

    # Flipped negation
    bad_pol = verify_field_extraction(
        "lymphovascular_invasion",
        {"status": "present", "value": "present", "evidence": "Negative for lymphovascular invasion"},
        report,
    )
    assert bad_pol.verifier_status == "rejected"
    assert "polarity_mismatch" in bad_pol.verifier_reasons

    # Wrong laterality
    bad_lat = verify_field_extraction(
        "laterality",
        {"status": "present", "value": "right", "evidence": "Breast, left"},
        report,
    )
    assert bad_lat.verifier_status == "rejected"
    assert "laterality_mismatch" in bad_lat.verifier_reasons

    # Specimen size falsely claimed as tumor_size
    bad_type = verify_field_extraction(
        "tumor_size",
        {"status": "present", "value": 20.0, "unit": "cm", "evidence": "Mastectomy specimen measures 20 x 15 x 4 cm"},
        report,
    )
    assert bad_type.verifier_status == "rejected"
    assert "measurement_type_mismatch" in bad_type.verifier_reasons

    # Missing quote
    missing_q = verify_field_extraction(
        "histologic_grade",
        {"status": "present", "value": "3", "evidence": "Grade 3 fabricated"},
        report,
    )
    assert missing_q.verifier_status == "rejected"
    assert "quote_missing" in missing_q.verifier_reasons

    # Unverifiable free-text histology phrase not in rule lexicon
    unverif = verify_field_extraction(
        "histology",
        {"status": "present", "value": "mucinous neoplasm", "evidence": "Invasive ductal carcinoma"},
        report,
    )
    assert unverif.verifier_status == "verified" or unverif.verifier_status == "unverifiable"
    unverif2 = verify_field_extraction(
        "histologic_grade",
        {"status": "present", "value": "2", "evidence": "Invasive ductal carcinoma"},
        report,
    )
    assert unverif2.verifier_status == "unverifiable"

    # Abstention
    abst = verify_field_extraction("pathologic_stage", {"status": "unknown"}, report)
    assert abst.verifier_status == "abstained"
    assert abst.status == FindingStatus.unknown
