"""Phase 8: Lightweight Streamlit Dashboard for Clinical Evidence Omission Auditor (CEOA).

Provides an interactive local CPU audit interface where users upload or paste:
    - Original oncology pathology report
    - AI-generated pathology summary

Returns:
    A. Summary quality overview (coverage rate, omissions, contradictions, latency)
    B. Ranked omissions by proxy severity and confidence
    C. Contradictions with conflicting summary evidence
    D. Covered findings (including semantic paraphrases)
    E. Confidence scores and coverage probability distributions
    F. Expandable source evidence showing original section and sentence index

Example usage:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

# Ensure repository root is importable regardless of launch working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.auditor import CEOAuditor

SAMPLE_REPORT = (
    "CLINICAL HISTORY: Left upper pole renal mass identified on CT.\n"
    "FINAL DIAGNOSIS:\n"
    "1. Kidney, Left Upper Pole; Partial Nephrectomy: Renal cell carcinoma, conventional (clear cell) type.\n"
    "Fuhrman Nuclear Grade: Nuclear grade III/IV.\n"
    "Tumor Size: Greatest diameter is 3.4 cm.\n"
    "Lymphovascular Invasion: No definite lymphovascular invasion is identified.\n"
    "Perineural Invasion: Not identified.\n"
    "Surgical Margins: All surgical resection margins are free of tumor; closest parenchymal margin is 0.3 cm.\n"
    "Lymph Nodes: 0 of 8 regional lymph nodes positive for metastatic carcinoma (pN0).\n"
    "Tumor Necrosis: Focal coagulative tumor necrosis is present (10%).\n"
    "Pathologic Stage: pT1a pN0.\n"
    "GROSS DESCRIPTION: Specimen is received fresh in container labeled left kidney partial nephrectomy."
)

SAMPLE_SUMMARY = (
    "Partial nephrectomy demonstrates clear cell renal cell carcinoma measuring 34 mm in maximal extent, "
    "Fuhrman nuclear grade III/IV (stage pT1a). "
    "Lymphovascular invasion is definitively present with vascular tumor emboli. "
    "All inked operative boundaries are clear of invasive neoplasm. "
    "Regional lymph nodes were dissected and examined, without reporting exact positive node counts."
)

SEVERITY_BADGE = {
    "Critical": "🔴 Critical",
    "High": "🟠 High",
    "Moderate": "🟡 Moderate",
    "Low": "🔵 Low",
    "None": "⚪ None",
}


@st.cache_resource(show_spinner="Loading CEOA local CPU checkpoints...")
def load_auditor() -> CEOAuditor:
    """Cache the lightweight CEOAuditor wrapper across Streamlit interactions."""
    return CEOAuditor(low_memory_mode=True)


def _render_finding_cards(items: List[Dict[str, Any]], empty_message: str) -> None:
    """Render expandable evidence-grounded finding cards showing original report location."""
    if not items:
        st.info(empty_message)
        return

    for idx, item in enumerate(items, start=1):
        sev_tag = SEVERITY_BADGE.get(str(item.get("severity_category", "None")), str(item.get("severity_category")))
        cov_cat = str(item["predicted_coverage_category"])
        ft = str(item["finding_category"])
        conf = float(item["omission_confidence"])
        sal = float(item["clinical_salience_score"])
        header = (
            f"#{idx} | {sev_tag} | {cov_cat} | {ft} "
            f"(Salience: {sal:.2f} | Omission Conf: {conf:.2f})"
        )
        with st.expander(header, expanded=(idx <= 3)):
            st.markdown(f"**Explanation (Evidence-Grounded):** {item['explanation']}")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"**Source Location:** Section `{item['section']}` · Sentence `#{item['sentence_id']}` · "
                    f"Polarity: `{item['polarity']}`"
                )
                st.code(str(item["original_source_sentence"]), language=None)
            with col2:
                rel_span = str(item.get("relevant_summary_text", "")).strip()
                st.markdown("**Matched Summary Text:**")
                if rel_span:
                    st.code(rel_span, language=None)
                else:
                    st.caption("No direct matching sentence detected in the generated summary.")

            cov_probs = item.get("coverage_probabilities")
            if isinstance(cov_probs, dict):
                prob_df = pd.DataFrame(
                    {"Coverage Category": list(cov_probs.keys()), "Probability": list(cov_probs.values())}
                )
                st.dataframe(prob_df, hide_index=True, width="stretch")


def main() -> None:
    """Launch the CEOA Streamlit audit interface."""
    st.set_page_config(
        page_title="CEOA — Clinical Evidence Omission Auditor",
        page_icon="🔬",
        layout="wide",
    )

    st.title("Clinical Evidence Omission Auditor (CEOA)")
    st.caption(
        "Lightweight multi-stage clinical NLP system (BioClinicalBERT Salience + MiniLM-L6 Semantic Coverage + LightGBM Prioritizer) "
        "running locally on CPU."
    )

    # Mandatory clinical disclaimer banner
    st.warning(
        "**Research Prototype Notice:** CEOA is an academic research prototype trained on synthetic omissions "
        "derived from public TCGA pathology reports. It is **NOT** a clinical decision-support tool, has not been "
        "validated by board-certified pathologists on prospective clinical care, and severity labels are heuristic "
        "oncology synoptic proxies rather than predictions of actual patient harm."
    )

    with st.sidebar:
        st.header("Audit Settings")
        salience_threshold = st.slider(
            "Clinical Salience Threshold (Model A)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        st.markdown("---")
        st.subheader("Upload Text Files (Optional)")
        report_file = st.file_uploader("Upload Original Pathology Report (.txt)", type=["txt"])
        summary_file = st.file_uploader("Upload AI-Generated Summary (.txt)", type=["txt"])
        use_sample = st.button("Load Sample Oncology Case")

    if "report_text" not in st.session_state:
        st.session_state["report_text"] = SAMPLE_REPORT
    if "summary_text" not in st.session_state:
        st.session_state["summary_text"] = SAMPLE_SUMMARY

    if use_sample:
        st.session_state["report_text"] = SAMPLE_REPORT
        st.session_state["summary_text"] = SAMPLE_SUMMARY

    if report_file is not None:
        st.session_state["report_text"] = report_file.read().decode("utf-8", errors="ignore")
    if summary_file is not None:
        st.session_state["summary_text"] = summary_file.read().decode("utf-8", errors="ignore")

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        report_text = st.text_area(
            "Original Oncology Pathology Report",
            value=st.session_state["report_text"],
            height=260,
        )
    with col_in2:
        summary_text = st.text_area(
            "AI-Generated Pathology Summary",
            value=st.session_state["summary_text"],
            height=260,
        )

    run_clicked = st.button("Run Clinical Omission Audit", type="primary", width="stretch")

    if run_clicked:
        if not report_text.strip() or not summary_text.strip():
            st.error("Please provide both an original pathology report and an AI-generated summary.")
            return

        with st.spinner("Running local CPU multi-stage audit (Model A -> Model B -> Model C)..."):
            auditor = load_auditor()
            result = auditor.audit_report(
                original_report=report_text,
                ai_summary=summary_text,
                salience_threshold=salience_threshold,
            )

        ov = result["overview"]
        st.markdown("### A. Summary Quality Overview")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Salient Findings", ov["salient_findings"], help=f"Out of {ov['total_sentences']} total sentences")
        m2.metric("Fully Covered", ov["fully_covered"], f"{ov['coverage_rate'] * 100:.0f}%")
        m3.metric("Partially Covered", ov["partially_covered"])
        m4.metric("Omissions", ov["omissions"])
        m5.metric("Contradictions", ov["contradictions"])
        m6.metric("CPU Latency", f"{ov['latency_ms']:.0f} ms")

        tab_omit, tab_contra, tab_cov, tab_all = st.tabs(
            [
                f"B. Ranked Omissions ({len(result['ranked_omissions'])})",
                f"C. Contradictions ({len(result['contradictions'])})",
                f"D. Covered Findings ({len(result['covered_findings'])})",
                f"E/F. All Audited Sentences ({len(result['all_findings'])})",
            ]
        )

        with tab_omit:
            _render_finding_cards(
                result["ranked_omissions"],
                "No clinically salient omissions or partial omissions detected.",
            )

        with tab_contra:
            _render_finding_cards(
                result["contradictions"],
                "No contradictions detected between the summary and original report.",
            )

        with tab_cov:
            _render_finding_cards(
                result["covered_findings"],
                "No salient findings were classified as fully covered.",
            )

        with tab_all:
            table_rows = [
                {
                    "Sent #": r["sentence_id"],
                    "Section": r["section"],
                    "Salient?": r["is_salient"],
                    "Salience": r["clinical_salience_score"],
                    "Finding": r["finding_category"],
                    "Polarity": r["polarity"],
                    "Coverage": r["predicted_coverage_category"],
                    "Omission Conf": r["omission_confidence"],
                    "Proxy Severity": r["severity_category"],
                    "Source Sentence": r["original_source_sentence"],
                }
                for r in result["all_findings"]
            ]
            st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
