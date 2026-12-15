"""Report summarization with optional LLM API and local extractive-paraphrase fallback.

Provides concise clinical summaries for TCGA pathology reports while keeping
local offline execution as the default so the full pipeline runs on Apple M1
without requiring paid API access.

Example usage:
    python -c "from src.synthetic_data.summarizer import summarize_findings; print(summarize_findings(['Renal cell carcinoma, clear cell type.', 'Margins free of tumor.']))"
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import requests

logger = logging.getLogger("ceoa.summarizer")


def _call_openai_summarizer(
    report_text: str,
    model: str = "gpt-4o-mini",
    timeout: int = 30,
) -> Optional[str]:
    """Optional LLM API summarization using OpenAI-compatible chat completions."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.1,
                "max_tokens": 220,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an oncology pathology assistant. Summarize the key pathology "
                            "findings concisely in 4-6 factual sentences without inventing any facts."
                        ),
                    },
                    {"role": "user", "content": report_text[:3500]},
                ],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        return payload["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        logger.warning("LLM API summarization failed (%s); using local fallback.", exc)
        return None


def summarize_findings(
    included_sentences: List[str],
    cancer_type: str = "",
    use_llm_api: bool = False,
    llm_model: str = "gpt-4o-mini",
    raw_report_text: Optional[str] = None,
) -> str:
    """Assemble a concise pathology summary from selected findings (or optional LLM API).

    Args:
        included_sentences: Ordered list of summary sentences representing covered,
            partially covered, or contradicted findings.
        cancer_type: TCGA cancer type code (used for clean summary lead-in if empty).
        use_llm_api: Whether to attempt optional OpenAI API summarization when
            `OPENAI_API_KEY` is configured and `raw_report_text` is provided.
        llm_model: Model identifier for optional API summarization.
        raw_report_text: Optional full report text for API mode.

    Returns:
        Coherent multi-sentence pathology summary string.
    """
    if use_llm_api and raw_report_text:
        llm_summary = _call_openai_summarizer(raw_report_text, model=llm_model)
        if llm_summary:
            return llm_summary

    clean_sents = [s.strip().rstrip(".") + "." for s in included_sentences if s and s.strip()]
    if not clean_sents:
        ct_label = f" ({cancer_type})" if cancer_type else ""
        return f"Surgical pathology specimen{ct_label} was reviewed; detailed synoptic findings were not summarized."

    return " ".join(clean_sents)
