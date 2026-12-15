"""Deterministic, evidence-grounded explanation generator for flagged omissions and contradictions.

Every explanation is strictly grounded in the original pathology report and the
actual summary text. No generative model is ever allowed to invent clinical facts.

Example usage:
    python -c "from src.explainability.explainer import build_grounded_explanation; print(build_grounded_explanation('No lymphovascular invasion is identified.', 'Tumor is grade 2.', 'Not covered', 'Lymphovascular invasion', 'Negative', 'FINAL_DIAGNOSIS', 0, 0.94, 0.91, 'High'))"
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from src.preprocessing.sentence_splitter import split_clinical_sentences

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "to", "for", "with", "by", "and", "or"}


def find_most_relevant_summary_span(
    source_sentence: str,
    summary_text: str,
    finding_type: str = "",
) -> str:
    """Locate the most lexically relevant sentence in the summary grounded strictly in summary text.

    Used to surface the relevant summary span for `Partially covered`, `Contradicted`,
    or `Fully covered` findings without inventing text.

    Args:
        source_sentence: Original clinical sentence.
        summary_text: Full AI-generated summary string.
        finding_type: Canonical finding category to boost topic-matched summary sentences.

    Returns:
        Best-matching sentence extracted verbatim from `summary_text` (or `""` if none matches).
    """
    summary_sents = split_clinical_sentences(summary_text, min_chars=5)
    if not summary_sents:
        return ""

    src_tokens = {w for w in _WORD_RE.findall(source_sentence.lower()) if len(w) > 2 and w not in _STOP}
    ft_tokens = {w for w in _WORD_RE.findall(finding_type.lower()) if len(w) > 2}
    query_tokens = src_tokens | ft_tokens

    best_sent = ""
    best_score = 0.0
    for s in summary_sents:
        s_tokens = {w for w in _WORD_RE.findall(s.lower()) if len(w) > 2 and w not in _STOP}
        if not s_tokens:
            continue
        inter = len(query_tokens & s_tokens)
        score = inter / max(1.0, (len(src_tokens) ** 0.5) * (len(s_tokens) ** 0.5))
        if score > best_score:
            best_score = score
            best_sent = s

    return best_sent if best_score > 0.08 else ""


def build_grounded_explanation(
    source_sentence: str,
    summary_text: str,
    predicted_coverage: str,
    finding_type: str,
    polarity: str,
    section: str,
    sentence_id: int,
    salience_score: float,
    omission_confidence: float,
    severity_category: str,
    coverage_probs: Optional[List[float]] = None,
) -> Dict[str, object]:
    """Construct a complete 7-field evidence-grounded explanation record for a pathology finding.

    Required fields included:
        1. original_source_sentence
        2. relevant_summary_text (verbatim from summary if partially covered / contradicted / covered)
        3. predicted_coverage_category
        4. clinical_salience_score
        5. omission_confidence
        6. finding_category
        7. explanation (strictly evidence-grounded, zero generative hallucination)
    """
    rel_span = ""
    if predicted_coverage in {"Partially covered", "Contradicted", "Fully covered"}:
        rel_span = find_most_relevant_summary_span(source_sentence, summary_text, finding_type)

    sec_label = section.replace("_", " ").title()
    pol_phrase = f"{polarity.lower()} " if polarity in {"Positive", "Negative", "Uncertain"} else ""

    if predicted_coverage == "Contradicted":
        span_note = f' Closest summary statement: "{rel_span}"' if rel_span else " Summary contains a conflicting statement."
        reason = (
            f"Flagged as CONTRADICTED ({severity_category} proxy severity): Source sentence #{sentence_id} "
            f"in {sec_label} reports a {pol_phrase}{finding_type.lower()} finding "
            f"(salience={salience_score:.2f}, confidence={omission_confidence:.2f}), but the summary "
            f"reverses or conflicts with this evidence.{span_note}"
        )
    elif predicted_coverage == "Not covered":
        neg_note = (
            " Explicit negative pathology findings are clinically important to preserve."
            if polarity == "Negative"
            else ""
        )
        reason = (
            f"Flagged as NOT COVERED ({severity_category} proxy severity): Source sentence #{sentence_id} "
            f"in {sec_label} documents a salient {pol_phrase}{finding_type.lower()} finding "
            f"(salience={salience_score:.2f}, confidence={omission_confidence:.2f}) that was not detected "
            f"in the generated summary.{neg_note}"
        )
    elif predicted_coverage == "Partially covered":
        span_note = f' Matched summary span: "{rel_span}"' if rel_span else ""
        reason = (
            f"Flagged as PARTIALLY COVERED ({severity_category} proxy severity): Source sentence #{sentence_id} "
            f"in {sec_label} reports {pol_phrase}{finding_type.lower()} details "
            f"(salience={salience_score:.2f}, confidence={omission_confidence:.2f}), while the summary "
            f"retains the general topic but omits key qualifying or quantitative specifics.{span_note}"
        )
    else:
        span_note = f' Supported by summary span: "{rel_span}"' if rel_span else ""
        reason = (
            f"Verified as FULLY COVERED: Source sentence #{sentence_id} in {sec_label} "
            f"({finding_type}, polarity={polarity}, salience={salience_score:.2f}) is semantically "
            f"represented in the generated summary.{span_note}"
        )

    record: Dict[str, object] = {
        "original_source_sentence": source_sentence,
        "relevant_summary_text": rel_span,
        "predicted_coverage_category": predicted_coverage,
        "clinical_salience_score": round(float(salience_score), 4),
        "omission_confidence": round(float(omission_confidence), 4),
        "finding_category": finding_type,
        "polarity": polarity,
        "section": section,
        "sentence_id": int(sentence_id),
        "severity_category": severity_category,
        "explanation": reason,
    }
    if coverage_probs is not None and len(coverage_probs) == 4:
        record["coverage_probabilities"] = {
            "Fully covered": round(float(coverage_probs[0]), 4),
            "Partially covered": round(float(coverage_probs[1]), 4),
            "Not covered": round(float(coverage_probs[2]), 4),
            "Contradicted": round(float(coverage_probs[3]), 4),
        }
    return record
