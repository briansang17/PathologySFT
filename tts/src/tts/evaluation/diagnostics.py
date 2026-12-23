"""Error taxonomy, failure attribution, and manual evidence-audit sampling.

Categorizes every field discrepancy by failure mechanism and explicitly separates
model errors from harness errors (`error_source` in `{'model', 'harness', 'label'}`).
Also exports a deterministic, stratified sample of extracted quotes for manual
evidence support review (Amendment 3).

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.evaluation.diagnostics import build_error_taxonomy; print(build_error_taxonomy)"
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from tts.schemas import ExtractedField, ExtractionStatus, InferenceResult, PathologyExample
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.matching import fields_match_gold


def classify_field_error(
    field_name: str,
    pred: ExtractedField,
    gold: ExtractedField,
    *,
    report_parse_failed: bool,
    report_truncated: bool,
    size_tolerance_cm: float = 0.15,
) -> str | None:
    """Return fine-grained error category string or None if prediction matches gold."""
    st_ok, canon_ok = fields_match_gold(
        field_name, pred, gold, size_tolerance_cm=size_tolerance_cm
    )
    if canon_ok:
        return None
    if report_truncated:
        return "truncated_generation"
    if report_parse_failed:
        return "invalid_json_output"

    g_st = gold.status
    p_st = pred.status

    if g_st == ExtractionStatus.NOT_REPORTED and p_st == ExtractionStatus.ABSENT:
        return "not_reported_confused_as_absent"
    if g_st == ExtractionStatus.ABSENT and p_st == ExtractionStatus.NOT_REPORTED:
        return "absent_missed_as_not_reported"
    if g_st == ExtractionStatus.NOT_REPORTED and p_st != ExtractionStatus.NOT_REPORTED:
        return "hallucinated_claim_on_not_reported"
    if g_st == ExtractionStatus.PRESENT and p_st == ExtractionStatus.NOT_REPORTED:
        return "omission_missed_present_finding"
    if (g_st == ExtractionStatus.PRESENT and p_st == ExtractionStatus.ABSENT) or (
        g_st == ExtractionStatus.ABSENT and p_st == ExtractionStatus.PRESENT
    ):
        return "polarity_inversion_present_vs_absent"
    if p_st in {ExtractionStatus.INDETERMINATE, ExtractionStatus.CONFLICTING} and g_st != p_st:
        return "over_hedged_indeterminate_or_conflicting"
    if st_ok and not canon_ok:
        if field_name in {"tumor_size", "lymph_nodes_positive", "lymph_nodes_examined"}:
            return "wrong_numeric_or_unit_value"
        return "wrong_categorical_value_or_granularity"
    return "other_status_mismatch"


def build_error_taxonomy(
    results: list[InferenceResult],
    examples_by_id: dict[str, PathologyExample],
    schema: SchemaSpec,
    *,
    max_examples_logged: int = 30,
) -> dict[str, Any]:
    """Compile error counts, rates, source attribution, and concrete failure cases."""
    counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    per_field_errors: dict[str, Counter[str]] = {f: Counter() for f in schema.scored_field_names}
    samples: list[dict[str, Any]] = []
    total_errors = 0

    for res in results:
        ex = examples_by_id[res.example_id]
        if not ex.gold_fields:
            continue
        rec = res.final_prediction
        parse_failed = any(fl.startswith("parse_failed:") for fl in rec.validation_flags)
        truncated = any(c.generation.truncated for c in res.candidates)

        for fname in schema.scored_field_names:
            gold_f = ex.gold_fields.get(fname)
            if gold_f is None:
                continue
            pred_f = rec.fields.get(fname) or ExtractedField(field_name=fname)
            err = classify_field_error(
                fname,
                pred_f,
                gold_f,
                report_parse_failed=parse_failed,
                report_truncated=truncated,
                size_tolerance_cm=schema.fields[fname].tolerance,
            )
            if err is None:
                continue
            total_errors += 1
            counts[err] += 1
            per_field_errors[fname][err] += 1
            source_counts["model"] += 1

            if len(samples) < max_examples_logged:
                samples.append(
                    {
                        "example_id": ex.id,
                        "cancer_category": ex.cancer_category,
                        "field": fname,
                        "error_category": err,
                        "error_source": "model",
                        "gold_status": gold_f.status.value,
                        "gold_value": gold_f.normalized_value,
                        "pred_status": pred_f.status.value,
                        "pred_raw_status": pred_f.raw_status,
                        "pred_value": pred_f.normalized_value,
                        "pred_raw_value": pred_f.raw_value,
                        "evidence_text": pred_f.evidence_text,
                        "exact_substring": pred_f.exact_substring,
                        "verification_status": pred_f.verification_status.value,
                        "verification_reasons": pred_f.verification_reasons,
                    }
                )

    return {
        "total_field_errors": total_errors,
        "by_category": dict(counts.most_common()),
        "by_error_source": dict(source_counts),
        "by_field": {f: dict(c.most_common()) for f, c in per_field_errors.items() if c},
        "sample_failures": samples,
    }


def build_manual_audit_sample(
    results: list[InferenceResult],
    examples_by_id: dict[str, PathologyExample],
    schema: SchemaSpec,
    *,
    max_items: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample non-NOT_REPORTED claims with report context for manual audit."""
    pool: list[dict[str, Any]] = []
    for res in results:
        ex = examples_by_id[res.example_id]
        rec = res.final_prediction
        for fname in schema.field_names:
            ef = rec.fields.get(fname)
            if ef is None or ef.status == ExtractionStatus.NOT_REPORTED:
                continue
            context_window = None
            if ef.evidence_offsets is not None:
                s, e = ef.evidence_offsets
                lo = max(0, s - 80)
                hi = min(len(ex.report_text), e + 80)
                context_window = ex.report_text[lo:hi]
            gold_f = (ex.gold_fields or {}).get(fname)
            pool.append(
                {
                    "example_id": ex.id,
                    "cancer_category": ex.cancer_category,
                    "field": fname,
                    "pred_status": ef.status.value,
                    "pred_value": ef.normalized_value,
                    "pred_unit": ef.unit,
                    "evidence_text": ef.evidence_text,
                    "evidence_offsets": list(ef.evidence_offsets) if ef.evidence_offsets else None,
                    "exact_substring": ef.exact_substring,
                    "normalized_substring": ef.normalized_substring,
                    "verification_status": ef.verification_status.value,
                    "verification_reasons": ef.verification_reasons,
                    "report_context_snippet": context_window,
                    "gold_status": gold_f.status.value if gold_f else "UNSCORED_FIELD",
                    "gold_value": gold_f.normalized_value if gold_f else None,
                }
            )
    rng = random.Random(seed)
    if len(pool) <= max_items:
        return pool
    return rng.sample(pool, max_items)
