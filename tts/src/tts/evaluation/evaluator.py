"""Strategy-agnostic Evaluator consuming `list[InferenceResult]` and `list[PathologyExample]`.

Computes overall metrics, length/cancer/format/institution stratifications,
compute summaries, error taxonomy, and manual evidence-audit samples without
ever branching on strategy type.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.evaluation.evaluator import Evaluator; print(Evaluator)"
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from tts.evaluation.compute_tracker import summarize_compute
from tts.evaluation.diagnostics import build_error_taxonomy, build_manual_audit_sample
from tts.evaluation.metrics import score_subset
from tts.schemas import InferenceResult, PathologyExample
from tts.tasks.pathology import SchemaSpec


def _char_length_bin(char_length: int) -> str:
    """Assign report character length into short / medium / long tertile-style bins."""
    if char_length < 4000:
        return "short_lt_4k_chars"
    if char_length < 8000:
        return "medium_4k_8k_chars"
    return "long_ge_8k_chars"


class Evaluator:
    """Evaluates any InferenceStrategy's outputs against PathologyExample ground truth."""

    def __init__(self, schema: SchemaSpec) -> None:
        """Bind evaluator to the active extraction SchemaSpec."""
        self.schema = schema

    def evaluate(
        self,
        results: list[InferenceResult],
        examples: list[PathologyExample],
        *,
        audit_sample_size: int = 30,
        seed: int = 42,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Return `(summary_metrics_dict, manual_audit_sample_rows)`."""
        examples_by_id = {ex.id: ex for ex in examples}
        overall = score_subset(results, examples_by_id, self.schema, compute_cis=True)
        compute_summary = summarize_compute(results)
        taxonomy = build_error_taxonomy(results, examples_by_id, self.schema)
        audit_rows = build_manual_audit_sample(
            results, examples_by_id, self.schema, max_items=audit_sample_size, seed=seed
        )

        # Stratify by SFT 1024-token window (Amendment 5), char length, cancer type, format, institution
        by_sft_window: dict[str, list[InferenceResult]] = defaultdict(list)
        by_char_bin: dict[str, list[InferenceResult]] = defaultdict(list)
        by_cancer: dict[str, list[InferenceResult]] = defaultdict(list)
        by_format: dict[str, list[InferenceResult]] = defaultdict(list)
        by_inst: dict[str, list[InferenceResult]] = defaultdict(list)

        for res in results:
            ex = examples_by_id[res.example_id]
            in_toks = int(res.metadata.get("input_tokens") or ex.prompt_tokens_est)
            win_key = "prompt_gt_1024_tokens" if in_toks > 1024 else "prompt_le_1024_tokens"
            by_sft_window[win_key].append(res)
            by_char_bin[_char_length_bin(ex.char_length)].append(res)
            by_cancer[ex.cancer_category].append(res)
            by_format[ex.report_format].append(res)
            by_inst[ex.institution_tss].append(res)

        def _compact_strata(groups: dict[str, list[InferenceResult]], min_n: int = 1) -> dict[str, Any]:
            out_s: dict[str, Any] = {}
            for key, grp in sorted(groups.items()):
                if len(grp) < min_n:
                    continue
                sc = score_subset(grp, examples_by_id, self.schema, compute_cis=False)
                out_s[key] = {
                    "n_reports": sc["n_reports"],
                    **sc["headline"],
                    "not_reported_accuracy": sc["status_separation"]["not_reported_accuracy"],
                    "absent_accuracy": sc["status_separation"]["absent_accuracy"],
                    "exact_substring_rate": sc["evidence_grounding"]["exact_substring_rate"],
                    "unsupported_extraction_rate": sc["evidence_grounding"]["unsupported_extraction_rate"],
                    "truncation_rate": sc["format_reliability"]["truncation_rate"],
                }
            return out_s

        label_kinds = sorted({ex.label_kind for ex in examples})
        summary = {
            "label_kinds": label_kinds,
            "is_secondary_silver_benchmark": ("machine_silver" in label_kinds),
            "overall": overall,
            "compute": compute_summary,
            "stratified": {
                "by_sft_1024_token_window": _compact_strata(by_sft_window),
                "by_report_char_length": _compact_strata(by_char_bin),
                "by_cancer_category": _compact_strata(by_cancer),
                "by_report_format": _compact_strata(by_format),
                "by_institution_tss_ge3": _compact_strata(by_inst, min_n=3),
            },
            "error_taxonomy": taxonomy,
        }
        return summary, audit_rows
