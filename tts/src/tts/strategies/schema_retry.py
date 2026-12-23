"""Strategy S2: Schema-Constrained Decoding Fallback, Targeted Retry, and Verifier Gate.

Workflow:
  1. Generate initial deterministic pass (`temperature=0.0`, reuses `greedy` cache).
  2. Audit with `CompositeVerifier` (`V1` + `V2` + `ConsistencyChecker`).
  3. If truncated, duplicate keys, missing keys, or rejected claims occur, run up to
     `max_retries` targeted repair passes with elevated `repetition_penalty` to break
     key-repetition loops and explicit validation feedback.
  4. Apply deterministic verifier gate on any remaining `REJECTED` fields (converting
     unsupported hallucinations to `NOT_REPORTED`, or applying `suggested_status` such as
     `CONFLICTING` / `ABSENT` when deterministically established from report context).

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/pilot-tts-20r/a_s2_schema_retry_v1.yaml
"""

from __future__ import annotations

import copy
import json
from typing import Any, Callable

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import (
    CandidateTrace,
    ComputeRecord,
    ExtractedField,
    ExtractionRecord,
    ExtractionStatus,
    GenConfig,
    Generation,
    InferenceResult,
    PathologyExample,
    VerificationResult,
    VerificationStatus,
)
from tts.strategies.base import InferenceStrategy
from tts.tasks.pathology import SchemaSpec, load_prompt_template
from tts.verifiers.consistency_checker import CompositeVerifier
from tts.verifiers.matching import parse_extraction_response


def serialize_record_compact(record: ExtractionRecord, schema: SchemaSpec) -> str:
    """Serialize an ExtractionRecord into compact 13-key JSON for repair/refinement prompts."""
    out: dict[str, Any] = {}
    for fname in schema.field_names:
        ef = record.fields.get(fname)
        if ef is None or ef.status == ExtractionStatus.NOT_REPORTED:
            out[fname] = {"status": "unknown", "value": None, "evidence": None}
        else:
            entry: dict[str, Any] = {
                "status": ef.status.value.lower(),
                "value": ef.normalized_value if ef.normalized_value is not None else ef.raw_value,
                "evidence": ef.evidence_text,
            }
            if ef.unit:
                entry["unit"] = ef.unit
            out[fname] = entry
    return json.dumps(out, ensure_ascii=False)


def format_validation_feedback(record: ExtractionRecord, verification: VerificationResult) -> str:
    """Summarize structural and per-field verification failures as concise bullet text."""
    bullets: list[str] = []
    if record.duplicate_keys:
        bullets.append(f"- Duplicate JSON keys detected: {', '.join(record.duplicate_keys)} (emit each key once).")
    if record.missing_keys:
        bullets.append(f"- Missing required JSON keys: {', '.join(record.missing_keys)}.")
    for fname, fv in verification.field_results.items():
        if fv.verification_status == VerificationStatus.REJECTED:
            sug = f" -> suggested status: {fv.suggested_status.value}" if fv.suggested_status else ""
            bullets.append(f"- `{fname}` rejected ({', '.join(fv.reasons)}){sug}")
    return "\n".join(bullets) if bullets else "- Minor schema normalization required."


def apply_deterministic_gate(
    record: ExtractionRecord,
    verification: VerificationResult,
    schema: SchemaSpec,
) -> tuple[ExtractionRecord, dict[str, str]]:
    """Gate remaining `REJECTED` fields using deterministic verifier findings (no gold used)."""
    gated = copy.deepcopy(record)
    actions: dict[str, str] = {}
    for fname in schema.field_names:
        fv = verification.field_results.get(fname)
        ef = gated.fields.get(fname)
        if fv is None or ef is None:
            continue
        if fv.verification_status != VerificationStatus.REJECTED:
            ef.confidence = 0.9 if fv.verification_status == VerificationStatus.VERIFIED else 0.7
            continue

        if fv.suggested_status == ExtractionStatus.CONFLICTING:
            ef.status = ExtractionStatus.CONFLICTING
            ef.normalized_value = None
            ef.raw_value = None
            ef.confidence = 0.6
            actions[fname] = "set_CONFLICTING_on_cross_section_conflict"
        elif fv.suggested_status == ExtractionStatus.ABSENT and schema.fields[fname].allow_absent:
            ef.status = ExtractionStatus.ABSENT
            ef.normalized_value = 0 if fname == "lymph_nodes_positive" else None
            ef.raw_value = ef.normalized_value
            ef.confidence = 0.75
            actions[fname] = "set_ABSENT_from_trailing_negation_context"
        else:
            # Default safe abstention on ungrounded/contradicted/unpaired-organ claims
            ef.status = ExtractionStatus.NOT_REPORTED
            ef.raw_status = "gated_abstain"
            ef.raw_value = None
            ef.normalized_value = None
            ef.unit = None
            ef.evidence_text = None
            ef.evidence_offsets = None
            ef.exact_substring = False
            ef.normalized_substring = False
            ef.verification_status = VerificationStatus.ABSTAINED
            ef.confidence = 0.75
            actions[fname] = f"abstained_to_NOT_REPORTED({','.join(fv.reasons)})"
    return gated, actions


def merge_repaired_fields(
    initial_rec: ExtractionRecord,
    initial_ver: VerificationResult,
    repaired_rec: ExtractionRecord,
    repaired_ver: VerificationResult,
    schema: SchemaSpec,
) -> ExtractionRecord:
    """Keep verified fields from initial pass if repair broke them, else prefer verified repair."""
    rank = {
        VerificationStatus.VERIFIED: 4,
        VerificationStatus.ABSTAINED: 3,
        VerificationStatus.UNVERIFIABLE: 2,
        VerificationStatus.UNCHECKED: 1,
        VerificationStatus.REJECTED: 0,
    }
    merged_fields: dict[str, ExtractedField] = {}
    for fname in schema.field_names:
        f0 = initial_rec.fields[fname]
        f1 = repaired_rec.fields[fname]
        v0 = initial_ver.field_results[fname].verification_status
        v1 = repaired_ver.field_results[fname].verification_status
        # If initial field was VERIFIED and repair degraded it, preserve initial
        if v0 == VerificationStatus.VERIFIED and rank[v1] < rank[v0]:
            merged_fields[fname] = copy.deepcopy(f0)
        else:
            merged_fields[fname] = copy.deepcopy(f1)
    return ExtractionRecord(
        fields=merged_fields,
        schema_valid=repaired_rec.schema_valid or initial_rec.schema_valid,
        parse_recovered=repaired_rec.parse_recovered or initial_rec.parse_recovered,
    )


class SchemaRetryAndGateStrategy(InferenceStrategy):
    """Strategy S2: Deterministic validation, targeted repair retry, and abstention gate."""

    name = "schema_retry"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        max_retries: int = 1,
        max_new_tokens: int = 1280,
        repetition_penalty: float = 1.0,
        retry_repetition_penalty: float = 1.08,
        apply_verifier_gate: bool = True,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure S2 retry count, anti-loop repetition penalty, and verifier gate."""
        super().__init__(llm, schema, cache=cache)
        self.max_retries = int(max_retries)
        self.apply_verifier_gate = bool(apply_verifier_gate)
        self.initial_gen_cfg = GenConfig(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=float(repetition_penalty),
            max_new_tokens=int(max_new_tokens),
            seed=int(seed),
            sample_index=0,
        )
        self.retry_base_penalty = float(retry_repetition_penalty)
        self.max_new_tokens = int(max_new_tokens)
        self.seed = int(seed)
        self.verifier = CompositeVerifier(schema)

    def _repair_template_for(self, prompt_version: str) -> str:
        """Select prompt-matched repair template (`v1_sft_native_repair` vs `v1_repair`)."""
        ver = "v1_sft_native_repair" if "sft_native" in prompt_version else "v1_repair"
        tmpl, _ = load_prompt_template(ver)
        return tmpl

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Run initial greedy decode, conditional targeted repair, and verifier gate."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        prompt = build_prompt(example)
        gen0 = self.call_llm(prompt, self.initial_gen_cfg, report_id=example.id, stage="greedy")
        rec0, err0 = parse_extraction_response(
            gen0.text, report_text=example.report_text, schema=self.schema, truncated=gen0.truncated
        )
        ver0 = self.verifier.verify(rec0, example.report_text)
        self.verifier.annotate_record(rec0, ver0)

        candidates = [
            CandidateTrace(
                candidate_index=0,
                stage="greedy",
                raw_response=gen0.text,
                extraction=rec0,
                verification=ver0,
                generation=gen0,
                error_type=err0 or ver0.error_type,
                error_source="model" if (err0 or ver0.error_type) else None,
            )
        ]

        gen_list: list[Generation] = [gen0]
        ref_list: list[Generation] = []

        best_rec = rec0
        best_ver = ver0
        needs_retry = (gen0.truncated) or (not ver0.valid) or bool(rec0.missing_keys) or bool(rec0.duplicate_keys)

        if needs_retry and self.max_retries > 0:
            repair_tmpl = self._repair_template_for(example.prompt_version)
            for r_idx in range(1, self.max_retries + 1):
                feedback = format_validation_feedback(best_rec, best_ver)
                prev_json = serialize_record_compact(best_rec, self.schema)
                r_prompt = repair_tmpl.format(
                    validation_feedback=feedback,
                    previous_json=prev_json,
                    report_text=example.report_text,
                )
                r_cfg = GenConfig(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=self.retry_base_penalty,
                    max_new_tokens=self.max_new_tokens,
                    seed=self.seed,
                    sample_index=r_idx,
                )
                r_gen = self.call_llm(r_prompt, r_cfg, report_id=example.id, stage="refinement")
                ref_list.append(r_gen)
                r_rec, r_err = parse_extraction_response(
                    r_gen.text,
                    report_text=example.report_text,
                    schema=self.schema,
                    truncated=r_gen.truncated,
                )
                r_ver = self.verifier.verify(r_rec, example.report_text)
                self.verifier.annotate_record(r_rec, r_ver)
                candidates.append(
                    CandidateTrace(
                        candidate_index=r_idx,
                        stage="refinement",
                        raw_response=r_gen.text,
                        extraction=r_rec,
                        verification=r_ver,
                        generation=r_gen,
                        error_type=r_err or r_ver.error_type,
                        error_source="model" if (r_err or r_ver.error_type) else None,
                    )
                )
                merged = merge_repaired_fields(best_rec, best_ver, r_rec, r_ver, self.schema)
                merged_ver = self.verifier.verify(merged, example.report_text)
                self.verifier.annotate_record(merged, merged_ver)
                best_rec, best_ver = merged, merged_ver
                if best_ver.valid:
                    break

        gate_actions: dict[str, str] = {}
        if self.apply_verifier_gate:
            best_rec, gate_actions = apply_deterministic_gate(best_rec, best_ver, self.schema)
            best_ver = self.verifier.verify(best_rec, example.report_text)
            self.verifier.annotate_record(best_rec, best_ver)

        compute = ComputeRecord.from_generations(
            gen_list=gen_list,
            ref_list=ref_list,
            peak_memory_gb=self.llm.peak_memory_gb(),
        )
        return InferenceResult(
            example_id=example.id,
            patient_id=example.patient_id,
            final_prediction=best_rec,
            candidates=candidates,
            verifier_decisions={
                "strategy": self.name,
                "retried": len(ref_list) > 0,
                "retry_calls": len(ref_list),
                "gate_actions": gate_actions,
                "final_verifier_score": best_ver.overall_score,
                "final_valid": best_ver.valid,
            },
            compute=compute,
            metadata={
                "prompt_version": example.prompt_version,
                "cancer_category": example.cancer_category,
                "institution_tss": example.institution_tss,
                "report_format": example.report_format,
                "input_tokens": gen0.input_tokens,
                "exceeds_sft_1024_window": gen0.input_tokens > 1024,
            },
        )
