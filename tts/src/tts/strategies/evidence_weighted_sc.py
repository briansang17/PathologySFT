"""Strategy S4: Evidence-Weighted Self-Consistency (`EvidenceWeightedSCStrategy`).

Extends `SelfConsistencyStrategy` (`S3`) by weighting every candidate's vote on
field `f` by its `CompositeVerifier` (`V1` + `V2` + `ConsistencyChecker`) support:
  * Verified exact-substring claims get maximum weight (`~1.05`).
  * Disciplined `NOT_REPORTED` abstentions get solid baseline weight (`~0.75`).
  * Rejected / ungrounded / cross-section-conflicting claims are down-weighted (`~0.05`),
    preventing repeated hallucinations from outvoting grounded extractions or abstentions.
  * Optionally applies `apply_deterministic_gate` on any remaining rejected fields.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/pilot-tts-20r/a_s4_ewsc4_v1.yaml
"""

from __future__ import annotations

from typing import Any, Callable

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import (
    ComputeRecord,
    ExtractedField,
    ExtractionRecord,
    InferenceResult,
    PathologyExample,
    VerificationStatus,
)
from tts.strategies.schema_retry import apply_deterministic_gate
from tts.strategies.self_consistency import SelfConsistencyStrategy, vote_field_across_candidates
from tts.tasks.pathology import SchemaSpec


def compute_candidate_field_weight(
    record_schema_score: float,
    field_v_status: VerificationStatus,
    exact_substring: bool,
    truncated: bool,
) -> float:
    """Compute non-negative verification weight for one candidate's field prediction."""
    trunc_factor = 0.5 if truncated else 1.0
    if field_v_status == VerificationStatus.VERIFIED:
        v_w = 1.0 + (0.12 if exact_substring else 0.0)
    elif field_v_status == VerificationStatus.ABSTAINED:
        v_w = 0.72
    elif field_v_status == VerificationStatus.UNVERIFIABLE:
        v_w = 0.40
    elif field_v_status == VerificationStatus.REJECTED:
        v_w = 0.03
    else:
        v_w = 0.30
    return round(trunc_factor * (0.20 * record_schema_score + 0.80 * v_w), 4)


class EvidenceWeightedSCStrategy(SelfConsistencyStrategy):
    """Strategy S4: Verification- and grounding-weighted multi-sample consensus."""

    name = "evidence_weighted_sc"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        num_samples: int = 4,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 50,
        repetition_penalty: float = 1.05,
        max_new_tokens: int = 960,
        apply_verifier_gate: bool = True,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure N-sample evidence-weighted voting and post-vote deterministic gate."""
        super().__init__(
            llm,
            schema,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cache=cache,
        )
        self.apply_verifier_gate = bool(apply_verifier_gate)

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Sample N candidates, compute per-field verifier weights, and aggregate."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        prompt = build_prompt(example)
        traces, gens = self.sample_candidates(example, prompt)

        voted_fields: dict[str, ExtractedField] = {}
        vote_meta: dict[str, Any] = {}

        for fname, fspec in self.schema.fields.items():
            cand_fields: list[ExtractedField] = []
            cand_weights: list[float] = []
            for t in traces:
                if t.extraction is None or t.verification is None:
                    continue
                ef = t.extraction.fields[fname]
                fv = t.verification.field_results[fname]
                sch_sc = float(t.verification.dimension_scores.get("schema", 0.5))
                w = compute_candidate_field_weight(
                    sch_sc,
                    fv.verification_status,
                    ef.exact_substring,
                    t.generation.truncated,
                )
                cand_fields.append(ef)
                cand_weights.append(w)

            voted_f, meta_f = vote_field_across_candidates(
                fname,
                cand_fields,
                weights=cand_weights,
                size_tolerance_cm=fspec.tolerance,
            )
            voted_fields[fname] = voted_f
            vote_meta[fname] = meta_f

        final_rec = ExtractionRecord(
            fields=voted_fields,
            schema_valid=True,
            parse_recovered=any(t.extraction.parse_recovered for t in traces if t.extraction),
        )
        final_ver = self.verifier.verify(final_rec, example.report_text)
        self.verifier.annotate_record(final_rec, final_ver)

        gate_actions: dict[str, str] = {}
        if self.apply_verifier_gate:
            final_rec, gate_actions = apply_deterministic_gate(final_rec, final_ver, self.schema)
            final_ver = self.verifier.verify(final_rec, example.report_text)
            self.verifier.annotate_record(final_rec, final_ver)

        compute = ComputeRecord.from_generations(
            gen_list=gens,
            peak_memory_gb=self.llm.peak_memory_gb(),
        )
        return InferenceResult(
            example_id=example.id,
            patient_id=example.patient_id,
            final_prediction=final_rec,
            candidates=traces,
            verifier_decisions={
                "strategy": self.name,
                "num_samples": self.num_samples,
                "vote_summary": vote_meta,
                "gate_actions": gate_actions,
                "final_verifier_score": final_ver.overall_score,
            },
            compute=compute,
            metadata={
                "prompt_version": example.prompt_version,
                "cancer_category": example.cancer_category,
                "institution_tss": example.institution_tss,
                "report_format": example.report_format,
                "input_tokens": gens[0].input_tokens if gens else 0,
                "exceeds_sft_1024_window": (gens[0].input_tokens > 1024) if gens else False,
            },
        )
