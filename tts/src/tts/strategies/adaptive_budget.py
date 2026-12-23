"""Strategy S8: Adaptive Compute / Confidence-Triggered Escalation (`AdaptiveBudgetStrategy`).

Allocates test-time compute per report based on objective uncertainty & verification signals:
  * Tier 1 (`1` call): Run fast deterministic pass (`temperature=0.0`).
  * Early Stop: If `CompositeVerifier` passes (`valid=True`), `not truncated`, and
    `overall_score >= min_accept_score` (and report length `<= long_report_token_threshold`),
    accept immediately at 1x compute!
  * Tier 2 Escalation: Otherwise escalate to `escalation_samples` (`K`) stochastic candidates
    and aggregate via `EvidenceWeightedSCStrategy` (`S4`) + deterministic verifier gate,
    computing entropy/agreement-based field confidences.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/pilot-tts-20r/a_s8_adaptive_v1.yaml
"""

from __future__ import annotations

from typing import Any, Callable

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import (
    CandidateTrace,
    ComputeRecord,
    ExtractedField,
    ExtractionRecord,
    GenConfig,
    Generation,
    InferenceResult,
    PathologyExample,
)
from tts.strategies.base import InferenceStrategy
from tts.strategies.evidence_weighted_sc import compute_candidate_field_weight
from tts.strategies.schema_retry import apply_deterministic_gate
from tts.strategies.self_consistency import vote_field_across_candidates
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.consistency_checker import CompositeVerifier
from tts.verifiers.matching import parse_extraction_response


class AdaptiveBudgetStrategy(InferenceStrategy):
    """Strategy S8: Confidence- and verifier-triggered adaptive compute controller."""

    name = "adaptive_budget"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        min_accept_score: float = 0.85,
        long_report_token_threshold: int = 2400,
        escalation_samples: int = 4,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 50,
        repetition_penalty: float = 1.05,
        greedy_max_new_tokens: int = 1280,
        sample_max_new_tokens: int = 960,
        apply_verifier_gate: bool = True,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure stopping threshold, long-context trigger, and escalation pool size."""
        super().__init__(llm, schema, cache=cache)
        self.min_accept_score = float(min_accept_score)
        self.long_report_token_threshold = int(long_report_token_threshold)
        self.escalation_samples = int(escalation_samples)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.greedy_max_new_tokens = int(greedy_max_new_tokens)
        self.sample_max_new_tokens = int(sample_max_new_tokens)
        self.apply_verifier_gate = bool(apply_verifier_gate)
        self.seed = int(seed)
        self.verifier = CompositeVerifier(schema)

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Execute Tier-1 greedy check and escalate to Tier-2 EWSC only when warranted."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        prompt = build_prompt(example)
        g0_cfg = GenConfig(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            max_new_tokens=self.greedy_max_new_tokens,
            seed=self.seed,
            sample_index=0,
        )
        gen0 = self.call_llm(prompt, g0_cfg, report_id=example.id, stage="greedy")
        rec0, err0 = parse_extraction_response(
            gen0.text, report_text=example.report_text, schema=self.schema, truncated=gen0.truncated
        )
        ver0 = self.verifier.verify(rec0, example.report_text)
        self.verifier.annotate_record(rec0, ver0)

        traces: list[CandidateTrace] = [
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
        gens: list[Generation] = [gen0]

        escalation_reasons: list[str] = []
        if gen0.truncated:
            escalation_reasons.append("greedy_truncated")
        if not ver0.valid:
            escalation_reasons.append("verifier_flagged_issues")
        if ver0.overall_score < self.min_accept_score:
            escalation_reasons.append(f"score_below_{self.min_accept_score}")
        if gen0.input_tokens > self.long_report_token_threshold:
            escalation_reasons.append("exceeds_long_report_token_threshold")

        if not escalation_reasons:
            for ef in rec0.fields.values():
                ef.confidence = round(ver0.overall_score, 4)
                ef.calibrated = False
            compute = ComputeRecord.from_generations(
                gen_list=gens, peak_memory_gb=self.llm.peak_memory_gb()
            )
            return InferenceResult(
                example_id=example.id,
                patient_id=example.patient_id,
                final_prediction=rec0,
                candidates=traces,
                verifier_decisions={
                    "strategy": self.name,
                    "escalated": False,
                    "escalation_reasons": [],
                    "final_verifier_score": ver0.overall_score,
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

        # Escalate: draw K stochastic samples (`stage='sample'` shares cache with S3/S4/S5!)
        for idx in range(self.escalation_samples):
            scfg = GenConfig(
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
                max_new_tokens=self.sample_max_new_tokens,
                seed=self.seed,
                sample_index=idx,
            )
            s_gen = self.call_llm(prompt, scfg, report_id=example.id, stage="sample")
            gens.append(s_gen)
            s_rec, s_err = parse_extraction_response(
                s_gen.text,
                report_text=example.report_text,
                schema=self.schema,
                truncated=s_gen.truncated,
            )
            s_ver = self.verifier.verify(s_rec, example.report_text)
            self.verifier.annotate_record(s_rec, s_ver)
            traces.append(
                CandidateTrace(
                    candidate_index=idx + 1,
                    stage="sample",
                    raw_response=s_gen.text,
                    extraction=s_rec,
                    verification=s_ver,
                    generation=s_gen,
                    error_type=s_err or s_ver.error_type,
                    error_source="model" if (s_err or s_ver.error_type) else None,
                )
            )

        # Pool greedy candidate + K stochastic candidates using verifier-weighted consensus
        voted_fields: dict[str, ExtractedField] = {}
        vote_meta: dict[str, Any] = {}
        for fname, fspec in self.schema.fields.items():
            c_fields: list[ExtractedField] = []
            c_weights: list[float] = []
            for t in traces:
                if t.extraction is None or t.verification is None:
                    continue
                ef = t.extraction.fields[fname]
                fv = t.verification.field_results[fname]
                sch_sc = float(t.verification.dimension_scores.get("schema", 0.5))
                c_fields.append(ef)
                c_weights.append(
                    compute_candidate_field_weight(
                        sch_sc, fv.verification_status, ef.exact_substring, t.generation.truncated
                    )
                )
            vf, mf = vote_field_across_candidates(
                fname, c_fields, weights=c_weights, size_tolerance_cm=fspec.tolerance
            )
            voted_fields[fname] = vf
            vote_meta[fname] = mf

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
            gen_list=gens, peak_memory_gb=self.llm.peak_memory_gb()
        )
        return InferenceResult(
            example_id=example.id,
            patient_id=example.patient_id,
            final_prediction=final_rec,
            candidates=traces,
            verifier_decisions={
                "strategy": self.name,
                "escalated": True,
                "escalation_reasons": escalation_reasons,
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
                "input_tokens": gen0.input_tokens,
                "exceeds_sft_1024_window": gen0.input_tokens > 1024,
            },
        )
