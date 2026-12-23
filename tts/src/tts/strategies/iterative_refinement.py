"""Strategy S6: Iterative Self-Critique and Targeted Revision (`IterativeRefinementStrategy`).

Drafts an initial deterministic extraction, runs `CompositeVerifier` (`V1` + `V2`)
and `LLMCritic` (`V3`, same model), and executes up to `max_rounds` targeted revision
rounds when any structural or clinical verification issue is flagged. Stops early as
soon as verification succeeds and logs all critic (`ver_list`) and revision (`ref_list`)
tokens in `ComputeRecord`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/pilot-tts-20r/a_s6_refine1_v1.yaml
"""

from __future__ import annotations

from typing import Callable

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import (
    CandidateTrace,
    ComputeRecord,
    ExtractionRecord,
    GenConfig,
    Generation,
    InferenceResult,
    PathologyExample,
    VerificationResult,
    VerificationStatus,
)
from tts.strategies.base import InferenceStrategy
from tts.strategies.schema_retry import (
    apply_deterministic_gate,
    format_validation_feedback,
    merge_repaired_fields,
    serialize_record_compact,
)
from tts.tasks.pathology import SchemaSpec, load_prompt_template
from tts.verifiers.consistency_checker import CompositeVerifier
from tts.verifiers.llm_critic import LLMCritic
from tts.verifiers.matching import parse_extraction_response


def _merge_critic_into_verification(
    det_ver: VerificationResult,
    critic_ver: VerificationResult,
    schema: SchemaSpec,
) -> VerificationResult:
    """Combine deterministic V1/V2 verification with V3 LLM self-critic verdicts."""
    for fname in schema.field_names:
        df = det_ver.field_results[fname]
        cf = critic_ver.field_results[fname]
        if cf.verification_status == VerificationStatus.REJECTED and df.verification_status != VerificationStatus.ABSTAINED:
            df.verification_status = VerificationStatus.REJECTED
            df.reasons = sorted(set(df.reasons + cf.reasons))
            if df.suggested_status is None and cf.suggested_status is not None:
                df.suggested_status = cf.suggested_status
            det_ver.valid = False
    det_ver.overall_score = round(0.70 * det_ver.overall_score + 0.30 * critic_ver.overall_score, 4)
    det_ver.record_flags = list(dict.fromkeys(det_ver.record_flags + critic_ver.record_flags))
    return det_ver


class IterativeRefinementStrategy(InferenceStrategy):
    """Strategy S6: Draft -> Self-Critique (V1+V2+V3) -> Targeted Revision."""

    name = "iterative_refinement"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        max_rounds: int = 1,
        use_llm_critic: bool = True,
        apply_verifier_gate: bool = True,
        max_new_tokens: int = 1280,
        repetition_penalty: float = 1.0,
        refine_repetition_penalty: float = 1.08,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure refinement rounds, self-critic toggle, and anti-loop repetition penalty."""
        super().__init__(llm, schema, cache=cache)
        self.max_rounds = int(max_rounds)
        self.use_llm_critic = bool(use_llm_critic)
        self.apply_verifier_gate = bool(apply_verifier_gate)
        self.max_new_tokens = int(max_new_tokens)
        self.seed = int(seed)
        self.draft_cfg = GenConfig(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=float(repetition_penalty),
            max_new_tokens=int(max_new_tokens),
            seed=int(seed),
            sample_index=0,
        )
        self.refine_penalty = float(refine_repetition_penalty)
        self.verifier = CompositeVerifier(schema)
        self.critic = LLMCritic(llm, schema, seed=seed, cache=cache) if self.use_llm_critic else None

    def _evaluate_candidate(
        self,
        rec: ExtractionRecord,
        report_text: str,
        report_id: str,
        ver_gens: list[Generation],
    ) -> VerificationResult:
        """Run CompositeVerifier + optional LLMCritic and record critic compute."""
        det_v = self.verifier.verify(rec, report_text)
        if self.critic is not None:
            c_v, c_g = self.critic.verify_with_compute(rec, report_text, report_id=report_id)
            ver_gens.extend(c_g)
            det_v = _merge_critic_into_verification(det_v, c_v, self.schema)
        self.verifier.annotate_record(rec, det_v)
        return det_v

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Execute Draft -> Critique -> Revise loop with early stopping on clean verification."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        prompt = build_prompt(example)
        gen0 = self.call_llm(prompt, self.draft_cfg, report_id=example.id, stage="greedy")
        gen_list: list[Generation] = [gen0]
        ver_list: list[Generation] = []
        ref_list: list[Generation] = []

        rec0, err0 = parse_extraction_response(
            gen0.text, report_text=example.report_text, schema=self.schema, truncated=gen0.truncated
        )
        ver0 = self._evaluate_candidate(rec0, example.report_text, f"{example.id}::r0", ver_list)
        traces = [
            CandidateTrace(
                candidate_index=0,
                stage="draft",
                raw_response=gen0.text,
                extraction=rec0,
                verification=ver0,
                generation=gen0,
                error_type=err0 or ver0.error_type,
                error_source="model" if (err0 or ver0.error_type) else None,
            )
        ]

        cur_rec, cur_ver = rec0, ver0
        repair_ver_name = "v1_sft_native_repair" if "sft_native" in example.prompt_version else "v1_repair"
        repair_tmpl, _ = load_prompt_template(repair_ver_name)

        for r_idx in range(1, self.max_rounds + 1):
            if cur_ver.valid and not traces[-1].generation.truncated:
                break
            feedback = format_validation_feedback(cur_rec, cur_ver)
            prev_json = serialize_record_compact(cur_rec, self.schema)
            r_prompt = repair_tmpl.format(
                validation_feedback=feedback,
                previous_json=prev_json,
                report_text=example.report_text,
            )
            r_cfg = GenConfig(
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                repetition_penalty=self.refine_penalty,
                max_new_tokens=self.max_new_tokens,
                seed=self.seed,
                sample_index=100 + r_idx,
            )
            r_gen = self.call_llm(r_prompt, r_cfg, report_id=example.id, stage="refinement")
            ref_list.append(r_gen)
            r_rec, r_err = parse_extraction_response(
                r_gen.text, report_text=example.report_text, schema=self.schema, truncated=r_gen.truncated
            )
            r_ver = self._evaluate_candidate(
                r_rec, example.report_text, f"{example.id}::r{r_idx}", ver_list
            )
            traces.append(
                CandidateTrace(
                    candidate_index=r_idx,
                    stage=f"refinement_{r_idx}",
                    raw_response=r_gen.text,
                    extraction=r_rec,
                    verification=r_ver,
                    generation=r_gen,
                    error_type=r_err or r_ver.error_type,
                    error_source="model" if (r_err or r_ver.error_type) else None,
                )
            )
            merged = merge_repaired_fields(cur_rec, cur_ver, r_rec, r_ver, self.schema)
            merged_ver = self.verifier.verify(merged, example.report_text)
            self.verifier.annotate_record(merged, merged_ver)
            cur_rec, cur_ver = merged, merged_ver

        gate_actions: dict[str, str] = {}
        if self.apply_verifier_gate:
            cur_rec, gate_actions = apply_deterministic_gate(cur_rec, cur_ver, self.schema)
            cur_ver = self.verifier.verify(cur_rec, example.report_text)
            self.verifier.annotate_record(cur_rec, cur_ver)

        compute = ComputeRecord.from_generations(
            gen_list=gen_list,
            ver_list=ver_list,
            ref_list=ref_list,
            peak_memory_gb=self.llm.peak_memory_gb(),
        )
        return InferenceResult(
            example_id=example.id,
            patient_id=example.patient_id,
            final_prediction=cur_rec,
            candidates=traces,
            verifier_decisions={
                "strategy": self.name,
                "refinement_rounds_used": len(ref_list),
                "critic_calls_used": len(ver_list),
                "gate_actions": gate_actions,
                "final_verifier_score": cur_ver.overall_score,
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
