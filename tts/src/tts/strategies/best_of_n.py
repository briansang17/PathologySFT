"""Strategy S5: Verifier-Guided Best-of-N Reranking (`BestOfNStrategy`).

Generates `num_samples` (`N`) whole-record candidates, scores each candidate using
`CompositeVerifier` (`V1` + `V2` + `ConsistencyChecker`) and optionally `LLMCritic`
(`V3`), and selects the single highest-scoring `ExtractionRecord` without cross-candidate
field mixing (preserving whole-record joint coherence).

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/pilot-tts-20r/a_s5_bon4_v1.yaml
"""

from __future__ import annotations

import copy
from typing import Callable

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import (
    ComputeRecord,
    Generation,
    InferenceResult,
    PathologyExample,
)
from tts.strategies.schema_retry import apply_deterministic_gate
from tts.strategies.self_consistency import SelfConsistencyStrategy
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.llm_critic import LLMCritic


class BestOfNStrategy(SelfConsistencyStrategy):
    """Strategy S5: Whole-record Best-of-N selection via verifier reranking."""

    name = "best_of_n"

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
        use_llm_critic: bool = False,
        critic_top_k: int = 2,
        apply_verifier_gate: bool = True,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure N-sample candidate pool, optional V3 critic reranker, and verifier gate."""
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
        self.use_llm_critic = bool(use_llm_critic)
        self.critic_top_k = int(critic_top_k)
        self.apply_verifier_gate = bool(apply_verifier_gate)
        self.critic = (
            LLMCritic(llm, schema, seed=seed, cache=cache) if self.use_llm_critic else None
        )

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Generate N candidates, rerank by verifier score, and return best whole record."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        prompt = build_prompt(example)
        traces, gens = self.sample_candidates(example, prompt)
        ver_gens: list[Generation] = []

        scored_indices = sorted(
            range(len(traces)),
            key=lambda i: (
                1 if (traces[i].verification and traces[i].verification.valid) else 0,
                0 if traces[i].generation.truncated else 1,
                traces[i].verification.overall_score if traces[i].verification else 0.0,
            ),
            reverse=True,
        )

        combined_scores: dict[int, float] = {
            i: (traces[i].verification.overall_score if traces[i].verification else 0.0)
            for i in range(len(traces))
        }

        if self.critic is not None and scored_indices:
            for idx in scored_indices[: self.critic_top_k]:
                rec_i = traces[idx].extraction
                if rec_i is None:
                    continue
                c_ver, c_gens = self.critic.verify_with_compute(
                    rec_i, example.report_text, report_id=f"{example.id}::cand{idx}"
                )
                ver_gens.extend(c_gens)
                combined_scores[idx] = round(0.65 * combined_scores[idx] + 0.35 * c_ver.overall_score, 4)

        best_idx = max(
            scored_indices,
            key=lambda i: (
                combined_scores[i],
                0 if traces[i].generation.truncated else 1,
            ),
        )
        best_trace = traces[best_idx]
        assert best_trace.extraction is not None and best_trace.verification is not None
        best_rec = copy.deepcopy(best_trace.extraction)
        best_ver = best_trace.verification

        gate_actions: dict[str, str] = {}
        if self.apply_verifier_gate:
            best_rec, gate_actions = apply_deterministic_gate(best_rec, best_ver, self.schema)
            best_ver = self.verifier.verify(best_rec, example.report_text)
            self.verifier.annotate_record(best_rec, best_ver)

        for ef in best_rec.fields.values():
            ef.confidence = round(combined_scores[best_idx], 4)
            ef.calibrated = False

        compute = ComputeRecord.from_generations(
            gen_list=gens,
            ver_list=ver_gens,
            peak_memory_gb=self.llm.peak_memory_gb(),
        )
        return InferenceResult(
            example_id=example.id,
            patient_id=example.patient_id,
            final_prediction=best_rec,
            candidates=traces,
            verifier_decisions={
                "strategy": self.name,
                "num_samples": self.num_samples,
                "selected_candidate_index": best_idx,
                "candidate_scores": combined_scores,
                "used_llm_critic": self.use_llm_critic,
                "gate_actions": gate_actions,
                "final_verifier_score": best_ver.overall_score,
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
