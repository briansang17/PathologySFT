"""Strategy S1: Deterministic single-pass greedy baseline (`A0` and `B0`).

Runs a single `temperature=0.0` generation, parses the JSON response into an
`ExtractionRecord`, and annotates verification diagnostics without altering
any predicted status or value (`A0` and `B0` remain pure single-pass baselines).

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/smoke/a0_smoke.yaml
"""

from __future__ import annotations

from typing import Callable

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import (
    CandidateTrace,
    ComputeRecord,
    GenConfig,
    InferenceResult,
    PathologyExample,
)
from tts.strategies.base import InferenceStrategy
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.deterministic_validator import DeterministicValidator
from tts.verifiers.matching import parse_extraction_response


class GreedyStrategy(InferenceStrategy):
    """Single-pass greedy decoding (`temperature=0.0`, `N=1`)."""

    name = "greedy"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        max_new_tokens: int = 768,
        repetition_penalty: float = 1.0,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure deterministic single-pass generation settings."""
        super().__init__(llm, schema, cache=cache)
        self.gen_config = GenConfig(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=float(repetition_penalty),
            max_new_tokens=int(max_new_tokens),
            seed=int(seed),
            sample_index=0,
        )
        self.validator = DeterministicValidator(schema)

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Run one greedy pass on `example` (whose `gold_fields` must be None)."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        prompt = build_prompt(example)
        gen = self.call_llm(prompt, self.gen_config, report_id=example.id, stage="greedy")

        extraction, parse_err = parse_extraction_response(
            gen.text,
            report_text=example.report_text,
            schema=self.schema,
            truncated=gen.truncated,
        )
        verification = self.validator.verify(extraction, example.report_text)
        self.validator.annotate_record(extraction, verification)

        # Assign heuristic uncalibrated confidence for single-pass baseline
        for ef in extraction.fields.values():
            if ef.confidence is None:
                ef.confidence = 1.0 if verification.valid else 0.5
                ef.calibrated = False

        err_type = parse_err or verification.error_type
        trace = CandidateTrace(
            candidate_index=0,
            stage="greedy",
            raw_response=gen.text,
            extraction=extraction,
            verification=verification,
            generation=gen,
            error_type=err_type,
            error_source="model" if err_type else None,
        )
        compute = ComputeRecord.from_generations(
            gen_list=[gen],
            peak_memory_gb=self.llm.peak_memory_gb(),
        )
        return InferenceResult(
            example_id=example.id,
            patient_id=example.patient_id,
            final_prediction=extraction,
            candidates=[trace],
            verifier_decisions={
                "strategy": self.name,
                "overall_verifier_score": verification.overall_score,
                "record_valid": verification.valid,
                "record_flags": verification.record_flags,
            },
            compute=compute,
            metadata={
                "prompt_version": example.prompt_version,
                "cancer_category": example.cancer_category,
                "institution_tss": example.institution_tss,
                "report_format": example.report_format,
                "input_tokens": gen.input_tokens,
                "exceeds_sft_1024_window": gen.input_tokens > 1024,
            },
        )
