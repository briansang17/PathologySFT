"""Self-Critic LLM Verifier (`V3`): audits extracted claims using the same model family.

CRITICAL FAIRNESS & ACCOUNTING RULES (Sections 5 & 8):
  1. Uses the SAME model (`llm`) being evaluated — never a stronger external LLM judge.
  2. Never accesses gold labels.
  3. Every critic generation is routed through `GenerationCache` (`stage='critic'`) and
     returned alongside `VerificationResult` so `ComputeRecord` logs `verifier_calls`,
     `input_tokens`, `output_tokens`, and `latency_sec`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.verifiers.llm_critic import LLMCritic; print(LLMCritic)"
"""

from __future__ import annotations

import json
from typing import Any

from tts.cache import GenerationCache
from tts.models.base import LLM
from tts.schemas import (
    ExtractionRecord,
    ExtractionStatus,
    FieldVerification,
    GenConfig,
    Generation,
    VerificationResult,
    VerificationStatus,
)
from tts.tasks.pathology import SchemaSpec, load_prompt_template
from tts.verifiers.base import Verifier
from tts.verifiers.matching import _extract_balanced_json_candidates


class LLMCritic(Verifier):
    """Prompted structured pathology extraction self-critic (`V3`)."""

    name = "llm_critic"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        critic_prompt_version: str = "v1_critic",
        max_new_tokens: int = 640,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Bind LLM backend, schema, critic prompt template, and cache."""
        self.llm = llm
        self.schema = schema
        self.template, _ = load_prompt_template(critic_prompt_version)
        self.gen_config = GenConfig(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=float(repetition_penalty),
            max_new_tokens=int(max_new_tokens),
            seed=int(seed),
            sample_index=0,
        )
        self.cache = cache
        self.last_generations: list[Generation] = []

    def _call_critic(self, prompt: str, report_id: str) -> Generation:
        """Invoke critic LLM call with optional content-addressed caching."""
        if self.cache is not None and self.cache.enabled:
            key = self.cache.make_key(
                report_id=report_id,
                prompt=prompt,
                gen_config=self.gen_config,
                stage="critic",
            )
            hit = self.cache.get(key)
            if hit is not None:
                return hit
            gen = self.llm.generate(prompt, self.gen_config)
            self.cache.put(key, gen, metadata={"report_id": report_id, "stage": "critic"})
            return gen
        return self.llm.generate(prompt, self.gen_config)

    def verify_with_compute(
        self,
        extraction: ExtractionRecord,
        report_text: str,
        *,
        report_id: str = "unknown",
    ) -> tuple[VerificationResult, list[Generation]]:
        """Audit all non-NOT_REPORTED claims in `extraction` and return `(VerificationResult, critic_gens)`."""
        active_payload: dict[str, Any] = {}
        for fname in self.schema.field_names:
            ef = extraction.fields.get(fname)
            if ef is not None and ef.status != ExtractionStatus.NOT_REPORTED:
                active_payload[fname] = {
                    "status": ef.status.value.lower(),
                    "value": ef.normalized_value if ef.normalized_value is not None else ef.raw_value,
                    "unit": ef.unit,
                    "evidence": ef.evidence_text,
                }

        if not active_payload:
            empty_fields = {
                fname: FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.ABSTAINED,
                    dimension_scores={"critic_support": 1.0},
                )
                for fname in self.schema.field_names
            }
            res = VerificationResult(
                valid=True,
                overall_score=0.75,
                dimension_scores={"critic_support": 1.0, "critic_parsed": 1.0},
                field_results=empty_fields,
            )
            self.last_generations = []
            return res, []

        prompt = self.template.format(
            candidate_json=json.dumps(active_payload, ensure_ascii=False, indent=2),
            report_text=report_text,
        )
        gen = self._call_critic(prompt, report_id=report_id)
        self.last_generations = [gen]

        parsed_verdicts: dict[str, Any] = {}
        critic_parsed = False
        for cand_str in _extract_balanced_json_candidates(gen.text):
            try:
                obj = json.loads(cand_str)
                if isinstance(obj, dict):
                    parsed_verdicts = obj
                    critic_parsed = True
                    break
            except Exception:
                continue

        field_results: dict[str, FieldVerification] = {}
        scores: list[float] = []
        rejected_n = 0
        flags: list[str] = []
        if not critic_parsed:
            flags.append("critic_json_unparseable")

        for fname in self.schema.field_names:
            ef = extraction.fields.get(fname)
            if ef is None or ef.status == ExtractionStatus.NOT_REPORTED:
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.ABSTAINED,
                    dimension_scores={"critic_support": 1.0},
                )
                continue

            v_entry = parsed_verdicts.get(fname)
            if not isinstance(v_entry, dict):
                field_results[fname] = FieldVerification(
                    field_name=fname,
                    verification_status=VerificationStatus.UNVERIFIABLE,
                    reasons=["critic_omitted_field"],
                    dimension_scores={"critic_support": 0.5},
                )
                scores.append(0.5)
                continue

            verdict = str(v_entry.get("verdict") or "").strip().lower()
            reason = str(v_entry.get("reason") or verdict or "critic_flag").strip()
            sug_raw = str(v_entry.get("suggested_status") or "").strip().lower()
            sug_map = {
                "present": ExtractionStatus.PRESENT,
                "absent": ExtractionStatus.ABSENT,
                "unknown": ExtractionStatus.NOT_REPORTED,
                "not_reported": ExtractionStatus.NOT_REPORTED,
                "indeterminate": ExtractionStatus.INDETERMINATE,
                "conflicting": ExtractionStatus.CONFLICTING,
            }
            suggested = sug_map.get(sug_raw)

            if verdict == "supported":
                vst = VerificationStatus.VERIFIED
                sc = 1.0
                reasons_l: list[str] = []
            elif verdict in {"unsupported", "contradicted"}:
                vst = VerificationStatus.REJECTED
                sc = 0.0
                rejected_n += 1
                reasons_l = [f"critic_{verdict}:{reason[:80]}"]
                flags.append(f"{fname}:critic_{verdict}")
            else:
                vst = VerificationStatus.UNVERIFIABLE
                sc = 0.5
                reasons_l = ["critic_unclear_verdict"]

            scores.append(sc)
            field_results[fname] = FieldVerification(
                field_name=fname,
                verification_status=vst,
                reasons=reasons_l,
                dimension_scores={"critic_support": sc},
                suggested_status=suggested,
            )

        mean_sc = sum(scores) / len(scores) if scores else 1.0
        result = VerificationResult(
            valid=(rejected_n == 0 and critic_parsed),
            overall_score=round(mean_sc, 4),
            dimension_scores={
                "critic_support": round(mean_sc, 4),
                "critic_parsed": 1.0 if critic_parsed else 0.0,
                "critic_rejected_claims": float(rejected_n),
            },
            field_results=field_results,
            record_flags=flags,
            error_type="critic_rejected" if rejected_n > 0 else None,
            error_source="model" if rejected_n > 0 else None,
        )
        return result, [gen]

    def verify(self, extraction: ExtractionRecord, report_text: str) -> VerificationResult:
        """Standard Verifier interface wrapper (stores Generation in `self.last_generations`)."""
        res, _ = self.verify_with_compute(extraction, report_text)
        return res
