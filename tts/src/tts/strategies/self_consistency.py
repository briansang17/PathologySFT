"""Strategy S3: Multi-Sample Self-Consistency (Field-Level Majority Vote).

Samples `num_samples` (`N`) stochastic extractions (`temperature > 0`) and aggregates
per field using `fields_compatible` equivalence clusters:
  * Categorical / polarity fields: plurality status + canonical value.
  * Numeric fields (`tumor_size`, `lymph_nodes_*`): median across members of the
    winning `PRESENT` cluster.
  * Confidence: empirical agreement fraction `winning_votes / N`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/pilot-tts-20r/a_s3_sc4_v1.yaml
"""

from __future__ import annotations

import copy
import statistics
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
)
from tts.strategies.base import InferenceStrategy
from tts.tasks.pathology import SchemaSpec
from tts.verifiers.consistency_checker import CompositeVerifier
from tts.verifiers.matching import fields_compatible, parse_extraction_response


def vote_field_across_candidates(
    field_name: str,
    candidates: list[ExtractedField],
    *,
    weights: list[float] | None = None,
    size_tolerance_cm: float = 0.15,
) -> tuple[ExtractedField, dict[str, Any]]:
    """Cluster compatible candidate fields and select highest-weight cluster + numeric median."""
    if not candidates:
        return ExtractedField(field_name=field_name, status=ExtractionStatus.NOT_REPORTED), {"n_clusters": 0}

    n = len(candidates)
    w_list = weights if weights is not None else [1.0] * n
    total_w = sum(w_list) if sum(w_list) > 0 else float(n)

    clusters: list[dict[str, Any]] = []
    for idx, ef in enumerate(candidates):
        placed = False
        for cl in clusters:
            rep: ExtractedField = cl["representative"]
            if fields_compatible(field_name, ef, rep, size_tolerance_cm=size_tolerance_cm):
                cl["members"].append((idx, ef, w_list[idx]))
                cl["weight"] += w_list[idx]
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "representative": ef,
                    "members": [(idx, ef, w_list[idx])],
                    "weight": w_list[idx],
                }
            )

    clusters.sort(
        key=lambda c: (
            c["weight"],
            len(c["members"]),
            1 if c["representative"].exact_substring else 0,
        ),
        reverse=True,
    )
    winner = clusters[0]
    members = winner["members"]
    agreement = round(winner["weight"] / total_w, 4)

    # Check exact tie between opposing PRESENT vs ABSENT non-NOT_REPORTED clusters
    if len(clusters) >= 2 and abs(clusters[0]["weight"] - clusters[1]["weight"]) < 1e-6:
        st0 = clusters[0]["representative"].status
        st1 = clusters[1]["representative"].status
        if {st0, st1} == {ExtractionStatus.PRESENT, ExtractionStatus.ABSENT}:
            conf_f = copy.deepcopy(clusters[0]["representative"])
            conf_f.status = ExtractionStatus.CONFLICTING
            conf_f.normalized_value = None
            conf_f.raw_value = None
            conf_f.confidence = 0.5
            return conf_f, {"n_clusters": len(clusters), "tie_conflict": True, "agreement": agreement}

    # Pick member with best grounding (exact_substring > normalized_substring > highest weight)
    members_sorted = sorted(
        members,
        key=lambda m: (1 if m[1].exact_substring else 0, 1 if m[1].normalized_substring else 0, m[2]),
        reverse=True,
    )
    chosen = copy.deepcopy(members_sorted[0][1])

    # Numeric median aggregation inside winning PRESENT cluster
    if chosen.status == ExtractionStatus.PRESENT and field_name in {
        "tumor_size",
        "lymph_nodes_positive",
        "lymph_nodes_examined",
    }:
        nums = [
            float(m[1].normalized_value)
            for m in members
            if isinstance(m[1].normalized_value, (int, float))
        ]
        if nums:
            med = statistics.median(nums)
            if field_name == "tumor_size":
                chosen.normalized_value = round(float(med), 2)
                chosen.raw_value = chosen.normalized_value
                chosen.unit = "cm"
            else:
                chosen.normalized_value = int(round(med))
                chosen.raw_value = chosen.normalized_value

    chosen.confidence = agreement
    chosen.calibrated = False
    return chosen, {
        "n_clusters": len(clusters),
        "winning_members": len(members),
        "agreement": agreement,
    }


class SelfConsistencyStrategy(InferenceStrategy):
    """Strategy S3: Unweighted multi-sample field-level majority voting."""

    name = "self_consistency"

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
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure N-sample stochastic decoding parameters explicitly."""
        super().__init__(llm, schema, cache=cache)
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.max_new_tokens = int(max_new_tokens)
        self.seed = int(seed)
        self.verifier = CompositeVerifier(schema)

    def sample_candidates(
        self,
        example: PathologyExample,
        prompt: str,
    ) -> tuple[list[CandidateTrace], list[Generation]]:
        """Generate and verify `num_samples` stochastic candidates (`stage='sample'`)."""
        traces: list[CandidateTrace] = []
        gens: list[Generation] = []
        for idx in range(self.num_samples):
            gcfg = GenConfig(
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
                max_new_tokens=self.max_new_tokens,
                seed=self.seed,
                sample_index=idx,
            )
            gen = self.call_llm(prompt, gcfg, report_id=example.id, stage="sample")
            gens.append(gen)
            rec, perr = parse_extraction_response(
                gen.text,
                report_text=example.report_text,
                schema=self.schema,
                truncated=gen.truncated,
            )
            ver = self.verifier.verify(rec, example.report_text)
            self.verifier.annotate_record(rec, ver)
            traces.append(
                CandidateTrace(
                    candidate_index=idx,
                    stage="sample",
                    raw_response=gen.text,
                    extraction=rec,
                    verification=ver,
                    generation=gen,
                    error_type=perr or ver.error_type,
                    error_source="model" if (perr or ver.error_type) else None,
                )
            )
        return traces, gens

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Sample N candidates and aggregate each field by unweighted majority vote."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        prompt = build_prompt(example)
        traces, gens = self.sample_candidates(example, prompt)

        voted_fields: dict[str, ExtractedField] = {}
        vote_meta: dict[str, Any] = {}
        for fname, fspec in self.schema.fields.items():
            cand_fields = [
                t.extraction.fields[fname]
                for t in traces
                if t.extraction is not None and fname in t.extraction.fields
            ]
            voted_f, meta_f = vote_field_across_candidates(
                fname, cand_fields, weights=None, size_tolerance_cm=fspec.tolerance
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
