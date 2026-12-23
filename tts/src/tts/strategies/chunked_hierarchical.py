"""Strategy S7: Chunked / Section-Wise Extraction + Hierarchical Reconciliation.

Addresses two core clinical pathology challenges simultaneously:
  1. **SFT 1024-token window generalization (Amendment 5):** Splits long multi-section
     pathology reports into section-typed chunks (`<= max_chunk_chars`, ~850 tokens)
     so every extraction call stays inside Model B's `1024`-token SFT training window.
  2. **Authority hierarchy & `CONFLICTING` synthesis (Amendment 2):** Uses
     `PathologySFT`'s lossless `locate_sections` (`addendum [4] > final_diagnosis/synoptic [3]
     > microscopic [2] > gross_description [1]`), drops `authority == 0` non-diagnostic
     headers (`clinical_history`, `specimens_submitted`, `frozen_section`), overrides
     lower-authority claims with higher-authority verified claims, and explicitly emits
     `ExtractionStatus.CONFLICTING` when two equal-authority diagnostic chunks disagree!

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/pilot-tts-20r/b_s7_chunked_sft_native.yaml
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

from data.extract_v2 import SectionSpan, locate_sections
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
    VerificationStatus,
)
from tts.strategies.base import InferenceStrategy
from tts.strategies.schema_retry import apply_deterministic_gate
from tts.tasks.pathology import SchemaSpec, load_prompt_template
from tts.verifiers.consistency_checker import CompositeVerifier
from tts.verifiers.matching import fields_compatible, locate_evidence_span, parse_extraction_response


@dataclass
class ReportChunk:
    """Bounded section-aware slice of a pathology report with authority rank."""

    section_name: str
    authority: int
    text: str


def build_section_chunks(
    report_text: str,
    *,
    max_chunk_chars: int = 2800,
    max_chunks: int = 4,
) -> list[ReportChunk]:
    """Partition `report_text` into `<= max_chunks` bounded, authority-ordered chunks."""
    spans: list[SectionSpan] = locate_sections(report_text)
    if not spans:
        return [ReportChunk(section_name="body", authority=2, text=report_text[:max_chunk_chars])]

    # Drop authority==0 sections (clinical_history, specimens_submitted, frozen_section) if higher exists
    high_spans = [sp for sp in spans if sp.authority >= 1 and sp.text.strip()]
    usable = high_spans if high_spans else [sp for sp in spans if sp.text.strip()]

    # Merge small consecutive spans only when they share the same canonical section_name
    merged: list[ReportChunk] = []
    for sp in usable:
        txt = sp.text.strip()
        if (
            merged
            and merged[-1].section_name == sp.name
            and len(merged[-1].text) + len(txt) + 2 <= max_chunk_chars
        ):
            merged[-1] = ReportChunk(
                section_name=sp.name,
                authority=sp.authority,
                text=f"{merged[-1].text}\n\n{txt}",
            )
        else:
            # Split an oversized single section on paragraph boundaries if > max_chunk_chars
            if len(txt) <= max_chunk_chars:
                merged.append(ReportChunk(section_name=sp.name, authority=sp.authority, text=txt))
            else:
                for start in range(0, len(txt), max_chunk_chars):
                    sub = txt[start : start + max_chunk_chars].strip()
                    if sub:
                        merged.append(ReportChunk(section_name=sp.name, authority=sp.authority, text=sub))

    # Prioritize highest-authority chunks first, keeping at most `max_chunks`
    merged.sort(key=lambda c: c.authority, reverse=True)
    return merged[:max_chunks]


class ChunkedHierarchicalStrategy(InferenceStrategy):
    """Strategy S7: Section-chunked extraction with authority-ranked reconciliation."""

    name = "chunked_hierarchical"

    def __init__(
        self,
        llm: LLM,
        schema: SchemaSpec,
        *,
        chunk_trigger_chars: int = 2600,
        max_chunk_chars: int = 2800,
        max_chunks: int = 4,
        max_new_tokens: int = 960,
        repetition_penalty: float = 1.06,
        apply_verifier_gate: bool = True,
        seed: int = 42,
        cache: GenerationCache | None = None,
    ) -> None:
        """Configure chunk trigger threshold, per-chunk char cap, and authority reconciler."""
        super().__init__(llm, schema, cache=cache)
        self.chunk_trigger_chars = int(chunk_trigger_chars)
        self.max_chunk_chars = int(max_chunk_chars)
        self.max_chunks = int(max_chunks)
        self.max_new_tokens = int(max_new_tokens)
        self.repetition_penalty = float(repetition_penalty)
        self.apply_verifier_gate = bool(apply_verifier_gate)
        self.seed = int(seed)
        self.verifier = CompositeVerifier(schema)

    def _chunk_template_for(self, prompt_version: str) -> str:
        """Select chunk prompt matching the active prompt family (`v1` vs `v1_sft_native`)."""
        ver = "v1_sft_native_chunk" if "sft_native" in prompt_version else "v1_chunk"
        tmpl, _ = load_prompt_template(ver)
        return tmpl

    def _reconcile_chunks(
        self,
        chunk_records: list[tuple[ReportChunk, ExtractionRecord]],
        full_report_text: str,
    ) -> tuple[ExtractionRecord, dict[str, Any]]:
        """Reconcile per-chunk extractions by `(authority, verification_rank)` and detect conflicts."""
        v_rank = {
            VerificationStatus.VERIFIED: 3,
            VerificationStatus.UNVERIFIABLE: 2,
            VerificationStatus.UNCHECKED: 1,
            VerificationStatus.ABSTAINED: 0,
            VerificationStatus.REJECTED: -1,
        }
        reconciled: dict[str, ExtractedField] = {}
        decisions: dict[str, Any] = {}

        for fname, fspec in self.schema.fields.items():
            # Gather non-NOT_REPORTED, non-REJECTED claims across chunks
            claims: list[tuple[int, int, str, ExtractedField]] = []
            for chunk, rec in chunk_records:
                ef = rec.fields.get(fname)
                if ef is None or ef.status == ExtractionStatus.NOT_REPORTED:
                    continue
                if ef.verification_status == VerificationStatus.REJECTED:
                    continue
                claims.append((chunk.authority, v_rank[ef.verification_status], chunk.section_name, ef))

            if not claims:
                reconciled[fname] = ExtractedField(
                    field_name=fname,
                    status=ExtractionStatus.NOT_REPORTED,
                    verification_status=VerificationStatus.ABSTAINED,
                    confidence=0.8,
                )
                decisions[fname] = "all_chunks_not_reported_or_rejected"
                continue

            claims.sort(key=lambda item: (item[0], item[1], 1 if item[3].exact_substring else 0), reverse=True)
            top_auth, top_vr, top_sec, top_ef = claims[0]

            # Check whether another chunk at the SAME highest authority (>=2) contradicts top_ef
            same_auth_conflicts = [
                item
                for item in claims[1:]
                if item[0] == top_auth
                and top_auth >= 2
                and item[1] >= 2
                and not fields_compatible(fname, top_ef, item[3], size_tolerance_cm=fspec.tolerance)
            ]
            if same_auth_conflicts:
                other_ef = same_auth_conflicts[0][3]
                joined_quote = top_ef.evidence_text or other_ef.evidence_text
                offs, ex_s, nm_s = locate_evidence_span(full_report_text, joined_quote)
                reconciled[fname] = ExtractedField(
                    field_name=fname,
                    status=ExtractionStatus.CONFLICTING,
                    raw_status="chunk_conflict",
                    raw_value=None,
                    normalized_value=None,
                    evidence_text=joined_quote,
                    evidence_offsets=offs,
                    exact_substring=ex_s,
                    normalized_substring=nm_s,
                    confidence=0.55,
                    verification_status=VerificationStatus.VERIFIED if nm_s else VerificationStatus.UNVERIFIABLE,
                )
                decisions[fname] = f"CONFLICTING_equal_authority_{top_sec}_vs_{same_auth_conflicts[0][2]}"
                continue

            chosen = copy.deepcopy(top_ef)
            offs, ex_s, nm_s = locate_evidence_span(full_report_text, chosen.evidence_text)
            chosen.evidence_offsets = offs
            chosen.exact_substring = ex_s
            chosen.normalized_substring = nm_s
            chosen.confidence = 0.9 if top_vr == 3 else 0.7
            reconciled[fname] = chosen
            decisions[fname] = f"selected_{top_sec}(auth={top_auth})"

        return ExtractionRecord(fields=reconciled, schema_valid=True), decisions

    def run(
        self,
        example: PathologyExample,
        build_prompt: Callable[[PathologyExample], str],
    ) -> InferenceResult:
        """Split report into authoritative section chunks, extract per chunk, and reconcile."""
        if example.gold_fields is not None:
            raise AssertionError("Safety violation: InferenceStrategy received non-None gold_fields!")

        chunks = build_section_chunks(
            example.report_text,
            max_chunk_chars=self.max_chunk_chars,
            max_chunks=self.max_chunks,
        )
        # If report is short and single-chunk without stripped headers, use standard full prompt
        use_single_full = len(example.report_text) < self.chunk_trigger_chars and len(chunks) == 1

        traces: list[CandidateTrace] = []
        gens: list[Generation] = []
        chunk_records: list[tuple[ReportChunk, ExtractionRecord]] = []

        if use_single_full:
            prompt = build_prompt(example)
            gcfg = GenConfig(
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                repetition_penalty=self.repetition_penalty,
                max_new_tokens=self.max_new_tokens,
                seed=self.seed,
                sample_index=0,
            )
            gen = self.call_llm(prompt, gcfg, report_id=example.id, stage="chunk_full")
            gens.append(gen)
            rec, perr = parse_extraction_response(
                gen.text, report_text=example.report_text, schema=self.schema, truncated=gen.truncated
            )
            ver = self.verifier.verify(rec, example.report_text)
            self.verifier.annotate_record(rec, ver)
            traces.append(
                CandidateTrace(
                    candidate_index=0,
                    stage="chunk_full",
                    raw_response=gen.text,
                    extraction=rec,
                    verification=ver,
                    generation=gen,
                    error_type=perr or ver.error_type,
                    error_source="model" if (perr or ver.error_type) else None,
                )
            )
            final_rec, rec_decisions = rec, {"mode": "single_short_report"}
            final_ver = ver
        else:
            chunk_tmpl = self._chunk_template_for(example.prompt_version)
            for idx, chunk in enumerate(chunks):
                c_prompt = chunk_tmpl.format(section_name=chunk.section_name, report_text=chunk.text)
                gcfg = GenConfig(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=self.repetition_penalty,
                    max_new_tokens=self.max_new_tokens,
                    seed=self.seed,
                    sample_index=idx,
                )
                gen = self.call_llm(
                    c_prompt, gcfg, report_id=f"{example.id}::chunk{idx}", stage="chunk"
                )
                gens.append(gen)
                rec, perr = parse_extraction_response(
                    gen.text, report_text=chunk.text, schema=self.schema, truncated=gen.truncated
                )
                # Verify chunk extraction against the chunk text first
                ver_c = self.verifier.verify(rec, chunk.text)
                self.verifier.annotate_record(rec, ver_c)
                chunk_records.append((chunk, rec))
                traces.append(
                    CandidateTrace(
                        candidate_index=idx,
                        stage=f"chunk:{chunk.section_name}",
                        raw_response=gen.text,
                        extraction=rec,
                        verification=ver_c,
                        generation=gen,
                        error_type=perr or ver_c.error_type,
                        error_source="model" if (perr or ver_c.error_type) else None,
                    )
                )
            final_rec, rec_decisions = self._reconcile_chunks(chunk_records, example.report_text)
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
                "num_chunks": len(gens),
                "reconciliation": rec_decisions,
                "gate_actions": gate_actions,
                "final_verifier_score": final_ver.overall_score,
            },
            compute=compute,
            metadata={
                "prompt_version": example.prompt_version,
                "cancer_category": example.cancer_category,
                "institution_tss": example.institution_tss,
                "report_format": example.report_format,
                "input_tokens": sum(g.input_tokens for g in gens),
                "exceeds_sft_1024_window": max((g.input_tokens for g in gens), default=0) > 1024,
            },
        )
