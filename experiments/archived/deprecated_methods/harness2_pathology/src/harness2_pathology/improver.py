"""Local SLM Propose-Probe-Compose loop + persistent improvement library."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import PreprocessedReport
from harness2_pathology.contracts import (
    ComposeDecision,
    HarnessArtifact,
    LibraryEntry,
    ProbeResult,
    ProposalRecord,
    stable_hash,
)
from harness2_pathology.evaluator import evaluate_harness
from harness2_pathology.harness_ops import (
    apply_harness_patch,
    diff_harnesses,
    parse_json_object,
    save_harness,
)
from harness2_pathology.slm_backend import TextGenerator


def load_library(path: Path, limit: int = 5) -> list[LibraryEntry]:
    if not path.exists():
        return []
    entries: list[LibraryEntry] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(LibraryEntry.model_validate_json(line))
    return entries[-limit:]


def append_library(path: Path, entry: LibraryEntry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")


def build_editor_prompt(
    harness: HarnessArtifact,
    probe: ProbeResult,
    recent_lessons: list[LibraryEntry],
    candidate_index: int,
) -> str:
    """Build a compact prompt so a lightweight local SLM can propose a valid patch."""
    lessons_block = ""
    if recent_lessons:
        lines = [f"- ({'accepted' if e.accepted else 'rejected'}, delta={e.score_delta:+.4f}) {e.lesson}" for e in recent_lessons]
        lessons_block = "PAST LESSONS:\n" + "\n".join(lines) + "\n\n"

    summary = {
        "json_parse_rate": probe.metrics.json_parse_rate,
        "schema_valid_rate": probe.metrics.schema_valid_rate,
        "evidence_exact_precision": probe.metrics.evidence_exact_precision,
        "unsupported_evidence_count": probe.metrics.unsupported_evidence_count,
        "clinical_hard_flags": probe.metrics.clinical_hard_flags,
        "reported_rate": probe.metrics.reported_rate,
        "not_reported_rate": probe.metrics.not_reported_rate,
        "composite_score": probe.metrics.composite_score,
        "exact_match_rate": probe.metrics.exact_match_rate,
    }
    focus_hints = [
        "Focus on improving JSON validity and schema compliance (e.g. json_repair_retry or clearer instructions).",
        "Focus on exact verbatim evidence copying and reducing unsupported spans.",
        "Focus on section ordering and report context budget (section_priorities or max_report_chars).",
    ]
    focus = focus_hints[candidate_index % len(focus_hints)]

    return (
        "You are optimizing a pathology extraction harness (NOT the model weights).\n"
        "Inspect the execution summary and failure samples, then propose ONE small improvement.\n"
        f"{focus}\n\n"
        f"{lessons_block}"
        f"CURRENT HARNESS:\n"
        f"- json_repair_retry: {harness.json_repair_retry}\n"
        f"- downgrade_unverified_evidence: {harness.downgrade_unverified_evidence}\n"
        f"- max_report_chars: {harness.max_report_chars}\n"
        f"- max_tokens: {harness.max_tokens}\n"
        f"- section_priorities: {json.dumps(harness.section_priorities)}\n"
        f"- instructions:\n{harness.instructions[:900]}\n\n"
        f"EXECUTION METRICS:\n{json.dumps(summary, indent=2)}\n\n"
        f"FAILURE SAMPLES:\n{json.dumps(probe.failure_samples[:4], indent=2)}\n\n"
        "ALLOWED PATCH KEYS (pick 1 or 2 to CHANGE from CURRENT HARNESS):\n"
        '- "json_repair_retry": boolean (true or false)\n'
        '- "downgrade_unverified_evidence": boolean (true or false)\n'
        '- "max_report_chars": integer (400..16000)\n'
        '- "max_tokens": integer (128..2048)\n'
        '- "section_priorities": list of strings\n'
        '- "instructions": string (complete replacement prompt, >= 40 chars)\n\n'
        "EXAMPLE OUTPUT FORMAT:\n"
        '{"rationale": "Increase max_tokens so long JSON outputs are not truncated mid-object.", '
        '"patch": {"max_tokens": 1024, "json_repair_retry": true}}\n\n'
        "Return ONLY valid JSON matching the example format:\nJSON:"
    )


def propose_candidates(
    harness: HarnessArtifact,
    probe: ProbeResult,
    editor: TextGenerator,
    recent_lessons: list[LibraryEntry],
    *,
    step: int,
    n_candidates: int = 2,
) -> list[ProposalRecord]:
    records: list[ProposalRecord] = []
    for i in range(n_candidates):
        prompt = build_editor_prompt(harness, probe, recent_lessons, candidate_index=i)
        raw, _ = editor.generate(prompt, max_tokens=512, temperature=0.3 if n_candidates > 1 else 0.0)
        parsed, err = parse_json_object(raw)
        if parsed is None:
            records.append(
                ProposalRecord(
                    step=step,
                    candidate_index=i,
                    status="invalid_json",
                    error=err,
                    raw_editor_output=raw[:500],
                )
            )
            continue

        rationale = str(parsed.get("rationale") or "").strip()[:300]
        patch = parsed.get("patch")
        if not isinstance(patch, dict):
            # Lightweight SLMs sometimes emit editable fields directly at top level.
            top_level_patch = {
                k: v for k, v in parsed.items() if k not in ("rationale", "reason", "explanation")
            }
            if top_level_patch:
                patch = top_level_patch
            else:
                records.append(
                    ProposalRecord(
                        step=step,
                        candidate_index=i,
                        status="invalid_schema",
                        error="missing_patch_object",
                        rationale=rationale,
                        raw_editor_output=raw[:500],
                    )
                )
                continue

        cand, patch_err = apply_harness_patch(harness, patch, name=f"step{step}_cand{i}")
        if cand is None:
            status = "noop" if patch_err == "noop_patch" else "invalid_schema"
            records.append(
                ProposalRecord(
                    step=step,
                    candidate_index=i,
                    status=status,
                    error=patch_err,
                    rationale=rationale,
                    raw_editor_output=raw[:500],
                )
            )
            continue

        records.append(
            ProposalRecord(
                step=step,
                candidate_index=i,
                status="valid",
                rationale=rationale,
                raw_editor_output=raw[:500],
                diff_summary=diff_harnesses(harness, cand),
                candidate_harness=cand,
            )
        )
    return records


def compose_best(
    step: int,
    ref_probe: ProbeResult,
    cand_probes: list[tuple[ProposalRecord, ProbeResult]],
    *,
    min_score_gain: float = 0.005,
    max_evidence_regression: float = 0.02,
    max_json_regression: float = 0.02,
) -> tuple[ComposeDecision, Optional[ProposalRecord], Optional[ProbeResult]]:
    """Select the best valid candidate that respects strict clinical/hygiene guardrails."""
    ref_m = ref_probe.metrics
    best_pair: Optional[tuple[ProposalRecord, ProbeResult]] = None
    best_delta = 0.0

    for prop, probe in cand_probes:
        m = probe.metrics
        delta = m.composite_score - ref_m.composite_score
        # Guardrails: refuse candidates that degrade JSON validity or verbatim evidence
        if m.json_parse_rate + max_json_regression < ref_m.json_parse_rate:
            continue
        if ref_m.evidence_checked > 0 and (
            m.evidence_exact_precision + max_evidence_regression < ref_m.evidence_exact_precision
        ):
            continue
        if delta > best_delta:
            best_delta = delta
            best_pair = (prop, probe)

    if best_pair is not None and best_delta >= min_score_gain:
        prop, probe = best_pair
        decision = ComposeDecision(
            step=step,
            reference_id=ref_probe.harness_id,
            chosen_id=probe.harness_id,
            accepted_improvement=True,
            score_delta=round(best_delta, 4),
            reason=f"Accepted candidate {prop.candidate_index} (+{best_delta:.4f}): {prop.rationale}",
            candidate_ids=[p.harness_id for _, p in cand_probes],
        )
        return decision, prop, probe

    decision = ComposeDecision(
        step=step,
        reference_id=ref_probe.harness_id,
        chosen_id=ref_probe.harness_id,
        accepted_improvement=False,
        score_delta=round(best_delta, 4),
        reason=(
            "No valid candidate met guardrails and min_score_gain "
            f"({min_score_gain:.4f}); keeping reference {ref_probe.harness_id}."
        ),
        candidate_ids=[p.harness_id for _, p in cand_probes],
    )
    return decision, None, None


def run_propose_probe_compose(
    seed_harness: HarnessArtifact,
    probe_reports: list[PreprocessedReport],
    schema: OntologySchema,
    executor: TextGenerator,
    editor: TextGenerator,
    *,
    output_dir: Path,
    k_steps: int = 2,
    n_candidates: int = 2,
    probe_labels: Optional[list[dict[str, dict[str, Any]]]] = None,
    label_source: Optional[Literal["internal_silver", "tcga242_gold"]] = None,
    split_name: str = "internal_dev",
    min_score_gain: float = 0.005,
) -> dict[str, object]:
    """Run k steps of local Propose-Probe-Compose and save artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    library_path = output_dir / "library.jsonl"
    log_path = output_dir / "trace.jsonl"

    current_harness = seed_harness
    save_harness(current_harness, output_dir / "seed_harness.yaml")

    same_model = executor is editor or executor.model_name == editor.model_name
    ref_probe = evaluate_harness(
        current_harness,
        probe_reports,
        schema,
        executor,
        split_name=split_name,
        labels=probe_labels,
        label_source=label_source,
    )
    seed_probe = ref_probe

    all_proposals: list[dict[str, object]] = []
    all_decisions: list[dict[str, object]] = []

    with log_path.open("a", encoding="utf-8") as log_f:
        log_f.write(json.dumps({"event": "seed_probe", "probe": ref_probe.model_dump()}) + "\n")

        for step in range(1, k_steps + 1):
            lessons = load_library(library_path, limit=5)

            # Unload executor before loading distinct editor to stay within 16 GB unified memory
            if not same_model and hasattr(executor, "unload"):
                executor.unload()
            proposals = propose_candidates(
                current_harness,
                ref_probe,
                editor,
                lessons,
                step=step,
                n_candidates=n_candidates,
            )
            for prop in proposals:
                log_f.write(
                    json.dumps(
                        {
                            "event": "proposal",
                            "proposal": prop.model_dump(exclude={"candidate_harness"}),
                        }
                    )
                    + "\n"
                )
            if not same_model and hasattr(editor, "unload"):
                editor.unload()

            valid_props = [p for p in proposals if p.status == "valid" and p.candidate_harness is not None]
            cand_probes: list[tuple[ProposalRecord, ProbeResult]] = []
            for prop in valid_props:
                cand_h = prop.candidate_harness
                assert cand_h is not None
                c_probe = evaluate_harness(
                    cand_h,
                    probe_reports,
                    schema,
                    executor,
                    split_name=split_name,
                    labels=probe_labels,
                    label_source=label_source,
                )
                cand_probes.append((prop, c_probe))
                log_f.write(
                    json.dumps(
                        {
                            "event": "candidate_probe",
                            "step": step,
                            "candidate_index": prop.candidate_index,
                            "diff": prop.diff_summary,
                            "probe": c_probe.model_dump(),
                        }
                    )
                    + "\n"
                )

            decision, winner_prop, winner_probe = compose_best(
                step,
                ref_probe,
                cand_probes,
                min_score_gain=min_score_gain,
            )
            all_decisions.append(decision.model_dump())
            for prop in proposals:
                all_proposals.append(prop.model_dump(exclude={"candidate_harness"}))

            # Log lesson to persistent library
            if winner_prop is not None and winner_probe is not None and winner_prop.candidate_harness is not None:
                entry = LibraryEntry(
                    entry_id=stable_hash({"step": step, "id": winner_probe.harness_id}),
                    step=step,
                    source_harness_id=current_harness.harness_id,
                    target_harness_id=winner_probe.harness_id,
                    lesson=winner_prop.rationale or f"Edited {list(winner_prop.diff_summary.keys())}",
                    diff_summary=winner_prop.diff_summary,
                    score_delta=decision.score_delta,
                    evidence_precision_delta=round(
                        winner_probe.metrics.evidence_exact_precision - ref_probe.metrics.evidence_exact_precision, 4
                    ),
                    json_parse_delta=round(
                        winner_probe.metrics.json_parse_rate - ref_probe.metrics.json_parse_rate, 4
                    ),
                    accepted=True,
                )
                append_library(library_path, entry)
                current_harness = winner_prop.candidate_harness
                ref_probe = winner_probe
                save_harness(current_harness, output_dir / f"step{step}_accepted.yaml")
            elif cand_probes:
                first_prop, first_probe = cand_probes[0]
                entry = LibraryEntry(
                    entry_id=stable_hash({"step": step, "id": first_probe.harness_id, "acc": False}),
                    step=step,
                    source_harness_id=current_harness.harness_id,
                    target_harness_id=first_probe.harness_id,
                    lesson=first_prop.rationale or f"Rejected edit to {list(first_prop.diff_summary.keys())}",
                    diff_summary=first_prop.diff_summary,
                    score_delta=round(
                        first_probe.metrics.composite_score - ref_probe.metrics.composite_score, 4
                    ),
                    evidence_precision_delta=round(
                        first_probe.metrics.evidence_exact_precision - ref_probe.metrics.evidence_exact_precision, 4
                    ),
                    json_parse_delta=round(
                        first_probe.metrics.json_parse_rate - ref_probe.metrics.json_parse_rate, 4
                    ),
                    accepted=False,
                )
                append_library(library_path, entry)

            log_f.write(json.dumps({"event": "compose", "decision": decision.model_dump()}) + "\n")

    save_harness(current_harness, output_dir / "best_harness.yaml")

    proposal_counts = {
        "total": len(all_proposals),
        "valid": sum(1 for p in all_proposals if p["status"] == "valid"),
        "invalid_json": sum(1 for p in all_proposals if p["status"] == "invalid_json"),
        "invalid_schema": sum(1 for p in all_proposals if p["status"] == "invalid_schema"),
        "noop": sum(1 for p in all_proposals if p["status"] == "noop"),
    }
    summary = {
        "executor_model": executor.model_name,
        "editor_model": editor.model_name,
        "split_name": split_name,
        "label_source": label_source,
        "k_steps": k_steps,
        "n_candidates": n_candidates,
        "seed_harness_id": seed_harness.harness_id,
        "best_harness_id": current_harness.harness_id,
        "improved": current_harness.harness_id != seed_harness.harness_id,
        "seed_metrics": seed_probe.metrics.model_dump(),
        "best_metrics": ref_probe.metrics.model_dump(),
        "composite_delta": round(ref_probe.metrics.composite_score - seed_probe.metrics.composite_score, 4),
        "proposal_stats": proposal_counts,
        "decisions": all_decisions,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
