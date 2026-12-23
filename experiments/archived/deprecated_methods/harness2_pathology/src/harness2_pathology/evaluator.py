"""Deterministic probe evaluator wrapping flagit_pathology validators."""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal, Optional

from flagit_pathology.categorization.normalization import normalize_value
from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import MissingnessStatus, PreprocessedReport, VariablePrediction
from flagit_pathology.validation.clinical_validator import validate_clinical_rules
from flagit_pathology.validation.evidence_validator import verify_all_evidence
from flagit_pathology.validation.schema_validator import validate_against_schema
from harness2_pathology.contracts import HarnessArtifact, ProbeMetrics, ProbeResult
from harness2_pathology.harness_ops import (
    build_extraction_prompt,
    build_json_repair_prompt,
    parse_json_object,
)
from harness2_pathology.slm_backend import TextGenerator

VALID_STATUSES = {s.value for s in MissingnessStatus}


def _to_predictions(
    parsed: dict[str, Any],
    schema: OntologySchema,
    harness: HarnessArtifact,
    model_name: str,
) -> tuple[dict[str, VariablePrediction], bool]:
    preds: dict[str, VariablePrediction] = {}
    schema_ok = True
    for var in harness.target_variables:
        spec = schema.variables.get(var)
        raw_entry = parsed.get(var)
        if not isinstance(raw_entry, dict):
            schema_ok = False
            preds[var] = VariablePrediction(
                variable=var,
                value=None,
                raw_value=None,
                status=MissingnessStatus.NOT_REPORTED,
                evidence=None,
                method=f"llm_harness:{harness.harness_id}",
                model_version=f"mlx:{model_name}",
            )
            continue

        raw_val = raw_entry.get("value")
        unit = raw_entry.get("unit")
        status_raw = str(raw_entry.get("status") or "not_reported").strip().lower()
        if status_raw not in VALID_STATUSES:
            schema_ok = False
            status = MissingnessStatus.INDETERMINATE
        else:
            status = MissingnessStatus(status_raw)
        evidence = raw_entry.get("evidence")
        evidence_str = str(evidence) if isinstance(evidence, str) and evidence.strip() else None

        norm_val = raw_val
        norm_unit = unit if isinstance(unit, str) else None
        if raw_val is not None and spec is not None:
            try:
                norm_val, norm_unit = normalize_value(raw_val, spec, unit=norm_unit)
            except Exception:
                norm_val = raw_val

        preds[var] = VariablePrediction(
            variable=var,
            value=norm_val,
            raw_value=str(raw_val) if raw_val is not None else None,
            unit=norm_unit,
            status=status,
            evidence=evidence_str,
            method=f"llm_harness:{harness.harness_id}",
            model_version=f"mlx:{model_name}",
        )
    return preds, schema_ok


def compute_composite_score(
    *,
    json_parse_rate: float,
    schema_valid_rate: float,
    evidence_exact_precision: float,
    hard_flag_rate: float,
    reported_rate: float,
    exact_match_rate: Optional[float] = None,
) -> float:
    """Deterministic score combining behavioral hygiene and (optional) labels.

    In label_free mode, rewards valid JSON, schema compliance, exact-substring
    evidence precision, and low clinical hard-flag rates — with a small bonus
    for non-empty extraction so an all-not_reported harness cannot trivially win.
    """
    base = (
        0.30 * json_parse_rate
        + 0.15 * schema_valid_rate
        + 0.35 * evidence_exact_precision
        + 0.10 * max(0.0, 1.0 - hard_flag_rate)
        + 0.10 * min(1.0, reported_rate * 2.0)
    )
    if exact_match_rate is not None:
        return round(0.55 * exact_match_rate + 0.45 * base, 4)
    return round(base, 4)


def evaluate_harness(
    harness: HarnessArtifact,
    reports: list[PreprocessedReport],
    schema: OntologySchema,
    executor: TextGenerator,
    *,
    split_name: str = "internal_dev",
    labels: Optional[list[dict[str, dict[str, Any]]]] = None,
    label_source: Optional[Literal["internal_silver", "tcga242_gold"]] = None,
    max_failure_samples: int = 6,
) -> ProbeResult:
    """Run frozen executor SLM with harness on reports and score deterministically."""
    n_reports = len(reports)
    json_ok_count = 0
    schema_ok_count = 0
    n_claims = 0
    evidence_checked = 0
    evidence_exact = 0
    unsupported_count = 0
    hard_flags = 0
    review_flags = 0
    status_counts: Counter[str] = Counter()
    total_latency_ms = 0.0
    failure_samples: list[dict[str, Any]] = []
    per_var_status: dict[str, Counter[str]] = {v: Counter() for v in harness.target_variables}
    em_hits = 0
    em_total = 0
    st_hits = 0
    st_total = 0

    for idx, report in enumerate(reports):
        prompt = build_extraction_prompt(report, schema, harness)
        raw_out, latency_ms = executor.generate(
            prompt,
            max_tokens=harness.max_tokens,
            temperature=harness.temperature,
        )
        total_latency_ms += latency_ms
        parsed, parse_err = parse_json_object(raw_out)

        if parsed is None and harness.json_repair_retry:
            repair_prompt = build_json_repair_prompt(raw_out, harness.target_variables)
            repaired_out, r_latency = executor.generate(
                repair_prompt,
                max_tokens=harness.max_tokens,
                temperature=0.0,
            )
            total_latency_ms += r_latency
            parsed, parse_err = parse_json_object(repaired_out)

        if parsed is None:
            if len(failure_samples) < max_failure_samples:
                failure_samples.append(
                    {
                        "report_id": report.report_id,
                        "failure_type": parse_err or "parse_failed",
                        "raw_preview": raw_out[:220],
                    }
                )
            for v in harness.target_variables:
                status_counts["not_reported"] += 1
                per_var_status[v]["not_reported"] += 1
                n_claims += 1
            if labels is not None:
                gold = labels[idx]
                for v in harness.target_variables:
                    if v in gold:
                        em_total += 1
                        st_total += 1
                        if gold[v].get("status") == "not_reported":
                            em_hits += 1
                            st_hits += 1
            continue

        json_ok_count += 1
        preds, schema_ok = _to_predictions(parsed, schema, harness, executor.model_name)
        if schema_ok:
            schema_ok_count += 1

        # Exact-substring evidence verification
        verified_preds, ev_flags = verify_all_evidence(
            preds,
            report,
            run_id=f"{harness.harness_id}:{report.report_id}",
        )
        if harness.downgrade_unverified_evidence:
            preds = verified_preds
        for p in preds.values():
            if p.evidence is not None or p.status == MissingnessStatus.UNSUPPORTED:
                evidence_checked += 1
                if p.status == MissingnessStatus.UNSUPPORTED:
                    unsupported_count += 1
                else:
                    evidence_exact += 1

        # Schema & clinical rule engine flags
        s_flags = validate_against_schema(preds, schema, run_id=f"{harness.harness_id}:{report.report_id}")
        c_flags = validate_clinical_rules(preds, report, run_id=f"{harness.harness_id}:{report.report_id}")
        all_flags = [*ev_flags, *s_flags, *c_flags]
        for fl in all_flags:
            sev = str(getattr(fl, "severity", "")).lower()
            if "hard" in sev:
                hard_flags += 1
            elif "review" in sev:
                review_flags += 1

        if (ev_flags or not schema_ok) and len(failure_samples) < max_failure_samples:
            failure_samples.append(
                {
                    "report_id": report.report_id,
                    "failure_type": "unverified_evidence" if ev_flags else "schema_mismatch",
                    "n_evidence_flags": len(ev_flags),
                    "flag_messages": [str(getattr(f, "message", ""))[:120] for f in ev_flags[:2]],
                }
            )

        for v, p in preds.items():
            n_claims += 1
            st_val = p.status.value
            status_counts[st_val] += 1
            per_var_status[v][st_val] += 1
            if labels is not None and v in labels[idx]:
                g = labels[idx][v]
                em_total += 1
                st_total += 1
                if st_val == g.get("status"):
                    st_hits += 1
                    if g.get("value") is None and p.value is None:
                        em_hits += 1
                    elif str(p.value).strip().lower() == str(g.get("value")).strip().lower():
                        em_hits += 1

    denom = max(1, n_reports)
    claims_denom = max(1, n_claims)
    json_parse_rate = json_ok_count / denom
    schema_valid_rate = schema_ok_count / denom
    ev_precision = evidence_exact / evidence_checked if evidence_checked > 0 else 0.0
    reported_rate = status_counts["reported"] / claims_denom
    exp_neg_rate = status_counts["explicitly_negative"] / claims_denom
    not_rep_rate = status_counts["not_reported"] / claims_denom
    hard_flag_rate = min(1.0, hard_flags / claims_denom)
    em_rate = (em_hits / em_total) if em_total > 0 else None
    st_acc = (st_hits / st_total) if st_total > 0 else None

    score = compute_composite_score(
        json_parse_rate=json_parse_rate,
        schema_valid_rate=schema_valid_rate,
        evidence_exact_precision=ev_precision,
        hard_flag_rate=hard_flag_rate,
        reported_rate=reported_rate,
        exact_match_rate=em_rate,
    )

    metrics = ProbeMetrics(
        n_reports=n_reports,
        n_claims=n_claims,
        json_parse_rate=round(json_parse_rate, 4),
        schema_valid_rate=round(schema_valid_rate, 4),
        evidence_checked=evidence_checked,
        evidence_exact_precision=round(ev_precision, 4),
        unsupported_evidence_count=unsupported_count,
        clinical_hard_flags=hard_flags,
        clinical_review_flags=review_flags,
        reported_rate=round(reported_rate, 4),
        explicit_negative_rate=round(exp_neg_rate, 4),
        not_reported_rate=round(not_rep_rate, 4),
        avg_latency_ms=round(total_latency_ms / denom, 2),
        label_source=label_source if labels is not None else None,
        exact_match_rate=round(em_rate, 4) if em_rate is not None else None,
        status_accuracy=round(st_acc, 4) if st_acc is not None else None,
        composite_score=score,
    )

    return ProbeResult(
        harness_id=harness.harness_id,
        harness_name=harness.name,
        split_name=split_name,
        metrics=metrics,
        failure_samples=failure_samples,
        per_variable_stats={v: dict(c) for v, c in per_var_status.items()},
    )
