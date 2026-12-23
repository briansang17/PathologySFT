"""Module H: Deterministic cross-field clinical validation engine.

Modeled after Flag-It's `decide/checks/engine.py`:
- Each check is pure, deterministic, versioned, and emits a ValidationFlag
  with deterministic UUID5 flag_id, severity (HARD / REVIEW / GUIDANCE), and evidence.
- Cross-section conflicts and clinical impossibilities trigger review or abstention.
"""

from __future__ import annotations

from typing import Callable

from flagit_pathology.contracts import (
    CheckResult,
    CheckSeverity,
    MissingnessStatus,
    PreprocessedReport,
    ValidationFlag,
    VariablePrediction,
    stable_id,
)

CLINICAL_RULE_VERSION = "1.0.0"

CheckFn = Callable[
    [dict[str, VariablePrediction], PreprocessedReport, str],
    list[ValidationFlag],
]


def _check_ln_counts(
    preds: dict[str, VariablePrediction],
    report: PreprocessedReport,
    run_id: str,
) -> list[ValidationFlag]:
    flags: list[ValidationFlag] = []
    pos = preds.get("lymph_nodes_positive")
    exam = preds.get("lymph_nodes_examined")
    status = preds.get("lymph_node_status")

    if pos and exam and pos.value is not None and exam.value is not None:
        try:
            pos_n, exam_n = int(pos.value), int(exam.value)
            if pos_n > exam_n:
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "ln_positive_exceeds_examined"),
                        check_id="ln_positive_exceeds_examined",
                        variable="lymph_nodes_positive",
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message=f"Positive lymph nodes ({pos_n}) cannot exceed examined lymph nodes ({exam_n})",
                        evidence=pos.evidence or exam.evidence,
                        rule_version=CLINICAL_RULE_VERSION,
                    )
                )
        except (TypeError, ValueError):
            pass

    if pos and status and pos.value is not None and status.value is not None:
        try:
            pos_n = int(pos.value)
            if pos_n > 0 and status.value == "negative":
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "ln_status_count_conflict"),
                        check_id="ln_status_count_conflict",
                        variable="lymph_node_status",
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message=f"lymph_nodes_positive={pos_n} conflicts with lymph_node_status='negative'",
                        evidence=pos.evidence or status.evidence,
                        rule_version=CLINICAL_RULE_VERSION,
                    )
                )
            elif pos_n == 0 and status.value == "positive":
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "ln_status_count_conflict_zero"),
                        check_id="ln_status_count_conflict_zero",
                        variable="lymph_node_status",
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message="lymph_nodes_positive=0 conflicts with lymph_node_status='positive'",
                        evidence=pos.evidence or status.evidence,
                        rule_version=CLINICAL_RULE_VERSION,
                    )
                )
        except (TypeError, ValueError):
            pass
    return flags


def _check_cross_section_conflicts(
    preds: dict[str, VariablePrediction],
    report: PreprocessedReport,
    run_id: str,
) -> list[ValidationFlag]:
    flags: list[ValidationFlag] = []
    for var_name, pred in preds.items():
        if pred.status == MissingnessStatus.CONFLICTING_EVIDENCE:
            flags.append(
                ValidationFlag(
                    flag_id=stable_id(run_id, "cross_section_conflict", var_name),
                    check_id="cross_section_conflict",
                    variable=var_name,
                    result=CheckResult.UNCLEAR,
                    severity=CheckSeverity.REVIEW,
                    message=f"{var_name}: conflicting evidence found across report sections ({len(pred.alternative_values)} alternative(s))",
                    evidence=pred.evidence,
                    rule_version=CLINICAL_RULE_VERSION,
                )
            )
        elif pred.alternative_values:
            flags.append(
                ValidationFlag(
                    flag_id=stable_id(run_id, "alternative_value_present", var_name),
                    check_id="alternative_value_present",
                    variable=var_name,
                    result=CheckResult.UNCLEAR,
                    severity=CheckSeverity.REVIEW,
                    message=f"{var_name}: alternative value detected ({pred.alternative_values[0]})",
                    evidence=pred.evidence,
                    rule_version=CLINICAL_RULE_VERSION,
                )
            )
    return flags


def _check_tnm_prefixes(
    preds: dict[str, VariablePrediction],
    report: PreprocessedReport,
    run_id: str,
) -> list[ValidationFlag]:
    flags: list[ValidationFlag] = []
    expected = {"t_stage": "pT", "n_stage": "pN", "m_stage": "pM"}
    for var_name, prefix in expected.items():
        pred = preds.get(var_name)
        if pred and pred.value is not None and pred.status == MissingnessStatus.REPORTED:
            if not str(pred.value).startswith(prefix):
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "tnm_prefix_invalid", var_name),
                        check_id="tnm_prefix_invalid",
                        variable=var_name,
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.REVIEW,
                        message=f"{var_name}: expected prefix '{prefix}', got {pred.value!r}",
                        evidence=pred.evidence,
                        rule_version=CLINICAL_RULE_VERSION,
                    )
                )
    return flags


def _check_margin_location_without_status(
    preds: dict[str, VariablePrediction],
    report: PreprocessedReport,
    run_id: str,
) -> list[ValidationFlag]:
    flags: list[ValidationFlag] = []
    loc = preds.get("margin_location")
    status = preds.get("margin_status")
    if loc and loc.status == MissingnessStatus.REPORTED and status and status.status == MissingnessStatus.NOT_REPORTED:
        flags.append(
            ValidationFlag(
                flag_id=stable_id(run_id, "margin_loc_without_status"),
                check_id="margin_loc_without_status",
                variable="margin_status",
                result=CheckResult.UNCLEAR,
                severity=CheckSeverity.GUIDANCE,
                message=f"margin_location='{loc.value}' extracted while margin_status is not_reported",
                evidence=loc.evidence,
                rule_version=CLINICAL_RULE_VERSION,
            )
        )
    return flags


CHECK_REGISTRY: list[CheckFn] = [
    _check_ln_counts,
    _check_cross_section_conflicts,
    _check_tnm_prefixes,
    _check_margin_location_without_status,
]


def validate_clinical_rules(
    predictions: dict[str, VariablePrediction],
    report: PreprocessedReport,
    run_id: str = "default",
) -> list[ValidationFlag]:
    """Run all registered deterministic clinical validation checks."""
    flags: list[ValidationFlag] = []
    for check in CHECK_REGISTRY:
        flags.extend(check(predictions, report, run_id))
    return flags
