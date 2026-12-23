"""Schema & domain validation against the versioned OntologySchema."""

from __future__ import annotations

from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import (
    CheckResult,
    CheckSeverity,
    MissingnessStatus,
    ValidationFlag,
    VariablePrediction,
    stable_id,
)


def validate_against_schema(
    predictions: dict[str, VariablePrediction],
    schema: OntologySchema,
    run_id: str = "default",
) -> list[ValidationFlag]:
    """Validate allowed values, numeric ranges, units, and missingness compliance."""
    flags: list[ValidationFlag] = []

    for var_name, spec in schema.variables.items():
        pred = predictions.get(var_name)
        if pred is None:
            flags.append(
                ValidationFlag(
                    flag_id=stable_id(run_id, "schema_missing_field", var_name),
                    check_id="schema_missing_field",
                    variable=var_name,
                    result=CheckResult.FAIL,
                    severity=CheckSeverity.HARD,
                    message=f"Missing variable '{var_name}' in extraction output",
                    rule_version=schema.version,
                )
            )
            continue

        # Check allowed missingness status
        if pred.status.value not in spec.missingness_allowed:
            flags.append(
                ValidationFlag(
                    flag_id=stable_id(run_id, "schema_missingness", var_name),
                    check_id="schema_missingness",
                    variable=var_name,
                    result=CheckResult.FAIL,
                    severity=CheckSeverity.REVIEW,
                    message=f"{var_name}: status '{pred.status.value}' not in allowed {spec.missingness_allowed}",
                    rule_version=schema.version,
                )
            )

        if pred.status in (
            MissingnessStatus.NOT_REPORTED,
            MissingnessStatus.NOT_APPLICABLE,
            MissingnessStatus.UNSUPPORTED,
        ):
            continue

        # Allowed categorical / ordinal / binary value check
        if spec.allowed_values and pred.value is not None:
            if str(pred.value) not in spec.allowed_values:
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "allowed_value_check", var_name),
                        check_id="allowed_value_check",
                        variable=var_name,
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.REVIEW,
                        message=f"{var_name}: value {pred.value!r} not in allowed values",
                        evidence=pred.evidence,
                        rule_version=schema.version,
                    )
                )

        # Numeric checks: unit required + range bounds
        if spec.data_type == "numeric" and pred.value is not None:
            try:
                num = float(pred.value)
            except (TypeError, ValueError):
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "numeric_type_check", var_name),
                        check_id="numeric_type_check",
                        variable=var_name,
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message=f"{var_name}: expected numeric value, got {pred.value!r}",
                        evidence=pred.evidence,
                        rule_version=schema.version,
                    )
                )
                continue

            if "unit_required" in spec.validation_rules and not pred.unit:
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "unit_required", var_name),
                        check_id="unit_required",
                        variable=var_name,
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message=f"{var_name}: numeric measurement missing unit",
                        evidence=pred.evidence,
                        rule_version=schema.version,
                    )
                )
            elif spec.allowed_units and pred.unit and pred.unit.lower() not in [u.lower() for u in spec.allowed_units]:
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "allowed_unit_check", var_name),
                        check_id="allowed_unit_check",
                        variable=var_name,
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message=f"{var_name}: unit {pred.unit!r} not in allowed {spec.allowed_units}",
                        evidence=pred.evidence,
                        rule_version=schema.version,
                    )
                )

            if spec.min_value is not None and num < spec.min_value:
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "min_value_check", var_name),
                        check_id="min_value_check",
                        variable=var_name,
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message=f"{var_name}: value {num} below minimum {spec.min_value}",
                        evidence=pred.evidence,
                        rule_version=schema.version,
                    )
                )
            if spec.max_value is not None and num > spec.max_value:
                flags.append(
                    ValidationFlag(
                        flag_id=stable_id(run_id, "max_value_check", var_name),
                        check_id="max_value_check",
                        variable=var_name,
                        result=CheckResult.FAIL,
                        severity=CheckSeverity.HARD,
                        message=f"{var_name}: value {num} exceeds maximum {spec.max_value}",
                        evidence=pred.evidence,
                        rule_version=schema.version,
                    )
                )

            if "non_negative_integer" in spec.validation_rules:
                if num < 0 or int(num) != num:
                    flags.append(
                        ValidationFlag(
                            flag_id=stable_id(run_id, "non_negative_integer", var_name),
                            check_id="non_negative_integer",
                            variable=var_name,
                            result=CheckResult.FAIL,
                            severity=CheckSeverity.HARD,
                            message=f"{var_name}: count must be a non-negative integer, got {pred.value!r}",
                            evidence=pred.evidence,
                            rule_version=schema.version,
                        )
                    )

    return flags
