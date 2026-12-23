"""JSON parsing, status/unit normalization, evidence-offset search, and field matching.

Enforces all domain invariants from Sections 7 & 9 and Phase 1 Gate Amendments:
  * `NOT_REPORTED` (`unknown`, `not_applicable`, `not_reported`) is NEVER merged with `ABSENT`.
  * `tumor_size` in `mm` converts cleanly to `cm` (`mm / 10.0`).
  * Evidence offsets distinguish strict `exact_substring` from `normalized_substring`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.verifiers.matching import locate_evidence_span
    print(locate_evidence_span('FINAL DIAGNOSIS: Tumor size: 2.4 cm.', 'Tumor size: 2.4 cm.'))
    "
"""

from __future__ import annotations

import json
import re
from typing import Any

from data.extract import normalize_report_text
from evaluation.eval_v3 import HISTOLOGY_SYNONYMS, canonical_value, grade_from_answer
from tts.schemas import ExtractedField, ExtractionRecord, ExtractionStatus
from tts.tasks.pathology import SchemaSpec

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
_SIZE_WITH_UNIT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(cm|mm)\b", re.I)
_STAGE_CLEAN_RE = re.compile(r"^(?:pathologic(?:al)?\s+|ajcc\s+)?(?:stage(?:\s+group)?\s*)?", re.I)
_ARABIC_STAGE_MAP = {"1": "I", "2": "II", "3": "III", "4": "IV", "0": "0"}

_NEGATIVE_VALUE_SYNONYMS = {
    "absent",
    "negative",
    "not identified",
    "not seen",
    "uninvolved",
    "free",
    "free of tumor",
    "clear",
    "none",
    "false",
    "no",
}
_POSITIVE_MARGIN_SYNONYMS = {"involved", "positive", "present", "true", "margin involved", "margins involved"}
_POSITIVE_INVASION_SYNONYMS = {"present", "positive", "identified", "true", "yes"}
_NOT_REPORTED_VALUE_SYNONYMS = {
    "unknown",
    "not_reported",
    "not reported",
    "not_applicable",
    "not applicable",
    "n/a",
    "na",
    "null",
    "none reported",
    "not stated",
    "not mentioned",
}


def locate_evidence_span(
    report_text: str,
    evidence_text: str | None,
) -> tuple[tuple[int, int] | None, bool, bool]:
    """Locate `evidence_text` inside `report_text`.

    Returns:
        `(offsets, exact_substring, normalized_substring)` where `exact_substring`
        requires a verbatim character match in `report_text` (`len >= 3`), and
        `normalized_substring` allows case/whitespace normalization.
    """
    if not evidence_text or not isinstance(evidence_text, str):
        return None, False, False
    q_raw = evidence_text.strip()
    if len(q_raw) < 3:
        return None, False, False

    # 1. Verbatim exact substring check in report_text
    idx = report_text.find(q_raw)
    if idx >= 0:
        return (idx, idx + len(q_raw)), True, True

    # Also check trimming surrounding quotation marks if model wrapped quote in quotes
    q_unquoted = q_raw.strip("\"'“”")
    if len(q_unquoted) >= 3:
        idx_u = report_text.find(q_unquoted)
        if idx_u >= 0:
            return (idx_u, idx_u + len(q_unquoted)), True, True

    # 2. Case-insensitive / whitespace-flexible normalized substring check
    q_norm = normalize_report_text(q_unquoted)
    if len(q_norm) < 3:
        return None, False, False
    m_ci = re.search(re.escape(q_norm), report_text, re.I)
    if m_ci:
        return m_ci.span(), False, True

    tokens = [re.escape(tok) for tok in q_norm.split() if tok]
    if not tokens:
        return None, False, False
    flex_re = re.compile(r"[\s\r\n]+".join(tokens), re.I)
    m_flex = flex_re.search(report_text)
    if m_flex:
        return m_flex.span(), False, True

    return None, False, False


def _extract_balanced_json_candidates(raw_text: str) -> list[str]:
    """Extract fenced or brace-balanced JSON object substrings from raw LLM output."""
    candidates: list[str] = []
    for fence in _CODE_FENCE_RE.finditer(raw_text):
        inner = fence.group(1).strip()
        if inner:
            candidates.append(inner)
    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)

    # Scan for outermost balanced `{ ... }` blocks
    depth = 0
    start_idx: int | None = None
    in_str = False
    escape = False
    for i, ch in enumerate(raw_text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(raw_text[start_idx : i + 1])
                    start_idx = None
    return candidates


def _salvage_truncated_json(raw_text: str, field_names: list[str]) -> tuple[dict[str, Any] | None, list[str]]:
    """Recover completed top-level field objects from a truncated JSON response."""
    salvaged: dict[str, Any] = {}
    dups: list[str] = []
    for fname in field_names:
        pat = re.compile(rf'"{re.escape(fname)}"\s*:\s*(\{{[^{{}}]*\}})', re.S)
        matches = list(pat.finditer(raw_text))
        if len(matches) > 1:
            dups.append(fname)
        if matches:
            try:
                obj = json.loads(matches[-1].group(1))
                if isinstance(obj, dict):
                    salvaged[fname] = obj
            except json.JSONDecodeError:
                continue
    return (salvaged if salvaged else None), dups


def _parse_json_with_duplicates(text: str) -> tuple[dict[str, Any], list[str]]:
    """Parse JSON while recording any duplicate object keys."""
    duplicates: list[str] = []

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: dict[str, Any] = {}
        for k, v in pairs:
            if k in seen:
                duplicates.append(k)
            seen[k] = v
        return seen

    parsed = json.loads(text, object_pairs_hook=hook)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level JSON value is not an object")
    return parsed, duplicates


def normalize_status_and_value(
    field_name: str,
    raw_obj: Any,
    schema: SchemaSpec,
) -> tuple[ExtractionStatus, str | None, Any, Any, str | None, str | None, float | None, list[str]]:
    """Normalize raw field dict into `(status, raw_status, raw_val, norm_val, unit, evidence, conf, flags)`."""
    flags: list[str] = []
    spec = schema.fields[field_name]

    if not isinstance(raw_obj, dict):
        # Handle bare primitive fallback while flagging schema violation
        flags.append(f"{field_name}:non_object_field")
        if raw_obj is None or str(raw_obj).strip().lower() in _NOT_REPORTED_VALUE_SYNONYMS:
            return ExtractionStatus.NOT_REPORTED, str(raw_obj), raw_obj, None, None, None, None, flags
        raw_obj = {"status": "present", "value": raw_obj}

    raw_status_val = raw_obj.get("status")
    raw_status_str = str(raw_status_val).strip().lower() if raw_status_val is not None else None
    raw_val = raw_obj.get("value")
    raw_unit = raw_obj.get("unit")
    unit = str(raw_unit).strip().lower() if isinstance(raw_unit, str) and raw_unit.strip() else None
    evidence = raw_obj.get("evidence")
    if evidence is None:
        evidence = raw_obj.get("quote") or raw_obj.get("evidence_text")
    evidence_str = str(evidence).strip() if isinstance(evidence, str) and evidence.strip() else None

    conf_raw = raw_obj.get("confidence")
    conf: float | None = None
    if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool):
        conf = max(0.0, min(1.0, float(conf_raw)))

    # Map status via schema aliases (NEVER collapsing NOT_REPORTED with ABSENT)
    if raw_status_str in schema.status_aliases:
        status = schema.status_aliases[raw_status_str]
    elif raw_status_str in {"not reported", "not-reported", "n/a", "na", "null", "none", ""}:
        status = ExtractionStatus.NOT_REPORTED
    elif raw_status_str in {"negative", "uninvolved", "clear"} and spec.allow_absent:
        status = ExtractionStatus.ABSENT
    elif raw_status_str in {"positive", "involved", "identified"}:
        status = ExtractionStatus.PRESENT
    elif raw_status_str in {"equivocal", "suspicious"}:
        status = ExtractionStatus.INDETERMINATE
    else:
        if raw_status_str is not None:
            flags.append(f"{field_name}:invalid_status_enum:{raw_status_str}")
        status = ExtractionStatus.NOT_REPORTED

    # Value-level semantic hygiene without ever turning null/unknown into ABSENT
    val_low = str(raw_val).strip().lower() if raw_val is not None else ""
    if status == ExtractionStatus.PRESENT and (raw_val is None or val_low in _NOT_REPORTED_VALUE_SYNONYMS):
        flags.append(f"{field_name}:present_without_value")
        status = ExtractionStatus.NOT_REPORTED
        return status, raw_status_str, raw_val, None, None, evidence_str, conf, flags

    if status == ExtractionStatus.PRESENT and spec.allow_absent:
        if field_name == "lymph_nodes_positive" and val_low in {"0", "0.0"}:
            status = ExtractionStatus.ABSENT
            return status, raw_status_str, raw_val, 0, None, evidence_str, conf, flags
        if val_low in _NEGATIVE_VALUE_SYNONYMS or raw_val is False:
            status = ExtractionStatus.ABSENT
            norm_v = 0 if field_name == "lymph_nodes_positive" else None
            return status, raw_status_str, raw_val, norm_v, None, evidence_str, conf, flags

    if status in {ExtractionStatus.NOT_REPORTED, ExtractionStatus.INDETERMINATE, ExtractionStatus.CONFLICTING}:
        return status, raw_status_str, raw_val, None, None, evidence_str, conf, flags

    if status == ExtractionStatus.ABSENT:
        if not spec.allow_absent:
            flags.append(f"{field_name}:absent_not_allowed_for_field")
        norm_v = 0 if field_name == "lymph_nodes_positive" else None
        return status, raw_status_str, raw_val, norm_v, None, evidence_str, conf, flags

    # Normalize PRESENT value by field value_type
    norm_val = _normalize_present_value(field_name, raw_val, unit, spec.value_type, flags)
    norm_unit = "cm" if field_name == "tumor_size" and norm_val is not None else unit
    if norm_val is None:
        flags.append(f"{field_name}:unparseable_value")
    return status, raw_status_str, raw_val, norm_val, norm_unit, evidence_str, conf, flags


def _normalize_present_value(
    field_name: str,
    raw_val: Any,
    unit: str | None,
    value_type: str,
    flags: list[str],
) -> Any:
    """Normalize a PRESENT field value according to its schema type and clinical units."""
    if raw_val is None:
        return None
    if field_name == "tumor_size" or value_type in {"float_size", "numeric_measurement"}:
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            num = float(raw_val)
            u = (unit or "cm").lower()
            return round(num / 10.0 if u == "mm" else num, 2)
        s = str(raw_val).strip()
        # Handle multi-dimension strings like "2.4 x 1.8 cm" -> largest dimension
        dims = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
        if not dims:
            return None
        m_u = _SIZE_WITH_UNIT_RE.search(s)
        inferred_unit = (m_u.group(2).lower() if m_u else (unit or "cm").lower())
        largest = max(dims)
        return round(largest / 10.0 if inferred_unit == "mm" else largest, 2)

    if field_name in {"lymph_nodes_positive", "lymph_nodes_examined"} or value_type in {"integer", "integer_count"}:
        if isinstance(raw_val, bool):
            return None
        if isinstance(raw_val, (int, float)):
            return int(round(float(raw_val)))
        m_int = re.search(r"-?\d+", str(raw_val))
        return int(m_int.group(0)) if m_int else None

    s = re.sub(r"\s+", " ", str(raw_val)).strip()
    s_low = s.lower()

    if field_name == "margins":
        if s_low in _POSITIVE_MARGIN_SYNONYMS or "involv" in s_low or "positive" in s_low:
            return "involved"
        return s_low

    if field_name in {"lymphovascular_invasion", "perineural_invasion"}:
        if s_low in _POSITIVE_INVASION_SYNONYMS:
            return "present"
        return s_low

    if field_name == "laterality":
        for side in ("bilateral", "left", "right"):
            if re.search(rf"\b{side}\b", s_low):
                return side
        return s_low

    if field_name == "histologic_grade":
        g = canonical_value("histologic_grade", s)
        return g or grade_from_answer(s) or s_low

    if field_name == "pathologic_stage":
        cleaned = _STAGE_CLEAN_RE.sub("", s).strip().upper()
        # Exclude bare TNM strings without stage group if they start with PT/PN
        if cleaned and cleaned[0] in _ARABIC_STAGE_MAP:
            cleaned = _ARABIC_STAGE_MAP[cleaned[0]] + cleaned[1:]
        return cleaned or s.upper()

    return s


def parse_extraction_response(
    raw_text: str,
    *,
    report_text: str,
    schema: SchemaSpec,
    truncated: bool = False,
) -> tuple[ExtractionRecord, str | None]:
    """Parse raw model text into an `ExtractionRecord` + optional model error type."""
    candidates = _extract_balanced_json_candidates(raw_text)
    parsed_dict: dict[str, Any] | None = None
    duplicate_keys: list[str] = []
    parse_recovered = False

    for idx, cand in enumerate(candidates):
        try:
            parsed_dict, duplicate_keys = _parse_json_with_duplicates(cand)
            if idx > 0 or cand.strip() != raw_text.strip():
                parse_recovered = True
            break
        except Exception:
            continue

    if parsed_dict is None:
        salvaged, sal_dups = _salvage_truncated_json(raw_text, schema.field_names)
        if salvaged:
            parsed_dict = salvaged
            duplicate_keys = sal_dups
            parse_recovered = True

    if parsed_dict is None:
        empty_fields = {
            fname: ExtractedField(field_name=fname, status=ExtractionStatus.NOT_REPORTED)
            for fname in schema.field_names
        }
        err = "truncated" if truncated else "invalid_json"
        return (
            ExtractionRecord(
                fields=empty_fields,
                schema_valid=False,
                parse_recovered=False,
                missing_keys=list(schema.field_names),
                duplicate_keys=[],
                validation_flags=[f"parse_failed:{err}"],
            ),
            err,
        )

    # Unwrap accidental single-key wrapper like {"extraction": {...}}
    if len(parsed_dict) == 1:
        sole_val = next(iter(parsed_dict.values()))
        if isinstance(sole_val, dict) and any(k in sole_val for k in schema.field_names):
            parsed_dict = sole_val
            parse_recovered = True

    missing_keys = [fname for fname in schema.field_names if fname not in parsed_dict]
    all_flags: list[str] = []
    if duplicate_keys:
        all_flags.append(f"duplicate_keys:{','.join(sorted(set(duplicate_keys)))}")
    if missing_keys:
        all_flags.append(f"missing_keys:{len(missing_keys)}")

    fields_out: dict[str, ExtractedField] = {}
    for fname in schema.field_names:
        if fname not in parsed_dict:
            fields_out[fname] = ExtractedField(field_name=fname, status=ExtractionStatus.NOT_REPORTED)
            continue
        st, raw_st, raw_v, norm_v, unit, ev, conf, f_flags = normalize_status_and_value(
            fname, parsed_dict[fname], schema
        )
        all_flags.extend(f_flags)
        offsets, is_exact, is_norm = locate_evidence_span(report_text, ev)
        fields_out[fname] = ExtractedField(
            field_name=fname,
            status=st,
            raw_status=raw_st,
            raw_value=raw_v,
            normalized_value=norm_v,
            unit=unit,
            evidence_text=ev,
            evidence_offsets=offsets,
            exact_substring=is_exact,
            normalized_substring=is_norm,
            confidence=conf,
            calibrated=False,
        )

    schema_valid = (not missing_keys) and (not duplicate_keys) and (not all_flags) and (not truncated)
    err_type: str | None = None
    if truncated and missing_keys:
        err_type = "truncated"
    elif not schema_valid and (missing_keys or duplicate_keys or all_flags):
        err_type = "schema_error"

    return (
        ExtractionRecord(
            fields=fields_out,
            schema_valid=schema_valid,
            parse_recovered=parse_recovered,
            missing_keys=missing_keys,
            duplicate_keys=sorted(set(duplicate_keys)),
            validation_flags=all_flags,
        ),
        err_type,
    )


def canonicalize_for_match(field_name: str, field: ExtractedField) -> tuple[ExtractionStatus, Any]:
    """Return `(status, canonical_value)` for candidate clustering and gold evaluation."""
    st = field.status
    if st != ExtractionStatus.PRESENT:
        if st == ExtractionStatus.ABSENT and field_name == "lymph_nodes_positive":
            return st, 0
        return st, None

    val = field.normalized_value if field.normalized_value is not None else field.raw_value
    if val is None:
        return st, None
    if field_name == "tumor_size":
        try:
            return st, round(float(val), 2)
        except (TypeError, ValueError):
            return st, None
    if field_name in {"lymph_nodes_positive", "lymph_nodes_examined"}:
        try:
            return st, int(round(float(val)))
        except (TypeError, ValueError):
            return st, None
    if field_name == "histology":
        c = canonical_value("histology", val)
        return st, HISTOLOGY_SYNONYMS.get(c or "", c)
    if field_name == "histologic_grade":
        return st, canonical_value("histologic_grade", val)
    if field_name == "pathologic_stage":
        cleaned = _STAGE_CLEAN_RE.sub("", str(val)).strip().upper()
        return st, cleaned
    return st, canonical_value(field_name, val)


def fields_compatible(
    field_name: str,
    a: ExtractedField,
    b: ExtractedField,
    *,
    size_tolerance_cm: float = 0.15,
) -> bool:
    """Return True iff two candidate extractions agree on status and canonical value."""
    st_a, val_a = canonicalize_for_match(field_name, a)
    st_b, val_b = canonicalize_for_match(field_name, b)
    if st_a != st_b:
        return False
    if st_a != ExtractionStatus.PRESENT:
        return True
    if val_a is None or val_b is None:
        return False
    if field_name == "tumor_size":
        return abs(float(val_a) - float(val_b)) <= size_tolerance_cm
    return val_a == val_b


def fields_match_gold(
    field_name: str,
    pred: ExtractedField,
    gold: ExtractedField,
    *,
    size_tolerance_cm: float = 0.15,
    strict_raw: bool = False,
) -> tuple[bool, bool]:
    """Compare `pred` against `gold` returning `(status_match, full_field_match)`."""
    status_ok = pred.status == gold.status
    if not status_ok:
        return False, False
    if gold.status != ExtractionStatus.PRESENT:
        return True, True
    if strict_raw:
        p_raw = pred.normalized_value if field_name == "tumor_size" else pred.raw_value
        g_raw = gold.normalized_value if field_name == "tumor_size" else gold.raw_value
        if p_raw is None or g_raw is None:
            return True, False
        if field_name == "tumor_size":
            try:
                return True, abs(float(p_raw) - float(g_raw)) <= size_tolerance_cm
            except (TypeError, ValueError):
                return True, False
        return True, str(p_raw).strip().lower() == str(g_raw).strip().lower()

    return True, fields_compatible(field_name, pred, gold, size_tolerance_cm=size_tolerance_cm)
