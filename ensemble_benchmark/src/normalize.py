"""Deterministic normalization & strict JSON parsing for PathologySFT ensemble benchmark.

Preserves four strictly distinct statuses:
  - present
  - absent
  - unknown  (not reported; NEVER collapsed to absent)
  - indeterminate  (equivocal / conflicting; NEVER collapsed to absent or unknown)

Reuses canonical histology synonym & grade rules from src/evaluation/eval_v3.py.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .prompts import SCORED_FIELDS

VALID_STATUSES = frozenset({"present", "absent", "unknown", "indeterminate"})

STATUS_SYNONYMS: dict[str, str] = {
    "present": "present",
    "positive": "present",
    "pos": "present",
    "involved": "present",
    "identified": "present",
    "detected": "present",
    "explicit": "present",
    "yes": "present",
    "true": "present",
    "absent": "absent",
    "negative": "absent",
    "neg": "absent",
    "uninvolved": "absent",
    "not identified": "absent",
    "not_identified": "absent",
    "none": "absent",
    "no": "absent",
    "false": "absent",
    "unknown": "unknown",
    "not reported": "unknown",
    "not_reported": "unknown",
    "not mentioned": "unknown",
    "not_mentioned": "unknown",
    "not stated": "unknown",
    "not_stated": "unknown",
    "unreported": "unknown",
    "n/r": "unknown",
    "missing": "unknown",
    "null": "unknown",
    "not applicable": "unknown",
    "not_applicable": "unknown",
    "indeterminate": "indeterminate",
    "equivocal": "indeterminate",
    "ambiguous": "indeterminate",
    "conflicting": "indeterminate",
    "cannot be determined": "indeterminate",
    "cannot_be_determined": "indeterminate",
    "suspicious": "indeterminate",
    "uncertain": "indeterminate",
}

HISTOLOGY_SYNONYMS: dict[str, str] = {
    "invasive ductal carcinoma": "invasive carcinoma no special type",
    "infiltrating ductal carcinoma": "invasive carcinoma no special type",
    "invasive carcinoma of no special type": "invasive carcinoma no special type",
    "invasive carcinoma no special type": "invasive carcinoma no special type",
    "invasive carcinoma, no special type": "invasive carcinoma no special type",
    "invasive carcinoma nst": "invasive carcinoma no special type",
    "idc": "invasive carcinoma no special type",
    "hcc": "hepatocellular carcinoma",
    "scc": "squamous cell carcinoma",
    "adeno": "adenocarcinoma",
}

GRADE_WORDS: dict[str, int] = {
    "well": 1,
    "low": 1,
    "moderately": 2,
    "moderate": 2,
    "intermediate": 2,
    "poorly": 3,
    "high": 3,
    "undifferentiated": 4,
    "anaplastic": 4,
}

ROMAN_TO_INT: dict[str, str] = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}

STAGE_ORDER: dict[str, int] = {
    "0": 0,
    "I": 10, "IA": 11, "IA1": 11, "IA2": 11, "IA3": 11, "IB": 12, "IC": 13,
    "II": 20, "IIA": 21, "IIB": 22, "IIC": 23,
    "III": 30, "IIIA": 31, "IIIB": 32, "IIIC": 33, "IIID": 34,
    "IV": 40, "IVA": 41, "IVB": 42, "IVC": 43,
}

POLARITY_FIELDS = frozenset({"lymphovascular_invasion", "perineural_invasion", "margins"})
COUNT_FIELDS = frozenset({"lymph_nodes_positive", "lymph_nodes_examined"})
NUMERIC_FIELDS = frozenset({"tumor_size"})
CATEGORICAL_FIELDS = frozenset({"histologic_grade", "histology", "laterality", "pathologic_stage"})

STATUS_PRECEDENCE_MULTI_SPECIMEN = {
    "present": 3,
    "indeterminate": 2,
    "absent": 1,
    "unknown": 0,
}


@dataclass(frozen=True)
class NormalizedField:
    status: str  # present | absent | unknown | indeterminate | invalid
    value: str | int | float | None
    unit: str | None = None
    raw_value: Any = None
    evidence: str | None = None

    def vote_key(self, field: str) -> tuple[str, str]:
        """Hashable canonical key used for voting & exact disagreement checks."""
        if self.status == "invalid":
            return ("invalid", "__INVALID__")
        if self.status == "unknown":
            return ("unknown", "")
        if field in POLARITY_FIELDS:
            return (self.status, "")
        if self.status == "indeterminate" and self.value is None:
            return ("indeterminate", "")
        if field in NUMERIC_FIELDS and isinstance(self.value, (int, float)):
            return (self.status, f"{float(self.value):.2f}")
        return (self.status, "" if self.value is None else str(self.value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "value": self.value,
            "unit": self.unit,
            "evidence": self.evidence,
        }


def normalize_status(raw_status: Any) -> str | None:
    if raw_status is None:
        return "unknown"
    s = re.sub(r"\s+", " ", str(raw_status).strip().lower())
    if s == "":
        return "unknown"
    return STATUS_SYNONYMS.get(s)


def _clean_text(value: Any) -> str:
    s = str(value).strip().lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:")


def normalize_grade(raw: Any) -> str | None:
    if raw is None:
        return None
    s = _clean_text(raw)
    if not s:
        return None
    words = re.findall(r"\b(well|low|moderately|moderate|intermediate|poorly|high|undifferentiated|anaplastic)\b", s)
    if words:
        return str(max(GRADE_WORDS[w] for w in words))
    m = re.search(r"\b(?:grade|g)?\s*([1-4]|iv|iii|ii|i)\b", s)
    if m:
        tok = m.group(1)
        return ROMAN_TO_INT.get(tok, tok)
    return s


def normalize_laterality(raw: Any) -> str | None:
    if raw is None:
        return None
    s = _clean_text(raw)
    if not s:
        return None
    has_left = bool(re.search(r"\bleft\b|\blt\b", s))
    has_right = bool(re.search(r"\bright\b|\brt\b", s))
    if "bilateral" in s or (has_left and has_right):
        return "bilateral"
    if has_left:
        return "left"
    if has_right:
        return "right"
    return s


def normalize_histology(raw: Any) -> str | None:
    if raw is None:
        return None
    s = _clean_text(raw)
    if not s:
        return None
    return HISTOLOGY_SYNONYMS.get(s, s)


def normalize_stage(raw: Any) -> str | None:
    if raw is None:
        return None
    s = re.sub(r"\s+", "", str(raw).upper())
    s = re.sub(r"^STAGE", "", s)
    s = re.sub(r"^P(?=I|V|0)", "", s)
    s = s.strip(".,;:")
    return s if s else None


def normalize_tumor_size_cm(raw: Any, unit: str | None = None) -> tuple[float | None, str | None]:
    """Normalize tumor size to cm. Handles lists by taking largest primary dimension."""
    if raw is None:
        return None, None
    if isinstance(raw, list):
        vals = []
        for item in raw:
            if isinstance(item, dict):
                v, _ = normalize_tumor_size_cm(item.get("value"), item.get("unit") or unit)
            else:
                v, _ = normalize_tumor_size_cm(item, unit)
            if v is not None:
                vals.append(v)
        return (round(max(vals), 4), "cm") if vals else (None, None)

    u = (unit or "").strip().lower()
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if u == "mm":
            return round(val / 10.0, 4), "cm"
        return round(val, 4), "cm"

    s = str(raw).strip().lower()
    if not s:
        return None, None
    # Detect explicit units in string; prefer string unit if present.
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(mm|cm|m)?", s)
    if not matches:
        return None, None
    parsed_cm: list[float] = []
    for num_str, tok_u in matches:
        v = float(num_str)
        eff_u = tok_u or u
        if eff_u == "mm":
            v = v / 10.0
        elif eff_u == "m":
            v = v * 100.0
        parsed_cm.append(v)
    return round(max(parsed_cm), 4), "cm"


def normalize_int_count(raw: Any) -> int | None:
    """Normalize integer lymph node count. Sums lists (multiple nodal stations)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, list):
        vals = [normalize_int_count(x) for x in raw]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if isinstance(raw, float):
        return int(round(raw)) if raw >= 0 and abs(raw - round(raw)) < 1e-6 else None
    s = str(raw).strip()
    m = re.search(r"\b(\d+)\b", s)
    return int(m.group(1)) if m else None


def normalize_field_entry(field: str, entry: Any) -> NormalizedField:
    """Normalize a single predicted or gold field entry into a NormalizedField."""
    if entry is None:
        return NormalizedField(status="unknown", value=None, unit=None, raw_value=None)

    if isinstance(entry, dict):
        # Support multi-specimen list wrapped in dict or plain dict
        if "specimens" in entry and isinstance(entry["specimens"], list):
            return merge_multi_specimen(field, [normalize_field_entry(field, x) for x in entry["specimens"]])
        raw_status = entry.get("status")
        raw_val = entry.get("value")
        raw_unit = entry.get("unit")
        evidence = entry.get("evidence") or entry.get("quotation")
        if raw_status is None:
            # Infer only when value is unambiguously present vs null
            status = "unknown" if raw_val is None else "present"
        else:
            status = normalize_status(raw_status)
            if status is None:
                return NormalizedField(status="invalid", value=None, raw_value=entry, evidence=evidence)
    elif isinstance(entry, list):
        return merge_multi_specimen(field, [normalize_field_entry(field, x) for x in entry])
    else:
        raw_val = entry
        raw_unit = None
        evidence = None
        st = normalize_status(entry)
        if field in POLARITY_FIELDS and st is not None:
            return NormalizedField(status=st, value=("present" if st == "present" else None), raw_value=entry)
        status = "present"

    if status == "unknown":
        return NormalizedField(status="unknown", value=None, unit=None, raw_value=raw_val, evidence=None)

    if status == "indeterminate":
        return NormalizedField(status="indeterminate", value=None, unit=None, raw_value=raw_val, evidence=evidence)

    if field in POLARITY_FIELDS:
        # Preserve status strictly: present or absent
        val = "present" if status == "present" else None
        return NormalizedField(status=status, value=val, unit=None, raw_value=raw_val, evidence=evidence)

    if field == "lymph_nodes_positive":
        n = normalize_int_count(raw_val)
        if n is None:
            if status == "absent":
                return NormalizedField(status="absent", value=0, unit=None, raw_value=raw_val, evidence=evidence)
            return NormalizedField(status="invalid", value=None, unit=None, raw_value=raw_val, evidence=evidence)
        if n == 0:
            return NormalizedField(status="absent", value=0, unit=None, raw_value=raw_val, evidence=evidence)
        return NormalizedField(status="present", value=n, unit=None, raw_value=raw_val, evidence=evidence)

    if field == "lymph_nodes_examined":
        n = normalize_int_count(raw_val)
        if n is None:
            if status == "absent":
                return NormalizedField(status="absent", value=0, unit=None, raw_value=raw_val, evidence=evidence)
            return NormalizedField(status="invalid", value=None, unit=None, raw_value=raw_val, evidence=evidence)
        return NormalizedField(status=("absent" if n == 0 else "present"), value=n, unit=None, raw_value=raw_val, evidence=evidence)

    if field == "tumor_size":
        cm, u = normalize_tumor_size_cm(raw_val, raw_unit)
        if cm is None:
            return NormalizedField(status="invalid", value=None, unit=None, raw_value=raw_val, evidence=evidence)
        return NormalizedField(status="present", value=cm, unit=u, raw_value=raw_val, evidence=evidence)

    if field == "histologic_grade":
        g = normalize_grade(raw_val)
        if g is None:
            return NormalizedField(status="invalid", value=None, unit=None, raw_value=raw_val, evidence=evidence)
        return NormalizedField(status="present", value=g, unit=None, raw_value=raw_val, evidence=evidence)

    if field == "laterality":
        lat = normalize_laterality(raw_val)
        if lat is None:
            return NormalizedField(status="invalid", value=None, unit=None, raw_value=raw_val, evidence=evidence)
        return NormalizedField(status="present", value=lat, unit=None, raw_value=raw_val, evidence=evidence)

    if field == "histology":
        h = normalize_histology(raw_val)
        if h is None:
            return NormalizedField(status="invalid", value=None, unit=None, raw_value=raw_val, evidence=evidence)
        return NormalizedField(status="present", value=h, unit=None, raw_value=raw_val, evidence=evidence)

    if field == "pathologic_stage":
        stg = normalize_stage(raw_val)
        if stg is None:
            return NormalizedField(status="invalid", value=None, unit=None, raw_value=raw_val, evidence=evidence)
        return NormalizedField(status="present", value=stg, unit=None, raw_value=raw_val, evidence=evidence)

    return NormalizedField(status=status, value=raw_val, unit=raw_unit, raw_value=raw_val, evidence=evidence)


def merge_multi_specimen(field: str, items: list[NormalizedField]) -> NormalizedField:
    """Deterministic aggregation when a model returns multiple specimens/tumors for one field."""
    valid = [x for x in items if x.status != "invalid"]
    if not valid:
        return NormalizedField(status="unknown", value=None)

    if field in POLARITY_FIELDS:
        best = max(valid, key=lambda x: STATUS_PRECEDENCE_MULTI_SPECIMEN.get(x.status, 0))
        return best

    present = [x for x in valid if x.status == "present" and x.value is not None]
    if not present:
        best = max(valid, key=lambda x: STATUS_PRECEDENCE_MULTI_SPECIMEN.get(x.status, 0))
        return best

    if field == "tumor_size":
        vals = [float(x.value) for x in present]
        return NormalizedField(status="present", value=round(max(vals), 4), unit="cm")

    if field in COUNT_FIELDS:
        total = sum(int(x.value) for x in present)
        if field == "lymph_nodes_positive" and total == 0:
            return NormalizedField(status="absent", value=0)
        return NormalizedField(status="present", value=total)

    if field == "histologic_grade":
        def _gkey(x: NormalizedField) -> int:
            try:
                return int(str(x.value))
            except ValueError:
                return 0
        best = max(present, key=_gkey)
        return best

    if field == "laterality":
        vals = {str(x.value) for x in present}
        if "bilateral" in vals or ("left" in vals and "right" in vals):
            return NormalizedField(status="present", value="bilateral")
        return present[0]

    if field == "pathologic_stage":
        best = max(present, key=lambda x: STAGE_ORDER.get(str(x.value), -1))
        return best

    # histology: deterministic sorted pick among non-null
    return min(present, key=lambda x: str(x.value))


def parse_strict_json(raw_text: str) -> tuple[bool, dict[str, NormalizedField], str | None]:
    """Strictly parse a model generation as a JSON object containing the 10 scored fields.

    Returns (is_valid, normalized_fields, error_reason).
    Invalid JSON is never silently coerced to unknown; all fields are marked status="invalid".
    """
    invalid_map = {f: NormalizedField(status="invalid", value=None) for f in SCORED_FIELDS}
    if not isinstance(raw_text, str) or not raw_text.strip():
        return False, invalid_map, "empty_output"

    text = raw_text.strip()
    # Allow stripping a single outer markdown code fence ONLY if the inner text is strict JSON
    # — wait: prompt forbids fences, so keep strict: require object braces directly.
    if not (text.startswith("{") and text.endswith("}")):
        return False, invalid_map, "not_pure_json_object"

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, invalid_map, f"json_decode_error:{exc.msg}"

    if not isinstance(obj, dict):
        return False, invalid_map, "top_level_not_object"

    missing_keys = [f for f in SCORED_FIELDS if f not in obj]
    if missing_keys:
        return False, invalid_map, f"missing_keys:{','.join(missing_keys)}"

    parsed: dict[str, NormalizedField] = {}
    for f in SCORED_FIELDS:
        nf = normalize_field_entry(f, obj[f])
        if nf.status == "invalid":
            return False, invalid_map, f"invalid_field_entry:{f}"
        parsed[f] = nf

    return True, parsed, None


def normalize_gold_record(gold_dict: dict[str, Any]) -> dict[str, NormalizedField]:
    """Normalize a TCGA-242 gold record dict (from eval_v3/narrative_tasks)."""
    return {f: normalize_field_entry(f, gold_dict.get(f)) for f in SCORED_FIELDS}
