"""Deterministic category and unit normalization rules.

Every normalization rule is pure, testable, and avoids silently inventing values.
"""

from __future__ import annotations

import re
from typing import Any, Optional

_ROMAN_TO_G = {"i": "G1", "ii": "G2", "iii": "G3", "iv": "G4"}

_HISTOLOGY_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\binvasive\s+ductal\s+carcinoma\b|\binfiltrating\s+duct(?:al)?\s+carcinoma\b", re.I), "invasive_ductal_carcinoma"),
    (re.compile(r"\binvasive\s+lobular\s+carcinoma\b|\binfiltrating\s+lobular\s+carcinoma\b", re.I), "invasive_lobular_carcinoma"),
    (re.compile(r"\bductal\s+carcinoma\s+in\s+situ\b|\bdcis\b", re.I), "ductal_carcinoma_in_situ"),
    (re.compile(r"\bclear\s+cell\b.*\brenal\s+cell\s+carcinoma\b|\bconventional\s*\(?\s*clear\s+cell\s*\)?", re.I), "clear_cell_renal_cell_carcinoma"),
    (re.compile(r"\bpapillary\s+renal\s+cell\s+carcinoma\b", re.I), "papillary_renal_cell_carcinoma"),
    (re.compile(r"\bchromophobe\s+renal\s+cell\s+carcinoma\b", re.I), "chromophobe_renal_cell_carcinoma"),
    (re.compile(r"\bpapillary\s+thyroid\s+carcinoma\b", re.I), "papillary_thyroid_carcinoma"),
    (re.compile(r"\bfollicular\s+carcinoma\b", re.I), "follicular_carcinoma"),
    (re.compile(r"\bsquamous\s+cell\s+carcinoma\b", re.I), "squamous_cell_carcinoma"),
    (re.compile(r"\bhepatocellular\s+carcinoma\b", re.I), "hepatocellular_carcinoma"),
    (re.compile(r"\burothelial\s+carcinoma\b|\btransitional\s+cell\s+carcinoma\b", re.I), "urothelial_carcinoma"),
    (re.compile(r"\bendometrioid\s+(?:adeno)?carcinoma\b", re.I), "endometrioid_carcinoma"),
    (re.compile(r"\bserous\s+(?:adeno)?carcinoma\b", re.I), "serous_carcinoma"),
    (re.compile(r"\badeno(?:squamous\s+)?carcinoma\b", re.I), "adenocarcinoma"),
    (re.compile(r"\bglioblastoma\b|\bgbm\b", re.I), "glioblastoma"),
    (re.compile(r"\boligodendroglioma\b", re.I), "oligodendroglioma"),
    (re.compile(r"\bastrocytoma\b", re.I), "astrocytoma"),
    (re.compile(r"\bmelanoma\b", re.I), "melanoma"),
    (re.compile(r"\bsarcoma\b", re.I), "sarcoma"),
    (re.compile(r"\blymphoma\b", re.I), "lymphoma"),
]


def convert_length(value: float, from_unit: str, to_unit: str) -> float:
    """Convert numeric tumor measurements strictly between mm and cm."""
    u_from = from_unit.strip().lower().rstrip(".")
    u_to = to_unit.strip().lower().rstrip(".")
    if u_from in ("millimeter", "millimeters"):
        u_from = "mm"
    elif u_from in ("centimeter", "centimeters"):
        u_from = "cm"
    if u_to in ("millimeter", "millimeters"):
        u_to = "mm"
    elif u_to in ("centimeter", "centimeters"):
        u_to = "cm"
    if u_from == u_to:
        return round(float(value), 4)
    if u_from == "mm" and u_to == "cm":
        return round(float(value) / 10.0, 4)
    if u_from == "cm" and u_to == "mm":
        return round(float(value) * 10.0, 4)
    raise ValueError(f"Unsupported length conversion: {from_unit!r} -> {to_unit!r}")


def normalize_grade(raw: str | int | None) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    low = s.lower()
    if re.search(r"\b(?:gx|cannot be assessed|indeterminate|not assessed)\b", low):
        return "GX"
    m = re.search(r"\bg\s*([1-4])\b", low)
    if m:
        return f"G{m.group(1)}"
    m = re.search(r"\b(?:grade|fuhrman(?:\s+nuclear)?(?:\s+grade)?|nottingham(?:\s+grade)?)\s*(?:is\s*)?(iv|iii|ii|i|[1-4])(?:\s*/\s*(?:3|4|iii|iv))?\b", low)
    if m:
        tok = m.group(1)
        return _ROMAN_TO_G.get(tok, f"G{tok}")
    if "well differentiated" in low or "low grade" in low:
        return "G1"
    if "moderately differentiated" in low or "intermediate grade" in low:
        return "G2"
    if "poorly differentiated" in low or "high grade" in low:
        return "G3"
    if "undifferentiated" in low or "anaplastic" in low:
        return "G4"
    if s in {"G1", "G2", "G3", "G4", "GX"}:
        return s
    if re.fullmatch(r"[1-4]", s):
        return f"G{s}"
    if low in _ROMAN_TO_G:
        return _ROMAN_TO_G[low]
    return None


def normalize_margin(raw: str | None) -> Optional[str]:
    if raw is None:
        return None
    low = raw.strip().lower()
    if not low:
        return None
    if low in {"negative", "positive", "close", "indeterminate"}:
        return low
    if any(p in low for p in ("free of tumor", "uninvolved", "negative for tumor", "benign margin", "no tumor at", "clear", "negative")):
        return "negative"
    if any(p in low for p in ("involved", "positive for tumor", "tumor cells are present", "tumor present at", "positive")):
        return "positive"
    if "close" in low:
        return "close"
    if any(p in low for p in ("indeterminate", "cannot be assessed", "equivocal")):
        return "indeterminate"
    return None


def normalize_binary(raw: str | bool | None) -> Optional[str]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "present" if raw else "absent"
    low = str(raw).strip().lower()
    if not low:
        return None
    if low in {"present", "positive", "identified", "yes", "true", "detected"}:
        return "present"
    if low in {"absent", "negative", "not identified", "no", "false", "none", "none identified"}:
        return "absent"
    return None


def normalize_ln_status(raw: str | None) -> Optional[str]:
    if raw is None:
        return None
    low = raw.strip().lower()
    if not low:
        return None
    if low in {"positive", "negative", "not_identified", "indeterminate"}:
        return low
    if any(p in low for p in ("not identified", "no lymph nodes", "none submitted", "not sampled")):
        return "not_identified"
    if any(p in low for p in ("positive", "metastatic", "involved", "metastasis present")):
        return "positive"
    if any(p in low for p in ("negative", "uninvolved", "free of tumor", "no metastatic", "no tumor")):
        return "negative"
    if any(p in low for p in ("indeterminate", "equivocal", "cannot be assessed")):
        return "indeterminate"
    return None


def normalize_histology(raw: str | None) -> Optional[str]:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    for pat, label in _HISTOLOGY_ALIASES:
        if pat.search(s):
            return label
    cleaned = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return cleaned or None


def normalize_tnm(raw: str | None, axis: Optional[str] = None) -> Optional[str]:
    if raw is None:
        return None
    s = re.sub(r"\s+", "", raw.strip())
    if not s:
        return None
    m = re.search(r"([py]?[TNM])(is|[0-4X](?:mi|[a-d])?)", s, re.IGNORECASE)
    if not m:
        return None
    prefix_raw = m.group(1).lower()
    code_raw = m.group(2)
    letter = prefix_raw[-1].upper()
    if axis and letter != axis.upper():
        return None
    if code_raw.lower() == "is":
        code = "is"
    elif code_raw.lower() == "x":
        code = "X"
    elif code_raw.lower().endswith("mi"):
        code = code_raw[:-2] + "mi"
    else:
        code = code_raw[0] + code_raw[1:].lower()
    return f"p{letter}{code}"


_NUM_UNIT_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(mm|cm|millimeters?|centimeters?)?\s*$", re.I)


def _parse_numeric(value: Any, unit: Optional[str]) -> tuple[Optional[float], Optional[str]]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), unit
    s = str(value).strip()
    m = _NUM_UNIT_RE.match(s)
    if not m:
        return None, unit
    num = float(m.group(1))
    inferred_unit = m.group(2).lower() if m.group(2) else unit
    return num, inferred_unit


def normalize_value(rule: str, value: Any, unit: Optional[str] = None) -> tuple[Any, Optional[str]]:
    """Dispatch normalization rule by ontology spec name."""
    if value is None:
        return None, unit
    if rule == "length_to_cm":
        num, eff_unit = _parse_numeric(value, unit)
        if num is None:
            return None, unit
        if eff_unit:
            try:
                return convert_length(num, eff_unit, "cm"), "cm"
            except ValueError:
                return num, eff_unit
        return num, unit
    if rule == "length_to_mm":
        num, eff_unit = _parse_numeric(value, unit)
        if num is None:
            return None, unit
        if eff_unit:
            try:
                return convert_length(num, eff_unit, "mm"), "mm"
            except ValueError:
                return num, eff_unit
        return num, unit
    if rule == "integer_count":
        num, _ = _parse_numeric(value, unit)
        if num is None:
            return None, "count"
        return int(round(num)), "count"
    if rule == "grade_to_g_scale":
        return normalize_grade(value), unit
    if rule == "margin_alias":
        return normalize_margin(str(value)), unit
    if rule == "binary_presence":
        return normalize_binary(value), unit
    if rule == "ln_status_alias":
        return normalize_ln_status(str(value)), unit
    if rule == "histology_alias":
        return normalize_histology(str(value)), unit
    if rule == "tnm_stage_normalize":
        return normalize_tnm(str(value)), unit
    if rule == "lowercase_strip":
        return str(value).strip().lower(), unit
    if rule == "uppercase_strip":
        return str(value).strip().upper(), unit
    return value, unit
