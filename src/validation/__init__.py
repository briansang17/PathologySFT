"""Deterministic JSON schema validation, unit normalization, and evidence verification."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from data.schema import PathologyExtraction
from verification.verifier import verify_extraction_bundle, verify_field_extraction

_SIZE_RE = re.compile(r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mm|millimeters?|cm|centimeters?)\b", re.I)


def normalize_measurement_cm(raw: Any) -> float | None:
    """Normalize a tumor-size measurement string or number to centimeters.

    Treats 24 mm and 2.4 cm as clinically equivalent (returns 2.4).
    Bare numbers are assumed centimeters unless explicitly tagged as mm.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return round(float(raw), 4)
    text = str(raw).strip()
    if not text:
        return None
    m = _SIZE_RE.search(text)
    if m:
        val = float(m.group("val"))
        unit = m.group("unit").lower()
        if unit.startswith("m"):
            val = val / 10.0
        return round(val, 4)
    bare = re.search(r"\b(\d+(?:\.\d+)?)\b", text)
    if bare:
        return round(float(bare.group(1)), 4)
    return None


def measurements_equivalent(a: Any, b: Any, tol_cm: float = 0.05) -> bool:
    """Return True if two measurements represent the same size within tolerance (default 0.05 cm)."""
    va = normalize_measurement_cm(a)
    vb = normalize_measurement_cm(b)
    if va is None or vb is None:
        return False
    return abs(va - vb) <= tol_cm


def validate_extraction_json(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate a candidate extraction dictionary against the Pydantic PathologyExtraction schema."""
    try:
        PathologyExtraction.model_validate(payload)
        return True, []
    except ValidationError as exc:
        return False, [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]


__all__ = [
    "measurements_equivalent",
    "normalize_measurement_cm",
    "validate_extraction_json",
    "verify_extraction_bundle",
    "verify_field_extraction",
]
