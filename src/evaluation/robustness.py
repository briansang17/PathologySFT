"""Text perturbations used to test extraction stability.

These checks score the deterministic extractor. The same perturbed reports can
be sent to a model later; this module does not call one.
"""

import re

from data.extract import extract_report
from data.schema import FIELD_NAMES


def abbreviate_invasion(text: str) -> str:
    """Replace the long invasion phrases with LVI and PNI."""
    updated = re.sub(r"lymph[oa]?[\s.\-]*vascular invasion|lymph[\s.\-]+vascular invasion", "LVI", text, flags=re.I)
    updated = re.sub(r"perineural invasion", "PNI", updated, flags=re.I)
    return updated


def expand_invasion(text: str) -> str:
    """Replace LVI and PNI abbreviations with the long phrases."""
    updated = re.sub(r"\bLVI\b", "lymphovascular invasion", text)
    updated = re.sub(r"\bPNI\b", "perineural invasion", updated)
    return updated


def drop_section(text: str, header: str = "FINAL DIAGNOSIS") -> str:
    """Remove a headed section when that header is present."""
    pattern = re.compile(rf"(?is){re.escape(header)}\s*:.*?(?=\n[A-Z][A-Z /]{{3,}}\s*:|\Z)")
    return pattern.sub("", text).strip()


def swap_size_unit(text: str) -> str:
    """Convert explicit cm measurements to mm and mm measurements to cm."""

    def cm_to_mm(match: re.Match) -> str:
        value = float(match.group(1)) * 10
        rendered = f"{value:g}"
        return f"{rendered} mm"

    def mm_to_cm(match: re.Match) -> str:
        value = float(match.group(1)) / 10
        rendered = f"{value:g}"
        return f"{rendered} cm"

    # Convert cm first using a placeholder so the new mm values are not converted back.
    updated = re.sub(r"(\d+(?:\.\d+)?)\s*cm\b", lambda m: cm_to_mm(m).replace(" mm", " MM"), text, flags=re.I)
    updated = re.sub(r"(\d+(?:\.\d+)?)\s*mm\b", mm_to_cm, updated, flags=re.I)
    return updated.replace(" MM", " mm")


def reflow(text: str) -> str:
    """Change spacing and header case without changing tokens."""
    updated = re.sub(r"[ ]{2,}", " ", text)
    updated = updated.replace("FINAL DIAGNOSIS", "Final Diagnosis")
    updated = updated.replace("DIAGNOSIS", "Diagnosis")
    return updated


def status_map(text: str) -> dict[str, str]:
    """Extract status labels for every schema field."""
    extraction, _rules = extract_report(text)
    payload = extraction.model_dump(mode="json")
    return {name: payload[name]["status"] + "|" + str(payload[name].get("value")) for name in FIELD_NAMES}


def compare_perturbation(text: str, perturbed: str, ignore: set[str] | None = None) -> dict:
    """Compare field labels before and after a perturbation."""
    ignore = ignore or set()
    before = status_map(text)
    after = status_map(perturbed)
    changed = [name for name in FIELD_NAMES if name not in ignore and before[name] != after[name]]
    return {"changed_fields": changed, "stable": not changed, "before": before, "after": after}
