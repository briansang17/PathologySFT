"""Plain-text harness artifact loading, rendering, patching, and diffing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import yaml

from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import PreprocessedReport
from harness2_pathology.contracts import HarnessArtifact

_DEFAULT_SEED_PATH = Path(__file__).parent / "defaults" / "seed_harness.yaml"
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)

EDITABLE_FIELDS = (
    "instructions",
    "section_priorities",
    "max_report_chars",
    "json_repair_retry",
    "downgrade_unverified_evidence",
    "max_tokens",
)


def load_harness(path: Optional[Path] = None) -> HarnessArtifact:
    target = path or _DEFAULT_SEED_PATH
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return HarnessArtifact.model_validate(data)


def save_harness(harness: HarnessArtifact, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(harness.model_dump(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def render_report_context(report: PreprocessedReport, harness: HarnessArtifact) -> str:
    """Order detected sections by harness priority and fit within max_report_chars.

    Preserves verbatim substrings from report.original_text inside each section.
    """
    sections = getattr(report, "sections", None) or []
    if not sections:
        return report.original_text[: harness.max_report_chars]

    priority = {name.lower(): idx for idx, name in enumerate(harness.section_priorities)}
    ordered = sorted(
        sections,
        key=lambda s: (priority.get(str(getattr(s, "name", "")).lower(), 999), getattr(s, "start", 0)),
    )

    chunks: list[str] = []
    remaining = harness.max_report_chars
    for sec in ordered:
        text = str(getattr(sec, "text", "") or "").strip()
        if not text:
            continue
        header = str(getattr(sec, "name", "section")).upper()
        block = f"[{header}]\n{text}\n"
        if len(block) <= remaining:
            chunks.append(block)
            remaining -= len(block)
        elif remaining > 120:
            chunks.append(block[:remaining])
            remaining = 0
            break
    if not chunks:
        return report.original_text[: harness.max_report_chars]
    return "\n".join(chunks).strip()


def build_extraction_prompt(
    report: PreprocessedReport,
    schema: OntologySchema,
    harness: HarnessArtifact,
) -> str:
    full_schema = schema.to_prompt_schema()
    sub_schema = {k: full_schema[k] for k in harness.target_variables if k in full_schema}
    schema_json = json.dumps(sub_schema, indent=2)
    report_text = render_report_context(report, harness)
    return (
        f"{harness.instructions.strip()}\n\n"
        f"TARGET SCHEMA ({schema.schema_id} v{schema.version}):\n{schema_json}\n\n"
        f"PATHOLOGY REPORT:\n\"\"\"\n{report_text}\n\"\"\"\n\n"
        f"JSON OUTPUT:"
    )


def build_json_repair_prompt(raw_output: str, target_variables: list[str]) -> str:
    keys = json.dumps(target_variables)
    return (
        "Fix the text below into a SINGLE valid JSON object.\n"
        f"Use only these top-level keys: {keys}.\n"
        "Each value must be an object with keys: value, unit, status, evidence.\n"
        "Output ONLY valid JSON, nothing else.\n\n"
        f"BROKEN OUTPUT:\n{raw_output[:2500]}\n\n"
        "VALID JSON:"
    )


def parse_json_object(raw_output: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if not raw_output or not raw_output.strip():
        return None, "empty_output"
    text = raw_output.strip()
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json:{exc.msg}"
    if not isinstance(parsed, dict):
        return None, "json_not_object"
    return parsed, None


def diff_harnesses(base: HarnessArtifact, cand: HarnessArtifact) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for field in EDITABLE_FIELDS:
        old = getattr(base, field)
        new = getattr(cand, field)
        if old != new:
            if field == "instructions":
                diff[field] = {
                    "old_chars": len(old),
                    "new_chars": len(new),
                    "old_preview": old[:120],
                    "new_preview": new[:120],
                }
            else:
                diff[field] = {"old": old, "new": new}
    return diff


def apply_harness_patch(
    base: HarnessArtifact,
    patch: dict[str, Any],
    *,
    name: str,
) -> tuple[Optional[HarnessArtifact], Optional[str]]:
    """Safely validate and apply an editor SLM patch to create a candidate harness."""
    updates: dict[str, Any] = {}
    for key, val in patch.items():
        if key not in EDITABLE_FIELDS:
            continue
        if key == "instructions" and isinstance(val, str) and len(val.strip()) >= 40:
            updates[key] = val.strip()
        elif key == "max_report_chars" and isinstance(val, (int, float)):
            updates[key] = max(400, min(16000, int(val)))
        elif key == "max_tokens" and isinstance(val, (int, float)):
            updates[key] = max(128, min(2048, int(val)))
        elif key in ("json_repair_retry", "downgrade_unverified_evidence") and isinstance(val, bool):
            updates[key] = val
        elif key == "section_priorities" and isinstance(val, list) and all(isinstance(x, str) for x in val):
            cleaned = [x.strip().lower() for x in val if x.strip()]
            if cleaned:
                updates[key] = cleaned

    if not updates:
        return None, "no_valid_editable_fields"

    try:
        cand_data = base.model_dump()
        cand_data.update(updates)
        cand_data["name"] = name
        cand_data["parent_id"] = base.harness_id
        cand = HarnessArtifact.model_validate(cand_data)
    except Exception as exc:
        return None, f"schema_validation_failed:{exc}"

    if cand.harness_id == base.harness_id:
        return None, "noop_patch"
    return cand, None
