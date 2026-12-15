"""Shared helpers for scoring saved model outputs."""

import json


def parse_json_object(text: str) -> tuple[dict | None, str | None]:
    """Extract the outer JSON object from a model completion.

    Returns the object and an error string. Invalid outputs are retained by the caller.
    """
    if not text:
        return None, "empty_output"
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None, "no_json_object"
    snippet = text[start : end + 1]
    try:
        value = json.loads(snippet)
    except json.JSONDecodeError as exc:
        return None, f"json_error:{exc.msg}"
    if not isinstance(value, dict):
        return None, "json_not_object"
    return value, None


def field_status(payload: dict, name: str) -> str:
    """Read a field status, using unknown when the field is missing."""
    field = payload.get(name) or {}
    return str(field.get("status") or "unknown")


def field_value(payload: dict, name: str):
    """Read a field value."""
    field = payload.get(name) or {}
    return field.get("value")
