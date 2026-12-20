"""Compact ("caveman say-less") extraction targets and their lossless parser.

The v2 extraction target was ~540 tokens of alphabetically-sorted JSON in which
every quotation appears three times (`evidence`, `original_value`, and a top-level
`evidence` dict). A 1B model trained for 240 iterations on it looped and never
closed the JSON (json_validity 0.0-0.03). This module replaces it with one fixed-order
line per field:

    histologic_grade: present=3 | "GRADE III/III"
    tumor_size: present=3.0 cm | "TUMOR SIZE = 3.0 CM"
    margins: absent | "MARGINS ARE FREE OF TUMOR"
    perineural_invasion: unknown
    END

Caveman rules kept: negations and numbers/units are never dropped, quotations are
copied verbatim (prefix-truncated only, so they remain substrings), no filler.
`parse_compact` turns the lines back into the v1 JSON payload the existing
scorer/verifier consume, so nothing downstream has to change.

Example:
    PYTHONPATH=src .venv/bin/python -m data.compact_targets --demo
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

# Fixed order (clinical reading order, not alphabetical) keeps generation deterministic.
COMPACT_FIELDS: tuple[str, ...] = (
    "cancer_type",
    "primary_site",
    "histology",
    "histologic_subtype",
    "laterality",
    "tumor_size",
    "histologic_grade",
    "lymphovascular_invasion",
    "perineural_invasion",
    "margins",
    "lymph_nodes_positive",
    "lymph_nodes_examined",
    "pathologic_stage",
)
VALID_STATUS = {"present", "absent", "unknown", "indeterminate", "not_applicable"}
LINE_RE = re.compile(
    r'^\s*(?P<field>[a-z_]+)\s*:\s*(?P<status>[a-z_]+)(?:\s*=\s*(?P<value>[^|"]*?))?\s*(?:\|\s*"(?P<quote>.*)"?)?\s*$'
)
END_TOKEN = "END"


def _short_quote(quote: str | None, max_chars: int) -> str | None:
    """Prefix-truncate a quotation at a word boundary so it stays a verbatim substring."""
    if not quote:
        return None
    q = " ".join(str(quote).split())
    if len(q) <= max_chars:
        return q
    cut = q[:max_chars]
    if " " in cut[max_chars // 2 :]:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:")


def _fmt_value(field: str, payload_field: dict[str, Any]) -> str | None:
    """Render the normalized value (with unit for tumor size) or None."""
    value = payload_field.get("value")
    if value is None or value == "":
        return None
    if field == "tumor_size":
        unit = payload_field.get("unit") or "cm"
        try:
            return f"{float(value):g} {unit}"
        except (TypeError, ValueError):
            return f"{value} {unit}"
    return str(value).replace('"', "'").replace("|", "/").strip()


def render_compact(v1_payload: dict[str, Any], *, max_quote_chars: int = 110, fields: tuple[str, ...] = COMPACT_FIELDS) -> str:
    """Render a v1 extraction payload as the compact line format (training target)."""
    lines: list[str] = []
    for name in fields:
        f = v1_payload.get(name) or {}
        status = str(f.get("status") or "unknown")
        if status not in VALID_STATUS:
            status = "unknown"
        if status == "unknown":
            lines.append(f"{name}: unknown")
            continue
        val = _fmt_value(name, f)
        head = f"{name}: {status}" + (f"={val}" if val is not None else "")
        quote = _short_quote(f.get("evidence"), max_quote_chars)
        lines.append(f'{head} | "{quote}"' if quote else head)
    lines.append(END_TOKEN)
    return "\n".join(lines)


def _coerce_value(field: str, raw: str | None) -> tuple[Any, str | None]:
    """Turn the rendered value back into the typed v1 value (+ unit for size)."""
    if raw is None or not raw.strip():
        return None, None
    txt = raw.strip()
    if field == "tumor_size":
        m = re.match(r"(\d+(?:\.\d+)?)\s*(cm|mm)?", txt, re.I)
        if not m:
            return None, None
        num = float(m.group(1))
        unit = (m.group(2) or "cm").lower()
        return (round(num / 10.0, 3) if unit == "mm" else num), "cm"
    if field in {"lymph_nodes_positive", "lymph_nodes_examined"}:
        m = re.match(r"(\d+)", txt)
        return (int(m.group(1)) if m else None), None
    return txt, None


def parse_compact(text: str, fields: tuple[str, ...] = COMPACT_FIELDS) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Parse compact lines into a v1 payload. Returns (payload or None, diagnostics).

    Robust to: missing END, repeated fields (first wins), stray prose lines, and a
    trailing unterminated quote. Fields never emitted become `unknown`.
    """
    diag = {"lines": 0, "parsed_lines": 0, "repeated_fields": 0, "has_end": False, "unparsed": []}
    payload: dict[str, Any] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip().strip("`")
        if not line:
            continue
        diag["lines"] += 1
        if line.upper() == END_TOKEN:
            diag["has_end"] = True
            break
        m = LINE_RE.match(line)
        if not m or m.group("field") not in fields:
            diag["unparsed"].append(line[:80])
            continue
        name = m.group("field")
        if name in payload:
            diag["repeated_fields"] += 1
            continue
        status = m.group("status")
        if status not in VALID_STATUS:
            status = "unknown"
        value, unit = _coerce_value(name, m.group("value"))
        quote = (m.group("quote") or "").rstrip('"').strip() or None
        payload[name] = {"status": status, "value": value, "unit": unit, "evidence": quote}
        diag["parsed_lines"] += 1
    if not payload:
        return None, diag
    for name in fields:
        payload.setdefault(name, {"status": "unknown", "value": None, "unit": None, "evidence": None})
    payload["missing_fields"] = [n for n in fields if payload[n]["status"] == "unknown"]
    return payload, diag


def compact_to_json(text: str) -> str:
    """Convert a compact model output to the JSON string the v2 scorer expects ('' if unparsable)."""
    payload, _ = parse_compact(text)
    return json.dumps(payload, ensure_ascii=False) if payload else ""


def looks_compact(text: str) -> bool:
    """Heuristic: is this output in compact line format (vs JSON)?"""
    t = (text or "").lstrip()
    return bool(t) and not t.startswith("{") and not t.startswith("```") and bool(LINE_RE.match(t.splitlines()[0]))


def main() -> None:
    """Demo: render a v2 training target in compact form and round-trip it."""
    parser = argparse.ArgumentParser(description="Compact extraction target demo.")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--data", default="data/processed/v2/stage3_filter_weighted/train.jsonl")
    args = parser.parse_args()
    from utils.config import resolve_path
    from utils.io import iter_jsonl

    for rec in iter_jsonl(resolve_path(args.data)):
        if rec.get("task") != "extraction":
            continue
        compact = render_compact(rec["reference"])
        back, diag = parse_compact(compact)
        print("--- v2 JSON target chars:", len(rec["completion"]), "| compact chars:", len(compact))
        print(compact)
        ok = all(back[f]["status"] == (rec["reference"][f]["status"]) for f in COMPACT_FIELDS)
        print("round-trip statuses equal:", ok, diag)
        break


if __name__ == "__main__":
    main()
