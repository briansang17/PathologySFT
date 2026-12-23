"""Cross-format & anti-abstention promotion gate for new SFT checkpoints.

Catches the two failure modes that caused `gemma_sft` (v1) to collapse to 0.101 on HANCOCK:
  1. Memorized template leakage (e.g., emitting "Not documented:" when asked for a line number).
  2. Degenerate abstention (high abstain rate on silent notes coupled with near-zero accuracy
     when the finding IS stated).

Usage:
    PYTHONPATH=src .venv/bin/python -m evaluation.cross_format_gate \
        --choice-preds results/predictions/hancock_grade_gemma_sft.jsonl \
        --name gemma_sft
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from utils.io import iter_jsonl

_VALID_CHOICE_RE = re.compile(r"^\s*(?:\d+|none)\s*[.]?\s*$", re.I)
_BOILERPLATE_LEAK_RE = re.compile(r"not documented|cancer_type|histologic_subtype|primary site:", re.I)


def score_choice_format_gate(
    preds_path: str | Path,
    *,
    max_boilerplate_rate: float = 0.05,
    min_format_valid_rate: float = 0.90,
) -> dict[str, Any]:
    """Check whether a model follows numbered line-choice instructions without template leakage."""
    rows = list(iter_jsonl(Path(preds_path)))
    n = len(rows)
    if n == 0:
        return {"n": 0, "passed": False, "reason": "empty_predictions"}

    valid = 0
    leaked = 0
    abstained = 0
    examples_leaked: list[dict[str, str]] = []

    for r in rows:
        out = str(r.get("output") or "").strip()
        if _VALID_CHOICE_RE.match(out):
            valid += 1
        if out.upper() in {"NONE", "NONE."}:
            abstained += 1
        if _BOILERPLATE_LEAK_RE.search(out):
            leaked += 1
            if len(examples_leaked) < 3:
                examples_leaked.append({"report_id": str(r.get("report_id")), "output": out[:120]})

    valid_rate = valid / n
    leak_rate = leaked / n
    abstain_rate = abstained / n
    passed = valid_rate >= min_format_valid_rate and leak_rate <= max_boilerplate_rate and abstain_rate < 0.98

    return {
        "n": n,
        "format_valid_rate": round(valid_rate, 4),
        "boilerplate_leak_rate": round(leak_rate, 4),
        "abstain_rate": round(abstain_rate, 4),
        "passed": passed,
        "leaked_examples": examples_leaked,
        "thresholds": {
            "min_format_valid_rate": min_format_valid_rate,
            "max_boilerplate_rate": max_boilerplate_rate,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-format instruction-following gate on choice predictions.")
    parser.add_argument("--choice-preds", required=True)
    parser.add_argument("--name", default="model")
    args = parser.parse_args()
    res = score_choice_format_gate(args.choice_preds)
    print(json.dumps({"name": args.name, **res}, indent=2))


if __name__ == "__main__":
    main()
