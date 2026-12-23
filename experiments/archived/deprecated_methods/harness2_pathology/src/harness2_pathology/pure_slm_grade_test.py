"""Pure SLM-only tumor grade test on HANCOCK external notes (ZERO regex extraction or filtering)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from flagit_pathology.categorization.normalization import normalize_grade
from harness2_pathology.gold_eval import load_hancock_gold
from harness2_pathology.slm_backend import LocalMLXBackend

# Used ONLY to select the exact same 106-note evaluation slice for apples-to-apples comparison
# (NOT passed to the SLM and NOT used for extraction).
_EVAL_SLICE_RE = re.compile(
    r"\b(?:G\s*([1-3])|grade\s*([1-3]|I{1,3})\b|(well|moderately|poorly)\s+differentiated)",
    re.I,
)
_OUT_RE = re.compile(r"\b(G[1-4]|NOT_REPORTED|[1-4])\b", re.I)


def build_pure_slm_prompt(report_text: str, max_chars: int = 2800) -> str:
    clipped = report_text[:max_chars]
    return (
        "Read the surgical pathology / surgery report below and extract the primary tumor histologic grade.\n"
        "Respond with ONLY one label: G1, G2, G3, G4, or NOT_REPORTED.\n"
        "If the grade is not stated, answer NOT_REPORTED.\n\n"
        f"REPORT:\n\"\"\"\n{clipped}\n\"\"\"\n\n"
        "GRADE:"
    )


def main() -> None:
    model_name = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    out_path = Path("harness2_pathology/runs/hancock_pure_slm_no_regex/summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_reports, h_golds = load_hancock_gold(Path.cwd(), limit=0, seed=42)
    cases = []
    for rep, gold in zip(h_reports, h_golds):
        if "tumor_grade" in gold and _EVAL_SLICE_RE.search(rep.original_text):
            g_norm = normalize_grade(gold["tumor_grade"]["value"]) or str(gold["tumor_grade"]["value"])
            cases.append((rep, g_norm))

    slm = LocalMLXBackend(model_name)
    hits = 0
    answered = 0
    not_reported = 0
    unparsed = 0
    t0 = time.perf_counter()
    samples: list[dict[str, Any]] = []

    for rep, gold_grade in cases:
        prompt = build_pure_slm_prompt(rep.original_text)
        raw, _ = slm.generate(prompt, max_tokens=6, temperature=0.0)
        m = _OUT_RE.search(raw.strip())
        if not m:
            pred = None
            unparsed += 1
        elif m.group(1).upper() == "NOT_REPORTED":
            pred = None
            not_reported += 1
        else:
            pred = normalize_grade(m.group(1))

        if pred is not None:
            answered += 1
            if pred == gold_grade:
                hits += 1

        if len(samples) < 8:
            samples.append(
                {
                    "report_id": rep.report_id,
                    "gold": gold_grade,
                    "slm_raw": raw.strip()[:24],
                    "pred": pred,
                    "hit": (pred == gold_grade if pred is not None else False),
                }
            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    n = len(cases)
    summary = {
        "dataset": "HANCOCK_external_grade_cue_same_106",
        "method": "pure_slm_no_regex",
        "model": model_name,
        "n_cases": n,
        "elapsed_s": elapsed_s,
        "answered": answered,
        "not_reported": not_reported,
        "unparsed": unparsed,
        "hits": hits,
        "exact_match": round(hits / max(1, n), 4),
        "precision_when_answered": round(hits / max(1, answered), 4),
        "evidence_exact_precision": None,
        "note": "No regex extraction or candidate selection used; raw report text fed directly to SLM.",
        "samples": samples,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
