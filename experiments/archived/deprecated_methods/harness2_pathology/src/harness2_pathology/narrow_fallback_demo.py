"""Approach #2 demo: Regex spine + narrow single-field SLM fallback on HANCOCK grade-cue notes."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from flagit_pathology.categorization.normalization import normalize_grade
from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.contracts import MissingnessStatus, VariablePrediction
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.validation.evidence_validator import verify_evidence_span
from harness2_pathology.gold_eval import load_hancock_gold
from harness2_pathology.slm_backend import LocalMLXBackend

GRADE_CUE_RE = re.compile(
    r"\b(?:G\s*([1-3])|grade\s*([1-3]|I{1,3})\b|(well|moderately|poorly)\s+differentiated)",
    re.I,
)
_DIFF_TO_GRADE = {"well": "1", "moderately": "2", "poorly": "3"}
_CHOICE_RE = re.compile(r"\b([A-F])\b")


def extract_grade_candidates(text: str, max_candidates: int = 5) -> list[dict[str, Any]]:
    """Pre-extract verbatim candidate spans with grade-like cues."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in GRADE_CUE_RE.finditer(text):
        start = max(0, m.start() - 45)
        end = min(len(text), m.end() + 45)
        snippet = text[start:end]
        norm_key = " ".join(snippet.lower().split())
        if norm_key in seen:
            continue
        seen.add(norm_key)

        if m.group(1):
            val = normalize_grade(m.group(1))
        elif m.group(2):
            val = normalize_grade(m.group(2))
        elif m.group(3):
            val = normalize_grade(_DIFF_TO_GRADE.get(m.group(3).lower()))
        else:
            val = None

        if val is None:
            continue
        out.append({"value": str(val), "evidence": snippet, "start": start, "end": end})
        if len(out) >= max_candidates:
            break
    return out


def build_narrow_choice_prompt(candidates: list[dict[str, Any]]) -> str:
    letters = "ABCDE"
    lines = [
        "Task: Identify the tumor histologic grade (G1/G2/G3) ONLY if a candidate directly states the patient's primary tumor grade.",
        "Candidates (verbatim snippets from an external surgery note):",
    ]
    for idx, c in enumerate(candidates):
        clean = " ".join(c["evidence"].split())
        lines.append(f"[{letters[idx]}] grade={c['value']} | \"{clean}\"")
    none_letter = letters[len(candidates)]
    lines.append(f"[{none_letter}] NOT_REPORTED (none directly states primary tumor grade)")
    lines.append(f"Answer with ONE letter ({', '.join(letters[: len(candidates) + 1])}):")
    return "\n".join(lines)


def main() -> None:
    model_name = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    out_path = Path("harness2_pathology/runs/hancock_narrow_fallback/summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    schema = load_ontology("common")
    rx = RegexExtractor()
    h_reports, h_golds = load_hancock_gold(Path.cwd(), limit=0, seed=42)

    # Filter to graded patients whose note contains a grade-like cue (n=104)
    cases = []
    for rep, gold in zip(h_reports, h_golds):
        if "tumor_grade" in gold and GRADE_CUE_RE.search(rep.original_text):
            g_norm = normalize_grade(gold["tumor_grade"]["value"]) or str(gold["tumor_grade"]["value"])
            cases.append((rep, g_norm))

    slm = LocalMLXBackend(model_name)
    letters = "ABCDE"
    rx_hits = 0
    rx_answered = 0
    hy_hits = 0
    hy_answered = 0
    slm_calls = 0
    slm_accepted = 0
    slm_hits = 0
    ev_checked = 0
    ev_exact = 0
    t0 = time.perf_counter()
    samples: list[dict[str, Any]] = []

    for rep, gold_grade in cases:
        rx_pred = rx.extract(rep, schema)["tumor_grade"]
        rx_val = str(rx_pred.value) if rx_pred.value is not None else None
        if rx_val is not None:
            rx_answered += 1
            if rx_val == gold_grade:
                rx_hits += 1
            final_pred = rx_pred
        else:
            # Approach #2: Narrow single-field SLM choice ONLY when regex stayed silent
            cands = extract_grade_candidates(rep.original_text, max_candidates=4)
            if not cands:
                final_pred = rx_pred
            else:
                prompt = build_narrow_choice_prompt(cands)
                raw, _ = slm.generate(prompt, max_tokens=6, temperature=0.0)
                slm_calls += 1
                m = _CHOICE_RE.search(raw.strip().upper())
                picked_idx = letters.find(m.group(1)) if m else -1
                if 0 <= picked_idx < len(cands):
                    chosen = cands[picked_idx]
                    cand_pred = VariablePrediction(
                        variable="tumor_grade",
                        value=chosen["value"],
                        raw_value=chosen["value"],
                        status=MissingnessStatus.REPORTED,
                        evidence=chosen["evidence"],
                        method="narrow_slm_choice",
                        model_version=f"mlx:{model_name}",
                    )
                    # Hard exact-substring verifier gate
                    verified_pred, _flags = verify_evidence_span(cand_pred, rep, run_id=rep.report_id)
                    if verified_pred.status != MissingnessStatus.UNSUPPORTED:
                        final_pred = verified_pred
                        slm_accepted += 1
                        if str(verified_pred.value) == gold_grade:
                            slm_hits += 1
                    else:
                        final_pred = rx_pred
                else:
                    final_pred = rx_pred

                if len(samples) < 6:
                    samples.append(
                        {
                            "report_id": rep.report_id,
                            "gold": gold_grade,
                            "n_cands": len(cands),
                            "slm_raw": raw.strip()[:20],
                            "final_val": str(final_pred.value) if final_pred.value is not None else None,
                            "hit": (str(final_pred.value) == gold_grade if final_pred.value is not None else False),
                        }
                    )

        if final_pred.value is not None:
            hy_answered += 1
            if str(final_pred.value) == gold_grade:
                hy_hits += 1
        if final_pred.evidence is not None or final_pred.status == MissingnessStatus.UNSUPPORTED:
            ev_checked += 1
            if final_pred.status != MissingnessStatus.UNSUPPORTED:
                ev_exact += 1

    elapsed_s = round(time.perf_counter() - t0, 2)
    n = len(cases)
    summary = {
        "dataset": "HANCOCK_external_grade_cue",
        "model": model_name,
        "n_cases": n,
        "elapsed_s": elapsed_s,
        "regex_only": {
            "answered": rx_answered,
            "hits": rx_hits,
            "exact_match": round(rx_hits / max(1, n), 4),
            "precision_when_answered": round(rx_hits / max(1, rx_answered), 4),
        },
        "hybrid_narrow_fallback": {
            "slm_calls": slm_calls,
            "slm_accepted": slm_accepted,
            "slm_hits": slm_hits,
            "answered": hy_answered,
            "hits": hy_hits,
            "exact_match": round(hy_hits / max(1, n), 4),
            "precision_when_answered": round(hy_hits / max(1, hy_answered), 4),
            "evidence_exact_precision": round(ev_exact / max(1, ev_checked), 4),
            "evidence_checked": ev_checked,
        },
        "em_delta": round((hy_hits - rx_hits) / max(1, n), 4),
        "samples": samples,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
