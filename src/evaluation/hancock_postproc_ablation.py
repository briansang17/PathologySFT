"""Paired Base vs Fine-Tuned (v4) 5-strategy post-processing ablation on HANCOCK.

Selects a deterministic stratified slice of HANCOCK grade-choice notes (10 where the
note text states the gold grade + 10 where the note text omits it, from the 121
candidate-bearing prompts) and evaluates both `gemma_base` and `v4_gemma3_1b_choice_ft`
across:
  1. greedy_p0             — canonical line-choice prompt (T=0.0)
  2. sample_maj_vote3      — unweighted majority vote over 3 sampled runs (T=0.7)
  3. sample_ev_vote3       — format/grounding-weighted vote over 3 sampled runs
  4. multiprompt_maj_vote3 — unweighted majority vote over 3 paraphrased prompts (T=0.0)
  5. multiprompt_ev_vote3  — format/grounding-weighted vote over 3 paraphrased prompts

Usage (Apple M1 Metal):
    MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src .venv/bin/python -m evaluation.hancock_postproc_ablation
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evaluation.hancock_external import hancock_grade_candidates, load_cases, note_states_grade, score_grades
from utils.config import load_config, resolve_path
from utils.logging import write_json

_VALID_CHOICE_RE = re.compile(r"^\s*(\d+|none)\s*[.]?\s*$", re.I)
_BOILERPLATE_RE = re.compile(r"not documented|cancer_type|histologic_subtype|primary site:", re.I)

PROMPT_HEADERS = (
    "Which line is the histologic grade of the invasive tumor?\nReply with one number, or NONE. Do not explain.",
    "Identify which numbered line states the tumor histologic grade.\nAnswer with only the line number, or NONE if conflicting/absent.",
    "Select the single line below that reports histologic grade.\nOutput just the integer line number (e.g. 1) or NONE.",
)


def _swap_header(prompt: str, new_header: str) -> str:
    """Replace the 2-line choice instruction header while keeping the numbered spans identical."""
    lines = prompt.splitlines()
    if len(lines) <= 2:
        return prompt
    return new_header + "\n" + "\n".join(lines[2:])


def _parse_choice(text: str) -> tuple[str | None, bool, bool]:
    """Return (normalized_token, is_valid_format, has_boilerplate_leak)."""
    s = str(text or "").strip()
    leaked = bool(_BOILERPLATE_RE.search(s))
    m = _VALID_CHOICE_RE.match(s)
    if m:
        return m.group(1).upper(), True, leaked
    # Fallback token search for first number or NONE
    m2 = re.search(r"\b(\d+|none)\b", s, re.I)
    return (m2.group(1).upper() if m2 else None), False, leaked


def _vote(outputs: list[str], *, weighted: bool) -> str:
    weights: dict[str, float] = defaultdict(float)
    for raw in outputs:
        tok, valid, leaked = _parse_choice(raw)
        if tok is None:
            continue
        if weighted:
            if leaked or not valid:
                w = 0.0
            else:
                w = 1.0
        else:
            w = 1.0
        weights[tok] += w
    if not weights:
        return "NONE"
    winner, w = max(weights.items(), key=lambda kv: (kv[1], kv[0] != "NONE"))
    return "NONE" if w <= 0.0 else winner


def _generate(model, tokenizer, prompt: str, *, max_tokens: int, temp: float, top_p: float = 0.95) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=temp, top_p=top_p)
    return generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, sampler=sampler, verbose=False)


def _select_slice(
    prompts_rows: list[dict[str, Any]],
    case_by_id: dict[str, dict[str, Any]],
    n_per_group: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    stated: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    for r in prompts_rows:
        c = case_by_id.get(str(r["report_id"]))
        if not c or c.get("gold_grade") is None:
            continue
        if note_states_grade(c["text"], c["gold_grade"]):
            stated.append(r)
        else:
            omitted.append(r)
    rng = random.Random(seed)
    rng.shuffle(stated)
    rng.shuffle(omitted)
    return stated[:n_per_group] + omitted[:n_per_group]


def run_model(
    model_id: str,
    adapter_path: str | None,
    label: str,
    rows: list[dict[str, Any]],
    case_by_id: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    max_tokens: int = 16,
) -> dict[str, Any]:
    cache = out_dir / f"{label}_raw.jsonl"
    if cache.exists():
        raw_records = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        import mlx.core as mx
        from mlx_lm import load

        print(f"[{label}] Loading {model_id} adapter={adapter_path} ...")
        model, tokenizer = load(model_id, adapter_path=adapter_path) if adapter_path else load(model_id)
        raw_records = []
        for idx, r in enumerate(rows, 1):
            p0 = r["prompt"]
            p1 = _swap_header(p0, PROMPT_HEADERS[1])
            p2 = _swap_header(p0, PROMPT_HEADERS[2])
            g0 = _generate(model, tokenizer, p0, max_tokens=max_tokens, temp=0.0)
            g1 = _generate(model, tokenizer, p1, max_tokens=max_tokens, temp=0.0)
            g2 = _generate(model, tokenizer, p2, max_tokens=max_tokens, temp=0.0)
            s0 = _generate(model, tokenizer, p0, max_tokens=max_tokens, temp=0.7)
            s1 = _generate(model, tokenizer, p0, max_tokens=max_tokens, temp=0.7)
            s2 = _generate(model, tokenizer, p0, max_tokens=max_tokens, temp=0.7)
            raw_records.append(
                {
                    "report_id": str(r["report_id"]),
                    "prompts": {"p0": g0, "p1": g1, "p2": g2},
                    "samples": [s0, s1, s2],
                }
            )
            if idx % 5 == 0 or idx == len(rows):
                print(f"  [{label}] {idx}/{len(rows)} done", flush=True)
        cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in raw_records) + "\n", encoding="utf-8")
        del model, tokenizer
        mx.clear_cache()

    subset_cases = [case_by_id[r["report_id"]] for r in raw_records]
    prompt_by_id = {str(r["report_id"]): r for r in rows}

    def _score_strategy(pred_outputs: dict[str, str]) -> dict[str, Any]:
        # Build grade predictions compatible with hancock_external.score_grades
        preds_for_scorer: dict[str, dict[str, Any]] = {}
        valid_n = 0
        leak_n = 0
        for rid, out_text in pred_outputs.items():
            tok, valid, leaked = _parse_choice(out_text)
            if valid:
                valid_n += 1
            if leaked:
                leak_n += 1
            cands = hancock_grade_candidates(case_by_id[rid]["text"])
            picked_val = None
            if tok and tok.isdigit():
                idx = int(tok) - 1
                if 0 <= idx < len(cands):
                    picked_val = cands[idx].get("value")
            preds_for_scorer[rid] = {"value": picked_val, "status": "present" if picked_val is not None else "unknown"}

        n_stated = 0
        hit_stated = 0
        n_omitted = 0
        abs_omitted = 0
        for c in subset_cases:
            rid = str(c["patient_id"])
            gold = str(c["gold_grade"]).strip()
            pred = preds_for_scorer[rid]["value"]
            if note_states_grade(c["text"], gold):
                n_stated += 1
                if pred is not None and str(pred).strip() == gold:
                    hit_stated += 1
            else:
                n_omitted += 1
                if pred is None:
                    abs_omitted += 1

        n = max(len(raw_records), 1)
        return {
            "n_total": len(raw_records),
            "n_stated": n_stated,
            "acc_when_stated": round(hit_stated / max(n_stated, 1), 4),
            "n_omitted": n_omitted,
            "abstain_when_omitted": round(abs_omitted / max(n_omitted, 1), 4),
            "format_valid": round(valid_n / n, 4),
            "boilerplate_leak": round(leak_n / n, 4),
        }

    strategies = {
        "greedy_p0": {r["report_id"]: r["prompts"]["p0"] for r in raw_records},
        "sample_maj_vote3": {r["report_id"]: _vote(r["samples"], weighted=False) for r in raw_records},
        "sample_ev_vote3": {r["report_id"]: _vote(r["samples"], weighted=True) for r in raw_records},
        "multiprompt_maj_vote3": {
            r["report_id"]: _vote([r["prompts"]["p0"], r["prompts"]["p1"], r["prompts"]["p2"]], weighted=False)
            for r in raw_records
        },
        "multiprompt_ev_vote3": {
            r["report_id"]: _vote([r["prompts"]["p0"], r["prompts"]["p1"], r["prompts"]["p2"]], weighted=True)
            for r in raw_records
        },
    }
    return {sname: _score_strategy(preds) for sname, preds in strategies.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="HANCOCK Base vs v4 5-strategy post-processing ablation.")
    parser.add_argument("--model", default="mlx-community/gemma-3-1b-it-qat-4bit")
    parser.add_argument("--adapter-path", default="adapters/v4/gemma3_1b_robust_choice_ft")
    parser.add_argument("--adapter-label", default="v4_gemma3_1b")
    parser.add_argument("--n-per-group", type=int, default=10)
    parser.add_argument("--out-dir", default="results/v4/hancock_postproc_ablation")
    args = parser.parse_args()

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/hancock.yaml")
    cases = load_cases(cfg)
    case_by_id = {str(c["patient_id"]): c for c in cases}

    prompt_rows = [
        json.loads(l)
        for l in resolve_path("results/predictions/hancock_grade_choice.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    subset = _select_slice(prompt_rows, case_by_id, n_per_group=args.n_per_group, seed=42)
    print(f"Selected {len(subset)} HANCOCK notes (seed=42)")

    all_scores: dict[str, Any] = {
        "gemma_base": run_model(args.model, None, "gemma_base", subset, case_by_id, out_dir),
        args.adapter_label: run_model(args.model, args.adapter_path, args.adapter_label, subset, case_by_id, out_dir),
    }

    write_json(out_dir / "summary.json", {"n": len(subset), "scores": all_scores})
    lines = [
        f"# HANCOCK Base vs Fine-Tuned Post-Processing Ablation (`n = {len(subset)}`)",
        "",
        "| Model | Strategy | Acc When Stated | Abstain When Omitted | Format Valid | Boilerplate Leak ↓ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for mname, smap in all_scores.items():
        for sname, m in smap.items():
            lines.append(
                f"| `{mname}` | `{sname}` | **{m['acc_when_stated']:.3f}** ({m['n_stated']}) | "
                f"{m['abstain_when_omitted']:.3f} ({m['n_omitted']}) | {m['format_valid']:.3f} | {m['boilerplate_leak']:.3f} |"
            )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
