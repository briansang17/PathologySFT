"""Paired Base vs Fine-Tuned SLM post-processing ablation on TCGA-242 dev.

Strictly uses TCGA-242 `dev` (never `final`, never HANCOCK) and never trains on test data.
For each model, makes 5 generation calls per report and derives 5 strategies:
  1. greedy_p0             — single deterministic call (canonical prompt P0)
  2. sample_maj_vote3      — unweighted majority vote over 3 sampled calls (T=0.7, P0)
  3. sample_ev_vote3       — verifier-weighted evidence vote over the same 3 sampled calls
  4. multiprompt_maj_vote3 — unweighted majority vote over 3 paraphrased prompts (T=0.0, P0/P1/P2)
  5. multiprompt_ev_vote3  — verifier-weighted evidence vote over the same 3 paraphrased prompts

Usage (Apple M1 Metal):
    PYTHONPATH=src .venv/bin/python -m evaluation.slm_postproc_ablation --n 20
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.compact_targets import looks_compact, parse_compact, render_compact
from data.prompts_v4 import EXTRACTION_TEMPLATES
from evaluation.comprehensive_eval import _norm_status, _parse_prediction, evaluate_system
from evaluation.eval_retrieval_extraction import FIELDS as EXT_FIELDS
from evaluation.narrative_tasks import load_cases as load_tcga242_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split
from retrieval.cue_trim import cue_trim
from utils.config import load_config, resolve_path
from utils.logging import write_json
from verification.verifier import verify_extraction_bundle


def _select_stratified_dev(cases: list[dict[str, Any]], n: int, seed: int = 42) -> list[dict[str, Any]]:
    """Select n deterministic cancer-stratified cases from TCGA-242 dev."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases:
        by_cat[str(c.get("cancer_category") or "other")].append(c)
    rng = random.Random(seed)
    for lst in by_cat.values():
        lst.sort(key=lambda x: x["report_id"])
        rng.shuffle(lst)
    chosen: list[dict[str, Any]] = []
    keys = sorted(by_cat.keys())
    while len(chosen) < n and any(by_cat.values()):
        for k in keys:
            if by_cat[k] and len(chosen) < n:
                chosen.append(by_cat[k].pop(0))
    return chosen


def _vote_fields(
    raw_outputs: list[str],
    report_text: str,
    *,
    evidence_weighted: bool,
) -> dict[str, dict[str, Any]]:
    """Aggregate multiple candidate outputs per field via majority or verifier-weighted voting."""
    parsed_list: list[dict[str, dict[str, Any]]] = []
    verified_list: list[dict[str, Any]] = []
    for raw in raw_outputs:
        parsed, ok = _parse_prediction(raw)
        if not ok or parsed is None:
            continue
        parsed_list.append(parsed)
        if evidence_weighted:
            verified_list.append(verify_extraction_bundle(parsed, report_text))
        else:
            verified_list.append({})

    out: dict[str, dict[str, Any]] = {}
    for field in EXT_FIELDS:
        weights: dict[tuple[str, str], float] = defaultdict(float)
        best_payload: dict[tuple[str, str], dict[str, Any]] = {}
        best_ev_score: dict[tuple[str, str], float] = defaultdict(lambda: -1.0)

        for parsed, vbundle in zip(parsed_list, verified_list):
            cand = parsed.get(field) or {"status": "unknown", "value": None, "evidence": None}
            st = _norm_status(cand.get("status"))
            val = cand.get("value")
            val_key = "" if val is None else str(val).strip().lower()
            key = (st, val_key)

            if evidence_weighted and st in ("present", "absent"):
                vr = vbundle.get(field)
                vs = getattr(vr, "verifier_status", "rejected") if vr is not None else "rejected"
                w = 1.0 if vs == "verified" else (0.5 if vs == "unverifiable" else 0.0)
            elif evidence_weighted and st == "unknown":
                w = 0.5  # don't let unverified abstentions crush verified extractions
            else:
                w = 1.0

            weights[key] += w
            if w > best_ev_score[key]:
                best_ev_score[key] = w
                best_payload[key] = {
                    "status": st,
                    "value": val,
                    "unit": cand.get("unit"),
                    "evidence": cand.get("evidence"),
                }

        if not weights:
            out[field] = {"status": "unknown", "value": None, "evidence": None}
            continue
        winner_key, winner_w = max(weights.items(), key=lambda kv: (kv[1], kv[0][0] != "unknown"))
        if winner_w <= 0.0:
            out[field] = {"status": "unknown", "value": None, "evidence": None}
        else:
            out[field] = best_payload[winner_key]
    return out


def _payload_to_json(payload: dict[str, dict[str, Any]]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _generate_text(model, tokenizer, prompt: str, *, max_tokens: int, temp: float, top_p: float = 0.95) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=temp, top_p=top_p)
    return generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, sampler=sampler, verbose=False)


def run_model_ablation(
    model_id: str,
    adapter_path: str | None,
    label: str,
    cases: list[dict[str, Any]],
    out_dir: Path,
    *,
    max_tokens: int = 320,
    max_chars: int = 2200,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm import load

    raw_cache = out_dir / f"{label}_raw_calls.jsonl"
    if raw_cache.exists():
        raw_records = [json.loads(l) for l in raw_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        print(f"[{label}] Loading model={model_id} adapter={adapter_path} ...")
        model, tokenizer = load(model_id, adapter_path=adapter_path) if adapter_path else load(model_id)
        raw_records = []
        for idx, case in enumerate(cases, 1):
            ctx = cue_trim(case["text"], EXT_FIELDS, max_chars=max_chars, field_coverage_k=1).context
            p0 = f"{EXTRACTION_TEMPLATES[0]}\n\nReport:\n{ctx}"
            p1 = f"{EXTRACTION_TEMPLATES[1]}\n\nReport:\n{ctx}"
            p2 = f"{EXTRACTION_TEMPLATES[2]}\n\nReport:\n{ctx}"

            g0 = _generate_text(model, tokenizer, p0, max_tokens=max_tokens, temp=0.0)
            g1 = _generate_text(model, tokenizer, p1, max_tokens=max_tokens, temp=0.0)
            g2 = _generate_text(model, tokenizer, p2, max_tokens=max_tokens, temp=0.0)
            s0 = _generate_text(model, tokenizer, p0, max_tokens=max_tokens, temp=0.7, top_p=0.95)
            s1 = _generate_text(model, tokenizer, p0, max_tokens=max_tokens, temp=0.7, top_p=0.95)
            s2 = _generate_text(model, tokenizer, p0, max_tokens=max_tokens, temp=0.7, top_p=0.95)

            rec = {
                "report_id": case["report_id"],
                "patient_id": case["patient_id"],
                "prompts": {"p0": g0, "p1": g1, "p2": g2},
                "samples": [s0, s1, s2],
            }
            raw_records.append(rec)
            print(f"  [{label}] {idx}/{len(cases)} ({case['report_id']}) done", flush=True)
        raw_cache.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_records) + "\n",
            encoding="utf-8",
        )
        del model, tokenizer
        mx.clear_cache()

    case_by_id = {c["report_id"]: c for c in cases}
    strategies = {
        "greedy_p0": lambda r, txt: r["prompts"]["p0"],
        "sample_maj_vote3": lambda r, txt: _payload_to_json(_vote_fields(r["samples"], txt, evidence_weighted=False)),
        "sample_ev_vote3": lambda r, txt: _payload_to_json(_vote_fields(r["samples"], txt, evidence_weighted=True)),
        "multiprompt_maj_vote3": lambda r, txt: _payload_to_json(
            _vote_fields([r["prompts"]["p0"], r["prompts"]["p1"], r["prompts"]["p2"]], txt, evidence_weighted=False)
        ),
        "multiprompt_ev_vote3": lambda r, txt: _payload_to_json(
            _vote_fields([r["prompts"]["p0"], r["prompts"]["p1"], r["prompts"]["p2"]], txt, evidence_weighted=True)
        ),
    }

    scores: dict[str, Any] = {}
    for sname, fn in strategies.items():
        pred_path = out_dir / f"{label}_{sname}.jsonl"
        lines = []
        for r in raw_records:
            txt = case_by_id[r["report_id"]]["text"]
            lines.append(
                json.dumps(
                    {"report_id": r["report_id"], "patient_id": r["patient_id"], "output": fn(r, txt)},
                    ensure_ascii=False,
                )
            )
        pred_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ev = evaluate_system(cases, pred_path, n_boot=500, seed=42)
        scores[sname] = {
            "parse_valid": ev["parse_validity_rate"],
            "macro_f1": ev["primary"]["macro_f1"],
            "balanced_accuracy": ev["primary"]["balanced_accuracy"],
            "verified_ext_f1": ev["primary"]["verified_extraction_f1"],
            "verified_precision": ev["extraction_specific"]["verified_precision"],
            "verified_recall": ev["extraction_specific"]["verified_recall"],
            "evidence_grounding": ev["extraction_specific"]["evidence_grounding_rate"],
            "negation_accuracy": ev["extraction_specific"]["negation_accuracy"],
            "missing_value_accuracy": ev["extraction_specific"]["missing_value_accuracy"],
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Base vs Fine-Tuned SLM post-processing ablation.")
    parser.add_argument("--model", default="mlx-community/gemma-3-1b-it-qat-4bit")
    parser.add_argument("--adapter-path", default="adapters/v4/gemma3_1b_robust_choice_ft")
    parser.add_argument("--adapter-label", default="v4_gemma3_1b")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out-dir", default="results/v4/postproc_ablation")
    args = parser.parse_args()

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_cases = load_tcga242_cases(load_config("configs/eval.yaml"))
    split_obj = load_tcga242_split(resolve_path("data/splits/tcga242_split_v1.json"))
    dev_cases = filter_cases_by_split(all_cases, split_obj, "dev")
    subset = _select_stratified_dev(dev_cases, n=args.n, seed=42)

    all_scores: dict[str, Any] = {}
    all_scores["gemma_base"] = run_model_ablation(args.model, None, "gemma_base", subset, out_dir)
    all_scores[args.adapter_label] = run_model_ablation(
        args.model, args.adapter_path, args.adapter_label, subset, out_dir
    )

    write_json(out_dir / "summary.json", {"n": len(subset), "split": "tcga242_dev", "scores": all_scores})

    lines = [
        f"# Base vs Fine-Tuned Post-Processing Ablation (`TCGA-242 dev`, `n = {len(subset)}`)",
        "",
        "| Model | Strategy | Parse | Status Macro-F1 | Bal. Acc | Verified Ext F1 | P | R | Ev. Ground | Neg Acc | Miss Acc |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, strat_map in all_scores.items():
        for sname, m in strat_map.items():
            lines.append(
                f"| `{model_name}` | `{sname}` | {m['parse_valid']:.3f} | {m['macro_f1']:.3f} | "
                f"{m['balanced_accuracy']:.3f} | **{m['verified_ext_f1']:.3f}** | {m['verified_precision']:.3f} | "
                f"{m['verified_recall']:.3f} | {m['evidence_grounding']:.3f} | {m['negation_accuracy']:.3f} | "
                f"{m['missing_value_accuracy']:.3f} |"
            )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
