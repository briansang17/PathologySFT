"""Run the 2-stage Qwen Evidence Agent pipeline on TCGA-242 (dev or final).

Reuses the exact Stage-1 / Stage-2 prompt framing and substring verification from:
  flagit_pathology/src/flagit_pathology/extraction/llm_extractor.py
  (find_evidence + extract_with_evidence_agent_voting)

Saves EVERY raw generation (Stage-1 evidence finder + 3 Stage-2 voters),
latency, token counts, seed, model version, prompt IDs, and git commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "flagit_pathology" / "src"))

from ensemble_benchmark.src.normalize import NormalizedField, normalize_field_entry, parse_strict_json
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split
from flagit_pathology.extraction.llm_extractor import (
    EVIDENCE_FINDER_INSTRUCTIONS,
    EVIDENCE_FIRST_INSTRUCTIONS,
    MISSINGNESS_STRICT_INSTRUCTIONS,
    SYSTEM_INSTRUCTIONS,
    parse_llm_json,
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)["report_id"]))
            except Exception:
                continue
    return done


def _format_chat(tokenizer: Any, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return prompt


def _build_evidence_finder_prompt(report_text: str, target_fields: tuple[str, ...]) -> str:
    keys_json = json.dumps({k: [] for k in target_fields})
    return (
        f"{EVIDENCE_FINDER_INSTRUCTIONS}\n\n"
        f"KEYS TO FIND (fill each list with exact verbatim quotes, or [] if unmentioned):\n{keys_json}\n\n"
        f'PATHOLOGY REPORT:\n"""\n{report_text}\n"""\n\n'
        f"JSON OUTPUT:"
    )


def _build_voter_prompt(instructions: str, doc_text: str, fields_order: list[str]) -> str:
    keys_str = ", ".join(fields_order)
    example_key = fields_order[0]
    example_out = json.dumps({
        example_key: {"value": None, "unit": None, "status": "not_reported", "evidence": None}
    })
    return (
        f"{instructions}\n\n"
        f"IMPORTANT: Output ONLY extracted results for these keys (in this order): {keys_str}.\n"
        f"Shape example: {example_out}\n"
        f"For tumor_size, put the numeric value in 'value' and 'cm' or 'mm' in 'unit'.\n"
        f"For lymph_nodes_positive=0, use status='explicitly_negative', value=0.\n\n"
        f'PATHOLOGY REPORT:\n"""\n{doc_text}\n"""\n\n'
        f"JSON OUTPUT:"
    )


def _map_agent_status(raw_status: Any) -> str:
    s = str(raw_status or "not_reported").strip().lower()
    mapping = {
        "reported": "present",
        "present": "present",
        "explicitly_negative": "absent",
        "absent": "absent",
        "negative": "absent",
        "not_reported": "unknown",
        "unknown": "unknown",
        "not_applicable": "unknown",
        "indeterminate": "indeterminate",
        "conflicting_evidence": "indeterminate",
        "conflicting": "indeterminate",
    }
    return mapping.get(s, "invalid")


def _parse_agent_voter(raw_output: str) -> tuple[bool, bool, dict[str, NormalizedField], str | None]:
    """Return (strict_valid, agent_valid, normalized_fields, err)."""
    # Strict check: raw output starts with { and ends with } and parses cleanly
    strict_ok = False
    t = raw_output.strip()
    if t.startswith("{") and t.endswith("}"):
        try:
            obj_s = json.loads(t)
            strict_ok = isinstance(obj_s, dict)
        except json.JSONDecodeError:
            strict_ok = False

    parsed, err = parse_llm_json(raw_output)
    if err or parsed is None:
        return strict_ok, False, {f: NormalizedField("invalid", None) for f in SCORED_FIELDS}, err

    out: dict[str, NormalizedField] = {}
    for f in SCORED_FIELDS:
        item = parsed.get(f)
        if not isinstance(item, dict):
            out[f] = NormalizedField("unknown", None)
            continue
        mapped_status = _map_agent_status(item.get("status"))
        if mapped_status == "invalid":
            out[f] = NormalizedField("invalid", None)
            continue
        entry = {
            "status": mapped_status,
            "value": item.get("value"),
            "unit": item.get("unit"),
            "evidence": item.get("evidence"),
        }
        out[f] = normalize_field_entry(f, entry)
    return strict_ok, True, out, None


def _verifier_weighted_vote(
    voters: list[tuple[str, dict[str, NormalizedField]]],
    raw_text_low: str,
) -> dict[str, dict[str, Any]]:
    """Exact verifier-weighted voting rule from llm_extractor.py."""
    merged: dict[str, dict[str, Any]] = {}
    for f in SCORED_FIELDS:
        scores: dict[tuple[str, str], float] = {}
        best_pred: dict[tuple[str, str], tuple[float, NormalizedField]] = {}
        total_w = 0.0
        for _vname, preds in voters:
            p = preds[f]
            if p.status == "invalid":
                continue
            if p.status == "unknown":
                w = 0.5
            elif p.evidence and str(p.evidence).strip().lower() in raw_text_low:
                w = 1.0
            else:
                w = 0.0
            if w <= 0.0:
                continue
            k = p.vote_key(f)
            scores[k] = scores.get(k, 0.0) + w
            total_w += w
            if k not in best_pred or w > best_pred[k][0]:
                best_pred[k] = (w, p)
        if not scores:
            merged[f] = {"status": "unknown", "value": None, "unit": None, "evidence": None, "vote_agreement": 0.0, "no_verified_votes": True}
        else:
            win_k = max(scores.items(), key=lambda kv: kv[1])[0]
            rep = best_pred[win_k][1]
            agr = round(scores[win_k] / max(total_w, 1e-9), 4)
            d = rep.to_dict()
            d["vote_agreement"] = agr
            merged[f] = d
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", default="qwen25_15b_evidence_agent")
    ap.add_argument("--hf-id", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    ap.add_argument("--split", choices=["dev", "final"], default="dev")
    ap.add_argument("--max-tokens-finder", type=int, default=400)
    ap.add_argument("--max-tokens-voter", type=int, default=512)
    ap.add_argument("--max-chars", type=int, default=4500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_done(out_path)

    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    split_cases = sorted(filter_cases_by_split(cases, split, args.split), key=lambda x: x["report_id"])
    if args.limit is not None:
        split_cases = split_cases[: args.limit]
    todo = [c for c in split_cases if c["report_id"] not in done_ids]

    print(f"[{args.model_key}] split={args.split} todo={len(todo)}/{len(split_cases)}")
    if not todo:
        print("Nothing to do.")
        return

    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(args.seed)
    model, tokenizer = load(args.hf_id)
    sampler = make_sampler(temp=0.0)
    commit = _git_commit()

    def _run_gen(prompt_text: str, max_tok: int) -> tuple[str, float, int, int]:
        formatted = _format_chat(tokenizer, prompt_text)
        ptok = len(tokenizer.encode(formatted))
        t0 = time.perf_counter()
        out = generate(model, tokenizer, prompt=formatted, max_tokens=max_tok, sampler=sampler, verbose=False)
        lat = time.perf_counter() - t0
        ctok = len(tokenizer.encode(out))
        return out, lat, ptok, ctok

    mid = len(SCORED_FIELDS) // 2
    rotated_fields = list(SCORED_FIELDS[mid:]) + list(SCORED_FIELDS[:mid])
    reversed_fields = list(reversed(SCORED_FIELDS))

    with out_path.open("a") as f:
        for idx, case in enumerate(todo, start=1):
            report_text = case["text"].strip()[: args.max_chars]
            raw_low = case["text"].lower()
            total_lat = 0.0
            total_ptok = 0
            total_ctok = 0

            # Stage 1: Evidence Finder
            ev_prompt = _build_evidence_finder_prompt(report_text, SCORED_FIELDS)
            ev_raw, lat, ptok, ctok = _run_gen(ev_prompt, args.max_tokens_finder)
            total_lat += lat
            total_ptok += ptok
            total_ctok += ctok
            ev_parsed, ev_err = parse_llm_json(ev_raw)
            verified_ev: dict[str, list[str]] = {k: [] for k in SCORED_FIELDS}
            if not ev_err and ev_parsed is not None:
                for var in SCORED_FIELDS:
                    rq = ev_parsed.get(var)
                    if isinstance(rq, str):
                        rq = [rq]
                    if isinstance(rq, list):
                        for q in rq:
                            if isinstance(q, str):
                                qs = q.strip()
                                if len(qs) >= 2 and qs.lower() in raw_low and qs not in verified_ev[var]:
                                    verified_ev[var].append(qs)

            snippet_lines = []
            n_vars_with_ev = 0
            for var in SCORED_FIELDS:
                qs = verified_ev[var]
                if qs:
                    n_vars_with_ev += 1
                    snippet_lines.append(f'- {var}: ' + " | ".join(f'"{q}"' for q in qs))
                else:
                    snippet_lines.append(f"- {var}: [no verbatim quote found]")
            evidence_doc = "VERIFIED EVIDENCE SNIPPETS FROM REPORT:\n" + "\n".join(snippet_lines)

            # Stage 2: 3 diverse-prompt voters
            voter_specs = [
                ("evidence_agent_value_first", SYSTEM_INSTRUCTIONS, evidence_doc, list(SCORED_FIELDS)),
                ("evidence_agent_ev_first_rev", EVIDENCE_FIRST_INSTRUCTIONS, evidence_doc, reversed_fields),
                ("full_report_missingness_safety", MISSINGNESS_STRICT_INSTRUCTIONS, report_text, rotated_fields),
            ]
            voters_for_vote: list[tuple[str, dict[str, NormalizedField]]] = []
            voter_logs: list[dict[str, Any]] = []
            n_strict_valid = 0
            n_agent_valid = 0

            for vname, instr, doc_txt, f_order in voter_specs:
                vp = _build_voter_prompt(instr, doc_txt, f_order)
                vraw, vlat, vpt, vct = _run_gen(vp, args.max_tokens_voter)
                total_lat += vlat
                total_ptok += vpt
                total_ctok += vct
                s_ok, a_ok, nf_map, verr = _parse_agent_voter(vraw)
                if s_ok:
                    n_strict_valid += 1
                if a_ok:
                    n_agent_valid += 1
                voters_for_vote.append((vname, nf_map))
                voter_logs.append({
                    "voter_id": vname,
                    "prompt_sha256": hashlib.sha256(vp.encode("utf-8")).hexdigest(),
                    "latency_sec": round(vlat, 4),
                    "prompt_tokens": vpt,
                    "completion_tokens": vct,
                    "strict_json_valid": s_ok,
                    "agent_json_valid": a_ok,
                    "parse_error": verr,
                    "raw_output": vraw,
                })

            merged = _verifier_weighted_vote(voters_for_vote, raw_low)
            strict_json_obj = {
                k: {
                    "status": merged[k]["status"],
                    "value": merged[k]["value"],
                    "unit": merged[k]["unit"],
                    "evidence": merged[k]["evidence"],
                }
                for k in SCORED_FIELDS
            }
            rec = {
                "report_id": case["report_id"],
                "patient_id": case["patient_id"],
                "split": args.split,
                "model_key": args.model_key,
                "hf_id": args.hf_id,
                "adapter_path": None,
                "model_type": "base_2stage_evidence_agent",
                "prompt_id": "E5_evidence_agent_v1",
                "seed": args.seed,
                "temperature": 0.0,
                "latency_sec": round(total_lat, 4),
                "prompt_tokens": total_ptok,
                "completion_tokens": total_ctok,
                "total_tokens": total_ptok + total_ctok,
                "evidence_vars_found": n_vars_with_ev,
                "strict_valid_voters": n_strict_valid,
                "agent_valid_voters": n_agent_valid,
                "json_valid": n_agent_valid > 0,
                "stage1_raw": ev_raw,
                "stage1_verified_evidence": verified_ev,
                "stage2_voters": voter_logs,
                "merged_fields": merged,
                "raw_output": json.dumps(strict_json_obj),
                "git_commit": commit,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if idx % 10 == 0 or idx == len(todo):
                print(f"  {idx}/{len(todo)} done (last={total_lat:.2f}s, ev_vars={n_vars_with_ev}/10, valid_voters={n_agent_valid}/3)")


if __name__ == "__main__":
    main()
