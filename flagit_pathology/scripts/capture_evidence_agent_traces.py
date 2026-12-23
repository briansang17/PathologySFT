"""Capture real verbatim Stage 1 + Stage 2 Qwen Evidence Agent traces
on TCGA-242 and HANCOCK (100% zero-shot, zero regex, zero fine-tuning).
Saves exact inputs, Stage 1 raw & verified quotes, Voter A/B/C outputs,
final voted predictions, and gold labels for docs/qwen-evidence-agent-story.html.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "flagit_pathology" / "src"))
sys.path.insert(0, str(REPO_ROOT / "flagit_pathology" / "scripts"))

from eval_hancock import HANCOCK_VARS, load_hancock  # noqa: E402
from flagit_pathology.categorization.ontology import load_ontology  # noqa: E402
from flagit_pathology.extraction.llm_extractor import (  # noqa: E402
    EVIDENCE_FIRST_INSTRUCTIONS,
    MISSINGNESS_STRICT_INSTRUCTIONS,
    SYSTEM_INSTRUCTIONS,
    LLMExtractor,
    build_evidence_finder_prompt,
    build_extraction_prompt,
    parse_llm_json,
)
from flagit_pathology.pipelines.benchmark import TCGA242_GOLD_VARS, load_tcga242_gold  # noqa: E402


def trace_one(
    llm: LLMExtractor,
    report,
    gold: dict[str, Any],
    schema,
    target_vars: list[str],
    dataset_label: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Stage 1: Evidence Finder
    ev_prompt = build_evidence_finder_prompt(report, target_vars)
    ev_raw = llm._generate(ev_prompt)
    ev_parsed, ev_err = parse_llm_json(ev_raw)
    low_text = report.original_text.lower()

    verified: dict[str, list[str]] = {v: [] for v in target_vars}
    rejected: dict[str, list[str]] = {v: [] for v in target_vars}
    if not ev_err and isinstance(ev_parsed, dict):
        for var in target_vars:
            rq = ev_parsed.get(var)
            if isinstance(rq, str):
                rq = [rq]
            if not isinstance(rq, list):
                continue
            for q in rq:
                if not isinstance(q, str):
                    continue
                qs = q.strip()
                if not qs:
                    continue
                if len(qs) >= 2 and qs.lower() in low_text:
                    if qs not in verified[var]:
                        verified[var].append(qs)
                else:
                    rejected[var].append(qs)

    # Build snippet document
    lines = []
    for var in target_vars:
        qs = verified[var]
        if qs:
            lines.append(f'- {var}: ' + ' | '.join(f'"{q}"' for q in qs))
        else:
            lines.append(f"- {var}: [no verbatim quote found]")
    evidence_doc = "VERIFIED EVIDENCE SNIPPETS FROM REPORT:\n" + "\n".join(lines)
    snippet_report = report.model_copy(update={"original_text": evidence_doc})

    mid = len(target_vars) // 2
    voters_spec = [
        (
            "voter_a_value_first",
            "Snippets only (value-first)",
            build_extraction_prompt(snippet_report, schema, instructions=SYSTEM_INSTRUCTIONS, target_variables=target_vars),
        ),
        (
            "voter_b_ev_first_rev",
            "Snippets only (evidence-first, reversed)",
            build_extraction_prompt(snippet_report, schema, instructions=EVIDENCE_FIRST_INSTRUCTIONS, target_variables=list(reversed(target_vars))),
        ),
        (
            "voter_c_full_safety",
            "Full report (missingness-strict, rotated)",
            build_extraction_prompt(report, schema, instructions=MISSINGNESS_STRICT_INSTRUCTIONS, target_variables=target_vars[mid:] + target_vars[:mid]),
        ),
    ]

    voter_records = []
    voter_tuples = []
    for vid, desc, prompt in voters_spec:
        raw = llm._generate(prompt)
        parsed, err = parse_llm_json(raw)
        preds = llm._preds_from_parsed(parsed, err, schema, target_vars)
        voter_tuples.append((vid, preds, 1.0))
        voter_records.append(
            {
                "id": vid,
                "description": desc,
                "valid_json": err is None and parsed is not None,
                "error": err,
                "raw_excerpt": raw[:900],
                "preds": {
                    v: {
                        "value": preds[v].value,
                        "unit": preds[v].unit,
                        "status": preds[v].status.value,
                        "evidence": preds[v].evidence,
                    }
                    for v in target_vars
                },
            }
        )

    merged = llm._weighted_vote(voter_tuples, target_vars, low_text, method="llm_evidence_agent_vote")
    dt = time.perf_counter() - t0

    exact = 0
    ev_claimed = 0
    ev_verified = 0
    field_rows = []
    for v in target_vars:
        mp = merged[v]
        gp = gold.get(v, {"value": None, "status": "not_reported"})
        g_key = str(gp.get("value")).lower() if gp.get("value") is not None else f"<{gp.get('status', 'not_reported')}>"
        p_key = str(mp.value).lower() if mp.value is not None else f"<{mp.status.value}>"
        ok = g_key == p_key
        if ok:
            exact += 1
        if mp.status.value in ("reported", "explicitly_negative") and mp.evidence:
            ev_claimed += 1
            if mp.evidence.strip().lower() in low_text:
                ev_verified += 1
        field_rows.append(
            {
                "variable": v,
                "gold_value": gp.get("value"),
                "gold_status": gp.get("status", "not_reported"),
                "pred_value": mp.value,
                "pred_unit": mp.unit,
                "pred_status": mp.status.value,
                "pred_evidence": mp.evidence,
                "confidence": mp.confidence,
                "exact_match": ok,
                "verified_quotes": verified[v],
                "rejected_quotes": rejected[v],
                "voter_summary": {
                    vr["id"]: vr["preds"][v]["value"] if vr["preds"][v]["value"] is not None else f"<{vr['preds'][v]['status']}>"
                    for vr in voter_records
                },
            }
        )

    return {
        "dataset": dataset_label,
        "report_id": report.report_id,
        "cancer_type": report.cancer_type,
        "report_len_chars": len(report.original_text),
        "report_excerpt": report.original_text[:1200],
        "runtime_sec": round(dt, 1),
        "exact_match": round(exact / max(len(target_vars), 1), 4),
        "correct_count": exact,
        "total_vars": len(target_vars),
        "ev_claimed": ev_claimed,
        "ev_verified": ev_verified,
        "stage1_error": ev_err,
        "stage1_verified_count": sum(1 for v in target_vars if verified[v]),
        "stage1_rejected_count": sum(len(rejected[v]) for v in target_vars),
        "stage1_evidence_doc": evidence_doc,
        "voters": voter_records,
        "fields": field_rows,
    }


def main() -> None:
    schema = load_ontology("common")
    llm = LLMExtractor(
        model_name="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        backend="mlx",
        max_tokens=768,
        temperature=0.0,
    )

    tcga_reports, tcga_golds, _ = load_tcga242_gold(REPO_ROOT / "data" / "raw" / "tcga242.zip")
    tcga_by_id = {r.report_id: (r, g) for r, g in zip(tcga_reports, tcga_golds)}

    h_reports, h_golds, _ = load_hancock(REPO_ROOT)
    h_by_id = {r.report_id: (r, g) for r, g in zip(h_reports, h_golds)}

    targets = [
        ("TCGA-242", tcga_by_id["tcga1_18"], TCGA242_GOLD_VARS),
        ("TCGA-242", tcga_by_id["tcga3_33"], TCGA242_GOLD_VARS),
        ("HANCOCK", h_by_id["hancock_006"], HANCOCK_VARS),
        ("HANCOCK", h_by_id["hancock_002"], HANCOCK_VARS),
    ]

    traces = []
    for ds_label, (rep, gold), tvars in targets:
        print(f"Tracing {ds_label} / {rep.report_id} ...", flush=True)
        tr = trace_one(llm, rep, gold, schema, tvars, ds_label)
        print(
            f"  -> EM={tr['exact_match']:.4f} ({tr['correct_count']}/{tr['total_vars']}) "
            f"ev_vars={tr['stage1_verified_count']} rej={tr['stage1_rejected_count']} "
            f"time={tr['runtime_sec']}s",
            flush=True,
        )
        traces.append(tr)

    out_path = REPO_ROOT / "flagit_pathology" / "experiments" / "text_to_structured" / "results" / "evidence_agent_traces.json"
    out_path.write_text(json.dumps({"model": llm.model_name, "traces": traces}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
