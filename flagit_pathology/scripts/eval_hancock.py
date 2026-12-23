"""Zero-shot external validation on HANCOCK (different institution, country & document style).

Reads data/raw/hancock/ in read-only mode without modifying or tuning any extractor rules.
Note: HANCOCK `reports_english/` contains English-translated *operative/surgery reports*
paired with `pathological_data.json` ground truth, so this also stress-tests whether the
pipeline refuses to hallucinate pathology fields and safely routes missing/uncertain docs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from flagit_pathology.categorization.normalization import normalize_grade, normalize_tnm
from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.evaluation.evidence_metrics import compute_evidence_metrics
from flagit_pathology.evaluation.extraction_metrics import compute_extraction_metrics
from flagit_pathology.extraction.llm_extractor import LLMExtractor
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.preprocessing.normalize import preprocess_report
from flagit_pathology.uncertainty.abstention import assess_confidence_and_route
from flagit_pathology.validation.clinical_validator import validate_clinical_rules
from flagit_pathology.validation.evidence_validator import verify_all_evidence
from flagit_pathology.validation.schema_validator import validate_against_schema

HANCOCK_VARS = [
    "tumor_grade",
    "margin_status",
    "lymphovascular_invasion",
    "perineural_invasion",
    "lymph_node_status",
    "lymph_nodes_examined",
    "lymph_nodes_positive",
    "t_stage",
    "n_stage",
]


def _map_yes_no(val: Any) -> tuple[Any, str]:
    if val is None:
        return None, "not_reported"
    low = str(val).strip().lower()
    if low in ("yes", "true", "1", "present", "positive"):
        return "present", "reported"
    if low in ("no", "false", "0", "absent", "negative"):
        return "absent", "explicitly_negative"
    if low in ("unknown", "not_tested", "indeterminate", "na", "n/a", ""):
        return None, "not_reported"
    return None, "not_reported"


def load_hancock(repo_root: Path):
    meta_path = repo_root / "data" / "raw" / "hancock" / "StructuredData" / "pathological_data.json"
    rep_dir = repo_root / "data" / "raw" / "hancock" / "TextData" / "reports_english"
    rows = json.loads(meta_path.read_text(encoding="utf-8"))
    by_pid = {str(r["patient_id"]).zfill(3): r for r in rows}

    reports, golds, sites = [], [], []
    for txt_file in sorted(rep_dir.glob("SurgeryReport_*.txt")):
        pid = txt_file.stem.split("_")[-1].zfill(3)
        row = by_pid.get(pid)
        if row is None:
            continue
        text = txt_file.read_text(encoding="utf-8", errors="replace")
        reports.append(
            preprocess_report(
                report_id=f"hancock_{pid}",
                text=text,
                patient_id=f"hancock_{pid}",
                cancer_type="HNSC",
                institution="hancock_external",
                detect_sections=True,
            )
        )
        sites.append(str(row.get("primary_tumor_site") or "unknown"))

        gr = normalize_grade(row.get("grading")) if row.get("grading") else None
        t_st = normalize_tnm(str(row.get("pT_stage")), axis="T") if row.get("pT_stage") else None
        n_st = normalize_tnm(str(row.get("pN_stage")), axis="N") if row.get("pN_stage") else None

        rs = str(row.get("resection_status") or "").strip().upper()
        if rs == "R0":
            margin = {"value": "negative", "status": "explicitly_negative"}
        elif rs in ("R1", "R2"):
            margin = {"value": "positive", "status": "reported"}
        elif rs == "RX":
            margin = {"value": "indeterminate", "status": "indeterminate"}
        else:
            margin = {"value": None, "status": "not_reported"}

        lvi_v, lvi_s = _map_yes_no(row.get("lymphovascular_invasion_L"))
        pni_v, pni_s = _map_yes_no(row.get("perineural_invasion_Pn"))

        pos = row.get("number_of_positive_lymph_nodes")
        exam = row.get("number_of_resected_lymph_nodes")
        pos_valid = isinstance(pos, (int, float)) and pos >= 0
        exam_valid = isinstance(exam, (int, float)) and exam >= 0

        golds.append(
            {
                "tumor_grade": {"value": gr, "status": "reported" if gr else "not_reported"},
                "margin_status": margin,
                "lymphovascular_invasion": {"value": lvi_v, "status": lvi_s},
                "perineural_invasion": {"value": pni_v, "status": pni_s},
                "t_stage": {"value": t_st, "status": "reported" if t_st else "not_reported"},
                "n_stage": {"value": n_st, "status": "reported" if n_st else "not_reported"},
                "lymph_nodes_examined": {"value": int(exam), "unit": "count", "status": "reported"} if exam_valid else {"value": None, "unit": None, "status": "not_reported"},
                "lymph_nodes_positive": {"value": int(pos), "unit": "count", "status": "explicitly_negative" if int(pos) == 0 else "reported"} if pos_valid else {"value": None, "unit": None, "status": "not_reported"},
                "lymph_node_status": {"value": "positive" if int(pos) > 0 else "negative", "status": "reported" if int(pos) > 0 else "explicitly_negative"} if pos_valid else {"value": None, "status": "not_reported"},
            }
        )
    return reports, golds, sites


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate on external HANCOCK cohort.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of reports (0 = all 742).")
    parser.add_argument("--include-llm", action="store_true", help="Also run Qwen2.5-1.5B evidence-agent voting.")
    parser.add_argument("--rules-voter", action="store_true", help="Include E0_regex as 4th voter.")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    reports, golds, sites = load_hancock(repo_root)
    if args.limit > 0:
        reports = reports[: args.limit]
        golds = golds[: args.limit]
        sites = sites[: args.limit]
    schema = load_ontology("common")
    ext = RegexExtractor()

    t0 = time.perf_counter()
    preds = []
    routes = {"auto_accept": 0, "human_review": 0, "abstain": 0}
    hard_flags = 0
    review_flags = 0
    for r in reports:
        raw = ext.extract(r, schema)
        vp, ef = verify_all_evidence(raw, r, run_id=r.report_id)
        sf = validate_against_schema(vp, schema, run_id=r.report_id)
        cf = validate_clinical_rules(vp, r, run_id=r.report_id)
        all_f = ef + sf + cf
        _, route, _ = assess_confidence_and_route(vp, all_f)
        routes[route.value] += 1
        hard_flags += sum(1 for f in all_f if f.severity.value == "hard")
        review_flags += sum(1 for f in all_f if f.severity.value == "review")
        preds.append(vp)
    dt = time.perf_counter() - t0

    em = compute_extraction_metrics(golds, preds, HANCOCK_VARS)
    ev = compute_evidence_metrics([r.original_text for r in reports], preds, HANCOCK_VARS)

    out: dict[str, Any] = {
        "dataset": "HANCOCK (external German HNSC cohort, operative/surgery reports)",
        "n_reports": len(reports),
        "runtime_sec": round(dt, 2),
        "latency_ms_per_report": round((dt / max(len(reports), 1)) * 1000.0, 2),
        "extraction": em,
        "evidence": ev,
        "routing": routes,
        "validation_flags": {"hard": hard_flags, "review": review_flags},
        "human_review_rate": round((routes["human_review"] + routes["abstain"]) / max(len(reports), 1), 4),
    }

    print(f"HANCOCK E0_regex n={len(reports)} in {dt:.2f}s ({out['latency_ms_per_report']} ms/rpt)", flush=True)
    print("Aggregate:", em["aggregate"], flush=True)
    print("Evidence:", ev, flush=True)
    print("Routing:", routes, "Flags:", out["validation_flags"], flush=True)

    if args.include_llm:
        llm = LLMExtractor(model_name=args.model, backend="mlx", max_tokens=args.max_tokens, temperature=0.0)
        label = "E3_ev_agent_vote3_plus_rules" if args.rules_voter else "E3_ev_agent_vote3"
        print(f"\n=== Running {label} ({args.model}) on HANCOCK n={len(reports)} ===", flush=True)
        lt0 = time.perf_counter()
        l_preds = []
        l_routes = {"auto_accept": 0, "human_review": 0, "abstain": 0}
        l_hard = 0
        l_rev = 0
        for idx, (r, rx_p) in enumerate(zip(reports, preds), 1):
            rt0 = time.perf_counter()
            extras = [rx_p] if args.rules_voter else None
            lp, st = llm.extract_with_evidence_agent_voting(
                r,
                schema,
                target_variables=HANCOCK_VARS,
                extra_voters=extras,
            )
            vp, ef = verify_all_evidence(lp, r, run_id=r.report_id)
            sf = validate_against_schema(vp, schema, run_id=r.report_id)
            cf = validate_clinical_rules(vp, r, run_id=r.report_id)
            all_f = ef + sf + cf
            _, route, _ = assess_confidence_and_route(vp, all_f)
            l_routes[route.value] += 1
            l_hard += sum(1 for f in all_f if f.severity.value == "hard")
            l_rev += sum(1 for f in all_f if f.severity.value == "review")
            l_preds.append(vp)
            print(
                f"  [{idx}/{len(reports)}] {r.report_id} ({time.perf_counter() - rt0:.1f}s) "
                f"ev_vars={st['evidence_vars_found']}/{len(HANCOCK_VARS)} valid_voters={st['valid_json_voters']}/{st['n_prompt_voters']}",
                flush=True,
            )
        ldt = time.perf_counter() - lt0
        lem = compute_extraction_metrics(golds, l_preds, HANCOCK_VARS)
        lev = compute_evidence_metrics([r.original_text for r in reports], l_preds, HANCOCK_VARS)
        out[label] = {
            "model": args.model,
            "runtime_sec": round(ldt, 2),
            "latency_ms_per_report": round((ldt / max(len(reports), 1)) * 1000.0, 2),
            "extraction": lem,
            "evidence": lev,
            "routing": l_routes,
            "validation_flags": {"hard": l_hard, "review": l_rev},
            "human_review_rate": round((l_routes["human_review"] + l_routes["abstain"]) / max(len(reports), 1), 4),
        }
        print(f"HANCOCK {label}: EM={lem['aggregate']['exact_match']:.4f} StAcc={lem['aggregate']['status_accuracy']:.4f} EvPrec={lev['evidence_precision']} Routing={l_routes}", flush=True)

    out_path = Path(args.output) if args.output else (
        repo_root / "flagit_pathology" / "experiments" / "text_to_structured" / "results" / "hancock_external_eval.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
