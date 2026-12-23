"""Gold-label-only evaluation & leakage-free split helpers (TCGA-242 + HANCOCK)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from flagit_pathology.categorization.normalization import normalize_grade
from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import MissingnessStatus, PreprocessedReport
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.pipelines.benchmark import load_tcga242_gold
from flagit_pathology.preprocessing.normalize import preprocess_report
from flagit_pathology.validation.clinical_validator import validate_clinical_rules
from flagit_pathology.validation.evidence_validator import verify_all_evidence
from flagit_pathology.validation.schema_validator import validate_against_schema
from harness2_pathology.evaluator import compute_composite_score


def split_tcga242_gold(
    zip_path: Path,
    *,
    dev_size: int = 20,
    test_limit: int = 0,
    seed: int = 42,
) -> tuple[
    tuple[list[PreprocessedReport], list[dict[str, dict[str, Any]]]],
    tuple[list[PreprocessedReport], list[dict[str, dict[str, Any]]]],
]:
    """Deterministically split TCGA-242 into disjoint gold_dev and gold_test."""
    reports, golds, _cats = load_tcga242_gold(zip_path)
    indices = list(range(len(reports)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    dev_idx = indices[:dev_size]
    test_idx = indices[dev_size:]
    if test_limit > 0:
        test_idx = test_idx[:test_limit]

    dev_reports = [reports[i] for i in dev_idx]
    dev_golds = [golds[i] for i in dev_idx]
    test_reports = [reports[i] for i in test_idx]
    test_golds = [golds[i] for i in test_idx]

    dev_ids = {r.report_id for r in dev_reports}
    test_ids = {r.report_id for r in test_reports}
    assert not (dev_ids & test_ids), "Leakage detected between TCGA-242 dev and test!"
    return (dev_reports, dev_golds), (test_reports, test_golds)


def load_hancock_gold(
    repo_root: Path,
    *,
    limit: int = 0,
    seed: int = 42,
) -> tuple[list[PreprocessedReport], list[dict[str, dict[str, Any]]]]:
    """Load HANCOCK external cohort (Erlangen, non-TCGA) with gold table labels.

    Only variables that are directly present in HANCOCK's pathological_data.json
    are included in each gold dict (tumor_grade, lymph_nodes_examined,
    lymph_nodes_positive, lymph_node_status). Unmapped variables are omitted so
    they are never falsely scored as not_reported.
    """
    base = repo_root / "data" / "raw" / "hancock"
    table_path = base / "StructuredData" / "pathological_data.json"
    reports_dir = base / "TextData" / "reports_english"
    histories_dir = base / "TextData" / "histories_english"

    rows = json.loads(table_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(rows)

    reports: list[PreprocessedReport] = []
    golds: list[dict[str, dict[str, Any]]] = []
    for row in rows:
        pid = str(row["patient_id"])
        rep_path = reports_dir / f"SurgeryReport_{pid}.txt"
        if not rep_path.exists():
            continue
        hist_path = histories_dir / f"SurgeryReport_History_{pid}.txt"
        text = rep_path.read_text(encoding="utf-8", errors="replace")
        if hist_path.exists():
            text = text + "\n" + hist_path.read_text(encoding="utf-8", errors="replace")

        grading = row.get("grading")
        grade_val = normalize_grade(grading[-1]) if grading in {"G1", "G2", "G3"} else None
        gold: dict[str, dict[str, Any]] = {}
        if grade_val is not None:
            gold["tumor_grade"] = {"value": grade_val, "status": "reported"}

        exam = row.get("number_of_resected_lymph_nodes")
        if isinstance(exam, (int, float)) and exam >= 0:
            gold["lymph_nodes_examined"] = {"value": int(exam), "unit": "count", "status": "reported"}

        pos = row.get("number_of_positive_lymph_nodes")
        if isinstance(pos, (int, float)) and pos >= 0:
            pos_i = int(pos)
            gold["lymph_nodes_positive"] = {
                "value": pos_i,
                "unit": "count",
                "status": "reported" if pos_i > 0 else "explicitly_negative",
            }
            gold["lymph_node_status"] = {
                "value": "positive" if pos_i > 0 else "negative",
                "status": "reported" if pos_i > 0 else "explicitly_negative",
            }

        if not gold:
            continue

        reports.append(
            preprocess_report(
                report_id=f"hancock_{pid}",
                text=text,
                patient_id=f"hancock_{pid}",
                cancer_type="HNSCC",
                institution="hancock_erlangen_external",
                detect_sections=True,
            )
        )
        golds.append(gold)
        if limit > 0 and len(reports) >= limit:
            break

    return reports, golds


def evaluate_regex_on_gold(
    reports: list[PreprocessedReport],
    golds: list[dict[str, dict[str, Any]]],
    schema: OntologySchema,
    target_variables: list[str],
    *,
    split_name: str,
) -> dict[str, Any]:
    """Score flagit_pathology's deterministic RegexExtractor on gold labels."""
    rx = RegexExtractor()
    n_reports = len(reports)
    n_claims = 0
    ev_checked = 0
    ev_exact = 0
    unsupported = 0
    hard_flags = 0
    review_flags = 0
    reported_count = 0
    em_hits = 0
    em_total = 0
    st_hits = 0
    st_total = 0

    for idx, rep in enumerate(reports):
        preds = rx.extract(rep, schema)
        preds, ev_fl = verify_all_evidence(preds, rep, run_id=f"regex:{rep.report_id}")
        s_fl = validate_against_schema(preds, schema, run_id=f"regex:{rep.report_id}")
        c_fl = validate_clinical_rules(preds, rep, run_id=f"regex:{rep.report_id}")
        for fl in [*ev_fl, *s_fl, *c_fl]:
            sev = str(getattr(fl, "severity", "")).lower()
            if "hard" in sev:
                hard_flags += 1
            elif "review" in sev:
                review_flags += 1

        gold = golds[idx]
        for var in target_variables:
            p = preds.get(var)
            if p is None:
                continue
            n_claims += 1
            if p.status == MissingnessStatus.REPORTED:
                reported_count += 1
            if p.evidence is not None or p.status == MissingnessStatus.UNSUPPORTED:
                ev_checked += 1
                if p.status == MissingnessStatus.UNSUPPORTED:
                    unsupported += 1
                else:
                    ev_exact += 1
            if var in gold:
                g = gold[var]
                em_total += 1
                st_total += 1
                if p.status.value == g.get("status"):
                    st_hits += 1
                    if g.get("value") is None and p.value is None:
                        em_hits += 1
                    elif str(p.value).strip().lower() == str(g.get("value")).strip().lower():
                        em_hits += 1

    ev_prec = ev_exact / ev_checked if ev_checked > 0 else 0.0
    rep_rate = reported_count / max(1, n_claims)
    em_rate = em_hits / em_total if em_total > 0 else 0.0
    st_acc = st_hits / st_total if st_total > 0 else 0.0
    score = compute_composite_score(
        json_parse_rate=1.0,
        schema_valid_rate=1.0,
        evidence_exact_precision=ev_prec,
        hard_flag_rate=min(1.0, hard_flags / max(1, n_claims)),
        reported_rate=rep_rate,
        exact_match_rate=em_rate,
    )
    return {
        "split_name": split_name,
        "n_reports": n_reports,
        "n_scored_vars": em_total,
        "json_parse_rate": 1.0,
        "schema_valid_rate": 1.0,
        "evidence_checked": ev_checked,
        "evidence_exact_precision": round(ev_prec, 4),
        "unsupported_evidence_count": unsupported,
        "clinical_hard_flags": hard_flags,
        "clinical_review_flags": review_flags,
        "exact_match_rate": round(em_rate, 4),
        "status_accuracy": round(st_acc, 4),
        "composite_score": score,
    }
