"""Phase 2: Synthetic summary, controlled omission, paraphrase, partial, and contradiction dataset builder.

Constructs strictly patient-disjoint train, validation, untouched test, held-out
cancer-type generalization test, and a 250-pair human-inspectable evaluation set.

Example usage:
    python -m src.synthetic_data.dataset_builder --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

from src.config import load_config, resolve_path
from src.synthetic_data.summarizer import summarize_findings
from src.synthetic_data.transformations import (
    CLINICAL_IMPORTANCE_WEIGHTS,
    COVERAGE_LABEL_TO_ID,
    COVERAGE_LABELS,
    transform_finding,
)
from src.utils import save_json, set_seed, setup_logging

logger = logging.getLogger("ceoa.synthetic_data")

# Proxy severity mapping (explicitly documented as clinically informed heuristic rubric, NOT patient harm prediction)
SEVERITY_LABELS: List[str] = ["None", "Low", "Moderate", "High", "Critical"]
SEVERITY_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(SEVERITY_LABELS)}


def compute_proxy_severity(
    is_salient: int,
    coverage_label: str,
    finding_type: str,
    polarity: str,
) -> Tuple[str, int]:
    """Assign a transparent clinically informed proxy severity category for an omission/contradiction.

    IMPORTANT: This does NOT predict actual patient harm; it encodes a proxy
    oncology synoptic priority rubric pending clinician validation.

    Args:
        is_salient: Binary salience flag (1 = clinically salient).
        coverage_label: Coverage status (`Fully covered`, `Partially covered`, `Not covered`, `Contradicted`).
        finding_type: Canonical finding category.
        polarity: Canonical polarity label.

    Returns:
        Tuple `(severity_category, severity_id)`.
    """
    if coverage_label == "Fully covered" or is_salient == 0:
        return "None", SEVERITY_TO_ID["None"]

    weight = CLINICAL_IMPORTANCE_WEIGHTS.get(finding_type, 0.5)

    # Contradictions of core staging/diagnostic/margin/nodal/biomarker facts are Critical
    if coverage_label == "Contradicted":
        if weight >= 0.80:
            return "Critical", SEVERITY_TO_ID["Critical"]
        return "High", SEVERITY_TO_ID["High"]

    if coverage_label == "Not covered":
        if weight >= 0.90:
            return "Critical", SEVERITY_TO_ID["Critical"]
        if weight >= 0.78:
            return "High", SEVERITY_TO_ID["High"]
        if weight >= 0.60:
            return "Moderate", SEVERITY_TO_ID["Moderate"]
        return "Low", SEVERITY_TO_ID["Low"]

    # Partially covered salient findings
    if coverage_label == "Partially covered":
        if weight >= 0.90:
            return "Moderate", SEVERITY_TO_ID["Moderate"]
        return "Low", SEVERITY_TO_ID["Low"]

    return "None", SEVERITY_TO_ID["None"]


def _select_distinct_findings(
    report_sents: pd.DataFrame,
    max_findings: int,
    rng: random.Random,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Select one representative sentence per distinct salient finding type plus non-salient distractors.

    Ensuring at most one source finding per `finding_type` per synthetic summary
    prevents accidental cross-sentence leakage where an omitted finding of type X
    is inadvertently still covered by another retained sentence of type X.

    Args:
        report_sents: All sentences belonging to a single pathology report.
        max_findings: Maximum total salient findings to include per report.
        rng: Deterministic random generator.

    Returns:
        Tuple `(salient_df, nonsalient_df)` selected for this report.
    """
    salient_pool = report_sents[report_sents["proxy_salient"] == 1].copy()
    nonsalient_pool = report_sents[report_sents["proxy_salient"] == 0].copy()

    # Prefer FINAL_DIAGNOSIS / SYNOPTIC_SUMMARY / MICROSCOPIC sentences when multiple exist per finding_type
    section_rank = {
        "FINAL_DIAGNOSIS": 0,
        "SYNOPTIC_SUMMARY": 1,
        "IMMUNOHISTOCHEMISTRY": 2,
        "ADDENDUM": 3,
        "MICROSCOPIC_DESCRIPTION": 4,
        "GROSS_DESCRIPTION": 5,
        "COMMENT": 6,
        "CLINICAL_HISTORY": 7,
        "UNSTRUCTURED": 8,
        "SPECIMEN": 9,
        "HEADER_PREAMBLE": 10,
    }
    salient_pool["_sec_rank"] = salient_pool["section"].map(lambda s: section_rank.get(s, 11))
    # Prefer clear positive/negative assertions over uncertain ones for crisp controlled perturbations
    pol_rank = {"Negative": 0, "Positive": 1, "Uncertain": 2, "Not applicable": 3}
    salient_pool["_pol_rank"] = salient_pool["polarity"].map(lambda p: pol_rank.get(p, 3))

    salient_pool = salient_pool.sort_values(["_sec_rank", "_pol_rank", "sentence_id"])
    dedup_salient = salient_pool.drop_duplicates(subset=["finding_type"], keep="first").copy()

    if len(dedup_salient) > max_findings:
        idx_list = list(dedup_salient.index)
        rng.shuffle(idx_list)
        dedup_salient = dedup_salient.loc[idx_list[:max_findings]].sort_values("sentence_id")

    # Sample 2-4 non-salient sentences per report to evaluate end-to-end salience filtering
    n_non = min(len(nonsalient_pool), max(2, min(4, len(dedup_salient) // 2)))
    if n_non > 0:
        non_idx = list(nonsalient_pool.index)
        rng.shuffle(non_idx)
        chosen_non = nonsalient_pool.loc[non_idx[:n_non]].sort_values("sentence_id")
    else:
        chosen_non = nonsalient_pool.iloc[:0]

    return dedup_salient.drop(columns=["_sec_rank", "_pol_rank"]), chosen_non


def _build_split_examples(
    sentences_df: pd.DataFrame,
    report_ids: List[str],
    split_name: str,
    cfg: Dict[str, Any],
    seed_offset: int,
) -> pd.DataFrame:
    """Generate synthetic report summaries and labeled source-summary pairs for a split of reports."""
    rng = random.Random(cfg["project"]["seed"] + seed_offset)
    syn_cfg = cfg["synthetic_data"]
    max_findings = int(syn_cfg["max_findings_per_report"])
    paraphrase_prob = float(syn_cfg["paraphrase_probability"])
    use_llm = bool(syn_cfg.get("use_llm_api", False))
    llm_model = str(syn_cfg.get("llm_model", "gpt-4o-mini"))

    class_weights_cfg = syn_cfg["target_class_balance"]
    class_choices = [
        ("Fully covered", float(class_weights_cfg["fully_covered"])),
        ("Partially covered", float(class_weights_cfg["partially_covered"])),
        ("Not covered", float(class_weights_cfg["not_covered"])),
        ("Contradicted", float(class_weights_cfg["contradicted"])),
    ]
    labels_order = [c[0] for c in class_choices]
    probs_order = [c[1] for c in class_choices]

    subset = sentences_df[sentences_df["report_id"].isin(set(report_ids))].copy()
    grouped = {rid: grp for rid, grp in subset.groupby("report_id", sort=False)}

    records: List[Dict[str, Any]] = []
    for rid in tqdm(report_ids, desc=f"Phase 2: Generating {split_name} synthetic summaries"):
        grp = grouped.get(rid)
        if grp is None or grp.empty:
            continue

        salient_df, nonsalient_df = _select_distinct_findings(grp, max_findings=max_findings, rng=rng)
        if len(salient_df) < int(syn_cfg["min_salient_findings_per_report"]):
            continue

        cancer_type = str(salient_df.iloc[0]["cancer_type"])
        patient_id = str(salient_df.iloc[0]["patient_id"])

        # Assign target coverage label to each salient finding, guaranteeing at least 1 covered & 1 omitted
        n_sal = len(salient_df)
        assigned_labels = rng.choices(labels_order, weights=probs_order, k=n_sal)
        if "Fully covered" not in assigned_labels:
            assigned_labels[0] = "Fully covered"
        if "Not covered" not in assigned_labels and n_sal >= 2:
            assigned_labels[1] = "Not covered"

        summary_sentences: List[str] = []
        per_finding_meta: List[Tuple[Any, str, str, Optional[str]]] = []

        for row, target_cov in zip(salient_df.itertuples(index=False), assigned_labels):
            transformed_sent, style = transform_finding(
                sentence=row.sentence,
                finding_type=row.finding_type,
                polarity=row.polarity,
                target_coverage=target_cov,
                paraphrase_prob=paraphrase_prob,
                rng=rng,
            )
            if transformed_sent is not None:
                summary_sentences.append(transformed_sent)
            per_finding_meta.append((row, target_cov, style, transformed_sent))

        # Shuffle summary sentences slightly (keeping diagnosis first if present) for natural summary order
        if len(summary_sentences) > 2:
            tail = summary_sentences[1:]
            rng.shuffle(tail)
            summary_sentences = [summary_sentences[0]] + tail

        summary_text = summarize_findings(
            included_sentences=summary_sentences,
            cancer_type=cancer_type,
            use_llm_api=use_llm,
            llm_model=llm_model,
        )

        # Record all salient findings with ground-truth coverage, omission flag, and proxy severity
        for row, target_cov, style, matched_span in per_finding_meta:
            sev_label, sev_id = compute_proxy_severity(
                is_salient=1,
                coverage_label=target_cov,
                finding_type=row.finding_type,
                polarity=row.polarity,
            )
            is_omission = int(target_cov in {"Not covered", "Partially covered", "Contradicted"})
            records.append(
                {
                    "patient_id": patient_id,
                    "report_id": rid,
                    "cancer_type": cancer_type,
                    "split": split_name,
                    "section": row.section,
                    "sentence_id": int(row.sentence_id),
                    "relative_position": float(row.relative_position),
                    "source_sentence": row.sentence,
                    "summary_text": summary_text,
                    "relevant_summary_span": matched_span or "",
                    "finding_type": row.finding_type,
                    "polarity": row.polarity,
                    "is_salient": 1,
                    "coverage_label": target_cov,
                    "coverage_id": COVERAGE_LABEL_TO_ID[target_cov],
                    "transformation_style": style,
                    "is_paraphrase": int(style.startswith("paraphrase")),
                    "is_omission_or_issue": is_omission,
                    "is_strict_omission": int(target_cov == "Not covered"),
                    "is_contradiction": int(target_cov == "Contradicted"),
                    "severity_label": sev_label,
                    "severity_id": sev_id,
                    "source": "synthetic_controlled",
                }
            )

        # Also add non-salient sentences from the same report (excluded from summary -> Not covered, NOT an important omission)
        for row in nonsalient_df.itertuples(index=False):
            records.append(
                {
                    "patient_id": patient_id,
                    "report_id": rid,
                    "cancer_type": cancer_type,
                    "split": split_name,
                    "section": row.section,
                    "sentence_id": int(row.sentence_id),
                    "relative_position": float(row.relative_position),
                    "source_sentence": row.sentence,
                    "summary_text": summary_text,
                    "relevant_summary_span": "",
                    "finding_type": row.finding_type,
                    "polarity": row.polarity,
                    "is_salient": 0,
                    "coverage_label": "Not covered",
                    "coverage_id": COVERAGE_LABEL_TO_ID["Not covered"],
                    "transformation_style": "nonsalient_excluded",
                    "is_paraphrase": 0,
                    "is_omission_or_issue": 0,
                    "is_strict_omission": 0,
                    "is_contradiction": 0,
                    "severity_label": "None",
                    "severity_id": SEVERITY_TO_ID["None"],
                    "source": "synthetic_controlled",
                }
            )

    return pd.DataFrame(records)


def _sample_eligible_reports(
    reports_df: pd.DataFrame,
    n_reports: int,
    min_salient: int,
    seed: int,
) -> List[str]:
    """Sample reports stratified across cancer types that have enough salient findings."""
    eligible = reports_df[reports_df["num_proxy_salient"] >= min_salient].copy()
    if len(eligible) <= n_reports:
        return eligible["report_id"].tolist()

    rng = np.random.default_rng(seed)
    # Stratified sampling proportional to cancer_type frequency
    chosen: List[str] = []
    counts = eligible["cancer_type"].value_counts()
    for ct, cnt in counts.items():
        ct_ids = eligible.loc[eligible["cancer_type"] == ct, "report_id"].to_numpy().copy()
        rng.shuffle(ct_ids)
        take = max(1, int(round(n_reports * (cnt / len(eligible)))))
        chosen.extend(ct_ids[: min(take, len(ct_ids))].tolist())

    rng.shuffle(chosen)
    return chosen[:n_reports]


def build_inspectable_eval_set(test_df: pd.DataFrame, n_pairs: int = 250, seed: int = 42) -> pd.DataFrame:
    """Create a balanced, human-inspectable evaluation set of at least 200 source-summary pairs."""
    salient_test = test_df[test_df["is_salient"] == 1].copy()
    per_class = max(1, n_pairs // len(COVERAGE_LABELS))
    sampled_parts: List[pd.DataFrame] = []
    for cov in COVERAGE_LABELS:
        sub = salient_test[salient_test["coverage_label"] == cov]
        k = min(len(sub), per_class)
        if k > 0:
            sampled_parts.append(sub.sample(n=k, random_state=seed))

    combined = pd.concat(sampled_parts, ignore_index=True)
    # Top up to exact n_pairs if rounding left a remainder
    if len(combined) < n_pairs and len(salient_test) > len(combined):
        remaining = salient_test.drop(index=combined.index, errors="ignore")
        extra_n = min(len(remaining), n_pairs - len(combined))
        if extra_n > 0:
            combined = pd.concat([combined, remaining.sample(n=extra_n, random_state=seed)], ignore_index=True)

    return combined.reset_index(drop=True)


def run_phase2_synthetic_generation(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Phase 2 end-to-end and verify zero patient leakage across all synthetic splits."""
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    processed_dir = resolve_path(cfg, "processed_dir")
    synthetic_dir = resolve_path(cfg, "synthetic_dir")
    results_dir = resolve_path(cfg, "results_dir")
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    reports_df = pl.read_parquet(processed_dir / "tcga_reports.parquet").to_pandas()
    sentences_df = pl.read_parquet(processed_dir / "tcga_sentences.parquet").to_pandas()

    syn_cfg = cfg["synthetic_data"]
    min_sal = int(syn_cfg["min_salient_findings_per_report"])
    heldout_cancers = set(cfg["ingestion"]["heldout_cancer_types"])

    # In-domain splits exclude heldout_cancer_types from train/val so Experiment F tests TRUE unseen cancer types!
    in_domain_train = reports_df[(reports_df["split"] == "train") & (~reports_df["cancer_type"].isin(heldout_cancers))]
    in_domain_val = reports_df[(reports_df["split"] == "val") & (~reports_df["cancer_type"].isin(heldout_cancers))]
    in_domain_test = reports_df[(reports_df["split"] == "test") & (~reports_df["cancer_type"].isin(heldout_cancers))]
    heldout_cancer_test = reports_df[reports_df["cancer_type"].isin(heldout_cancers)]

    train_rids = _sample_eligible_reports(in_domain_train, int(syn_cfg["num_train_reports"]), min_sal, seed=101)
    val_rids = _sample_eligible_reports(in_domain_val, int(syn_cfg["num_val_reports"]), min_sal, seed=202)
    test_rids = _sample_eligible_reports(in_domain_test, int(syn_cfg["num_test_reports"]), min_sal, seed=303)
    gen_rids = _sample_eligible_reports(heldout_cancer_test, int(syn_cfg["num_generalization_test_reports"]), min_sal, seed=404)

    train_df = _build_split_examples(sentences_df, train_rids, "train", cfg, seed_offset=11)
    val_df = _build_split_examples(sentences_df, val_rids, "val", cfg, seed_offset=22)
    test_df = _build_split_examples(sentences_df, test_rids, "test", cfg, seed_offset=33)
    gen_df = _build_split_examples(sentences_df, gen_rids, "heldout_cancer_test", cfg, seed_offset=44)

    # Strict patient-disjointness assertion across ALL four synthetic splits
    p_sets = {
        "train": set(train_df["patient_id"]),
        "val": set(val_df["patient_id"]),
        "test": set(test_df["patient_id"]),
        "heldout_cancer_test": set(gen_df["patient_id"]),
    }
    for a in p_sets:
        for b in p_sets:
            if a < b:
                overlap = len(p_sets[a] & p_sets[b])
                assert overlap == 0, f"Patient leakage between {a} and {b}: {overlap}"

    # Verify zero cancer type overlap between train and heldout_cancer_test
    assert len(set(train_df["cancer_type"]) & set(gen_df["cancer_type"])) == 0, "Cancer type leakage in Experiment F split!"

    inspectable_df = build_inspectable_eval_set(
        test_df,
        n_pairs=int(syn_cfg["inspectable_eval_pairs"]),
        seed=cfg["project"]["seed"],
    )

    # Save Parquet and CSV artifacts
    train_out = synthetic_dir / "train_pairs.parquet"
    val_out = synthetic_dir / "val_pairs.parquet"
    test_out = synthetic_dir / "test_pairs.parquet"
    gen_out = synthetic_dir / "heldout_cancer_test_pairs.parquet"
    insp_parquet = synthetic_dir / "inspectable_eval_250.parquet"
    insp_csv = synthetic_dir / "inspectable_eval_250.csv"

    pl.from_pandas(train_df).write_parquet(train_out)
    pl.from_pandas(val_df).write_parquet(val_out)
    pl.from_pandas(test_df).write_parquet(test_out)
    pl.from_pandas(gen_df).write_parquet(gen_out)
    pl.from_pandas(inspectable_df).write_parquet(insp_parquet)
    inspectable_df.to_csv(insp_csv, index=False)

    def _split_stats(df: pd.DataFrame) -> Dict[str, Any]:
        sal = df[df["is_salient"] == 1]
        return {
            "total_rows": int(len(df)),
            "salient_rows": int(len(sal)),
            "nonsalient_rows": int(len(df) - len(sal)),
            "unique_patients": int(df["patient_id"].nunique()),
            "unique_reports": int(df["report_id"].nunique()),
            "cancer_types": int(df["cancer_type"].nunique()),
            "salient_coverage_counts": sal["coverage_label"].value_counts().to_dict(),
            "paraphrase_count": int(sal["is_paraphrase"].sum()),
            "negative_finding_count": int((sal["polarity"] == "Negative").sum()),
            "severity_counts": sal["severity_label"].value_counts().to_dict(),
        }

    summary = {
        "phase": "phase2_synthetic_data_generation",
        "train": _split_stats(train_df),
        "val": _split_stats(val_df),
        "test": _split_stats(test_df),
        "heldout_cancer_test": _split_stats(gen_df),
        "inspectable_eval_pairs": int(len(inspectable_df)),
        "heldout_cancer_types": sorted(list(set(gen_df["cancer_type"]))),
        "patient_leakage_verified_zero": True,
        "cancer_type_leakage_verified_zero": True,
        "artifacts": {
            "train_parquet": str(train_out),
            "val_parquet": str(val_out),
            "test_parquet": str(test_out),
            "heldout_cancer_test_parquet": str(gen_out),
            "inspectable_eval_csv": str(insp_csv),
        },
    }
    save_json(summary, results_dir / "phase2_summary.json")
    logger.info(
        "Phase 2 complete: train=%d, val=%d, test=%d, heldout_cancer=%d, inspectable=%d",
        len(train_df),
        len(val_df),
        len(test_df),
        len(gen_df),
        len(inspectable_df),
    )
    return summary


def main() -> None:
    """CLI entry point for Phase 2 synthetic summary and omission dataset generation."""
    parser = argparse.ArgumentParser(description="Run Phase 2 synthetic dataset builder.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    summary = run_phase2_synthetic_generation(cfg)
    print(f"Phase 2 complete: train={summary['train']['total_rows']}, test={summary['test']['total_rows']}")


if __name__ == "__main__":
    main()
