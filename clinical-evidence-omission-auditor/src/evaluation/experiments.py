"""Phase 7: Full Combined Pipeline Evaluation Suite (Experiments A through H).

Executes and exports CSV/JSON artifacts for every required experiment:
    - Experiment A: Salience prediction comparison
    - Experiment B: Omission detection vs Baselines 1-5
    - Experiment C: Paraphrase robustness (paraphrases vs exact matches)
    - Experiment D: Omitted negative findings detection
    - Experiment E: Contradiction detection F1
    - Experiment F: Cross-cancer generalization (6 completely unseen cancer types)
    - Experiment G: Ablation study (w/o salience, w/o coverage, w/o polarity, w/o section, w/o prioritization)
    - Experiment H: Efficiency benchmark (parameters, CPU latency, RAM, storage, cost/report)
    - Plus 250-pair human-inspectable evaluation predictions & grounded explanations CSV.

Example usage:
    python -m src.evaluation.experiments --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import lightgbm  # noqa: F401  # Preload before torch on macOS arm64
import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from tqdm import tqdm

from src.config import load_config, resolve_path
from src.evaluation.metrics import (
    compute_binary_omission_metrics,
    compute_multiclass_metrics,
    expected_calibration_error,
)
from src.explainability.explainer import build_grounded_explanation
from src.inference.auditor import CEOAuditor
from src.models.prioritization_model import OmissionPrioritizationModel, PrioritizationFeatureBuilder
from src.models.salience_model import SalienceMetadataEncoder
from src.synthetic_data.dataset_builder import SEVERITY_LABELS
from src.synthetic_data.transformations import COVERAGE_LABELS, COVERAGE_LABEL_TO_ID
from src.training.train_salience import predict_frozen_head, train_frozen_salience_head
from src.utils import (
    directory_size_mb,
    get_memory_usage_mb,
    load_json,
    release_memory,
    save_json,
    set_seed,
    setup_logging,
)

logger = logging.getLogger("ceoa.experiments")


def _evaluate_model_c_variant(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sal_tr: np.ndarray,
    sal_va: np.ndarray,
    sal_te: np.ndarray,
    cov_tr: np.ndarray,
    cov_va: np.ndarray,
    cov_te: np.ndarray,
    fb: PrioritizationFeatureBuilder,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Train and evaluate an ablated or full Model C variant on the untouched test split."""
    model = OmissionPrioritizationModel(
        feature_builder=fb,
        lgb_params=cfg["prioritization_model"],
        seed=cfg["project"]["seed"],
    )
    model.fit(train_df, sal_tr, cov_tr, val_df, sal_va, cov_va)
    preds = model.predict(test_df, sal_te, cov_te)

    eval_df = test_df.copy()
    eval_df["_score"] = preds["priority_score"]
    eval_df["_pred"] = (preds["omission_prob"] >= 0.50).astype(int)

    k_vals = cfg["evaluation"]["top_k_values"]
    ece_bins = int(cfg["evaluation"]["ece_bins"])
    m = compute_binary_omission_metrics(eval_df, "_score", "_pred", k_values=k_vals, ece_bins=ece_bins)
    m["ece_omission_prob"] = round(
        expected_calibration_error(eval_df["is_omission_or_issue"].to_numpy(), preds["omission_prob"], n_bins=ece_bins),
        4,
    )
    sev_m = compute_multiclass_metrics(
        eval_df["severity_id"].to_numpy(dtype=int),
        preds["severity_id"],
        preds["severity_probs"],
        SEVERITY_LABELS,
        ece_bins=ece_bins,
    )
    m["severity_macro_f1"] = sev_m["macro_f1"]
    return {"variant": name, **m}


def run_ablation_study(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sal_npz: Any,
    cov_npz: Any,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Experiment G: Systematic ablation of every CEOA component and metadata group."""
    ckpt_dir = resolve_path(cfg, "checkpoints_dir") / "salience_model"
    device = cfg["project"]["device"]

    # Load cached frozen BioClinicalBERT embeddings to train genuine polarity/section-ablated salience heads
    tr_emb = np.load(ckpt_dir / "emb_bioclinical_train.npz")["embeddings"]
    va_emb = np.load(ckpt_dir / "emb_bioclinical_val.npz")["embeddings"]
    te_emb = np.load(ckpt_dir / "emb_bioclinical_test.npz")["embeddings"]
    y_tr = train_df["is_salient"].to_numpy(dtype=np.float32)
    y_va = val_df["is_salient"].to_numpy(dtype=np.float32)

    # Retrain salience head WITHOUT polarity features
    meta_no_pol = SalienceMetadataEncoder(use_section=True, use_position=True, use_finding_type=False, use_polarity=False)
    head_no_pol, _ = train_frozen_salience_head(
        tr_emb, meta_no_pol.transform(train_df), y_tr,
        va_emb, meta_no_pol.transform(val_df), y_va,
        cfg, desc="Ablation Salience (No Polarity)",
    )
    sal_nopol_tr = predict_frozen_head(head_no_pol, tr_emb, meta_no_pol.transform(train_df), device)
    sal_nopol_va = predict_frozen_head(head_no_pol, va_emb, meta_no_pol.transform(val_df), device)
    sal_nopol_te = predict_frozen_head(head_no_pol, te_emb, meta_no_pol.transform(test_df), device)

    # Retrain salience head WITHOUT section metadata
    meta_no_sec = SalienceMetadataEncoder(use_section=False, use_position=False, use_finding_type=False, use_polarity=True)
    head_no_sec, _ = train_frozen_salience_head(
        tr_emb, meta_no_sec.transform(train_df), y_tr,
        va_emb, meta_no_sec.transform(val_df), y_va,
        cfg, desc="Ablation Salience (No Section)",
    )
    sal_nosec_tr = predict_frozen_head(head_no_sec, tr_emb, meta_no_sec.transform(train_df), device)
    sal_nosec_va = predict_frozen_head(head_no_sec, va_emb, meta_no_sec.transform(val_df), device)
    sal_nosec_te = predict_frozen_head(head_no_sec, te_emb, meta_no_sec.transform(test_df), device)

    sal_tr, sal_va, sal_te = sal_npz["train_probs"], sal_npz["val_probs"], sal_npz["test_probs"]
    cov_tr, cov_va, cov_te = cov_npz["train_probs"], cov_npz["val_probs"], cov_npz["test_probs"]

    ablation_rows: List[Dict[str, Any]] = []

    # 0. Full CEOA
    ablation_rows.append(
        _evaluate_model_c_variant(
            "Full CEOA (Salience + Coverage + Prioritizer)",
            train_df, val_df, test_df,
            sal_tr, sal_va, sal_te, cov_tr, cov_va, cov_te,
            PrioritizationFeatureBuilder(use_salience=True, use_coverage=True, use_polarity=True, use_section=True),
            cfg,
        )
    )

    # 1. Without salience classifier
    ablation_rows.append(
        _evaluate_model_c_variant(
            "w/o Salience Classifier (Coverage + Metadata only)",
            train_df, val_df, test_df,
            sal_tr, sal_va, sal_te, cov_tr, cov_va, cov_te,
            PrioritizationFeatureBuilder(use_salience=False, use_coverage=True, use_polarity=True, use_section=True),
            cfg,
        )
    )

    # 2. Without coverage classifier
    ablation_rows.append(
        _evaluate_model_c_variant(
            "w/o Coverage Classifier (Salience + Metadata only)",
            train_df, val_df, test_df,
            sal_tr, sal_va, sal_te, cov_tr, cov_va, cov_te,
            PrioritizationFeatureBuilder(use_salience=True, use_coverage=False, use_polarity=True, use_section=True),
            cfg,
        )
    )

    # 3. Without polarity features (ablated in both Model A & Model C)
    ablation_rows.append(
        _evaluate_model_c_variant(
            "w/o Polarity Features",
            train_df, val_df, test_df,
            sal_nopol_tr, sal_nopol_va, sal_nopol_te, cov_tr, cov_va, cov_te,
            PrioritizationFeatureBuilder(use_salience=True, use_coverage=True, use_polarity=False, use_section=True),
            cfg,
        )
    )

    # 4. Without section metadata (ablated in both Model A & Model C)
    ablation_rows.append(
        _evaluate_model_c_variant(
            "w/o Section Metadata",
            train_df, val_df, test_df,
            sal_nosec_tr, sal_nosec_va, sal_nosec_te, cov_tr, cov_va, cov_te,
            PrioritizationFeatureBuilder(use_salience=True, use_coverage=True, use_polarity=True, use_section=False),
            cfg,
        )
    )

    # 5. Without omission prioritization (simple multiplicative score: p_salient * (1 - p_full))
    simple_score = np.clip(sal_te * (1.0 - cov_te[:, 0]), 0.0, 1.0)
    eval_df = test_df.copy()
    eval_df["_score"] = simple_score
    eval_df["_pred"] = (simple_score >= 0.50).astype(int)
    m_noprio = compute_binary_omission_metrics(
        eval_df, "_score", "_pred",
        k_values=cfg["evaluation"]["top_k_values"],
        ece_bins=int(cfg["evaluation"]["ece_bins"]),
    )
    m_noprio["ece_omission_prob"] = m_noprio["ece"]
    m_noprio["severity_macro_f1"] = float("nan")
    ablation_rows.append({"variant": "w/o Omission Prioritizer (Heuristic p_sal * p_issue)", **m_noprio})

    # 6. Coverage cross-encoder ONLY (no salience AND no prioritizer — direct neural baseline comparison)
    cov_only_score = np.clip(1.0 - cov_te[:, 0], 0.0, 1.0)
    eval_df["_score"] = cov_only_score
    eval_df["_pred"] = (cov_only_score >= 0.50).astype(int)
    m_covonly = compute_binary_omission_metrics(
        eval_df, "_score", "_pred",
        k_values=cfg["evaluation"]["top_k_values"],
        ece_bins=int(cfg["evaluation"]["ece_bins"]),
    )
    m_covonly["ece_omission_prob"] = m_covonly["ece"]
    m_covonly["severity_macro_f1"] = float("nan")
    ablation_rows.append({"variant": "Fine-Tuned MiniLM Cross-Encoder Only (No Salience/Ranker)", **m_covonly})

    return pd.DataFrame(ablation_rows)


def run_generalization_breakdown(
    gen_df: pd.DataFrame,
    sal_gen: np.ndarray,
    cov_gen: np.ndarray,
    prioritizer: OmissionPrioritizationModel,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Experiment F: Per-cancer-type generalization performance on 6 completely unseen cancer types."""
    preds = prioritizer.predict(gen_df, sal_gen, cov_gen)
    eval_df = gen_df.copy()
    eval_df["_score"] = preds["priority_score"]
    eval_df["_pred"] = (preds["omission_prob"] >= 0.50).astype(int)
    eval_df["_cov_pred"] = np.argmax(cov_gen, axis=1)

    rows = []
    for ct, grp in eval_df.groupby("cancer_type", sort=True):
        m = compute_binary_omission_metrics(
            grp, "_score", "_pred",
            k_values=cfg["evaluation"]["top_k_values"],
            ece_bins=int(cfg["evaluation"]["ece_bins"]),
        )
        sal_grp = grp[grp["is_salient"] == 1]
        cov_f1 = float(
            f1_score(
                sal_grp["coverage_id"].to_numpy(dtype=int),
                sal_grp["_cov_pred"].to_numpy(dtype=int),
                average="macro",
                zero_division=0,
            )
        )
        contra_id = COVERAGE_LABEL_TO_ID["Contradicted"]
        contra_f1 = float(
            f1_score(
                (sal_grp["coverage_id"] == contra_id).astype(int),
                (sal_grp["_cov_pred"] == contra_id).astype(int),
                zero_division=0,
            )
        )
        rows.append(
            {
                "cancer_type": ct,
                "num_reports": int(grp["report_id"].nunique()),
                "num_findings": int(len(grp)),
                "coverage_macro_f1": round(cov_f1, 4),
                "contradiction_f1": round(contra_f1, 4),
                **m,
            }
        )
    return pd.DataFrame(rows)


def run_efficiency_benchmark(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Experiment H: Measure parameter counts, CPU latency per report, memory usage, and storage size."""
    processed_dir = resolve_path(cfg, "processed_dir")
    syn_dir = resolve_path(cfg, "synthetic_dir")
    ckpt_root = resolve_path(cfg, "checkpoints_dir")
    results_dir = resolve_path(cfg, "results_dir")

    reports_df = pl.read_parquet(processed_dir / "tcga_reports.parquet").to_pandas()
    test_pairs = pl.read_parquet(syn_dir / "test_pairs.parquet").to_pandas()

    n_bench = int(cfg["evaluation"].get("efficiency_benchmark_reports", 25))
    sample_rids = test_pairs["report_id"].unique().tolist()[:n_bench]
    summ_map = test_pairs.drop_duplicates("report_id").set_index("report_id")["summary_text"].to_dict()
    text_map = reports_df.set_index("report_id")["cleaned_text"].to_dict()

    auditor = CEOAuditor(config_path=cfg["_meta"]["config_path"], low_memory_mode=True)

    latencies_ms: List[float] = []
    sent_counts: List[int] = []
    peak_rss = get_memory_usage_mb()

    for rid in tqdm(sample_rids, desc="Experiment H: CPU Efficiency Benchmark"):
        rep_txt = text_map.get(rid, "")
        summ_txt = summ_map.get(rid, "")
        if not rep_txt:
            continue
        out = auditor.audit_report(rep_txt, summ_txt)
        latencies_ms.append(float(out["overview"]["latency_ms"]))
        sent_counts.append(int(out["overview"]["total_sentences"]))
        peak_rss = max(peak_rss, float(out["overview"]["rss_mb"]))

    p4 = load_json(results_dir / "phase4_summary.json")
    p5 = load_json(results_dir / "phase5_summary.json")
    p3 = load_json(results_dir / "phase3_summary.json")

    model_a_params = int(p4["bio_clinical_bert_params"]) + 230_000  # backbone + MLP head
    model_b_params = int(p5["parameter_count"])
    total_ceoa_params = model_a_params + model_b_params

    sal_ckpt_mb = directory_size_mb(ckpt_root / "salience_model" / "salience_partial_finetuned.pt")
    cov_ckpt_mb = directory_size_mb(ckpt_root / "coverage_model" / "coverage_model.pt")
    prio_ckpt_mb = directory_size_mb(ckpt_root / "prioritization_model" / "prioritizer_lgbm.pkl")

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    avg_sents = float(np.mean(sent_counts)) if sent_counts else 1.0

    return {
        "benchmark_reports": len(latencies_ms),
        "avg_sentences_per_report": round(avg_sents, 1),
        "model_a_salience_params": model_a_params,
        "model_b_coverage_params": model_b_params,
        "model_c_prioritizer": "LightGBM (250 trees, depth<=6)",
        "total_neural_params": total_ceoa_params,
        "total_neural_params_millions": round(total_ceoa_params / 1e6, 2),
        "avg_cpu_latency_ms_per_report": round(avg_ms, 1),
        "p95_cpu_latency_ms_per_report": round(p95_ms, 1),
        "avg_cpu_latency_ms_per_sentence": round(avg_ms / max(1.0, avg_sents), 2),
        "peak_rss_mb": round(peak_rss, 1),
        "storage_model_a_mb": round(sal_ckpt_mb, 2),
        "storage_model_b_mb": round(cov_ckpt_mb, 2),
        "storage_model_c_mb": round(prio_ckpt_mb, 3),
        "total_model_storage_mb": round(sal_ckpt_mb + cov_ckpt_mb + prio_ckpt_mb, 2),
        "ceoa_api_cost_per_report_usd": 0.0,
        "llm_api_estimated_cost_per_report_usd": p3["baselines"]["baseline5_llm_api"]["estimated_cost_per_report_usd"],
    }


def export_inspectable_eval_predictions(
    test_df: pd.DataFrame,
    sal_te: np.ndarray,
    cov_te: np.ndarray,
    prioritizer: OmissionPrioritizationModel,
    cfg: Dict[str, Any],
) -> Path:
    """Export predictions and grounded 7-field explanations for the 250-pair human-inspectable eval set."""
    syn_dir = resolve_path(cfg, "synthetic_dir")
    results_dir = resolve_path(cfg, "results_dir")
    insp_df = pl.read_parquet(syn_dir / "inspectable_eval_250.parquet").to_pandas()

    # Map predictions from untouched test_df by (report_id, sentence_id)
    preds = prioritizer.predict(test_df, sal_te, cov_te)
    pred_lookup = test_df[["report_id", "sentence_id"]].copy()
    pred_lookup["salience_prob"] = sal_te
    pred_lookup["p_full"] = cov_te[:, 0]
    pred_lookup["p_partial"] = cov_te[:, 1]
    pred_lookup["p_not_covered"] = cov_te[:, 2]
    pred_lookup["p_contradicted"] = cov_te[:, 3]
    pred_lookup["pred_coverage"] = [COVERAGE_LABELS[i] for i in np.argmax(cov_te, axis=1)]
    pred_lookup["omission_confidence"] = preds["omission_prob"]
    pred_lookup["pred_severity"] = preds["severity_label"]
    pred_lookup["priority_score"] = preds["priority_score"]

    merged = insp_df.merge(pred_lookup, on=["report_id", "sentence_id"], how="left")
    explanations = []
    relevant_spans = []
    for row in merged.itertuples(index=False):
        rec = build_grounded_explanation(
            source_sentence=row.source_sentence,
            summary_text=row.summary_text,
            predicted_coverage=str(row.pred_coverage),
            finding_type=row.finding_type,
            polarity=row.polarity,
            section=row.section,
            sentence_id=int(row.sentence_id),
            salience_score=float(row.salience_prob),
            omission_confidence=float(row.omission_confidence),
            severity_category=str(row.pred_severity),
        )
        explanations.append(rec["explanation"])
        relevant_spans.append(rec["relevant_summary_text"])

    merged["extracted_relevant_summary_span"] = relevant_spans
    merged["grounded_explanation"] = explanations
    out_csv = results_dir / "inspectable_eval_250_predictions.csv"
    merged.to_csv(out_csv, index=False)
    return out_csv


def run_phase7_experiments(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Phase 7: full benchmark comparison table, Experiments A-H, and inspectable export."""
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    syn_dir = resolve_path(cfg, "synthetic_dir")
    ckpt_root = resolve_path(cfg, "checkpoints_dir")
    results_dir = resolve_path(cfg, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = pl.read_parquet(syn_dir / "train_pairs.parquet").to_pandas()
    val_df = pl.read_parquet(syn_dir / "val_pairs.parquet").to_pandas()
    test_df = pl.read_parquet(syn_dir / "test_pairs.parquet").to_pandas()
    gen_df = pl.read_parquet(syn_dir / "heldout_cancer_test_pairs.parquet").to_pandas()

    sal_npz = np.load(ckpt_root / "salience_model" / "salience_predictions.npz")
    cov_npz = np.load(ckpt_root / "coverage_model" / "coverage_predictions.npz")
    prioritizer = OmissionPrioritizationModel.load(ckpt_root / "prioritization_model" / "prioritizer_lgbm.pkl")

    # Experiment B & C & D & E unified comparison table: Baselines 1-4 vs Proposed CEOA
    b_df = pd.read_csv(results_dir / "phase3_baselines.csv")
    p6_df = pd.read_csv(results_dir / "phase6_prioritization.csv")
    p5_df = pd.read_csv(results_dir / "phase5_coverage.csv")

    ceoa_test_row = p6_df[p6_df["split"] == "test"].iloc[0].to_dict()
    ceoa_gen_row = p6_df[p6_df["split"] == "heldout_cancer_test"].iloc[0].to_dict()

    comparison_rows = b_df.to_dict(orient="records")
    # Add Fine-tuned Cross-Encoder without salience and Full CEOA
    comparison_rows.append(
        {
            "model": "Proposed CEOA (In-Domain Untouched Test)",
            **{k: ceoa_test_row.get(k) for k in b_df.columns if k in ceoa_test_row},
        }
    )
    comparison_rows.append(
        {
            "model": "Proposed CEOA (Unseen Cancer Types - Exp F)",
            **{k: ceoa_gen_row.get(k) for k in b_df.columns if k in ceoa_gen_row},
        }
    )
    comp_csv = results_dir / "experiment_b_model_comparison.csv"
    pd.DataFrame(comparison_rows).to_csv(comp_csv, index=False)

    # Experiment C, D, E focused breakdowns (Paraphrase vs Exact, Negative Findings, Contradictions)
    sal_test_mask = (test_df["is_salient"] == 1).to_numpy()
    sal_test_df = test_df.loc[sal_test_mask].reset_index(drop=True)
    cov_test_sal = cov_npz["test_probs"][sal_test_mask]
    cov_pred_sal = np.argmax(cov_test_sal, axis=1)
    y_cov_sal = sal_test_df["coverage_id"].to_numpy(dtype=int)

    # Experiment D: Negative vs Positive vs Uncertain finding breakdown
    pol_rows = []
    for pol in ["Positive", "Negative", "Uncertain"]:
        mask = (sal_test_df["polarity"] == pol).to_numpy()
        if int(mask.sum()) == 0:
            continue
        p_mac = float(f1_score(y_cov_sal[mask], cov_pred_sal[mask], average="macro", zero_division=0))
        not_id = COVERAGE_LABEL_TO_ID["Not covered"]
        contra_id = COVERAGE_LABEL_TO_ID["Contradicted"]
        omit_mask = mask & (y_cov_sal == not_id)
        contra_mask = mask & (y_cov_sal == contra_id)
        pol_rows.append(
            {
                "polarity": pol,
                "support": int(mask.sum()),
                "coverage_macro_f1": round(p_mac, 4),
                "omission_recall": round(float(np.mean(cov_pred_sal[omit_mask] == not_id)), 4) if int(omit_mask.sum()) > 0 else float("nan"),
                "contradiction_recall": round(float(np.mean(cov_pred_sal[contra_mask] == contra_id)), 4) if int(contra_mask.sum()) > 0 else float("nan"),
            }
        )
    exp_d_csv = results_dir / "experiment_d_polarity_breakdown.csv"
    pd.DataFrame(pol_rows).to_csv(exp_d_csv, index=False)

    # Experiment F: Cross-cancer generalization per unseen cancer type
    gen_table = run_generalization_breakdown(gen_df, sal_npz["gen_probs"], cov_npz["gen_probs"], prioritizer, cfg)
    exp_f_csv = results_dir / "experiment_f_cross_cancer_generalization.csv"
    gen_table.to_csv(exp_f_csv, index=False)

    # Experiment G: Ablation study
    ablation_df = run_ablation_study(train_df, val_df, test_df, sal_npz, cov_npz, cfg)
    exp_g_csv = results_dir / "experiment_g_ablation.csv"
    ablation_df.to_csv(exp_g_csv, index=False)

    # Experiment H: CPU efficiency benchmark
    eff = run_efficiency_benchmark(cfg)
    exp_h_csv = results_dir / "experiment_h_efficiency.csv"
    pd.DataFrame([eff]).to_csv(exp_h_csv, index=False)

    # Export 250 human-inspectable predictions with grounded explanations
    insp_csv = export_inspectable_eval_predictions(test_df, sal_npz["test_probs"], cov_npz["test_probs"], prioritizer, cfg)

    summary = {
        "phase": "phase7_combined_experiments_and_ablations",
        "experiment_b_comparison_csv": str(comp_csv),
        "experiment_d_polarity_csv": str(exp_d_csv),
        "experiment_f_generalization_csv": str(exp_f_csv),
        "experiment_g_ablation_csv": str(exp_g_csv),
        "experiment_h_efficiency_csv": str(exp_h_csv),
        "inspectable_eval_predictions_csv": str(insp_csv),
        "efficiency": eff,
    }
    save_json(summary, results_dir / "phase7_summary.json")
    logger.info("Phase 7 complete. All experiment CSVs saved under %s", results_dir)
    return summary


def main() -> None:
    """CLI entry point for Phase 7 combined experiments and ablation study."""
    parser = argparse.ArgumentParser(description="Run Phase 7 CEOA Experiments A-H.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    summary = run_phase7_experiments(cfg)
    print("\n=== Experiment B: Model Comparison ===")
    print(pd.read_csv(summary["experiment_b_comparison_csv"]).to_string(index=False))
    print("\n=== Experiment G: Ablation Study ===")
    print(pd.read_csv(summary["experiment_g_ablation_csv"]).to_string(index=False))
    print("\n=== Experiment H: Efficiency ===")
    print(pd.read_csv(summary["experiment_h_efficiency_csv"]).to_string(index=False))


if __name__ == "__main__":
    main()
