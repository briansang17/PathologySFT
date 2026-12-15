"""Phase 5: Training and evaluating Model B (MiniLM-L6 4-Class Semantic Coverage Classifier).

Trains the MiniLM-L6 cross-encoder on controlled paraphrases, partial-coverage
transformations, omissions, and contradictions, then evaluates:
    - Macro F1, per-class precision/recall/F1, confusion matrix, ECE
    - Paraphrased vs exact-match coverage performance
    - Negative finding coverage/omission performance
    - Contradiction detection F1
    - Cross-cancer generalization on held-out cancer types

Example usage:
    python -m src.training.train_coverage --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.config import load_config, resolve_path
from src.evaluation.metrics import compute_multiclass_metrics
from src.models.coverage_model import (
    SemanticCoverageCrossEncoder,
    build_focused_summary_context,
    predict_coverage_probabilities,
)
from src.synthetic_data.transformations import COVERAGE_LABELS, COVERAGE_LABEL_TO_ID
from src.utils import (
    directory_size_mb,
    get_device,
    get_memory_usage_mb,
    release_memory,
    save_json,
    set_seed,
    setup_logging,
)

logger = logging.getLogger("ceoa.train_coverage")


class CoveragePairDataset(Dataset):
    """PyTorch Dataset of `(source_sentence, summary_text, coverage_id)` pairs."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.sources = df["source_sentence"].astype(str).tolist()
        self.summaries = df["summary_text"].astype(str).tolist()
        self.labels = df["coverage_id"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "source": self.sources[idx],
            "summary": self.summaries[idx],
            "label": int(self.labels[idx]),
        }


def _evaluate_coverage_slice(df: pd.DataFrame, probs: np.ndarray, ece_bins: int = 10) -> Dict[str, Any]:
    """Evaluate 4-class coverage metrics plus paraphrase vs exact and negative-finding slices."""
    sal_mask = (df["is_salient"] == 1).to_numpy()
    sal_df = df.loc[sal_mask].reset_index(drop=True)
    sal_probs = probs[sal_mask]
    y_true = sal_df["coverage_id"].to_numpy(dtype=int)
    y_pred = np.argmax(sal_probs, axis=1)

    metrics = compute_multiclass_metrics(y_true, y_pred, sal_probs, COVERAGE_LABELS, ece_bins=ece_bins)

    # Exact vs Paraphrase accuracy on Fully covered findings
    full_id = COVERAGE_LABEL_TO_ID["Fully covered"]
    exact_mask = (sal_df["coverage_id"] == full_id) & (sal_df["is_paraphrase"] == 0)
    para_mask = (sal_df["coverage_id"] == full_id) & (sal_df["is_paraphrase"] == 1)

    metrics["exact_match_recall"] = (
        round(float(np.mean(y_pred[exact_mask.to_numpy()] == full_id)), 4)
        if int(exact_mask.sum()) > 0
        else float("nan")
    )
    metrics["paraphrase_recall"] = (
        round(float(np.mean(y_pred[para_mask.to_numpy()] == full_id)), 4)
        if int(para_mask.sum()) > 0
        else float("nan")
    )
    metrics["paraphrase_false_omission_rate"] = (
        round(float(np.mean(y_pred[para_mask.to_numpy()] != full_id)), 4)
        if int(para_mask.sum()) > 0
        else float("nan")
    )

    # Contradiction F1 (binary one-vs-rest on Contradicted class)
    contra_id = COVERAGE_LABEL_TO_ID["Contradicted"]
    metrics["contradiction_f1"] = round(
        float(f1_score((y_true == contra_id).astype(int), (y_pred == contra_id).astype(int), zero_division=0)),
        4,
    )

    # Negative findings Macro F1 and Not-covered recall
    neg_mask = (sal_df["polarity"] == "Negative").to_numpy()
    if int(neg_mask.sum()) > 0:
        metrics["negative_findings_macro_f1"] = round(
            float(f1_score(y_true[neg_mask], y_pred[neg_mask], average="macro", zero_division=0)),
            4,
        )
        not_cov_id = COVERAGE_LABEL_TO_ID["Not covered"]
        neg_omit = neg_mask & (y_true == not_cov_id)
        metrics["negative_omission_recall"] = (
            round(float(np.mean(y_pred[neg_omit] == not_cov_id)), 4)
            if int(neg_omit.sum()) > 0
            else float("nan")
        )
    return metrics


def run_phase5_coverage(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Phase 5: train MiniLM-L6 4-class cross-encoder, save checkpoint & out-of-sample probs."""
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    syn_dir = resolve_path(cfg, "synthetic_dir")
    ckpt_dir = resolve_path(cfg, "checkpoints_dir") / "coverage_model"
    results_dir = resolve_path(cfg, "results_dir")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_full_df = pl.read_parquet(syn_dir / "train_pairs.parquet").to_pandas()
    val_full_df = pl.read_parquet(syn_dir / "val_pairs.parquet").to_pandas()
    test_full_df = pl.read_parquet(syn_dir / "test_pairs.parquet").to_pandas()
    gen_full_df = pl.read_parquet(syn_dir / "heldout_cancer_test_pairs.parquet").to_pandas()

    c_cfg = cfg["coverage_model"]
    device = get_device(cfg["project"]["device"])
    backbone_name = str(c_cfg["backbone_name"])
    max_length = int(c_cfg["max_length"])
    batch_size = int(c_cfg["batch_size"])
    eval_bs = int(c_cfg["eval_batch_size"])
    epochs = int(c_cfg["epochs"])
    ece_bins = int(cfg["evaluation"]["ece_bins"])

    # Train on all salient pairs + a balanced slice of non-salient Not-covered pairs for robust full-report inference
    sal_tr = train_full_df[train_full_df["is_salient"] == 1].copy()
    non_tr = train_full_df[train_full_df["is_salient"] == 0].sample(
        n=min(350, int((train_full_df["is_salient"] == 0).sum())),
        random_state=cfg["project"]["seed"],
    )
    train_fit_df = pd.concat([sal_tr, non_tr], ignore_index=True).sample(
        frac=1.0, random_state=cfg["project"]["seed"]
    ).reset_index(drop=True)

    max_tr = int(c_cfg.get("max_train_samples", 4800))
    if len(train_fit_df) > max_tr:
        train_fit_df = train_fit_df.iloc[:max_tr].reset_index(drop=True)

    val_sal_df = val_full_df[val_full_df["is_salient"] == 1].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    model = SemanticCoverageCrossEncoder(backbone_name=backbone_name, num_labels=4).to(device)
    param_count = model.parameter_count()

    # Inverse-frequency class weights to sharpen Contradicted and Partially covered recall
    counts = np.bincount(train_fit_df["coverage_id"].to_numpy(dtype=int), minlength=4).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * 4.0, 1.0)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(c_cfg.get("label_smoothing", 0.03)),
    )

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        focused_summaries = [
            build_focused_summary_context(b["source"], b["summary"]) for b in batch
        ]
        enc = tokenizer(
            [b["source"] for b in batch],
            focused_summaries,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    train_loader = DataLoader(
        CoveragePairDataset(train_fit_df),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(c_cfg["learning_rate"]),
        weight_decay=float(c_cfg["weight_decay"]),
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * float(c_cfg.get("warmup_ratio", 0.1))),
        num_training_steps=total_steps,
    )

    best_val_f1 = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Phase 5: Coverage epoch {ep + 1}/{epochs}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(c_cfg.get("gradient_clip", 1.0)))
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        # Validation evaluation
        val_sal_probs = predict_coverage_probabilities(
            model,
            tokenizer,
            val_sal_df["source_sentence"].tolist(),
            val_sal_df["summary_text"].tolist(),
            batch_size=eval_bs,
            max_length=max_length,
            device=str(device),
            desc=f"Val coverage ep {ep + 1}",
        )
        val_preds = np.argmax(val_sal_probs, axis=1)
        val_f1 = float(f1_score(val_sal_df["coverage_id"].to_numpy(dtype=int), val_preds, average="macro", zero_division=0))
        logger.info(
            "Coverage epoch %d/%d | train_loss=%.4f | val_macro_f1=%.4f",
            ep + 1,
            epochs,
            running_loss / max(1, len(train_loader)),
            val_f1,
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.perf_counter() - t0, 1)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    ckpt_path = model.save_checkpoint(
        ckpt_dir,
        extra_meta={
            "max_length": max_length,
            "best_val_macro_f1": best_val_f1,
            "parameter_count": param_count,
            "train_seconds": train_seconds,
        },
    )

    # Generate 4-class coverage probability predictions across all splits for Phase 6 & Phase 7
    train_probs = predict_coverage_probabilities(
        model, tokenizer, train_full_df["source_sentence"].tolist(), train_full_df["summary_text"].tolist(),
        batch_size=eval_bs, max_length=max_length, device=str(device), desc="Model B train preds",
    )
    val_probs = predict_coverage_probabilities(
        model, tokenizer, val_full_df["source_sentence"].tolist(), val_full_df["summary_text"].tolist(),
        batch_size=eval_bs, max_length=max_length, device=str(device), desc="Model B val preds",
    )
    test_probs = predict_coverage_probabilities(
        model, tokenizer, test_full_df["source_sentence"].tolist(), test_full_df["summary_text"].tolist(),
        batch_size=eval_bs, max_length=max_length, device=str(device), desc="Model B test preds",
    )
    gen_probs = predict_coverage_probabilities(
        model, tokenizer, gen_full_df["source_sentence"].tolist(), gen_full_df["summary_text"].tolist(),
        batch_size=eval_bs, max_length=max_length, device=str(device), desc="Model B held-out cancer preds",
    )

    np.savez_compressed(
        ckpt_dir / "coverage_predictions.npz",
        train_probs=train_probs,
        val_probs=val_probs,
        test_probs=test_probs,
        gen_probs=gen_probs,
    )

    test_metrics = _evaluate_coverage_slice(test_full_df, test_probs, ece_bins=ece_bins)
    gen_metrics = _evaluate_coverage_slice(gen_full_df, gen_probs, ece_bins=ece_bins)

    # Write flat CSV table
    csv_rows = []
    for split_lbl, m in [("test", test_metrics), ("heldout_cancer_test", gen_metrics)]:
        row = {
            "split": split_lbl,
            "macro_f1": m["macro_f1"],
            "accuracy": m["accuracy"],
            "ece": m["ece"],
            "exact_match_recall": m["exact_match_recall"],
            "paraphrase_recall": m["paraphrase_recall"],
            "paraphrase_false_omission_rate": m["paraphrase_false_omission_rate"],
            "contradiction_f1": m["contradiction_f1"],
            "negative_findings_macro_f1": m.get("negative_findings_macro_f1", float("nan")),
            "negative_omission_recall": m.get("negative_omission_recall", float("nan")),
        }
        for cname in COVERAGE_LABELS:
            row[f"f1_{cname.lower().replace(' ', '_')}"] = m["per_class"][cname]["f1"]
        csv_rows.append(row)

    csv_out = results_dir / "phase5_coverage.csv"
    pd.DataFrame(csv_rows).to_csv(csv_out, index=False)

    summary = {
        "phase": "phase5_semantic_coverage_classifier",
        "backbone_name": backbone_name,
        "parameter_count": param_count,
        "train_seconds": train_seconds,
        "best_val_macro_f1": round(best_val_f1, 4),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_dir_mb": round(directory_size_mb(ckpt_dir), 2),
        "peak_rss_mb": round(get_memory_usage_mb(), 1),
        "test_metrics": test_metrics,
        "heldout_cancer_metrics": gen_metrics,
        "csv_path": str(csv_out),
    }
    save_json(summary, results_dir / "phase5_summary.json")

    del model
    del tokenizer
    release_memory()
    logger.info("Phase 5 complete. Test Macro F1=%.4f | Contradiction F1=%.4f", test_metrics["macro_f1"], test_metrics["contradiction_f1"])
    return summary


def main() -> None:
    """CLI entry point for Phase 5 semantic coverage cross-encoder training."""
    parser = argparse.ArgumentParser(description="Train and evaluate Model B (Semantic Coverage Classifier).")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    summary = run_phase5_coverage(cfg)
    print(pd.read_csv(summary["csv_path"]).to_string(index=False))


if __name__ == "__main__":
    main()
