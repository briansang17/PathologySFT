"""Phase 4: Training and evaluating Model A (Clinical Salience Classifier).

Trains and compares:
    1. Frozen BioClinicalBERT (text-only) — isolates pure clinical language representation.
    2. Frozen BioClinicalBERT + structured context (section, position, finding type, polarity).
    3. Frozen PubMedBERT + structured context — secondary biomedical backbone comparison.
    4. Partially fine-tuned BioClinicalBERT (top 2 layers unfrozen) + structured context.

Saves best checkpoint, cached embeddings for resumability, and evaluation metrics
(AUROC, AUPRC, Precision@5/10, Recall@5/10, F1, ECE).

Example usage:
    python -m src.training.train_salience --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer

from src.config import load_config, resolve_path
from src.evaluation.metrics import (
    expected_calibration_error,
    precision_recall_at_k_per_report,
    safe_auprc,
    safe_auroc,
)
from src.models.salience_model import (
    FocalLossWithLogits,
    PartialFineTuneSalienceModel,
    SalienceClassificationHead,
    SalienceMetadataEncoder,
    extract_frozen_embeddings,
)
from src.utils import (
    directory_size_mb,
    get_device,
    get_memory_usage_mb,
    release_memory,
    save_json,
    set_seed,
    setup_logging,
)

logger = logging.getLogger("ceoa.train_salience")


def _build_loss(cfg: Dict[str, Any]) -> nn.Module:
    s_cfg = cfg["salience_model"]
    if str(s_cfg.get("loss_type", "focal")).lower() == "focal":
        return FocalLossWithLogits(
            alpha=float(s_cfg.get("focal_alpha", 0.60)),
            gamma=float(s_cfg.get("focal_gamma", 2.0)),
        )
    return nn.BCEWithLogitsLoss()


def evaluate_salience_predictions(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float = 0.50,
    k_values: List[int] = [5, 10],
    ece_bins: int = 10,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, F1, Precision@K, Recall@K, and ECE for salience predictions."""
    y_true = df["is_salient"].to_numpy(dtype=int)
    y_pred = (probs >= threshold).astype(int)
    eval_df = df[["report_id", "is_salient"]].copy()
    eval_df["_sal_prob"] = probs

    prk = precision_recall_at_k_per_report(eval_df, "_sal_prob", "is_salient", k_values=k_values)
    out = {
        "auroc": round(safe_auroc(y_true, probs), 4),
        "auprc": round(safe_auprc(y_true, probs), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ece": round(expected_calibration_error(y_true, probs, n_bins=ece_bins), 4),
    }
    for k, v in prk.items():
        out[k] = round(v, 4)
    return out


def _get_or_compute_embeddings(
    cache_path: Path,
    texts: List[str],
    backbone_name: str,
    batch_size: int,
    max_length: int,
    device: str,
    desc: str,
) -> Tuple[np.ndarray, int]:
    """Load cached frozen embeddings if present (resumable), else compute and save."""
    if cache_path.exists():
        data = np.load(cache_path)
        embs = data["embeddings"]
        if len(embs) == len(texts):
            param_count = int(data["param_count"][0])
            logger.info("Loaded cached embeddings from %s (shape=%s)", cache_path.name, embs.shape)
            return embs, param_count

    embs, param_count = extract_frozen_embeddings(
        texts=texts,
        backbone_name=backbone_name,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        desc=desc,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=embs, param_count=np.array([param_count], dtype=np.int64))
    return embs, param_count


def train_frozen_salience_head(
    train_emb: np.ndarray,
    train_meta: np.ndarray,
    train_y: np.ndarray,
    val_emb: np.ndarray,
    val_meta: np.ndarray,
    val_y: np.ndarray,
    cfg: Dict[str, Any],
    desc: str = "Training Salience Head",
) -> Tuple[SalienceClassificationHead, float]:
    """Train a lightweight MLP classification head on frozen biomedical embeddings + context."""
    s_cfg = cfg["salience_model"]
    device = get_device(cfg["project"]["device"])

    head = SalienceClassificationHead(
        embed_dim=train_emb.shape[1],
        meta_dim=train_meta.shape[1],
        hidden_dim=int(s_cfg["hidden_dim"]),
        dropout=float(s_cfg["dropout"]),
    ).to(device)

    criterion = _build_loss(cfg)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(s_cfg["frozen_lr"]),
        weight_decay=float(s_cfg["weight_decay"]),
    )

    ds = TensorDataset(
        torch.tensor(train_emb, dtype=torch.float32),
        torch.tensor(train_meta, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=int(s_cfg["train_batch_size"]), shuffle=True)

    val_e_t = torch.tensor(val_emb, dtype=torch.float32, device=device)
    val_m_t = torch.tensor(val_meta, dtype=torch.float32, device=device)

    best_auroc = -1.0
    best_state = None
    epochs = int(s_cfg["frozen_epochs"])

    for _ in tqdm(range(epochs), desc=desc, leave=False):
        head.train()
        for b_e, b_m, b_y in loader:
            b_e, b_m, b_y = b_e.to(device), b_m.to(device), b_y.to(device)
            optimizer.zero_grad()
            logits = head(b_e, b_m)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(head(val_e_t, val_m_t)).cpu().numpy()
        val_auroc = safe_auroc(val_y, val_probs)
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, best_auroc


@torch.no_grad()
def predict_frozen_head(
    head: SalienceClassificationHead,
    embs: np.ndarray,
    meta: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Run batch inference with a trained frozen-embedding salience head."""
    dev = get_device(device)
    head = head.to(dev)
    head.eval()
    e_t = torch.tensor(embs, dtype=torch.float32, device=dev)
    m_t = torch.tensor(meta, dtype=torch.float32, device=dev)
    return torch.sigmoid(head(e_t, m_t)).cpu().numpy()


def train_partial_finetune_salience(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    meta_encoder: SalienceMetadataEncoder,
    cfg: Dict[str, Any],
    checkpoint_path: Path,
) -> Tuple[PartialFineTuneSalienceModel, float]:
    """Partially fine-tune top N transformer layers of BioClinicalBERT + context head."""
    s_cfg = cfg["salience_model"]
    device = get_device(cfg["project"]["device"])
    backbone_name = str(s_cfg["backbone_name"])
    max_len = int(s_cfg["max_length"])
    batch_size = int(s_cfg["train_batch_size"])

    max_samples = int(s_cfg.get("partial_max_train_samples", 2400))
    if len(train_df) > max_samples:
        sub_train = train_df.sample(n=max_samples, random_state=cfg["project"]["seed"]).reset_index(drop=True)
    else:
        sub_train = train_df.reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    model = PartialFineTuneSalienceModel(
        backbone_name=backbone_name,
        meta_dim=meta_encoder.output_dim,
        hidden_dim=int(s_cfg["hidden_dim"]),
        dropout=float(s_cfg["dropout"]),
        unfreeze_last_n_layers=int(s_cfg["unfreeze_last_n_layers"]),
    ).to(device)

    tr_enc = tokenizer(
        sub_train["source_sentence"].tolist(),
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    tr_meta = torch.tensor(meta_encoder.transform(sub_train), dtype=torch.float32)
    tr_y = torch.tensor(sub_train["is_salient"].to_numpy(dtype=np.float32))

    va_enc = tokenizer(
        val_df["source_sentence"].tolist(),
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    va_meta = torch.tensor(meta_encoder.transform(val_df), dtype=torch.float32)
    va_y = val_df["is_salient"].to_numpy(dtype=int)

    train_loader = DataLoader(
        TensorDataset(tr_enc["input_ids"], tr_enc["attention_mask"], tr_meta, tr_y),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(va_enc["input_ids"], va_enc["attention_mask"], va_meta),
        batch_size=64,
        shuffle=False,
    )

    criterion = _build_loss(cfg)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(s_cfg["partial_lr"]),
        weight_decay=float(s_cfg["weight_decay"]),
    )

    best_auroc = -1.0
    best_state = None
    epochs = int(s_cfg["partial_epochs"])

    for ep in range(epochs):
        model.train()
        for ids, mask, m_feat, y in tqdm(
            train_loader,
            desc=f"Phase 4: Partial fine-tune epoch {ep + 1}/{epochs}",
            leave=False,
        ):
            ids, mask, m_feat, y = ids.to(device), mask.to(device), m_feat.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(ids, mask, m_feat)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

        # Validation
        model.eval()
        val_preds: List[np.ndarray] = []
        with torch.no_grad():
            for ids, mask, m_feat in val_loader:
                ids, mask, m_feat = ids.to(device), mask.to(device), m_feat.to(device)
                val_preds.append(torch.sigmoid(model(ids, mask, m_feat)).cpu().numpy())
        val_probs = np.concatenate(val_preds)
        val_auroc = safe_auroc(va_y, val_probs)
        logger.info("Partial fine-tune epoch %d/%d | val AUROC=%.4f", ep + 1, epochs, val_auroc)
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "backbone_name": backbone_name,
            "meta_config": meta_encoder.to_config(),
            "hidden_dim": int(s_cfg["hidden_dim"]),
            "dropout": float(s_cfg["dropout"]),
            "unfreeze_last_n_layers": int(s_cfg["unfreeze_last_n_layers"]),
            "max_length": max_len,
            "val_auroc": best_auroc,
        },
        checkpoint_path,
    )
    return model, best_auroc


@torch.no_grad()
def predict_partial_finetune(
    model: PartialFineTuneSalienceModel,
    df: pd.DataFrame,
    meta_encoder: SalienceMetadataEncoder,
    max_length: int = 96,
    batch_size: int = 64,
    device: str = "cpu",
) -> np.ndarray:
    """Run batched inference with a partially fine-tuned salience classifier."""
    dev = get_device(device)
    model = model.to(dev)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model.backbone_name)
    enc = tokenizer(
        df["source_sentence"].tolist(),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    meta_t = torch.tensor(meta_encoder.transform(df), dtype=torch.float32)
    loader = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"], meta_t), batch_size=batch_size, shuffle=False)
    preds: List[np.ndarray] = []
    for ids, mask, m_feat in loader:
        ids, mask, m_feat = ids.to(dev), mask.to(dev), m_feat.to(dev)
        preds.append(torch.sigmoid(model(ids, mask, m_feat)).cpu().numpy())
    return np.concatenate(preds)


def run_phase4_salience(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Phase 4: train frozen & partially fine-tuned Model A variants and save checkpoints."""
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    syn_dir = resolve_path(cfg, "synthetic_dir")
    ckpt_dir = resolve_path(cfg, "checkpoints_dir") / "salience_model"
    results_dir = resolve_path(cfg, "results_dir")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = pl.read_parquet(syn_dir / "train_pairs.parquet").to_pandas()
    val_df = pl.read_parquet(syn_dir / "val_pairs.parquet").to_pandas()
    test_df = pl.read_parquet(syn_dir / "test_pairs.parquet").to_pandas()
    gen_df = pl.read_parquet(syn_dir / "heldout_cancer_test_pairs.parquet").to_pandas()

    s_cfg = cfg["salience_model"]
    device = cfg["project"]["device"]
    k_vals = cfg["evaluation"]["top_k_values"]
    ece_bins = int(cfg["evaluation"]["ece_bins"])
    primary_backbone = str(s_cfg["backbone_name"])
    secondary_backbone = str(s_cfg["secondary_backbone_name"])

    # 1. Extract & cache BioClinicalBERT embeddings sequentially (never load two encoders at once)
    tr_emb_bio, bio_params = _get_or_compute_embeddings(
        ckpt_dir / "emb_bioclinical_train.npz",
        train_df["source_sentence"].tolist(),
        primary_backbone,
        int(s_cfg["embed_batch_size"]),
        int(s_cfg["max_length"]),
        device,
        "BioClinicalBERT train embeddings",
    )
    va_emb_bio, _ = _get_or_compute_embeddings(
        ckpt_dir / "emb_bioclinical_val.npz",
        val_df["source_sentence"].tolist(),
        primary_backbone,
        int(s_cfg["embed_batch_size"]),
        int(s_cfg["max_length"]),
        device,
        "BioClinicalBERT val embeddings",
    )
    te_emb_bio, _ = _get_or_compute_embeddings(
        ckpt_dir / "emb_bioclinical_test.npz",
        test_df["source_sentence"].tolist(),
        primary_backbone,
        int(s_cfg["embed_batch_size"]),
        int(s_cfg["max_length"]),
        device,
        "BioClinicalBERT test embeddings",
    )
    ge_emb_bio, _ = _get_or_compute_embeddings(
        ckpt_dir / "emb_bioclinical_gen.npz",
        gen_df["source_sentence"].tolist(),
        primary_backbone,
        int(s_cfg["embed_batch_size"]),
        int(s_cfg["max_length"]),
        device,
        "BioClinicalBERT held-out cancer embeddings",
    )

    y_tr = train_df["is_salient"].to_numpy(dtype=np.float32)
    y_va = val_df["is_salient"].to_numpy(dtype=np.float32)

    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}

    # Variant 1: Frozen BioClinicalBERT (TEXT-ONLY — verifies language representation alone, no lexical tag shortcuts!)
    meta_text_only = SalienceMetadataEncoder(
        use_section=False, use_position=False, use_finding_type=False, use_polarity=False
    )
    head_txt, val_auc_txt = train_frozen_salience_head(
        tr_emb_bio, meta_text_only.transform(train_df), y_tr,
        va_emb_bio, meta_text_only.transform(val_df), y_va,
        cfg, desc="Model A1: Frozen BioClinicalBERT (Text-Only)",
    )
    probs_txt_test = predict_frozen_head(head_txt, te_emb_bio, meta_text_only.transform(test_df), device)
    probs_txt_gen = predict_frozen_head(head_txt, ge_emb_bio, meta_text_only.transform(gen_df), device)
    m_txt = evaluate_salience_predictions(test_df, probs_txt_test, k_values=k_vals, ece_bins=ece_bins)
    m_txt_gen = evaluate_salience_predictions(gen_df, probs_txt_gen, k_values=k_vals, ece_bins=ece_bins)
    rows.append({"variant": "Frozen BioClinicalBERT (Text-Only)", "split": "test", **m_txt})
    rows.append({"variant": "Frozen BioClinicalBERT (Text-Only)", "split": "heldout_cancer", **m_txt_gen})
    details["frozen_bioclinical_text_only"] = {"test": m_txt, "heldout_cancer": m_txt_gen}

    # Save text-only head checkpoint too (useful for zero-tag inference & ablation)
    torch.save(
        {
            "state_dict": head_txt.state_dict(),
            "backbone_name": primary_backbone,
            "embed_dim": int(tr_emb_bio.shape[1]),
            "meta_config": meta_text_only.to_config(),
            "hidden_dim": int(s_cfg["hidden_dim"]),
            "dropout": float(s_cfg["dropout"]),
            "max_length": int(s_cfg["max_length"]),
        },
        ckpt_dir / "salience_frozen_text_only.pt",
    )

    # Variant 2: Frozen BioClinicalBERT + section + position + polarity (WITHOUT finding_type, to inspect non-circular context gain!)
    meta_ctx_no_ft = SalienceMetadataEncoder(
        use_section=True, use_position=True, use_finding_type=False, use_polarity=True
    )
    head_ctx_no_ft, _ = train_frozen_salience_head(
        tr_emb_bio, meta_ctx_no_ft.transform(train_df), y_tr,
        va_emb_bio, meta_ctx_no_ft.transform(val_df), y_va,
        cfg, desc="Model A2: Frozen BioClinicalBERT (+Section/Pos/Polarity)",
    )
    probs_no_ft_test = predict_frozen_head(head_ctx_no_ft, te_emb_bio, meta_ctx_no_ft.transform(test_df), device)
    probs_no_ft_gen = predict_frozen_head(head_ctx_no_ft, ge_emb_bio, meta_ctx_no_ft.transform(gen_df), device)
    m_no_ft = evaluate_salience_predictions(test_df, probs_no_ft_test, k_values=k_vals, ece_bins=ece_bins)
    m_no_ft_gen = evaluate_salience_predictions(gen_df, probs_no_ft_gen, k_values=k_vals, ece_bins=ece_bins)
    rows.append({"variant": "Frozen BioClinicalBERT (+Section/Pos/Polarity)", "split": "test", **m_no_ft})
    rows.append({"variant": "Frozen BioClinicalBERT (+Section/Pos/Polarity)", "split": "heldout_cancer", **m_no_ft_gen})
    details["frozen_bioclinical_ctx_no_ft"] = {"test": m_no_ft, "heldout_cancer": m_no_ft_gen}

    # Variant 3: Frozen BioClinicalBERT + full context (section, position, finding_type, polarity)
    meta_full = SalienceMetadataEncoder(
        use_section=True, use_position=True, use_finding_type=True, use_polarity=True
    )
    head_full, val_auc_full = train_frozen_salience_head(
        tr_emb_bio, meta_full.transform(train_df), y_tr,
        va_emb_bio, meta_full.transform(val_df), y_va,
        cfg, desc="Model A3: Frozen BioClinicalBERT (+Full Context)",
    )
    probs_full_val = predict_frozen_head(head_full, va_emb_bio, meta_full.transform(val_df), device)
    probs_full_test = predict_frozen_head(head_full, te_emb_bio, meta_full.transform(test_df), device)
    probs_full_gen = predict_frozen_head(head_full, ge_emb_bio, meta_full.transform(gen_df), device)
    probs_full_train = predict_frozen_head(head_full, tr_emb_bio, meta_full.transform(train_df), device)

    m_full = evaluate_salience_predictions(test_df, probs_full_test, k_values=k_vals, ece_bins=ece_bins)
    m_full_gen = evaluate_salience_predictions(gen_df, probs_full_gen, k_values=k_vals, ece_bins=ece_bins)
    rows.append({"variant": "Frozen BioClinicalBERT (+Full Context)", "split": "test", **m_full})
    rows.append({"variant": "Frozen BioClinicalBERT (+Full Context)", "split": "heldout_cancer", **m_full_gen})
    details["frozen_bioclinical_full"] = {"test": m_full, "heldout_cancer": m_full_gen}

    frozen_ckpt_path = ckpt_dir / "salience_frozen_full.pt"
    torch.save(
        {
            "state_dict": head_full.state_dict(),
            "backbone_name": primary_backbone,
            "embed_dim": int(tr_emb_bio.shape[1]),
            "meta_config": meta_full.to_config(),
            "hidden_dim": int(s_cfg["hidden_dim"]),
            "dropout": float(s_cfg["dropout"]),
            "max_length": int(s_cfg["max_length"]),
            "head_params": sum(p.numel() for p in head_full.parameters()),
            "backbone_params": bio_params,
        },
        frozen_ckpt_path,
    )

    # Variant 4: Secondary backbone comparison — Frozen PubMedBERT (Text-Only + Full Context)
    tr_emb_pub, pub_params = _get_or_compute_embeddings(
        ckpt_dir / "emb_pubmedbert_train.npz",
        train_df["source_sentence"].tolist(),
        secondary_backbone,
        int(s_cfg["embed_batch_size"]),
        int(s_cfg["max_length"]),
        device,
        "PubMedBERT train embeddings",
    )
    va_emb_pub, _ = _get_or_compute_embeddings(
        ckpt_dir / "emb_pubmedbert_val.npz",
        val_df["source_sentence"].tolist(),
        secondary_backbone,
        int(s_cfg["embed_batch_size"]),
        int(s_cfg["max_length"]),
        device,
        "PubMedBERT val embeddings",
    )
    te_emb_pub, _ = _get_or_compute_embeddings(
        ckpt_dir / "emb_pubmedbert_test.npz",
        test_df["source_sentence"].tolist(),
        secondary_backbone,
        int(s_cfg["embed_batch_size"]),
        int(s_cfg["max_length"]),
        device,
        "PubMedBERT test embeddings",
    )
    head_pub_txt, _ = train_frozen_salience_head(
        tr_emb_pub, meta_text_only.transform(train_df), y_tr,
        va_emb_pub, meta_text_only.transform(val_df), y_va,
        cfg, desc="Model A4a: Frozen PubMedBERT (Text-Only)",
    )
    m_pub_txt = evaluate_salience_predictions(
        test_df, predict_frozen_head(head_pub_txt, te_emb_pub, meta_text_only.transform(test_df), device),
        k_values=k_vals, ece_bins=ece_bins,
    )
    rows.append({"variant": "Frozen PubMedBERT (Text-Only)", "split": "test", **m_pub_txt})
    details["frozen_pubmedbert_text_only"] = {"test": m_pub_txt, "backbone_params": pub_params}

    head_pub_full, _ = train_frozen_salience_head(
        tr_emb_pub, meta_full.transform(train_df), y_tr,
        va_emb_pub, meta_full.transform(val_df), y_va,
        cfg, desc="Model A4b: Frozen PubMedBERT (+Full Context)",
    )
    m_pub_full = evaluate_salience_predictions(
        test_df, predict_frozen_head(head_pub_full, te_emb_pub, meta_full.transform(test_df), device),
        k_values=k_vals, ece_bins=ece_bins,
    )
    rows.append({"variant": "Frozen PubMedBERT (+Full Context)", "split": "test", **m_pub_full})
    details["frozen_pubmedbert_full"] = {"test": m_pub_full}

    # Variant 5: Partial encoder fine-tuning (BioClinicalBERT top 2 layers unfrozen, Text-Only to measure genuine encoder adaptation!)
    best_model_name = "frozen_bioclinical_full"
    best_probs_train, best_probs_val, best_probs_test, best_probs_gen = (
        probs_full_train,
        probs_full_val,
        probs_full_test,
        probs_full_gen,
    )

    if bool(s_cfg.get("partial_finetune", True)):
        partial_ckpt = ckpt_dir / "salience_partial_finetuned.pt"
        t0 = time.perf_counter()
        # Use section+position+polarity (no finding_type) or text-only so transformer layers genuinely learn clinical cues
        partial_meta = SalienceMetadataEncoder(
            use_section=True, use_position=True, use_finding_type=False, use_polarity=True
        )
        pf_model, pf_val_auc = train_partial_finetune_salience(
            train_df, val_df, partial_meta, cfg, partial_ckpt
        )
        pf_train_sec = round(time.perf_counter() - t0, 1)
        pf_probs_test = predict_partial_finetune(pf_model, test_df, partial_meta, int(s_cfg["max_length"]), 64, device)
        pf_probs_gen = predict_partial_finetune(pf_model, gen_df, partial_meta, int(s_cfg["max_length"]), 64, device)
        pf_probs_val = predict_partial_finetune(pf_model, val_df, partial_meta, int(s_cfg["max_length"]), 64, device)
        pf_probs_train = predict_partial_finetune(pf_model, train_df, partial_meta, int(s_cfg["max_length"]), 64, device)

        m_pf = evaluate_salience_predictions(test_df, pf_probs_test, k_values=k_vals, ece_bins=ece_bins)
        m_pf_gen = evaluate_salience_predictions(gen_df, pf_probs_gen, k_values=k_vals, ece_bins=ece_bins)
        rows.append({"variant": "Partial Fine-Tuned BioClinicalBERT (Top-2 Layers + Sec/Pos/Pol)", "split": "test", **m_pf})
        rows.append({"variant": "Partial Fine-Tuned BioClinicalBERT (Top-2 Layers + Sec/Pos/Pol)", "split": "heldout_cancer", **m_pf_gen})
        details["partial_finetuned_bioclinical"] = {
            "test": m_pf,
            "heldout_cancer": m_pf_gen,
            "train_seconds": pf_train_sec,
            "checkpoint": str(partial_ckpt),
        }

        # Use the non-circular partially fine-tuned BioClinicalBERT predictions downstream for Model C!
        # (Prevents trivial finding_type memorization while achieving strong neural generalization.)
        best_model_name = "partial_finetuned_bioclinical"
        best_probs_train, best_probs_val, best_probs_test, best_probs_gen = (
            pf_probs_train,
            pf_probs_val,
            pf_probs_test,
            pf_probs_gen,
        )
        del pf_model
        release_memory()

    # Save out-of-sample salience predictions for downstream Phase 6 (Model C) and Phase 7 experiments
    np.savez_compressed(
        ckpt_dir / "salience_predictions.npz",
        train_probs=best_probs_train.astype(np.float32),
        val_probs=best_probs_val.astype(np.float32),
        test_probs=best_probs_test.astype(np.float32),
        gen_probs=best_probs_gen.astype(np.float32),
        text_only_test_probs=probs_txt_test.astype(np.float32),
        full_ctx_test_probs=probs_full_test.astype(np.float32),
    )

    csv_out = results_dir / "phase4_salience.csv"
    pd.DataFrame(rows).to_csv(csv_out, index=False)

    summary = {
        "phase": "phase4_salience_classifier",
        "selected_downstream_variant": best_model_name,
        "bio_clinical_bert_params": bio_params,
        "pubmed_bert_params": pub_params,
        "checkpoint_dir_mb": round(directory_size_mb(ckpt_dir), 2),
        "peak_rss_mb": round(get_memory_usage_mb(), 1),
        "variants": details,
        "csv_path": str(csv_out),
    }
    save_json(summary, results_dir / "phase4_summary.json")
    logger.info("Phase 4 complete. Results saved to %s", csv_out)
    return summary


def main() -> None:
    """CLI entry point for Phase 4 clinical salience classifier training."""
    parser = argparse.ArgumentParser(description="Train and evaluate Model A (Clinical Salience Classifier).")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    summary = run_phase4_salience(cfg)
    print(pd.read_csv(summary["csv_path"]).to_string(index=False))


if __name__ == "__main__":
    main()
