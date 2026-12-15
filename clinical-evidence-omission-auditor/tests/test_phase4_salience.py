"""Unit and integration tests for Phase 4: Model A (Clinical Salience Classifier)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.config import load_config, resolve_path
from src.models.salience_model import (
    FocalLossWithLogits,
    SalienceClassificationHead,
    SalienceMetadataEncoder,
)


def test_salience_head_and_focal_loss():
    meta_enc = SalienceMetadataEncoder()
    df = pd.DataFrame(
        {
            "section": ["FINAL_DIAGNOSIS", "GROSS_DESCRIPTION"],
            "relative_position": [0.1, 0.9],
            "finding_type": ["Margin status", "Other"],
            "polarity": ["Negative", "Not applicable"],
        }
    )
    meta = meta_enc.transform(df)
    assert meta.shape == (2, meta_enc.output_dim)

    head = SalienceClassificationHead(embed_dim=16, meta_dim=meta_enc.output_dim, hidden_dim=32)
    emb = torch.randn(2, 16)
    logits = head(emb, torch.tensor(meta))
    assert logits.shape == (2,)

    loss_fn = FocalLossWithLogits()
    loss = loss_fn(logits, torch.tensor([1.0, 0.0]))
    assert torch.isfinite(loss) and float(loss) > 0.0


def test_phase4_checkpoints_and_metrics_exist():
    cfg = load_config()
    ckpt_dir = resolve_path(cfg, "checkpoints_dir") / "salience_model"
    csv_path = resolve_path(cfg, "results_dir") / "phase4_salience.csv"
    assert (ckpt_dir / "salience_frozen_full.pt").exists()
    assert (ckpt_dir / "salience_predictions.npz").exists()
    assert csv_path.exists()

    df = pd.read_csv(csv_path)
    assert len(df) >= 5
    # Verify text-only clinical salience achieves strong AUROC (> 0.85) without finding_type shortcuts
    txt_row = df[(df["variant"] == "Frozen BioClinicalBERT (Text-Only)") & (df["split"] == "test")].iloc[0]
    assert txt_row["auroc"] > 0.85
