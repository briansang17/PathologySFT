"""Model A: Clinical Salience Classifier with BioClinicalBERT / PubMedBERT backbones.

Supports:
    1. Frozen encoder embeddings + structured context MLP head (fast CPU baseline).
    2. Partial encoder fine-tuning (unfreezing last N transformer layers).
    3. Binary Cross-Entropy or Focal Loss.
    4. Configurable feature ablations (text-only, without polarity, without section metadata).

Example usage:
    python -m src.training.train_salience --config configs/default_config.yaml
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.annotation.finding_tagger import FINDING_TYPES, POLARITY_LABELS
from src.utils import get_device, materialize_model_weights, release_memory

logger = logging.getLogger("ceoa.salience_model")

KNOWN_SECTIONS: List[str] = [
    "FINAL_DIAGNOSIS",
    "SYNOPTIC_SUMMARY",
    "CLINICAL_HISTORY",
    "SPECIMEN",
    "GROSS_DESCRIPTION",
    "MICROSCOPIC_DESCRIPTION",
    "IMMUNOHISTOCHEMISTRY",
    "ADDENDUM",
    "COMMENT",
    "HEADER_PREAMBLE",
    "UNSTRUCTURED",
    "OTHER",
]


class FocalLossWithLogits(nn.Module):
    """Binary focal loss for handling class imbalance in clinical salience classification."""

    def __init__(self, alpha: float = 0.60, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1.0 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class SalienceMetadataEncoder:
    """Encodes structured report context (section, relative position, finding category, polarity)."""

    def __init__(
        self,
        use_section: bool = True,
        use_position: bool = True,
        use_finding_type: bool = True,
        use_polarity: bool = True,
    ) -> None:
        self.use_section = use_section
        self.use_position = use_position
        self.use_finding_type = use_finding_type
        self.use_polarity = use_polarity

        self.section_to_idx = {s: i for i, s in enumerate(KNOWN_SECTIONS)}
        self.finding_to_idx = {f: i for i, f in enumerate(FINDING_TYPES)}
        self.polarity_to_idx = {p: i for i, p in enumerate(POLARITY_LABELS)}

    @property
    def output_dim(self) -> int:
        dim = 0
        if self.use_section:
            dim += len(KNOWN_SECTIONS)
        if self.use_position:
            dim += 1
        if self.use_finding_type:
            dim += len(FINDING_TYPES)
        if self.use_polarity:
            dim += len(POLARITY_LABELS)
        return dim

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame metadata columns into a dense float32 feature matrix."""
        n = len(df)
        parts: List[np.ndarray] = []

        if self.use_section:
            mat = np.zeros((n, len(KNOWN_SECTIONS)), dtype=np.float32)
            for i, val in enumerate(df["section"].tolist()):
                idx = self.section_to_idx.get(str(val), self.section_to_idx["OTHER"])
                mat[i, idx] = 1.0
            parts.append(mat)

        if self.use_position:
            pos = df["relative_position"].to_numpy(dtype=np.float32).reshape(-1, 1)
            parts.append(np.clip(pos, 0.0, 1.0))

        if self.use_finding_type:
            mat = np.zeros((n, len(FINDING_TYPES)), dtype=np.float32)
            for i, val in enumerate(df["finding_type"].tolist()):
                idx = self.finding_to_idx.get(str(val), self.finding_to_idx["Other"])
                mat[i, idx] = 1.0
            parts.append(mat)

        if self.use_polarity:
            mat = np.zeros((n, len(POLARITY_LABELS)), dtype=np.float32)
            for i, val in enumerate(df["polarity"].tolist()):
                idx = self.polarity_to_idx.get(str(val), self.polarity_to_idx["Not applicable"])
                mat[i, idx] = 1.0
            parts.append(mat)

        if not parts:
            return np.zeros((n, 0), dtype=np.float32)
        return np.hstack(parts)

    def to_config(self) -> Dict[str, bool]:
        return {
            "use_section": self.use_section,
            "use_position": self.use_position,
            "use_finding_type": self.use_finding_type,
            "use_polarity": self.use_polarity,
        }


class SalienceClassificationHead(nn.Module):
    """MLP classification head fusing clinical transformer embeddings with structured context."""

    def __init__(self, embed_dim: int, meta_dim: int, hidden_dim: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        in_dim = embed_dim + meta_dim
        mid_dim = max(64, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, text_emb: torch.Tensor, meta_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        if meta_feats is not None and meta_feats.shape[1] > 0:
            x = torch.cat([text_emb, meta_feats], dim=-1)
        else:
            x = text_emb
        return self.net(x).squeeze(-1)


class PartialFineTuneSalienceModel(nn.Module):
    """BioClinicalBERT/PubMedBERT encoder with top-N layers unfrozen + structured salience head."""

    def __init__(
        self,
        backbone_name: str,
        meta_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        unfreeze_last_n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.encoder = materialize_model_weights(AutoModel.from_pretrained(backbone_name))
        embed_dim = int(self.encoder.config.hidden_size)
        self.head = SalienceClassificationHead(
            embed_dim=embed_dim,
            meta_dim=meta_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.freeze_except_top_layers(unfreeze_last_n_layers)

    def freeze_except_top_layers(self, n_layers: int) -> None:
        """Freeze embeddings and lower transformer blocks; unfreeze top `n_layers` + pooler."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            layers = self.encoder.encoder.layer
            for layer in layers[-max(0, n_layers) :]:
                for p in layer.parameters():
                    p.requires_grad = True
        if hasattr(self.encoder, "pooler") and self.encoder.pooler is not None:
            for p in self.encoder.pooler.parameters():
                p.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        meta_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (outputs.last_hidden_state * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.head(pooled, meta_feats)


@torch.no_grad()
def extract_frozen_embeddings(
    texts: List[str],
    backbone_name: str,
    batch_size: int = 64,
    max_length: int = 96,
    device: str = "cpu",
    desc: str = "Extracting frozen embeddings",
) -> Tuple[np.ndarray, int]:
    """Extract mean-pooled embeddings from a frozen biomedical BERT backbone in batches.

    Immediately frees the encoder after extraction so multiple encoders are never
    held simultaneously in RAM.

    Args:
        texts: List of clinical sentences.
        backbone_name: HuggingFace model ID (`BioClinicalBERT` or `PubMedBERT`).
        batch_size: Inference batch size.
        max_length: Max token sequence length.
        device: Compute device (`cpu` default).
        desc: tqdm progress bar label.

    Returns:
        Tuple `(embeddings_ndarray, parameter_count)`.
    """
    dev = get_device(device)
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    encoder = materialize_model_weights(AutoModel.from_pretrained(backbone_name)).to(dev)
    encoder.eval()
    param_count = sum(p.numel() for p in encoder.parameters())

    chunks: List[np.ndarray] = []
    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(dev)
        out = encoder(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        chunks.append(pooled.cpu().numpy().astype(np.float32))

    hidden_size = int(encoder.config.hidden_size)
    del encoder
    del tokenizer
    release_memory()

    embs = np.vstack(chunks) if chunks else np.zeros((0, hidden_size), dtype=np.float32)
    return embs, param_count
