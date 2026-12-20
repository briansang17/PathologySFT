"""Model B: Semantic Coverage Classifier built on MiniLM-L6 Cross-Encoder.

Classifies `[Source finding] [SEP] [Generated summary]` into four semantic
coverage categories:
    0: Fully covered
    1: Partially covered
    2: Not covered
    3: Contradicted

Example usage:
    python -m src.training.train_coverage --config configs/default_config.yaml
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.explainability.explainer import find_most_relevant_summary_span
from src.preprocessing.sentence_splitter import split_clinical_sentences
from src.synthetic_data.transformations import COVERAGE_LABELS, COVERAGE_LABEL_TO_ID, ID_TO_COVERAGE_LABEL
from src.utils import get_device, materialize_model_weights, release_memory

logger = logging.getLogger("ceoa.coverage_model")


def build_focused_summary_context(source_sentence: str, summary_text: str) -> str:
    """Place the most lexically aligned summary sentence first so MiniLM-L6 attends cleanly to local evidence.

    Uses only `(source_sentence, summary_text)` at both training and inference time
    (zero label leakage). Preserves the full summary afterward so semantic paraphrases
    with low lexical overlap are never truncated away.
    """
    best_span = find_most_relevant_summary_span(source_sentence, summary_text)
    if best_span:
        return f"Focus: {best_span} | Summary: {summary_text}"
    return f"Focus: None | Summary: {summary_text}"


class SemanticCoverageCrossEncoder(nn.Module):
    """Lightweight MiniLM-L6 4-class cross-encoder for semantic coverage and contradiction detection."""

    def __init__(
        self,
        backbone_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        num_labels: int = 4,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_labels = num_labels
        config = AutoConfig.from_pretrained(
            backbone_name,
            num_labels=num_labels,
            id2label=ID_TO_COVERAGE_LABEL,
            label2id=COVERAGE_LABEL_TO_ID,
        )
        self.model = materialize_model_weights(
            AutoModelForSequenceClassification.from_pretrained(
                backbone_name,
                config=config,
                ignore_mismatched_sizes=True,
            )
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        return self.model(**kwargs).logits

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self, save_dir: Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        """Persist trained weights and metadata to disk for reproducible inference and resuming."""
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / "coverage_model.pt"
        payload: Dict[str, Any] = {
            "backbone_name": self.backbone_name,
            "num_labels": self.num_labels,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "labels": COVERAGE_LABELS,
        }
        if extra_meta:
            payload.update(extra_meta)
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        ckpt_path: Path,
        device: str = "cpu",
    ) -> Tuple["SemanticCoverageCrossEncoder", Dict[str, Any]]:
        """Load a saved coverage cross-encoder checkpoint onto the target device."""
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        instance = cls(
            backbone_name=payload["backbone_name"],
            num_labels=int(payload.get("num_labels", 4)),
        )
        instance.load_state_dict(payload["state_dict"])
        instance = instance.to(get_device(device))
        instance.eval()
        return instance, payload


@torch.no_grad()
def predict_coverage_probabilities(
    model: SemanticCoverageCrossEncoder,
    tokenizer: Any,
    source_sentences: List[str],
    summaries: List[str],
    batch_size: int = 32,
    max_length: int = 256,
    device: str = "cpu",
    desc: str = "Model B coverage inference",
    show_progress: bool = True,
) -> np.ndarray:
    """Run batched 4-class coverage probability inference for `(source, summary)` pairs.

    Returns:
        Array of shape `(N, 4)` corresponding to `[Fully covered, Partially covered, Not covered, Contradicted]`.
    """
    dev = get_device(device)
    model = model.to(dev)
    model.eval()
    all_probs: List[np.ndarray] = []

    iterator = range(0, len(source_sentences), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc=desc, leave=False)

    for start in iterator:
        src_b = source_sentences[start : start + batch_size]
        sum_b = [
            build_focused_summary_context(s, t)
            for s, t in zip(src_b, summaries[start : start + batch_size])
        ]
        enc = tokenizer(
            src_b,
            sum_b,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(dev)
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            token_type_ids=enc.get("token_type_ids"),
        )
        probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
        all_probs.append(probs)

    return np.vstack(all_probs) if all_probs else np.zeros((0, 4), dtype=np.float32)
