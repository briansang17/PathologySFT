"""End-to-end Clinical Evidence Omission Auditor (CEOA) local CPU inference engine.

Runs sequential, memory-safe inference on arbitrary `(original_report, ai_summary)` pairs:
    1. Cleans OCR artifacts, identifies pathology sections, splits clinical sentences.
    2. Tags lexical finding category & polarity.
    3. Scores clinical salience via Model A (BioClinicalBERT).
    4. Classifies 4-way semantic coverage via Model B (MiniLM-L6 cross-encoder).
    5. Ranks omissions & proxy severity via Model C (LightGBM).
    6. Produces evidence-grounded 7-field explanations for every finding.

Avoids holding multiple large transformer encoders simultaneously when
`low_memory_mode=True` (default for 16 GB Apple M1).

Example usage:
    python -c "from src.inference.auditor import CEOAuditor; a = CEOAuditor(); res = a.audit_report('DIAGNOSIS: Clear cell renal cell carcinoma, 2.4 cm. No lymphovascular invasion. Margins free of tumor.', 'Clear cell renal cell carcinoma measuring 24 mm. Lymphovascular invasion is present.'); print(res['overview'])"
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import lightgbm  # noqa: F401  # Preload before torch on macOS arm64
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from src.annotation.finding_tagger import classify_finding_type, classify_polarity
from src.config import load_config, resolve_path
from src.explainability.explainer import build_grounded_explanation
from src.models.coverage_model import SemanticCoverageCrossEncoder, predict_coverage_probabilities
from src.models.prioritization_model import OmissionPrioritizationModel
from src.models.salience_model import (
    PartialFineTuneSalienceModel,
    SalienceClassificationHead,
    SalienceMetadataEncoder,
)
from src.preprocessing.cleaner import clean_pathology_text
from src.preprocessing.sectionizer import split_into_sections
from src.preprocessing.sentence_splitter import split_clinical_sentences
from src.synthetic_data.transformations import COVERAGE_LABELS
from src.utils import get_device, get_memory_usage_mb, materialize_model_weights, release_memory

logger = logging.getLogger("ceoa.auditor")


class CEOAuditor:
    """Multi-stage local CPU pathology omission auditor."""

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        low_memory_mode: bool = True,
    ) -> None:
        self.cfg = load_config(config_path)
        self.device = get_device(self.cfg["project"]["device"])
        self.low_memory_mode = low_memory_mode
        self.ckpt_root = resolve_path(self.cfg, "checkpoints_dir")

        self.salience_ckpt_partial = self.ckpt_root / "salience_model" / "salience_partial_finetuned.pt"
        self.salience_ckpt_frozen = self.ckpt_root / "salience_model" / "salience_frozen_full.pt"
        self.coverage_ckpt = self.ckpt_root / "coverage_model" / "coverage_model.pt"
        self.prioritizer_ckpt = self.ckpt_root / "prioritization_model" / "prioritizer_lgbm.pkl"

        if not self.prioritizer_ckpt.exists():
            raise FileNotFoundError(f"Model C checkpoint missing: {self.prioritizer_ckpt}")
        self.prioritizer = OmissionPrioritizationModel.load(self.prioritizer_ckpt)

        # Optional persistent handles if low_memory_mode=False
        self._sal_loaded = None
        self._cov_loaded = None

    def preprocess_report(self, report_text: str) -> pd.DataFrame:
        """Clean, sectionize, sentence-split, and weakly tag an arbitrary pathology report."""
        cleaned = clean_pathology_text(report_text)
        sections = split_into_sections(cleaned)
        min_chars = int(self.cfg["ingestion"]["min_sentence_chars"])
        max_chars = int(self.cfg["ingestion"]["max_sentence_chars"])

        sent_pairs: List[tuple[str, str]] = []
        for sec in sections:
            for s in split_clinical_sentences(sec.text, min_chars=min_chars, max_chars=max_chars):
                sent_pairs.append((sec.section, s))

        total = len(sent_pairs)
        rows = []
        for sid, (sec_name, s_txt) in enumerate(sent_pairs):
            ft = classify_finding_type(s_txt)
            pol = classify_polarity(s_txt, ft)
            rows.append(
                {
                    "sentence_id": sid,
                    "section": sec_name,
                    "source_sentence": s_txt,
                    "finding_type": ft,
                    "polarity": pol,
                    "relative_position": round(sid / max(1, total - 1), 4) if total > 1 else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def _load_salience_backend(self) -> Dict[str, Any]:
        """Load Model A once and reuse it until `_release_salience_backend` is called."""
        if self._sal_loaded is not None:
            return self._sal_loaded

        use_partial = self.salience_ckpt_partial.exists()
        ckpt_path = self.salience_ckpt_partial if use_partial else self.salience_ckpt_frozen
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta_enc = SalienceMetadataEncoder(**payload["meta_config"])
        backbone_name = payload["backbone_name"]
        tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        backend: Dict[str, Any] = {
            "use_partial": use_partial,
            "tokenizer": tokenizer,
            "meta_enc": meta_enc,
            "max_len": int(payload.get("max_length", 96)),
            "model": None,
            "encoder": None,
            "head": None,
        }
        if use_partial:
            model = PartialFineTuneSalienceModel(
                backbone_name=backbone_name,
                meta_dim=meta_enc.output_dim,
                hidden_dim=int(payload["hidden_dim"]),
                dropout=float(payload["dropout"]),
                unfreeze_last_n_layers=int(payload["unfreeze_last_n_layers"]),
            )
            model.load_state_dict(payload["state_dict"])
            model = model.to(self.device)
            model.eval()
            backend["model"] = model
        else:
            encoder = materialize_model_weights(AutoModel.from_pretrained(backbone_name)).to(self.device)
            encoder.eval()
            head = SalienceClassificationHead(
                embed_dim=int(payload["embed_dim"]),
                meta_dim=meta_enc.output_dim,
                hidden_dim=int(payload["hidden_dim"]),
                dropout=float(payload["dropout"]),
            ).to(self.device)
            head.load_state_dict(payload["state_dict"])
            head.eval()
            backend["encoder"] = encoder
            backend["head"] = head
        self._sal_loaded = backend
        return backend

    def _release_salience_backend(self) -> None:
        """Drop Model A weights and free CPU/accelerator memory."""
        backend = self._sal_loaded
        if backend is None:
            return
        for key in ("model", "encoder", "head", "tokenizer"):
            backend[key] = None
        self._sal_loaded = None
        release_memory()

    def _load_coverage_backend(self) -> Dict[str, Any]:
        """Load Model B once and reuse it until `_release_coverage_backend` is called."""
        if self._cov_loaded is not None:
            return self._cov_loaded
        model, payload = SemanticCoverageCrossEncoder.load_checkpoint(self.coverage_ckpt, device=str(self.device))
        tokenizer = AutoTokenizer.from_pretrained(payload["backbone_name"])
        self._cov_loaded = {
            "model": model,
            "tokenizer": tokenizer,
            "max_len": int(payload.get("max_length", 256)),
        }
        return self._cov_loaded

    def _release_coverage_backend(self) -> None:
        """Drop Model B weights and free CPU/accelerator memory."""
        if self._cov_loaded is None:
            return
        self._cov_loaded = None
        release_memory()

    @torch.no_grad()
    def _score_salience(self, df: pd.DataFrame, keep_loaded: bool = False) -> np.ndarray:
        """Run Model A salience inference, preferring partially fine-tuned BioClinicalBERT."""
        if df.empty:
            return np.zeros(0, dtype=np.float32)

        backend = self._load_salience_backend()
        tokenizer = backend["tokenizer"]
        meta_enc = backend["meta_enc"]
        max_len = int(backend["max_len"])
        enc = tokenizer(
            df["source_sentence"].tolist(),
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        meta_t = torch.tensor(meta_enc.transform(df), dtype=torch.float32)

        probs_list = []
        bs = 32
        if backend["use_partial"]:
            model = backend["model"]
            for start in range(0, len(df), bs):
                logits = model(
                    enc["input_ids"][start : start + bs].to(self.device),
                    enc["attention_mask"][start : start + bs].to(self.device),
                    meta_t[start : start + bs].to(self.device),
                )
                probs_list.append(torch.sigmoid(logits).cpu().numpy())
        else:
            encoder = backend["encoder"]
            head = backend["head"]
            for start in range(0, len(df), bs):
                ids = enc["input_ids"][start : start + bs].to(self.device)
                mask = enc["attention_mask"][start : start + bs].to(self.device)
                out = encoder(input_ids=ids, attention_mask=mask)
                m = mask.unsqueeze(-1).float()
                pooled = (out.last_hidden_state * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
                logits = head(pooled, meta_t[start : start + bs].to(self.device))
                probs_list.append(torch.sigmoid(logits).cpu().numpy())
        probs = np.concatenate(probs_list).astype(np.float32)

        if self.low_memory_mode and not keep_loaded:
            self._release_salience_backend()
        return probs

    @torch.no_grad()
    def _score_coverage(
        self,
        df: pd.DataFrame,
        summary_text: str,
        keep_loaded: bool = False,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Run Model B 4-class MiniLM-L6 cross-encoder coverage inference."""
        if df.empty:
            return np.zeros((0, 4), dtype=np.float32)
        return self._score_coverage_pairs(
            source_sentences=df["source_sentence"].tolist(),
            summaries=[summary_text] * len(df),
            keep_loaded=keep_loaded,
            show_progress=show_progress,
        )

    @torch.no_grad()
    def _score_coverage_pairs(
        self,
        source_sentences: List[str],
        summaries: List[str],
        keep_loaded: bool = False,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Score an arbitrary list of `(source sentence, summary)` pairs with Model B."""
        if not source_sentences:
            return np.zeros((0, 4), dtype=np.float32)
        backend = self._load_coverage_backend()
        probs = predict_coverage_probabilities(
            model=backend["model"],
            tokenizer=backend["tokenizer"],
            source_sentences=source_sentences,
            summaries=summaries,
            batch_size=32,
            max_length=int(backend["max_len"]),
            device=str(self.device),
            show_progress=show_progress,
            desc="CEOA Model B coverage",
        )
        if self.low_memory_mode and not keep_loaded:
            self._release_coverage_backend()
        return probs

    def _empty_audit(self, latency_ms: float) -> Dict[str, Any]:
        """Return a zero-finding audit payload for empty or unreadable reports."""
        return {
            "overview": {
                "total_sentences": 0,
                "salient_findings": 0,
                "fully_covered": 0,
                "partially_covered": 0,
                "omissions": 0,
                "contradictions": 0,
                "coverage_rate": 1.0,
                "latency_ms": latency_ms,
                "rss_mb": round(get_memory_usage_mb(), 1),
            },
            "ranked_omissions": [],
            "contradictions": [],
            "covered_findings": [],
            "all_findings": [],
        }

    def _assemble_audit(
        self,
        df: pd.DataFrame,
        sal_probs: np.ndarray,
        cov_probs: np.ndarray,
        ai_summary: str,
        sal_thresh: float,
        latency_ms: float,
    ) -> Dict[str, Any]:
        """Combine salience, coverage, and prioritizer scores into one grounded audit."""
        if df.empty:
            return self._empty_audit(latency_ms)

        prio_out = self.prioritizer.predict(df, sal_probs, cov_probs)
        all_records: List[Dict[str, Any]] = []
        for i, row in enumerate(df.itertuples(index=False)):
            cov_id = int(np.argmax(cov_probs[i]))
            cov_label = COVERAGE_LABELS[cov_id]
            sal_p = float(sal_probs[i])
            omit_conf = float(prio_out["omission_prob"][i])
            priority = float(prio_out["priority_score"][i])
            sev_label = str(prio_out["severity_label"][i])
            is_salient_pred = sal_p >= sal_thresh

            rec = build_grounded_explanation(
                source_sentence=row.source_sentence,
                summary_text=ai_summary,
                predicted_coverage=cov_label,
                finding_type=row.finding_type,
                polarity=row.polarity,
                section=row.section,
                sentence_id=int(row.sentence_id),
                salience_score=sal_p,
                omission_confidence=omit_conf,
                severity_category=sev_label if is_salient_pred else "None",
                coverage_probs=cov_probs[i].tolist(),
            )
            rec["is_salient"] = bool(is_salient_pred)
            rec["priority_score"] = round(priority, 4)
            all_records.append(rec)

        salient_records = [r for r in all_records if r["is_salient"]]
        contradictions = sorted(
            [r for r in salient_records if r["predicted_coverage_category"] == "Contradicted"],
            key=lambda x: x["priority_score"],
            reverse=True,
        )
        ranked_omissions = sorted(
            [
                r
                for r in salient_records
                if r["predicted_coverage_category"] in {"Not covered", "Partially covered"}
                or (r["omission_confidence"] >= 0.50 and r["predicted_coverage_category"] != "Fully covered")
            ],
            key=lambda x: x["priority_score"],
            reverse=True,
        )
        covered_findings = sorted(
            [r for r in salient_records if r["predicted_coverage_category"] == "Fully covered"],
            key=lambda x: x["clinical_salience_score"],
            reverse=True,
        )

        n_sal = len(salient_records)
        n_full = len(covered_findings)
        n_part = sum(1 for r in salient_records if r["predicted_coverage_category"] == "Partially covered")
        n_not = sum(1 for r in salient_records if r["predicted_coverage_category"] == "Not covered")
        n_contra = len(contradictions)
        return {
            "overview": {
                "total_sentences": len(all_records),
                "salient_findings": n_sal,
                "fully_covered": n_full,
                "partially_covered": n_part,
                "omissions": n_not,
                "contradictions": n_contra,
                "coverage_rate": round(n_full / max(1, n_sal), 4),
                "latency_ms": latency_ms,
                "rss_mb": round(get_memory_usage_mb(), 1),
            },
            "ranked_omissions": ranked_omissions,
            "contradictions": contradictions,
            "covered_findings": covered_findings,
            "all_findings": all_records,
        }

    def audit_report(
        self,
        original_report: str,
        ai_summary: str,
        salience_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run a full clinical evidence omission audit on one pathology report and summary.

        Args:
            original_report: Raw original surgical pathology report text.
            ai_summary: AI-generated summary text to audit.
            salience_threshold: Minimum salience probability to classify a sentence as salient.

        Returns:
            Structured audit dictionary with overview stats, ranked omissions, contradictions,
            covered findings, all sentence-level records, and latency telemetry.
        """
        t0 = time.perf_counter()
        sal_thresh = float(
            salience_threshold
            if salience_threshold is not None
            else self.cfg["salience_model"]["salience_threshold"]
        )
        df = self.preprocess_report(original_report)
        if df.empty:
            return self._empty_audit(round((time.perf_counter() - t0) * 1000.0, 2))
        sal_probs = self._score_salience(df)
        cov_probs = self._score_coverage(df, ai_summary)
        return self._assemble_audit(
            df,
            sal_probs,
            cov_probs,
            ai_summary,
            sal_thresh,
            round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def audit_many(
        self,
        pairs: List[tuple[str, str]],
        salience_threshold: Optional[float] = None,
        show_progress: bool = True,
    ) -> List[Dict[str, Any]]:
        """Audit many `(report, summary)` pairs while loading each encoder only once.

        Model A is scored for every report, then released. Model B is then scored
        for every sentence-summary pair and released. This keeps peak RAM lower
        than holding both transformers at once, while avoiding per-report reloads.
        """
        from tqdm import tqdm

        sal_thresh = float(
            salience_threshold
            if salience_threshold is not None
            else self.cfg["salience_model"]["salience_threshold"]
        )
        t0 = time.perf_counter()
        preprocess_iter = pairs
        if show_progress:
            preprocess_iter = tqdm(pairs, desc="CEOA preprocess", unit="report")
        frames = [self.preprocess_report(report) for report, _summary in preprocess_iter]
        summaries = [summary for _report, summary in pairs]
        try:
            sal_scores = self._score_frames_salience(frames, show_progress=show_progress)
            cov_scores = self._score_frames_coverage(frames, summaries, show_progress=show_progress)
        finally:
            self._release_salience_backend()
            self._release_coverage_backend()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        per_report_ms = round(elapsed_ms / max(1, len(pairs)), 2)
        return [
            self._assemble_audit(df, sal, cov, summary, sal_thresh, per_report_ms)
            for df, sal, cov, summary in zip(frames, sal_scores, cov_scores, summaries)
        ]

    def _score_frames_salience(self, frames: List[pd.DataFrame], show_progress: bool = True) -> List[np.ndarray]:
        """Score Model A for every report while keeping BioClinicalBERT loaded once."""
        from tqdm import tqdm

        nonempty = [df for df in frames if not df.empty]
        if not nonempty:
            return [np.zeros(0, dtype=np.float32) for _ in frames]
        combined = pd.concat(nonempty, ignore_index=True)
        if show_progress:
            logger.info("Scoring Model A salience on %d sentences from %d reports", len(combined), len(nonempty))
            tqdm.write(f"Scoring Model A salience on {len(combined)} sentences")
        combined_probs = self._score_salience(combined, keep_loaded=True)
        scores: List[np.ndarray] = []
        cursor = 0
        for df in frames:
            if df.empty:
                scores.append(np.zeros(0, dtype=np.float32))
                continue
            n = len(df)
            scores.append(combined_probs[cursor : cursor + n])
            cursor += n
        return scores

    def _score_frames_coverage(
        self,
        frames: List[pd.DataFrame],
        summaries: List[str],
        show_progress: bool = True,
    ) -> List[np.ndarray]:
        """Score Model B for every sentence-summary pair while keeping MiniLM loaded once."""
        source_sentences: List[str] = []
        pair_summaries: List[str] = []
        spans: List[tuple[int, int]] = []
        for df, summary in zip(frames, summaries):
            start = len(source_sentences)
            if not df.empty:
                source_sentences.extend(df["source_sentence"].tolist())
                pair_summaries.extend([summary] * len(df))
            spans.append((start, len(source_sentences)))
        combined = self._score_coverage_pairs(
            source_sentences,
            pair_summaries,
            keep_loaded=True,
            show_progress=show_progress,
        )
        return [combined[start:end] if end > start else np.zeros((0, 4), dtype=np.float32) for start, end in spans]
