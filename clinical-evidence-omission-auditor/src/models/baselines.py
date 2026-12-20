"""Baseline omission detectors for Phase 3 benchmarking.

Implements all five comparative baselines specified in CEOA:
    - Baseline 1: Exact keyword matching (content token overlap)
    - Baseline 2: TF-IDF + cosine similarity
    - Baseline 3: Sentence embedding similarity (`all-MiniLM-L6-v2`)
    - Baseline 4: Pretrained MiniLM cross-encoder without salience ranking
    - Baseline 5: Optional LLM-only evaluator (when OPENAI_API_KEY is available)

Models are loaded sequentially and explicitly freed between evaluations to keep
peak RAM well within 16 GB on Apple M1.

Example usage:
    python -m src.models.baselines --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
import requests
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.config import load_config, resolve_path
from src.evaluation.metrics import compute_binary_omission_metrics
from src.preprocessing.sentence_splitter import split_clinical_sentences
from src.utils import get_device, get_memory_usage_mb, materialize_model_weights, release_memory, save_json, set_seed, setup_logging

logger = logging.getLogger("ceoa.baselines")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of",
    "in", "on", "at", "to", "for", "with", "by", "from", "and", "or", "that",
    "this", "as", "it", "its", "into", "within", "shows", "show", "showing",
}


def _tokenize_keywords(text: str) -> set[str]:
    """Extract normalized alphanumeric clinical content tokens for exact keyword overlap."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in _STOPWORDS}


class KeywordOverlapBaseline:
    """Baseline 1: Exact lexical keyword overlap between source sentence and summary sentences."""

    def __init__(self, threshold: float = 0.35) -> None:
        self.threshold = threshold

    def score_pairs(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Return omission scores (`1 - max_overlap`) and binary omission predictions."""
        omission_scores = np.zeros(len(df), dtype=np.float64)
        summary_cache: Dict[str, List[set[str]]] = {}

        for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="Baseline 1 (Keyword)")):
            src_tokens = _tokenize_keywords(row.source_sentence)
            if not src_tokens:
                omission_scores[i] = 0.5
                continue
            summ = row.summary_text
            if summ not in summary_cache:
                s_sents = split_clinical_sentences(summ, min_chars=5) or [summ]
                summary_cache[summ] = [_tokenize_keywords(s) for s in s_sents]

            best_overlap = 0.0
            for st in summary_cache[summ]:
                if not st:
                    continue
                # Containment overlap relative to source finding tokens
                overlap = len(src_tokens & st) / max(1, len(src_tokens))
                if overlap > best_overlap:
                    best_overlap = overlap
            omission_scores[i] = 1.0 - best_overlap

        preds = (omission_scores >= (1.0 - self.threshold)).astype(int)
        return omission_scores, preds


class TfidfCosineBaseline:
    """Baseline 2: TF-IDF n-gram vectorization + maximum sentence cosine similarity."""

    def __init__(self, max_features: int = 10000, threshold: float = 0.25) -> None:
        self.max_features = max_features
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )

    def fit(self, corpus_texts: List[str]) -> "TfidfCosineBaseline":
        """Fit TF-IDF vocabulary strictly on training corpus text."""
        self.vectorizer.fit(corpus_texts)
        return self

    def score_pairs(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Compute `1 - max_cosine_similarity(source_sent, summary_sents)` per row."""
        omission_scores = np.zeros(len(df), dtype=np.float64)
        summary_vec_cache: Dict[str, Any] = {}

        src_vecs = self.vectorizer.transform(df["source_sentence"].tolist())

        for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="Baseline 2 (TF-IDF)")):
            summ = row.summary_text
            if summ not in summary_vec_cache:
                s_sents = split_clinical_sentences(summ, min_chars=5) or [summ]
                summary_vec_cache[summ] = self.vectorizer.transform(s_sents)
            sims = cosine_similarity(src_vecs[i], summary_vec_cache[summ])[0]
            max_sim = float(np.max(sims)) if len(sims) > 0 else 0.0
            omission_scores[i] = float(np.clip(1.0 - max_sim, 0.0, 1.0))

        preds = (omission_scores >= (1.0 - self.threshold)).astype(int)
        return omission_scores, preds


class MiniLMBiEncoderBaseline:
    """Baseline 3: Dense sentence embedding similarity using `all-MiniLM-L6-v2`."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        threshold: float = 0.55,
        batch_size: int = 64,
        max_length: int = 128,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = get_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = materialize_model_weights(AutoModel.from_pretrained(model_name)).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], desc: str = "Encoding MiniLM") -> np.ndarray:
        """Mean-pool and L2-normalize token embeddings in memory-safe batches."""
        all_embs: List[np.ndarray] = []
        for start in tqdm(range(0, len(texts), self.batch_size), desc=desc, leave=False):
            batch = texts[start : start + self.batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            emb = torch.nn.functional.normalize(summed / counts, p=2, dim=1)
            all_embs.append(emb.cpu().numpy())
        return np.vstack(all_embs) if all_embs else np.zeros((0, 384), dtype=np.float32)

    def score_pairs(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Compute `1 - max_embedding_cosine(source_sent, summary_sents)` per row."""
        unique_src = df["source_sentence"].unique().tolist()
        src_embs = self.encode(unique_src, desc="Baseline 3 (MiniLM src)")
        src_map = {t: src_embs[i] for i, t in enumerate(unique_src)}

        unique_summs = df["summary_text"].unique().tolist()
        summ_sent_lists: Dict[str, List[str]] = {}
        all_summ_sents: List[str] = []
        for s in unique_summs:
            sents = split_clinical_sentences(s, min_chars=5) or [s]
            summ_sent_lists[s] = sents
            all_summ_sents.extend(sents)
        unique_summ_sents = list(dict.fromkeys(all_summ_sents))
        summ_sent_embs = self.encode(unique_summ_sents, desc="Baseline 3 (MiniLM summary)")
        summ_sent_map = {t: summ_sent_embs[i] for i, t in enumerate(unique_summ_sents)}

        summ_mat_cache = {
            s: np.vstack([summ_sent_map[x] for x in sents])
            for s, sents in summ_sent_lists.items()
        }

        omission_scores = np.zeros(len(df), dtype=np.float64)
        for i, row in enumerate(df.itertuples(index=False)):
            v = src_map[row.source_sentence]
            mat = summ_mat_cache[row.summary_text]
            max_sim = float(np.max(mat @ v))
            # Map cosine similarity [-1, 1] -> omission score [0, 1]
            omission_scores[i] = float(np.clip(1.0 - max(0.0, max_sim), 0.0, 1.0))

        preds = (omission_scores >= (1.0 - self.threshold)).astype(int)
        return omission_scores, preds

    def close(self) -> None:
        """Unload model weights and free memory."""
        del self.model
        del self.tokenizer
        release_memory()


class PretrainedMiniLMCrossEncoderBaseline:
    """Baseline 4: Pretrained MiniLM cross-encoder (`ms-marco-MiniLM-L-6-v2`) without salience ranking."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
        max_length: int = 192,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = get_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = materialize_model_weights(
            AutoModelForSequenceClassification.from_pretrained(model_name)
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score_pairs(self, df: pd.DataFrame, threshold: float = 0.50) -> Tuple[np.ndarray, np.ndarray]:
        """Score `(source_sentence, summary_text)` pairs and convert relevance to omission probability."""
        sources = df["source_sentence"].tolist()
        summaries = df["summary_text"].tolist()
        rel_probs: List[np.ndarray] = []

        for start in tqdm(range(0, len(df), self.batch_size), desc="Baseline 4 (Cross-Encoder w/o Salience)"):
            s_batch = sources[start : start + self.batch_size]
            t_batch = summaries[start : start + self.batch_size]
            enc = self.tokenizer(
                s_batch,
                t_batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            rel_probs.append(np.atleast_1d(probs))

        relevance = np.concatenate(rel_probs) if rel_probs else np.zeros(0)
        omission_scores = np.clip(1.0 - relevance, 0.0, 1.0)
        preds = (omission_scores >= threshold).astype(int)
        return omission_scores, preds

    def close(self) -> None:
        """Unload cross-encoder weights and free RAM."""
        del self.model
        del self.tokenizer
        release_memory()


def evaluate_optional_llm_baseline(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    max_eval_reports: int = 10,
) -> Dict[str, Any]:
    """Baseline 5: Optional LLM-only evaluator when `OPENAI_API_KEY` is present.

    Always computes transparent per-report token & API cost estimates so efficiency
    comparisons remain scientifically grounded even when offline.
    """
    # Estimate token budget per report (approx 1.35 tokens/word)
    report_groups = df.groupby("report_id", sort=False)
    input_tokens_per_report = []
    for _, grp in report_groups:
        src_words = sum(len(s.split()) for s in grp["source_sentence"].tolist())
        summ_words = len(str(grp.iloc[0]["summary_text"]).split())
        # Prompt overhead (~180 tokens) + source findings + summary
        input_tokens_per_report.append(int((src_words + summ_words) * 1.35 + 180))

    avg_in_tok = float(np.mean(input_tokens_per_report)) if input_tokens_per_report else 600.0
    avg_out_tok = 220.0  # Structured JSON output listing coverage for each finding
    in_price = float(cfg["evaluation"]["llm_cost_per_1k_input_tokens_usd"])
    out_price = float(cfg["evaluation"]["llm_cost_per_1k_output_tokens_usd"])
    est_cost_per_report = (avg_in_tok / 1000.0) * in_price + (avg_out_tok / 1000.0) * out_price

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "skipped_no_api_key",
            "note": "OPENAI_API_KEY not configured; LLM-only baseline not executed. Cost estimate computed from measured report token counts.",
            "avg_input_tokens_per_report": round(avg_in_tok, 1),
            "avg_output_tokens_per_report": avg_out_tok,
            "estimated_cost_per_report_usd": round(est_cost_per_report, 6),
        }

    # Optional live execution path when key is configured
    model_name = cfg["synthetic_data"].get("llm_model", "gpt-4o-mini")
    rids = df["report_id"].unique().tolist()[:max_eval_reports]
    sub = df[df["report_id"].isin(rids)].copy()
    preds = np.zeros(len(sub), dtype=int)
    t0 = time.perf_counter()
    for i, row in enumerate(tqdm(sub.itertuples(index=False), total=len(sub), desc="Baseline 5 (LLM API)")):
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model_name,
                    "temperature": 0.0,
                    "max_tokens": 10,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Answer ONLY 'OMITTED' if the pathology finding is clinically salient and missing/contradicted/incomplete in the summary, else 'OK'.",
                        },
                        {
                            "role": "user",
                            "content": f"Finding: {row.source_sentence}\nSummary: {row.summary_text}",
                        },
                    ],
                },
                timeout=20,
            )
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"].strip().upper()
            preds[i] = 1 if "OMIT" in txt else 0
        except Exception:
            preds[i] = 0
    elapsed = time.perf_counter() - t0
    sub["_score"] = preds.astype(float)
    sub["_pred"] = preds
    metrics = compute_binary_omission_metrics(sub, "_score", "_pred")
    return {
        "status": "evaluated",
        "model": model_name,
        "reports_evaluated": len(rids),
        "avg_latency_sec_per_report": round(elapsed / max(1, len(rids)), 3),
        "estimated_cost_per_report_usd": round(est_cost_per_report, 6),
        "metrics": metrics,
    }


def _tune_threshold_on_val(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select the binary decision threshold maximizing macro-F1 on the validation split."""
    from sklearn.metrics import f1_score

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 29):
        f1 = f1_score(y_true, (scores >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def run_phase3_baselines(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run all Phase 3 baselines on validation (threshold tuning) and untouched test sets."""
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    syn_dir = resolve_path(cfg, "synthetic_dir")
    results_dir = resolve_path(cfg, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = pl.read_parquet(syn_dir / "train_pairs.parquet").to_pandas()
    val_df = pl.read_parquet(syn_dir / "val_pairs.parquet").to_pandas()
    test_df = pl.read_parquet(syn_dir / "test_pairs.parquet").to_pandas()

    b_cfg = cfg["baselines"]
    k_vals = cfg["evaluation"]["top_k_values"]
    ece_bins = int(cfg["evaluation"]["ece_bins"])
    device = cfg["project"]["device"]

    results_rows: List[Dict[str, Any]] = []
    detailed: Dict[str, Any] = {}

    # 1. Exact Keyword Overlap Baseline
    t0 = time.perf_counter()
    kw = KeywordOverlapBaseline(threshold=float(b_cfg["similarity_thresholds"]["keyword"]))
    val_scores, _ = kw.score_pairs(val_df)
    best_t = _tune_threshold_on_val(val_df["is_omission_or_issue"].to_numpy(), val_scores)
    t_test = time.perf_counter()
    test_scores, _ = kw.score_pairs(test_df)
    elapsed_ms = (time.perf_counter() - t_test) * 1000.0
    eval_df = test_df.copy()
    eval_df["_score"] = test_scores
    eval_df["_pred"] = (test_scores >= best_t).astype(int)
    m_kw = compute_binary_omission_metrics(eval_df, "_score", "_pred", k_values=k_vals, ece_bins=ece_bins)
    m_kw["ms_per_report"] = round(elapsed_ms / max(1, test_df["report_id"].nunique()), 2)
    m_kw["threshold"] = round(best_t, 3)
    detailed["baseline1_keyword"] = m_kw
    results_rows.append({"model": "Baseline 1: Exact Keyword", **m_kw})

    # 2. TF-IDF + Cosine Similarity Baseline
    tfidf = TfidfCosineBaseline(
        max_features=int(b_cfg["tfidf_max_features"]),
        threshold=float(b_cfg["similarity_thresholds"]["tfidf"]),
    )
    tfidf.fit(train_df["source_sentence"].tolist() + train_df["summary_text"].unique().tolist())
    val_scores, _ = tfidf.score_pairs(val_df)
    best_t = _tune_threshold_on_val(val_df["is_omission_or_issue"].to_numpy(), val_scores)
    t_test = time.perf_counter()
    test_scores, _ = tfidf.score_pairs(test_df)
    elapsed_ms = (time.perf_counter() - t_test) * 1000.0
    eval_df["_score"] = test_scores
    eval_df["_pred"] = (test_scores >= best_t).astype(int)
    m_tfidf = compute_binary_omission_metrics(eval_df, "_score", "_pred", k_values=k_vals, ece_bins=ece_bins)
    m_tfidf["ms_per_report"] = round(elapsed_ms / max(1, test_df["report_id"].nunique()), 2)
    m_tfidf["threshold"] = round(best_t, 3)
    detailed["baseline2_tfidf"] = m_tfidf
    results_rows.append({"model": "Baseline 2: TF-IDF Cosine", **m_tfidf})

    # 3. Sentence Embedding Similarity (all-MiniLM-L6-v2)
    bi = MiniLMBiEncoderBaseline(
        model_name=b_cfg["embedding_model"],
        threshold=float(b_cfg["similarity_thresholds"]["minilm_biencoder"]),
        batch_size=int(b_cfg["batch_size"]),
        device=device,
    )
    val_scores, _ = bi.score_pairs(val_df)
    best_t = _tune_threshold_on_val(val_df["is_omission_or_issue"].to_numpy(), val_scores)
    t_test = time.perf_counter()
    test_scores, _ = bi.score_pairs(test_df)
    elapsed_ms = (time.perf_counter() - t_test) * 1000.0
    bi.close()
    eval_df["_score"] = test_scores
    eval_df["_pred"] = (test_scores >= best_t).astype(int)
    m_bi = compute_binary_omission_metrics(eval_df, "_score", "_pred", k_values=k_vals, ece_bins=ece_bins)
    m_bi["ms_per_report"] = round(elapsed_ms / max(1, test_df["report_id"].nunique()), 2)
    m_bi["threshold"] = round(best_t, 3)
    detailed["baseline3_minilm_biencoder"] = m_bi
    results_rows.append({"model": "Baseline 3: all-MiniLM-L6-v2 Cosine", **m_bi})

    # 4. Pretrained MiniLM Cross-Encoder without salience ranking
    ce = PretrainedMiniLMCrossEncoderBaseline(
        model_name=b_cfg["cross_encoder_model"],
        batch_size=32,
        max_length=int(b_cfg["max_length"]),
        device=device,
    )
    val_scores, _ = ce.score_pairs(val_df)
    best_t = _tune_threshold_on_val(val_df["is_omission_or_issue"].to_numpy(), val_scores)
    t_test = time.perf_counter()
    test_scores, _ = ce.score_pairs(test_df)
    elapsed_ms = (time.perf_counter() - t_test) * 1000.0
    ce.close()
    eval_df["_score"] = test_scores
    eval_df["_pred"] = (test_scores >= best_t).astype(int)
    m_ce = compute_binary_omission_metrics(eval_df, "_score", "_pred", k_values=k_vals, ece_bins=ece_bins)
    m_ce["ms_per_report"] = round(elapsed_ms / max(1, test_df["report_id"].nunique()), 2)
    m_ce["threshold"] = round(best_t, 3)
    detailed["baseline4_minilm_crossencoder_nosalience"] = m_ce
    results_rows.append({"model": "Baseline 4: Pretrained MiniLM Cross-Encoder (No Salience)", **m_ce})

    # 5. Optional LLM-only baseline + cost estimate
    llm_res = evaluate_optional_llm_baseline(test_df, cfg)
    detailed["baseline5_llm_api"] = llm_res

    summary_df = pd.DataFrame(results_rows)
    csv_out = results_dir / "phase3_baselines.csv"
    summary_df.to_csv(csv_out, index=False)

    summary = {
        "phase": "phase3_baselines",
        "peak_rss_mb": round(get_memory_usage_mb(), 1),
        "baselines": detailed,
        "csv_path": str(csv_out),
    }
    save_json(summary, results_dir / "phase3_summary.json")
    logger.info("Phase 3 complete. Saved baseline metrics to %s", csv_out)
    return summary


def main() -> None:
    """CLI entry point for Phase 3 baseline evaluation."""
    parser = argparse.ArgumentParser(description="Run Phase 3 CEOA baselines.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    summary = run_phase3_baselines(cfg)
    print(pd.read_csv(summary["csv_path"]).to_string(index=False))


if __name__ == "__main__":
    main()
