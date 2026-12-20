"""Deterministic pure-Python BM25 field-specific retriever for pathology chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from data.extract_v2 import SECTION_AUTHORITY
from interfaces.contracts import RetrievedChunk
from retrieval.chunker import chunk_report

# Preserve decimals (1.7), ratios (2/18), stage/grade tokens (pT2, G3), units (cm, mm)
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./\-][a-z0-9]+)*", re.I)

FIELD_QUERIES: dict[str, list[str]] = {
    "histologic_grade": [
        "histologic grade nottingham bloom richardson fuhrman who nuclear grade",
        "moderately poorly well differentiated g1 g2 g3 g4",
    ],
    "tumor_size": [
        "tumor size greatest dimension diameter invasive component cm mm",
        "maximum tumor size mass lesion nodule measures",
    ],
    "lymph_nodes_positive": [
        "lymph nodes positive involved metastatic sentinel axillary",
        "lymph nodes negative free of tumor examined",
    ],
    "lymph_nodes_examined": [
        "lymph nodes examined number of nodes sentinel axillary",
        "regional lymph nodes negative positive of",
    ],
    "margins": [
        "surgical resection margins negative positive involved uninvolved free clear",
        "deep proximal distal radial anterior posterior medial lateral inked margin distance cm mm",
    ],
    "lymphovascular_invasion": [
        "lymphovascular lymphatic vascular angiolymphatic space invasion lvi",
        "venous lymphatic tumor emboli identified not identified absent present",
    ],
    "perineural_invasion": [
        "perineural neural invasion pni identified not identified absent present",
    ],
    "pathologic_stage": [
        "pathologic stage group ajcc tnm ptnm stage i ii iii iv",
        "pt pn pm stage ia ib iia iib iiia iiib",
    ],
    "laterality": [
        "laterality left right bilateral breast kidney lung ovary",
    ],
    "histology": [
        "final diagnosis invasive ductal lobular adenocarcinoma squamous cell renal cell carcinoma",
        "histologic type histology tumor",
    ],
}


def tokenize_pathology(text: str) -> list[str]:
    """Tokenize pathology text while preserving numbers, decimals, and ratios."""
    tokens = TOKEN_RE.findall((text or "").lower())
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "/" in tok or "-" in tok:
            for part in re.split(r"[/\-]", tok):
                if part:
                    expanded.append(part)
    return expanded


class BM25Okapi:
    """Pure-Python deterministic BM25Okapi scorer."""

    def __init__(self, corpus: Sequence[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus]
        self.doc_lens: list[int] = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0
        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((self.corpus_size - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def score(self, query_tokens: Sequence[str], doc_index: int) -> float:
        freqs = self.doc_freqs[doc_index]
        dl = self.doc_lens[doc_index]
        if dl == 0:
            return 0.0
        total = 0.0
        norm = 1.0 - self.b + self.b * (dl / self.avgdl)
        for term in query_tokens:
            tf = freqs.get(term, 0)
            if tf == 0:
                continue
            idf = self.idf.get(term, 0.0)
            total += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        return total


def retrieve_field_chunks(
    chunks: list[RetrievedChunk], field: str, top_k: int = 5
) -> list[RetrievedChunk]:
    """Score and rank `chunks` for a specific clinical field via BM25Okapi."""
    if not chunks:
        return []
    tokenized_docs = [tokenize_pathology(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized_docs)
    queries = FIELD_QUERIES.get(field, [field.replace("_", " ")])
    q_tokens = tokenize_pathology(" ".join(queries))

    scored: list[tuple[float, int, RetrievedChunk]] = []
    for idx, chunk in enumerate(chunks):
        s = bm25.score(q_tokens, idx)
        # Small deterministic authority tie-breaker when BM25 matches (>0)
        auth_bonus = 0.05 * SECTION_AUTHORITY.get(chunk.source_section, 1) if s > 0 else 0.0
        final_score = round(s + auth_bonus, 6)
        scored.append(
            (
                final_score,
                -idx,
                chunk.model_copy(update={"score": final_score}),
            )
        )
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]


def build_retrieved_context(
    report_text: str,
    fields: Sequence[str],
    *,
    max_chars_per_chunk: int = 500,
    overlap_chars: int = 100,
    top_k_per_field: int = 3,
    max_total_chars: int = 2600,
) -> tuple[str, dict[str, list[RetrievedChunk]]]:
    """Retrieve top chunks per field and merge into a compact section-labeled context."""
    chunks = chunk_report(report_text, max_chars=max_chars_per_chunk, overlap_chars=overlap_chars)
    by_field: dict[str, list[RetrievedChunk]] = {}
    selected: dict[str, tuple[RetrievedChunk, float]] = {}

    for field in fields:
        ranked = retrieve_field_chunks(chunks, field, top_k=top_k_per_field)
        by_field[field] = ranked
        for rank_idx, chunk in enumerate(ranked):
            if chunk.score <= 0 and rank_idx > 0:
                continue
            prev = selected.get(chunk.chunk_id)
            if prev is None or chunk.score > prev[1]:
                selected[chunk.chunk_id] = (chunk, chunk.score)

    # Always include highest-authority diagnosis/addendum opening chunk if space allows
    for chunk in chunks:
        if chunk.source_section in {"final_diagnosis", "synoptic", "addendum"} and chunk.chunk_id not in selected:
            selected[chunk.chunk_id] = (chunk, 0.01)
            break

    # Greedily keep highest-scoring chunks under max_total_chars, then sort in report order
    prioritized = sorted(selected.values(), key=lambda x: (x[1], -x[0].char_start), reverse=True)
    kept: list[RetrievedChunk] = []
    used = 0
    for chunk, _score in prioritized:
        block_len = len(chunk.text) + len(chunk.source_section) + 16
        if kept and used + block_len > max_total_chars:
            continue
        kept.append(chunk)
        used += block_len

    kept.sort(key=lambda c: c.char_start)
    blocks = [f"[{c.source_section}]\n{c.text}" for c in kept]
    return "\n\n".join(blocks), by_field
