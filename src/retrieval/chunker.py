"""Lossless section-aware report chunker preserving exact character offsets."""

from __future__ import annotations

import re

from data.extract import normalize_report_text
from data.extract_v2 import SectionSpan, locate_sections
from interfaces.contracts import RetrievedChunk

SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_span_offsets(span: SectionSpan, max_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    """Split one SectionSpan into overlapping `(char_start, char_end)` slices with zero gaps."""
    start = span.char_start
    end = span.char_end
    length = end - start
    if length <= max_chars:
        return [(start, end)]

    # Collect local sentence/line end offsets inside the span
    boundaries = [0]
    for m in SENTENCE_BOUNDARY_RE.finditer(span.text):
        boundaries.append(m.end())
    if boundaries[-1] != length:
        boundaries.append(length)

    slices: list[tuple[int, int]] = []
    cur = 0
    while cur < length:
        target = min(length, cur + max_chars)
        if target == length:
            slices.append((start + cur, start + length))
            break
        # Pick the furthest sentence boundary <= target that makes forward progress
        best = None
        for b in boundaries:
            if cur < b <= target:
                best = b
        if best is None or best - cur < max(60, max_chars // 4):
            # Fall back to whitespace boundary near target
            ws = span.text.rfind(" ", cur + max(40, max_chars // 2), target + 1)
            best = ws + 1 if ws > cur else target
        slices.append((start + cur, start + best))
        if best >= length:
            break
        # Step back by overlap_chars, snapping to nearest whitespace/boundary so words aren't shredded
        next_cur = max(cur + 1, best - overlap_chars)
        ws_back = span.text.rfind(" ", cur, next_cur + 1)
        if ws_back > cur and best - ws_back <= overlap_chars + 40:
            next_cur = ws_back + 1
        cur = next_cur
    return slices


def chunk_report(
    text: str, max_chars: int = 500, overlap_chars: int = 100
) -> list[RetrievedChunk]:
    """Chunk normalized report text into lossless section-aware `RetrievedChunk`s.

    Every character index in `[0, len(normalized))` is covered by at least one chunk,
    and `normalized[c.char_start:c.char_end] == c.text`.
    """
    normalized = normalize_report_text(text)
    if not normalized:
        return []
    spans = locate_sections(normalized)
    chunks: list[RetrievedChunk] = []
    idx = 0
    for span in spans:
        for s, e in _split_span_offsets(span, max_chars=max_chars, overlap_chars=overlap_chars):
            piece = normalized[s:e]
            if not piece:
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=f"c{idx}_{span.name}",
                    source_section=span.name,
                    text=piece,
                    char_start=s,
                    char_end=e,
                    score=0.0,
                )
            )
            idx += 1
    return chunks
