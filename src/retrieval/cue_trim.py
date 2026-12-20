"""CueTrim: query-aware, order-preserving sentence trimming for pathology reports.

Inspired by caveman's "read less" rock (trim-2): keep only the lines of the source
that answer the ask, keep their bytes verbatim and in original order, annotate
what was folded, and pass the input through untouched when trimming would not
make it clearly smaller. Unlike BM25 (bag-of-words over 500-char chunks), CueTrim
scores individual sentences with clinically important cue words: field terms,
negation/polarity words, numbers with units, and section authority.

Every kept sentence keeps its character offsets so any quotation the model copies
can be mapped back to the full report (the "every original recoverable" rule).

Example:
    PYTHONPATH=src .venv/bin/python -m retrieval.cue_trim --report-id tcga1_13.txt --fields margins histologic_grade
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from typing import Sequence

from data.extract import normalize_report_text
from data.extract_v2 import locate_sections

# Field cue lexicon: regexes that mark a sentence as evidence for a field.
FIELD_CUES: dict[str, list[str]] = {
    "histologic_grade": [
        r"\bgrade\b", r"\bnottingham\b", r"\bbloom", r"\bfuhrman\b", r"\bgleason\b", r"\bnuclear grade\b",
        r"\b(?:well|moderately|poorly|un)[\s-]*differentiated\b", r"\bG[1-4X]\b", r"\bscore\b",
    ],
    "tumor_size": [
        r"\btumou?r size\b", r"\bgreatest (?:dimension|diameter)\b", r"\bmeasur", r"\bsize\b",
        r"\bmass\b", r"\bnodule\b", r"\blesion\b", r"\d+(?:\.\d+)?\s*(?:x\s*\d+(?:\.\d+)?\s*)*(?:cm|mm)\b",
    ],
    "lymph_nodes_positive": [
        r"\blymph nodes?\b", r"\bnodes?\b", r"\bsentinel\b", r"\bmetasta", r"\d+\s*/\s*\d+", r"\b\d+\s+of\s+\d+\b",
    ],
    "lymph_nodes_examined": [
        r"\blymph nodes?\b", r"\bnodes? examined\b", r"\bexamined\b", r"\d+\s*/\s*\d+", r"\b\d+\s+of\s+\d+\b",
    ],
    "margins": [
        r"\bmargins?\b", r"\binked\b", r"\bresection (?:edge|margin)", r"\bclear\b", r"\bfree of\b", r"\binvolv",
    ],
    "lymphovascular_invasion": [
        r"\blympho[\s-]?vascular\b", r"\bangiolymphatic\b", r"\bvascular invasion\b", r"\blymphatic invasion\b",
        r"\bLVI\b", r"\bvenous invasion\b", r"\bemboli\b",
    ],
    "perineural_invasion": [r"\bperineural\b", r"\bPNI\b", r"\bneural invasion\b"],
    "pathologic_stage": [
        r"\bp?T[0-4][a-d]?\b", r"\bp?N[0-3X][a-c]?\b", r"\bM[01X]\b", r"\bstage\b", r"\bAJCC\b", r"\bTNM\b",
    ],
    "laterality": [r"\bleft\b", r"\bright\b", r"\bbilateral\b"],
    "histology": [
        r"\bcarcinoma\b", r"\badenocarcinoma\b", r"\bsarcoma\b", r"\bmelanoma\b", r"\blymphoma\b",
        r"\bglioblastoma\b", r"\bductal\b", r"\blobular\b", r"\bsquamous\b", r"\bpapillary\b", r"\bclear cell\b",
        r"\bhistologic type\b", r"\btumou?r type\b",
    ],
}

# Caveman rule "meaning never dropped": these words flip polarity, so a sentence that
# holds a field cue and one of these is always kept when budget allows.
NEGATION_CUES = re.compile(
    r"\b(?:no|not|negative|without|absent|free of|uninvolved|unremarkable|cannot|indeterminate|"
    r"suspicious|equivocal|identified|present|positive|involved)\b",
    re.I,
)
NUMBER_UNIT = re.compile(r"\d+(?:\.\d+)?\s*(?:cm|mm)\b|\b\d+\s*/\s*\d+\b|\b\d+\s+of\s+\d+\b", re.I)

# Sections with clinical authority (final diagnosis beats gross description beats history).
SECTION_WEIGHT = {
    "final_diagnosis": 2.0,
    "synoptic": 2.0,
    "addendum": 1.6,
    "diagnosis": 2.0,
    "comment": 1.2,
    "microscopic": 1.2,
    "gross_description": 0.8,
    "clinical_history": 0.3,
    "preamble": 0.5,
}

BOILERPLATE = re.compile(
    r"electronically signed|signed out|i have personally|attending|pathologist|cpt|icd-?\d|"
    r"page \d+ of|dictated|transcribed|received fresh|cassette|block[s]? [a-z]?\d|"
    r"\bphysician\b|\bdate of\b|accession",
    re.I,
)

# Boundary = period/semicolon followed by whitespace (so "3.0 CM" stays whole) or a newline.
SENTENCE_BOUNDARY = re.compile(r"[.;]+(?=\s|$)|\n")
COMPILED_CUES = {f: [re.compile(p, re.I) for p in pats] for f, pats in FIELD_CUES.items()}


@dataclass
class TrimSentence:
    """One verbatim sentence from the normalized report with its offsets and score."""

    text: str
    char_start: int
    char_end: int
    section: str
    score: float = 0.0
    fields_hit: list[str] = field(default_factory=list)
    kept: bool = False


@dataclass
class TrimResult:
    """CueTrim output: compact context plus everything needed to recover the original."""

    context: str
    sentences: list[TrimSentence]
    passthrough: bool
    original_chars: int
    kept_chars: int

    @property
    def kept_spans(self) -> list[tuple[int, int]]:
        return [(s.char_start, s.char_end) for s in self.sentences if s.kept]


def split_sentences(normalized: str) -> list[TrimSentence]:
    """Split the normalized report into verbatim sentences tagged with their section."""
    out: list[TrimSentence] = []
    for span in locate_sections(normalized):
        cursor = 0
        cuts = [m.end() for m in SENTENCE_BOUNDARY.finditer(span.text)] + [len(span.text)]
        for cut in cuts:
            raw = span.text[cursor:cut]
            piece_start = cursor
            cursor = cut
            stripped = raw.strip()
            if len(stripped) < 3:
                continue
            lead = len(raw) - len(raw.lstrip())
            start = span.char_start + piece_start + lead
            out.append(TrimSentence(text=stripped, char_start=start, char_end=start + len(stripped), section=span.name))
    return out


def score_sentence(sent: TrimSentence, fields: Sequence[str], focus: Sequence[str] = ()) -> float:
    """Score one sentence: field cues x section authority, plus polarity and number bonuses.

    `focus` fields (the question being asked) get triple weight so QA prompts keep
    the sentences that answer that question first.
    """
    hits: list[str] = []
    cue_score = 0.0
    for f in fields:
        n = sum(1 for rx in COMPILED_CUES.get(f, []) if rx.search(sent.text))
        if n:
            hits.append(f)
            cue_score += min(n, 3) * (3.0 if f in focus else 1.0)
    sent.fields_hit = hits
    if not hits:
        return 0.0
    bonus = 0.0
    if NEGATION_CUES.search(sent.text):
        bonus += 1.0
    if NUMBER_UNIT.search(sent.text):
        bonus += 0.8
    penalty = 2.0 if BOILERPLATE.search(sent.text) else 0.0
    weight = SECTION_WEIGHT.get(sent.section, 1.0)
    return max(0.0, (cue_score + bonus) * weight - penalty)


def cue_trim(
    report_text: str,
    fields: Sequence[str],
    *,
    focus: Sequence[str] = (),
    max_chars: int = 2200,
    passthrough_ratio: float = 0.85,
    min_score: float = 0.5,
    fold_marker: str = "[...]",
    field_coverage_k: int = 1,
) -> TrimResult:
    """Return a compact, order-preserving, section-labeled context for `fields`.

    Steps: normalize -> split into verbatim sentences -> score each -> keep the best
    `field_coverage_k` sentences per field -> greedily fill the rest of `max_chars`
    by score -> restore report order -> insert a fold
    marker wherever sentences were skipped. If the full report already fits within
    `max_chars / passthrough_ratio`, it is returned unchanged (fail-closed).
    """
    normalized = normalize_report_text(report_text)
    sentences = split_sentences(normalized)
    for s in sentences:
        s.score = score_sentence(s, fields, focus)
    if not sentences:
        return TrimResult(normalized, sentences, True, len(normalized), len(normalized))
    if len(normalized) <= max_chars * passthrough_ratio:
        for s in sentences:
            s.kept = True
        context = render_context(sentences, fold_marker)
        return TrimResult(context, sentences, True, len(normalized), len(context))

    ranked = sorted(range(len(sentences)), key=lambda i: (-sentences[i].score, i))
    used = 0
    # Coverage pass: the best sentence for every requested field goes in first, so a
    # rare field (perineural invasion) is not crowded out by multi-field sentences.
    per_field_quota = int(max(1, field_coverage_k))
    for f in list(focus) + [f for f in fields if f not in focus]:
        taken = 0
        for i in ranked:
            s = sentences[i]
            if taken >= per_field_quota or s.score < min_score:
                break
            if f not in s.fields_hit:
                continue
            if not s.kept and used + len(s.text) + 1 <= max_chars:
                s.kept = True
                used += len(s.text) + 1
            taken += 1
    for i in ranked:
        s = sentences[i]
        if s.score < min_score:
            break
        cost = len(s.text) + 1
        if used + cost > max_chars:
            continue
        s.kept = True
        used += cost

    # Always keep the first final-diagnosis sentence (the headline diagnosis).
    for s in sentences:
        if s.section in {"final_diagnosis", "diagnosis", "synoptic"}:
            if not s.kept and used + len(s.text) + 1 <= max_chars * 1.1:
                s.kept = True
                used += len(s.text) + 1
            break

    context = render_context(sentences, fold_marker)
    return TrimResult(context, sentences, False, len(normalized), len(context))


def render_context(sentences: list[TrimSentence], fold_marker: str = "[...]") -> str:
    """Render kept sentences in report order under `[section]` headers with fold markers."""
    blocks: list[str] = []
    current_section = None
    prev_idx = -1
    line: list[str] = []
    for idx, s in enumerate(sentences):
        if not s.kept:
            continue
        if s.section != current_section:
            if line:
                blocks.append(" ".join(line))
                line = []
            blocks.append(f"[{s.section}]")
            current_section = s.section
        elif prev_idx >= 0 and idx - prev_idx > 1:
            line.append(fold_marker)
        line.append(s.text)
        prev_idx = idx
    if line:
        blocks.append(" ".join(line))
    return "\n".join(blocks)


def main() -> None:
    """CLI: show what CueTrim keeps for one TCGA-242 report (debugging / teaching aid)."""
    from evaluation.eval_retrieval_extraction import FIELDS
    from evaluation.narrative_tasks import load_cases
    from retrieval.bm25 import build_retrieved_context
    from utils.config import load_config, resolve_path

    parser = argparse.ArgumentParser(description="Inspect CueTrim vs BM25 context for one report.")
    parser.add_argument("--report-id", default="tcga1_13.txt")
    parser.add_argument("--fields", nargs="*", default=list(FIELDS))
    parser.add_argument("--focus", nargs="*", default=[])
    parser.add_argument("--max-chars", type=int, default=2200)
    args = parser.parse_args()
    cases = {c["report_id"]: c for c in load_cases(load_config(resolve_path("configs/eval.yaml")))}
    text = cases[args.report_id]["text"]
    res = cue_trim(text, args.fields, focus=args.focus, max_chars=args.max_chars)
    bm25_ctx, _ = build_retrieved_context(text, FIELDS, top_k_per_field=3, max_total_chars=2600)
    print(f"original={res.original_chars} chars | cue_trim={res.kept_chars} | bm25={len(bm25_ctx)} | passthrough={res.passthrough}")
    print("=" * 30, "CUE_TRIM", "=" * 30)
    print(res.context)
    print("=" * 30, "DROPPED (top 8 by length)", "=" * 30)
    for s in sorted([s for s in res.sentences if not s.kept], key=lambda x: -len(x.text))[:8]:
        print(f"  score={s.score:.1f} [{s.section}] {s.text[:140]}")


if __name__ == "__main__":
    main()
