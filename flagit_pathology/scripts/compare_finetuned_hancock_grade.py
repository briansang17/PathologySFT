"""Head-to-head comparison on HANCOCK grade-cue notes:
1. RegexExtractor alone
2. pick_first_candidate ablation (Regex + always pick [A] + Verifier)
3. Zero-shot Qwen2.5-1.5B-Instruct-4bit (pure grade, no regex)
4. Fine-tuned Qwen2.5-1.5B + adapters/e1_multitask (TCGA-trained, pure grade)
5. Fine-tuned Gemma-3-1B + adapters/v3/multitask_seed42 (TCGA v3-trained, pure grade)
6. Fine-tuned Gemma-3-1B + adapters/e1_gemma3_choice_curated (TCGA choice-trained, pure grade)
7. Approach #2 (Regex + Narrow Choice + Verifier) with Zero-shot Qwen2.5-1.5B
8. Approach #2 (Regex + Narrow Choice + Verifier) with Fine-tuned Qwen2.5-1.5B (adapters/e1_multitask)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "flagit_pathology" / "src"))
sys.path.insert(0, str(REPO_ROOT / "flagit_pathology" / "scripts"))

from eval_hancock import load_hancock  # noqa: E402
from flagit_pathology.categorization.normalization import normalize_grade  # noqa: E402
from flagit_pathology.categorization.ontology import load_ontology  # noqa: E402
from flagit_pathology.extraction.regex_extractor import RegexExtractor  # noqa: E402

GRADE_CUE_RE = re.compile(
    r"(?:(?<![A-Za-z])G\s*[1-4](?![0-9])|\bgrade\s*(?:IV|III|II|I|[1-4])\b|\bgrading\b|\b(?:well|moderately|poorly|un)differentiated\b)",
    re.I,
)
CAND_RE = re.compile(
    r"(?:(?<![A-Za-z])(G\s*[1-4])(?![0-9])|\bgrade\s*(IV|III|II|I|[1-4])\b|\b(well|moderately|poorly|un)\s*differentiated\b)",
    re.I,
)
LETTER_RE = re.compile(r"\b([A-E])\b")
LABEL_RE = re.compile(r"\b(G[1-4]|NOT_REPORTED)\b", re.I)


def extract_grade_candidates(text: str) -> list[tuple[str, str]]:
    """Return unique (normalized_grade, verbatim_snippet) candidates."""
    seen: set[str] = set()
    cands: list[tuple[str, str]] = []
    for m in CAND_RE.finditer(text):
        raw = m.group(0)
        norm = normalize_grade(raw)
        if not norm or norm in seen:
            continue
        start = max(0, m.start() - 40)
        end = min(len(text), m.end() + 40)
        snippet = text[start:end].replace("\n", " ").strip()
        seen.add(norm)
        cands.append((norm, snippet))
    return cands[:4]


def _run_mlx_single(
    model_name: str,
    adapter_path: Optional[str],
    prompts: list[str],
    max_tokens: int = 8,
) -> tuple[list[str], float]:
    from mlx_lm import generate, load

    kwargs: dict[str, Any] = {}
    if adapter_path:
        kwargs["adapter_path"] = adapter_path
    t0 = time.perf_counter()
    model, tok = load(model_name, **kwargs)
    outputs: list[str] = []
    for p in prompts:
        fp = p
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                fp = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            except Exception:
                fp = p
        out = generate(model, tok, prompt=fp, max_tokens=max_tokens, verbose=False)
        outputs.append(out.strip())
    dt = time.perf_counter() - t0
    del model, tok
    return outputs, dt


def _score(preds: list[Optional[str]], gold_vals: list[Optional[str]]) -> dict[str, Any]:
    answered = sum(1 for p in preds if p is not None)
    correct = sum(1 for p, g in zip(preds, gold_vals) if p == g)
    prec_num = sum(1 for p, g in zip(preds, gold_vals) if p is not None and p == g)
    n = len(gold_vals)
    return {
        "n": n,
        "answered": answered,
        "correct": correct,
        "exact_match": round(correct / max(n, 1), 4),
        "precision_when_answered": round(prec_num / max(answered, 1), 4) if answered else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-notes", type=int, default=106, help="Max HANCOCK grade-cue notes.")
    args = parser.parse_args()

    reports, golds, _ = load_hancock(REPO_ROOT)
    pairs = [(r, g) for r, g in zip(reports, golds) if GRADE_CUE_RE.search(r.original_text)]
    if args.max_notes > 0:
        pairs = pairs[: args.max_notes]
    reports = [p[0] for p in pairs]
    golds = [p[1] for p in pairs]
    gold_vals = [g["tumor_grade"]["value"] for g in golds]
    n_cands_ge2 = sum(1 for r in reports if len(extract_grade_candidates(r.original_text)) >= 2)
    print(f"HANCOCK grade-cue slice: n={len(reports)} (n_cands>=2: {n_cands_ge2})", flush=True)

    schema = load_ontology("common")
    rx = RegexExtractor()
    rx_preds: list[Optional[str]] = []
    for r in reports:
        p = rx.extract(r, schema)["tumor_grade"].value
        rx_preds.append(normalize_grade(p) if p is not None else None)

    summary: dict[str, Any] = {
        "slice_n": len(reports),
        "n_cands_ge2": n_cands_ge2,
        "results": {
            "E0_regex_alone": {**_score(rx_preds, gold_vals), "runtime_sec": 0.0},
        },
    }

    # Ablation: Regex + always pick [A] (first candidate) + Verifier
    cands_list = [extract_grade_candidates(r.original_text) for r in reports]
    pick_first_preds = [
        rx_p if rx_p is not None else (cands[0][0] if cands else None)
        for rx_p, cands in zip(rx_preds, cands_list)
    ]
    summary["results"]["ablation_regex_plus_pick_first_cand"] = {
        **_score(pick_first_preds, gold_vals),
        "runtime_sec": 0.0,
    }
    print("Regex alone:", summary["results"]["E0_regex_alone"], flush=True)
    print("Regex + pick_first_cand:", summary["results"]["ablation_regex_plus_pick_first_cand"], flush=True)

    # Pure grade prompt (no regex)
    pure_prompts = [
        "Read the surgical/pathology report and extract primary tumor histologic grade.\n"
        "Respond with ONLY one label: G1, G2, G3, G4, or NOT_REPORTED.\n\n"
        f"REPORT:\n{r.original_text[:3000]}\n\nLABEL:"
        for r in reports
    ]

    # Approach #2 fallback prompts (only for notes regex missed with >=1 candidate)
    fb_indices = [i for i, (rx_p, cands) in enumerate(zip(rx_preds, cands_list)) if rx_p is None and cands]
    fb_prompts: list[str] = []
    fb_letters: list[list[Optional[str]]] = []
    for i in fb_indices:
        cands = cands_list[i]
        lines = []
        mapping: list[Optional[str]] = []
        for idx_c, (norm_g, snip) in enumerate(cands):
            ltr = chr(ord("A") + idx_c)
            lines.append(f'[{ltr}] grade={norm_g} | "{snip}"')
            mapping.append(norm_g)
        ltr_nr = chr(ord("A") + len(cands))
        lines.append(f"[{ltr_nr}] NOT_REPORTED")
        mapping.append(None)
        letters_str = ", ".join(chr(ord("A") + j) for j in range(len(mapping)))
        fb_prompts.append(
            "Candidates (verbatim snippets from an external surgery note):\n"
            + "\n".join(lines)
            + f"\nAnswer with ONE letter ({letters_str}):"
        )
        fb_letters.append(mapping)

    runs = [
        ("pure_qwen25_15b_zeroshot", "mlx-community/Qwen2.5-1.5B-Instruct-4bit", None, "pure"),
        ("pure_qwen25_15b_ft_e1_multitask", "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "adapters/e1_multitask", "pure"),
        ("pure_gemma3_1b_ft_v3_seed42", "mlx-community/gemma-3-1b-it-qat-4bit", "adapters/v3/multitask_seed42", "pure"),
        ("pure_gemma3_1b_ft_choice_curated", "mlx-community/gemma-3-1b-it-qat-4bit", "adapters/e1_gemma3_choice_curated", "pure"),
        ("approach2_qwen25_15b_zeroshot", "mlx-community/Qwen2.5-1.5B-Instruct-4bit", None, "narrow"),
        ("approach2_qwen25_15b_ft_e1_multitask", "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "adapters/e1_multitask", "narrow"),
    ]

    for name, model_name, adapter, mode in runs:
        print(f"\n=== Running {name} (adapter={adapter}, mode={mode}) ===", flush=True)
        try:
            if mode == "pure":
                raws, dt = _run_mlx_single(model_name, adapter, pure_prompts, max_tokens=8)
                preds: list[Optional[str]] = []
                for out in raws:
                    m = LABEL_RE.search(out)
                    if not m:
                        preds.append(None)
                    else:
                        tok = m.group(1).upper()
                        preds.append(None if tok == "NOT_REPORTED" else tok)
                rec = {**_score(preds, gold_vals), "runtime_sec": round(dt, 2)}
            else:
                raws, dt = _run_mlx_single(model_name, adapter, fb_prompts, max_tokens=4)
                preds = list(rx_preds)
                picked_a = 0
                for idx_fb, (orig_i, out, mapping) in enumerate(zip(fb_indices, raws, fb_letters)):
                    m = LETTER_RE.search(out.upper())
                    if m:
                        choice_idx = ord(m.group(1)) - ord("A")
                        if 0 <= choice_idx < len(mapping):
                            if choice_idx == 0:
                                picked_a += 1
                            preds[orig_i] = mapping[choice_idx]
                rec = {
                    **_score(preds, gold_vals),
                    "runtime_sec": round(dt, 2),
                    "fallback_calls": len(fb_indices),
                    "picked_first_option_A": picked_a,
                }
            summary["results"][name] = rec
            print(f"  -> {rec}", flush=True)
        except Exception as exc:
            summary["results"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  ERROR: {type(exc).__name__}: {exc}", flush=True)

        out_path = REPO_ROOT / "flagit_pathology" / "experiments" / "text_to_structured" / "results" / "hancock_finetuned_vs_zeroshot_grade.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
