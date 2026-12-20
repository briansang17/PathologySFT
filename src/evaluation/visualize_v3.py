"""v3 figures: scorecard, per-field heatmap, confusion matrices, embedding maps, token budgets.

All CPU (TF-IDF + truncated SVD + t-SNE; no GPU). Figures go to results/v3/figures/.

  1. scorecard_bars.png        headline metric per task x system (with 95% CI when available)
  2. per_field_heatmap.png     extraction verified recall per field x system (+ rules tool row)
  3. uncertainty_confusion.png row-normalized confusion matrices (explicit/absent/not_mentioned)
  4. embedding_reports.png     report space (t-SNE) colored by cancer type and by per-report recall
  5. embedding_summaries.png   generated summaries of every system + rule reference in one space
  6. cuetrim_sentences.png     sentence space: kept vs dropped by CueTrim, evidence sentences starred,
                               plus the words that most separate kept from dropped sentences
  7. token_budget.png          context chars (BM25 vs CueTrim) and target tokens (JSON vs compact)
  8. seed_variance.png         headline metrics per seed (v2 vs v3) to show run-to-run spread
  9. risk_coverage.png         accuracy vs coverage for majority-vote agreement (if vote runs exist)

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.visualize_v3 --scorecard results/v3/eval/v2_final_final/scorecard.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from data.extract import normalize_report_text
from evaluation.eval_retrieval_extraction import FIELDS as EXT_FIELDS
from evaluation.eval_v3 import HEADLINES, load_split_cases, parse_extraction_any
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_scorecard(card: dict, out: Path) -> Path:
    """Grouped bars: one panel per headline metric, one bar per system."""
    systems = list(card)
    cols = HEADLINES
    n = len(cols)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, (label, task, _desc, getter) in zip(axes, cols):
        vals = []
        for s in systems:
            try:
                v = getter(card[s][task])
            except (KeyError, TypeError):
                v = None
            vals.append(np.nan if v is None else float(v))
        ax.bar(range(len(systems)), vals, color=[PALETTE[i % len(PALETTE)] for i in range(len(systems))])
        ax.set_title(label, fontsize=9)
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(systems, rotation=60, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        for i, v in enumerate(vals):
            if not np.isnan(v):
                ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6)
        lower_better = any(w in label.lower() for w in ("hallucination", "abstain", "not documented", "unsupported"))
        ax.set_facecolor("#fff5f5" if lower_better else "#f5fff5")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("v3 scorecard (green panel = higher is better, red panel = lower is better)", fontsize=11)
    return _save(fig, out, "scorecard_bars.png")


def plot_field_heatmap(card: dict, out: Path) -> Path:
    """Systems x fields heatmap of verified extraction recall when the expert says the field is known."""
    systems = [s for s in card if "extraction" in card[s]]
    mat = np.array([[card[s]["extraction"]["per_field_verified_recall"].get(f) or 0.0 for f in EXT_FIELDS] for s in systems])
    fig, ax = plt.subplots(figsize=(1.0 * len(EXT_FIELDS) + 3, 0.5 * len(systems) + 2))
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(EXT_FIELDS)))
    ax.set_xticklabels(EXT_FIELDS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels(systems, fontsize=8)
    for i in range(len(systems)):
        for j in range(len(EXT_FIELDS)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] < 0.5 else "black", fontsize=7)
    n_known = next(iter(card.values()))["extraction"]["per_field_known_n"] if systems else {}
    ax.set_title("Extraction recall per field (verified quote + correct value); n_known: " + ", ".join(f"{k[:6]}={v}" for k, v in n_known.items()), fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03)
    return _save(fig, out, "per_field_heatmap.png")


def plot_confusions(card: dict, out: Path) -> Path:
    """Row-normalized uncertainty confusion matrices (rows = gold, cols = predicted)."""
    systems = [s for s in card if "uncertainty" in card[s]]
    classes = ["explicit", "absent", "not_mentioned"]
    pred_cols = classes + ["other/parse"]
    fig, axes = plt.subplots(1, len(systems), figsize=(3.3 * len(systems), 3.3))
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, systems):
        conf = card[s]["uncertainty"]["confusion"]
        mat = []
        for g in classes:
            row = conf.get(g, {})
            tot = max(1, sum(row.values()))
            mat.append([row.get(c, 0) / tot for c in classes] + [(row.get("other", 0) + row.get("parse_fail", 0)) / tot])
        mat = np.array(mat)
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(4):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if mat[i, j] > 0.6 else "black")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["expl", "abs", "not_m", "other"], fontsize=7)
        ax.set_yticks(range(3))
        ax.set_yticklabels(["gold expl", "gold abs", "gold not_m"], fontsize=7)
        ax.set_title(f"{s}\nmacroF1={card[s]['uncertainty']['macro_f1']}", fontsize=8)
    fig.suptitle("Uncertainty: a model that always says not_mentioned has a dark right-middle column", fontsize=9)
    return _save(fig, out, "uncertainty_confusion.png")


def _embed(texts: list[str], seed: int = 42, perplexity: float = 25.0):
    """TF-IDF (word 1-2 grams) -> SVD(50) -> t-SNE(2). Returns 2D coords and the SVD vectors."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.manifold import TSNE

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    X = vec.fit_transform(texts)
    k = max(2, min(50, X.shape[1] - 1, X.shape[0] - 1))
    Z = TruncatedSVD(n_components=k, random_state=seed).fit_transform(X)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    perp = min(perplexity, max(5.0, (len(texts) - 1) / 3))
    Y = TSNE(n_components=2, perplexity=perp, random_state=seed, init="pca", metric="cosine").fit_transform(Z)
    return Y, Z, vec


def _cancer_types() -> dict[str, str]:
    path = resolve_path("data/raw/tcga_patient_to_cancer_type.csv")
    if not path.exists():
        return {}
    with path.open() as fh:
        return {r["patient_id"].upper(): r["cancer_type"] for r in csv.DictReader(fh)}


def per_report_recall(cases: list[dict], preds_path: Path, tol: float = 0.15) -> dict[str, float]:
    """Raw extraction recall per report (correct known fields / known fields)."""
    from evaluation.eval_v3 import value_match_v3

    if not preds_path.exists():
        return {}
    by_id = {str(r["report_id"]): r for r in iter_jsonl(preds_path)}
    out = {}
    for c in cases:
        cands, _ = parse_extraction_any((by_id.get(str(c["report_id"])) or {}).get("output") or "")
        known = ok = 0
        for f in EXT_FIELDS:
            g = c["gold"][f]
            if g.get("status") not in {"present", "absent"}:
                continue
            known += 1
            if cands:
                ok += int(value_match_v3(f, g, {"status": cands[f]["status"], "value": cands[f]["value"]}, tol))
        out[str(c["report_id"])] = ok / known if known else np.nan
    return out


def plot_report_embedding(cases: list[dict], recall_sources: dict[str, Path], out: Path) -> Path:
    """t-SNE of report texts; color by cancer type, then by per-report recall for each system."""
    texts = [normalize_report_text(c["text"]) for c in cases]
    Y, _, _ = _embed(texts)
    ctype = _cancer_types()
    labels = [ctype.get(str(c.get("patient_id") or "").upper(), "other") for c in cases]
    top = [t for t, _ in Counter(labels).most_common(9)]
    labels = [l if l in top else "other" for l in labels]
    panels = 1 + len(recall_sources)
    fig, axes = plt.subplots(1, panels, figsize=(4.6 * panels, 4.4))
    axes = np.atleast_1d(axes)
    for i, t in enumerate(sorted(set(labels))):
        m = np.array([l == t for l in labels])
        axes[0].scatter(Y[m, 0], Y[m, 1], s=14, label=t, color=PALETTE[i % len(PALETTE)])
    axes[0].legend(fontsize=6, markerscale=0.8, loc="best")
    axes[0].set_title("TCGA-242 final reports (TF-IDF->SVD->t-SNE)\ncolored by cancer type", fontsize=8)
    for ax, (name, path) in zip(axes[1:], recall_sources.items()):
        rec = per_report_recall(cases, path)
        vals = np.array([rec.get(str(c["report_id"]), np.nan) for c in cases])
        sc = ax.scatter(Y[:, 0], Y[:, 1], c=np.nan_to_num(vals, nan=0.0), cmap="RdYlGn", vmin=0, vmax=1, s=14)
        ax.set_title(f"{name}: per-report raw recall\nmean={np.nanmean(vals):.2f}", fontsize=8)
        fig.colorbar(sc, ax=ax, fraction=0.04)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    return _save(fig, out, "embedding_reports.png")


def plot_summary_embedding(cases: list[dict], sum_sources: dict[str, Path], out: Path) -> Path:
    """Embed every system's summaries + rule reference summaries in one space."""
    from data.build_dataset_v2 import render_summary_v2
    from data.extract_v2 import extract_report_v2

    texts, owners, rids = [], [], []
    for c in cases:
        texts.append(render_summary_v2(extract_report_v2(normalize_report_text(c["text"]))))
        owners.append("rules_reference")
        rids.append(str(c["report_id"]))
    for name, path in sum_sources.items():
        if not path.exists():
            continue
        for r in iter_jsonl(path):
            if (r.get("output") or "").strip():
                texts.append(r["output"])
                owners.append(name)
                rids.append(str(r["report_id"]))
    Y, Z, _ = _embed(texts, perplexity=30)
    ref = {rid: Z[i] for i, (o, rid) in enumerate(zip(owners, rids)) if o == "rules_reference"}
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, name in enumerate(dict.fromkeys(owners)):
        m = np.array([o == name for o in owners])
        sims = [float(Z[j] @ ref[rids[j]]) for j in np.where(m)[0] if rids[j] in ref] if name != "rules_reference" else [1.0]
        ax.scatter(Y[m, 0], Y[m, 1], s=10 if name != "rules_reference" else 22, alpha=0.75,
                   marker="x" if name == "rules_reference" else "o", color=PALETTE[i % len(PALETTE)],
                   label=f"{name} (cos to ref={np.mean(sims):.2f})")
    ax.legend(fontsize=7)
    ax.set_title("Summary embedding space: tight clusters = templated outputs; distance to x = drift from rule reference", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return _save(fig, out, "embedding_summaries.png")


def plot_cuetrim_sentences(cases: list[dict], out: Path, max_reports: int = 60) -> Path:
    """Sentence-level view of CueTrim: what it keeps, whether evidence survives, and which words matter."""
    from data.extract_v2 import extract_report_v2
    from retrieval.cue_trim import cue_trim

    sents, kept, is_ev = [], [], []
    for c in tqdm(cases[:max_reports], desc="CueTrim sentences", unit="report"):
        norm = normalize_report_text(c["text"])
        res = cue_trim(norm, EXT_FIELDS, max_chars=2200)
        v2 = extract_report_v2(norm)
        spans = [(e.char_start, e.char_end) for f in v2.fields.values() for e in f.evidence]
        for s in res.sentences:
            sents.append(s.text)
            kept.append(s.kept)
            is_ev.append(any(a < s.char_end and b > s.char_start for a, b in spans))
    kept, is_ev = np.array(kept), np.array(is_ev)
    Y, _, vec = _embed(sents, perplexity=40)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax.scatter(Y[~kept, 0], Y[~kept, 1], s=5, color="#c8c8c8", label=f"dropped ({(~kept).sum()})")
    ax.scatter(Y[kept, 0], Y[kept, 1], s=6, color="#4C72B0", label=f"kept ({kept.sum()})")
    ax.scatter(Y[is_ev, 0], Y[is_ev, 1], s=26, marker="*", facecolor="none", edgecolor="#C44E52", linewidth=0.7,
               label=f"rule-evidence sentence (kept {kept[is_ev].mean():.0%})")
    ax.legend(fontsize=7, markerscale=1.5)
    ax.set_title(f"Sentence space of {min(max_reports, len(cases))} reports: CueTrim keeps the evidence clusters", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b", lowercase=True)
    X = cv.fit_transform(sents)
    vocab = np.array(cv.get_feature_names_out())
    k_freq = np.asarray(X[kept].sum(0)).ravel() + 1
    d_freq = np.asarray(X[~kept].sum(0)).ravel() + 1
    lr = np.log((k_freq / k_freq.sum()) / (d_freq / d_freq.sum()))
    order = np.argsort(lr)
    idx = np.concatenate([order[:10], order[-15:]])
    ax2.barh(range(len(idx)), lr[idx], color=["#c8c8c8"] * 10 + ["#4C72B0"] * 15)
    ax2.set_yticks(range(len(idx)))
    ax2.set_yticklabels(vocab[idx], fontsize=7)
    ax2.axvline(0, color="black", linewidth=0.6)
    ax2.set_title("'Important words': log-odds kept vs dropped\n(blue = what the model now reads, grey = folded away)", fontsize=9)
    return _save(fig, out, "cuetrim_sentences.png")


def plot_token_budget(cases: list[dict], out: Path) -> Path:
    """Context length (BM25 vs CueTrim) and extraction target length (v2 JSON vs v3 compact)."""
    from retrieval.bm25 import build_retrieved_context
    from retrieval.cue_trim import cue_trim

    bm, ct, full = [], [], []
    for c in cases:
        full.append(len(normalize_report_text(c["text"])))
        bm.append(len(build_retrieved_context(c["text"], EXT_FIELDS, top_k_per_field=3, max_total_chars=2600)[0]))
        ct.append(len(cue_trim(c["text"], EXT_FIELDS, max_chars=2200).context))
    js, cp = [], []
    v3 = resolve_path("data/processed/v3/cuetrim_compact/train.jsonl")
    v2 = resolve_path("data/processed/v2/stage3_filter_weighted/train.jsonl")
    if v2.exists():
        js = [len(r["completion"]) / 4 for r in iter_jsonl(v2) if r.get("task") == "extraction"]
    if v3.exists():
        cp = [(r.get("n_tokens") or {}).get("completion", len(r["completion"]) / 4) for r in iter_jsonl(v3) if r.get("task") == "extraction"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.linspace(0, max(full + [3000]), 40)
    a.hist(full, bins=bins, alpha=0.4, label=f"full report (mean {np.mean(full):.0f})", color="#8C8C8C")
    a.hist(bm, bins=bins, alpha=0.6, label=f"BM25 v2 (mean {np.mean(bm):.0f})", color="#DD8452")
    a.hist(ct, bins=bins, alpha=0.6, label=f"CueTrim v3 (mean {np.mean(ct):.0f})", color="#4C72B0")
    a.set_xlabel("context characters")
    a.legend(fontsize=7)
    a.set_title("What the model reads", fontsize=9)
    if js or cp:
        b.hist(js, bins=40, alpha=0.6, label=f"v2 JSON target (median {np.median(js):.0f} tok)" if js else "v2 JSON", color="#DD8452")
        b.hist(cp, bins=40, alpha=0.6, label=f"v3 compact target (median {np.median(cp):.0f} tok)" if cp else "v3 compact", color="#4C72B0")
        b.axvline(680, color="red", linestyle="--", linewidth=0.8, label="v2 max_tokens=680")
        b.legend(fontsize=7)
    b.set_xlabel("extraction target tokens (v2: chars/4 estimate)")
    b.set_title("What the model writes", fontsize=9)
    return _save(fig, out, "token_budget.png")


def plot_seed_variance(card: dict, out: Path) -> Path:
    """Dot plot of headline metrics per seed for each model family (v2 multitask vs v3)."""
    families = {"v2_multitask": [s for s in card if s.startswith("v2_multitask_seed")],
                "v3_greedy": [s for s in card if s.startswith("v3_seed") and s.endswith("_greedy")]}
    metrics = [h for h in HEADLINES if h[0] in {"Extraction recall (verified)", "QA balanced acc", "Summary fact F1", "Uncertainty macro-F1"}]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.2))
    for ax, (label, task, _d, getter) in zip(axes, metrics):
        for i, (fam, names) in enumerate(families.items()):
            vals = []
            for n in names:
                try:
                    vals.append(float(getter(card[n][task])))
                except (KeyError, TypeError, ValueError):
                    pass
            if vals:
                ax.scatter([i] * len(vals), vals, color=PALETTE[i], s=30)
                ax.errorbar([i + 0.15], [np.mean(vals)], yerr=[np.std(vals)], fmt="D", color="black", capsize=3, markersize=4)
        ax.set_xticks(range(len(families)))
        ax.set_xticklabels(list(families), fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(label, fontsize=8)
    fig.suptitle("Run-to-run variance across seeds (dots = seeds, diamond = mean +/- SD)", fontsize=9)
    return _save(fig, out, "seed_variance.png")


def plot_risk_coverage(card: dict, out: Path) -> Path | None:
    """Accuracy at each coverage level when only high-agreement answers are kept."""
    curves = {s: v["extraction"]["risk_coverage_claims"] for s, v in card.items() if "extraction" in v and v["extraction"].get("risk_coverage_claims")}
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for i, (s, pts) in enumerate(curves.items()):
        ax.plot([p["coverage"] for p in pts], [p["accuracy"] for p in pts], marker="o", label=s, color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel("coverage (fraction of claims kept, most-agreed first)")
    ax.set_ylabel("claim accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.set_title("Majority-vote agreement as confidence", fontsize=9)
    return _save(fig, out, "risk_coverage.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="v3 figures.")
    parser.add_argument("--config", default="configs/v3/eval_v3.yaml")
    parser.add_argument("--scorecard", default="results/v3/eval/all_final/scorecard.json")
    parser.add_argument("--split", default="final")
    parser.add_argument("--out-dir", default="results/v3/figures")
    parser.add_argument("--skip", nargs="*", default=[], help="Names to skip, e.g. cuetrim summaries")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = resolve_path(args.out_dir)
    card = json.loads(resolve_path(args.scorecard).read_text())["systems"]
    cases = load_split_cases(cfg, args.split)
    root = resolve_path("results/v2/final_eval")
    v3 = resolve_path(cfg.get("preds_dir", "results/v3/preds"))
    rec_src = {"e1_gemma3_ceoa": root / "final_ext_e1_gemma3_ceoa.jsonl", "rules_v2_tool": v3 / f"{args.split}_ext_rules_v2.jsonl",
               "v3_seed42_greedy": v3 / f"{args.split}_ext_v3_seed42_greedy.jsonl"}
    rec_src = {k: v for k, v in rec_src.items() if v.exists()}
    sum_src = {"gemma_base": root / "final_sum_gemma_base.jsonl", "e1_gemma3_ceoa": root / "final_sum_e1_gemma3_ceoa.jsonl",
               "v2_multitask_seed42": root / "final_sum_v2_multitask_seed42.jsonl", "v3_seed42_greedy": v3 / f"{args.split}_sum_v3_seed42_greedy.jsonl"}

    jobs = [
        ("scorecard", lambda: plot_scorecard(card, out)),
        ("heatmap", lambda: plot_field_heatmap(card, out)),
        ("confusion", lambda: plot_confusions(card, out)),
        ("reports", lambda: plot_report_embedding(cases, rec_src, out)),
        ("summaries", lambda: plot_summary_embedding(cases, sum_src, out)),
        ("cuetrim", lambda: plot_cuetrim_sentences(cases, out)),
        ("tokens", lambda: plot_token_budget(cases, out)),
        ("seeds", lambda: plot_seed_variance(card, out)),
        ("risk", lambda: plot_risk_coverage(card, out)),
    ]
    for name, fn in tqdm(jobs, desc="Figures", unit="figure"):
        if name in args.skip:
            continue
        path = fn()
        if path:
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
