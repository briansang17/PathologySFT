"""Generate publication-quality technical architecture diagram and result charts for CEOA.

Example usage:
    python -m src.evaluation.generate_architecture_diagram
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str = "#1f2937",
    title_color: str = "#111827",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.72,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.34,
        body,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#374151",
        linespacing=1.3,
    )


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4",
        color="#374151",
        linewidth=1.6,
        mutation_scale=1.0,
    )
    ax.add_patch(arrow)


def generate_architecture_diagram(output_path: Path | None = None) -> Path:
    """Render the CEOA multi-stage technical architecture diagram to PNG."""
    out = output_path or (REPO_ROOT / "docs" / "architecture_diagram.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.50,
        0.96,
        "Clinical Evidence Omission Auditor (CEOA) — Multi-Stage Local CPU Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.50,
        0.92,
        "Decoupled Clinical Salience + 4-Class Semantic Coverage + Proxy Severity Prioritization (Apple M1, 16 GB RAM, 0 LLM API Calls)",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#475569",
    )

    # Row 1: Inputs & Preprocessing
    _draw_box(
        ax, 0.03, 0.71, 0.24, 0.16,
        "1. Input Pathology Report",
        "Raw TCGA / Surgical Pathology Text\n+ AI-Generated Summary\n(Heterogeneous report structures)",
        facecolor="#eff6ff", edgecolor="#2563eb",
    )
    _draw_box(
        ax, 0.33, 0.71, 0.30, 0.16,
        "2. Preprocessing & Tagging",
        "OCR Artifact & Boilerplate Cleaning\nSection Header Detection & Sentence Splitting\n14 Finding Types + 4 Polarities (Pos/Neg/Unc/NA)",
        facecolor="#f0fdf4", edgecolor="#16a34a",
    )
    _draw_box(
        ax, 0.69, 0.71, 0.28, 0.16,
        "Synthetic Data & Leakage Guard",
        "Patient-Disjoint Splits (0 Overlap)\nControlled Paraphrase / Partial /\nOmission / Contradiction Benchmarks",
        facecolor="#fefce8", edgecolor="#ca8a04",
    )
    _draw_arrow(ax, 0.27, 0.79, 0.33, 0.79)
    _draw_arrow(ax, 0.63, 0.79, 0.69, 0.79)

    # Row 2: Model A & Model B (Decoupled OmitEHR-inspired core)
    _draw_box(
        ax, 0.05, 0.41, 0.40, 0.21,
        "3A. Model A — Clinical Salience Classifier",
        "Backbone: BioClinicalBERT (108M) / PubMedBERT (109M)\nFrozen Embeddings + MLP Head & Partial Top-2 Fine-Tuning\nInputs: Sentence + Section + Position + Polarity\nOutput: P(clinically salient | sentence, context)",
        facecolor="#eef2ff", edgecolor="#4f46e5",
    )
    _draw_box(
        ax, 0.55, 0.41, 0.40, 0.21,
        "3B. Model B — Semantic Coverage Cross-Encoder",
        "Backbone: MiniLM-L6 Cross-Encoder (22.7M params)\nInput: [Source Finding] [SEP] [Generated Summary]\n4-Class Outputs: Fully Covered | Partially Covered |\nNot Covered | Contradicted (Paraphrase & Negation Aware)",
        facecolor="#fdf2f8", edgecolor="#db2777",
    )

    _draw_arrow(ax, 0.44, 0.71, 0.26, 0.62)
    _draw_arrow(ax, 0.52, 0.71, 0.74, 0.62)

    # Row 3: Model C & Grounded Explainability / UI
    _draw_box(
        ax, 0.10, 0.12, 0.38, 0.20,
        "4. Model C — Omission Prioritizer (LightGBM)",
        "Fuses P(salient) + 4 Coverage Probs + Entropy/Confidence\n+ Finding Type + Polarity + Section + Clinical Weights\nOutputs: Omission Probability, Proxy Severity\n(Critical / High / Moderate / Low / None) & Top-K Ranking",
        facecolor="#fff7ed", edgecolor="#ea580c",
    )
    _draw_box(
        ax, 0.54, 0.12, 0.41, 0.20,
        "5. Evidence-Grounded Explainer & Streamlit UI",
        "Deterministic 7-Field Audit Cards (Zero LLM Hallucination):\nExact Source Sentence, Section, Matched Summary Span,\nSalience, Confidence, Coverage Class & Grounded Rationale\n+ Research Prototype Disclaimer & Expandable Inspection",
        facecolor="#ecfeff", edgecolor="#0891b2",
    )

    _draw_arrow(ax, 0.25, 0.41, 0.25, 0.32)
    _draw_arrow(ax, 0.70, 0.41, 0.40, 0.32)
    _draw_arrow(ax, 0.48, 0.22, 0.54, 0.22)

    ax.text(
        0.50,
        0.04,
        "Sequential model loading keeps peak RAM < 2 GB on 16 GB Apple M1 | All components independently trainable & checkpointed",
        ha="center",
        va="center",
        fontsize=8.5,
        style="italic",
        color="#64748b",
    )

    plt.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def generate_benchmark_charts() -> list[Path]:
    """Generate comparison and ablation PNG plots from Phase 7 CSV outputs if available."""
    res_dir = REPO_ROOT / "results"
    docs_dir = REPO_ROOT / "docs"
    saved: list[Path] = []

    comp_csv = res_dir / "experiment_b_model_comparison.csv"
    if comp_csv.exists():
        df = pd.read_csv(comp_csv)
        fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
        models = [m.replace(" (No Salience)", "\n(No Salience)").replace(" (In-Domain Untouched Test)", "\n(In-Domain Test)").replace(" (Unseen Cancer Types - Exp F)", "\n(Unseen Cancers)") for m in df["model"]]
        x = range(len(models))
        w = 0.25
        ax.bar([i - w for i in x], df["auroc"], width=w, label="AUROC", color="#2563eb")
        ax.bar(list(x), df["macro_f1"], width=w, label="Macro F1", color="#16a34a")
        ax.bar([i + w for i in x], df["precision_at_5"], width=w, label="Precision@5", color="#ea580c")
        ax.set_xticks(list(x))
        ax.set_xticklabels(models, fontsize=8, rotation=15, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Experiment B & F: Omission Detection Performance — Baselines vs. Proposed CEOA")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper left")
        plt.tight_layout()
        p = docs_dir / "benchmark_comparison.png"
        fig.savefig(p, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved.append(p)

    abl_csv = res_dir / "experiment_g_ablation.csv"
    if abl_csv.exists():
        df = pd.read_csv(abl_csv)
        fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=160)
        labels = [v.replace(" (", "\n(") for v in df["variant"]]
        x = range(len(labels))
        w = 0.25
        ax.bar([i - w for i in x], df["auroc"], width=w, label="AUROC", color="#4f46e5")
        ax.bar(list(x), df["macro_f1"], width=w, label="Macro F1", color="#0891b2")
        ax.bar([i + w for i in x], df["ndcg_at_5"], width=w, label="NDCG@5", color="#d97706")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=7.5, rotation=18, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Experiment G: Component & Metadata Ablation Study on Untouched Test Set")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
        plt.tight_layout()
        p = docs_dir / "ablation_study.png"
        fig.savefig(p, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved.append(p)

    return saved


if __name__ == "__main__":
    p = generate_architecture_diagram()
    print(f"Saved architecture diagram: {p}")
    for c in generate_benchmark_charts():
        print(f"Saved chart: {c}")
