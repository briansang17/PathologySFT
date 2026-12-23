"""CLI runner for surgical local SLM rescue on top of upgraded regex (MLX / offline).

Uses cached local MLX weights (e.g., mlx-community/Qwen2.5-1.5B-Instruct-4bit)
and invokes the SLM ONLY on fields where regex returned `not_reported` or
`conflicting_evidence`. Every SLM prediction MUST pass verbatim substring
evidence verification before it is accepted.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from flagit_pathology.categorization.ontology import load_ontology
from flagit_pathology.evaluation.evidence_metrics import compute_evidence_metrics
from flagit_pathology.evaluation.extraction_metrics import compute_extraction_metrics
from flagit_pathology.extraction.hybrid_extractor import HybridExtractor
from flagit_pathology.extraction.llm_extractor import LLMExtractor
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.pipelines.benchmark import TCGA242_GOLD_VARS, load_tcga242_gold


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E0_regex vs surgical verified SLM rescue on TCGA-242.")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--limit", type=int, default=20, help="Number of TCGA-242 reports to evaluate (0 = all 242).")
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    reports, golds, _ = load_tcga242_gold(repo_root / "data" / "raw" / "tcga242.zip")
    if args.limit > 0:
        reports = reports[: args.limit]
        golds = golds[: args.limit]

    schema = load_ontology("common")
    regex_ext = RegexExtractor()
    llm_ext = LLMExtractor(
        model_name=args.model,
        backend="mlx",
        adapter_path=args.adapter,
        max_tokens=args.max_tokens,
    )
    hybrid = HybridExtractor(regex_extractor=regex_ext, llm_extractor=llm_ext, surgical_rescue=True)

    t0 = time.perf_counter()
    r_preds = [regex_ext.extract(r, schema) for r in reports]
    t_regex = time.perf_counter() - t0

    t0 = time.perf_counter()
    h_preds = [hybrid.extract(r, schema) for r in reports]
    t_hybrid = time.perf_counter() - t0

    r_metrics = compute_extraction_metrics(golds, r_preds, TCGA242_GOLD_VARS)
    h_metrics = compute_extraction_metrics(golds, h_preds, TCGA242_GOLD_VARS)
    r_ev = compute_evidence_metrics([r.original_text for r in reports], r_preds, TCGA242_GOLD_VARS)
    h_ev = compute_evidence_metrics([r.original_text for r in reports], h_preds, TCGA242_GOLD_VARS)

    out = {
        "model": args.model,
        "adapter": args.adapter,
        "n_reports": len(reports),
        "rescue_stats": hybrid.rescue_stats,
        "E0_regex": {"runtime_sec": round(t_regex, 2), "aggregate": r_metrics["aggregate"], "evidence": r_ev},
        "E9_regex_plus_slm_rescue": {"runtime_sec": round(t_hybrid, 2), "aggregate": h_metrics["aggregate"], "evidence": h_ev},
    }
    out_path = repo_root / "flagit_pathology" / "experiments" / "text_to_structured" / "results" / "slm_rescue_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
