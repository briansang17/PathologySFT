"""Score a suite of Colab prediction JSONL files without MLX dependencies.

Discovers every `<run_name>/predictions.jsonl` or `<run_name>.jsonl` inside
`--suite-dir`, computes the exact metrics used by `internal_test_summaries.py`,
and writes both a structured JSON report and a copy-paste Markdown summary.

Example:
    PYTHONPATH=src python src/evaluation/score_colab_ablations.py \
      --prompts results/predictions/internal_test_summaries.jsonl \
      --suite-dir outputs/ablation_suite \
      --out-json outputs/ablation_suite/ablation_report.json \
      --out-md outputs/ablation_suite/ablation_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from evaluation.ceoa_audit import extract_report_from_prompt, load_summary_outputs
from evaluation.narrative_tasks import SUMMARY_FIELDS, score_summary_lookup
from evaluation.summarization import score_summary_records
from utils.io import iter_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION


def _silver_gold(extraction: dict) -> dict:
    """Keep the status and value fields used by the narrative summary scorer."""
    gold = {}
    for name in SUMMARY_FIELDS:
        field = extraction.get(name) or {}
        gold[name] = {"status": field.get("status"), "value": field.get("value")}
    return gold


def load_prompt_cases(prompts_path: str | Path) -> list[dict[str, Any]]:
    """Load prompt cases and repaired rule references from an internal-test JSONL."""
    cases = []
    for record in iter_jsonl(Path(prompts_path)):
        extraction = (record.get("reference") or {}).get("extraction") or {}
        prompt = record.get("prompt") or ""
        cases.append(
            {
                "report_id": str(record.get("report_id")),
                "patient_id": record.get("patient_id"),
                "text": record.get("text") or extract_report_from_prompt(prompt),
                "gold": _silver_gold(extraction),
                "reference": record.get("reference") or {},
                "prompt": prompt,
            }
        )
    return cases


def discover_prediction_files(suite_dir: str | Path) -> dict[str, Path]:
    """Discover `<run_name>/predictions.jsonl` and `<run_name>.jsonl` inside suite_dir."""
    root = Path(suite_dir)
    found: dict[str, Path] = {}
    if not root.exists():
        return found
    for child in sorted(root.iterdir()):
        if child.name.startswith("_"):
            continue
        if child.is_dir():
            pred = child / "predictions.jsonl"
            if pred.exists():
                found[child.name] = pred
        elif child.is_file() and child.suffix == ".jsonl" and child.name != "eval_prompts.jsonl":
            found[child.stem] = child
    return found


def _fmt(value: float | None) -> str:
    """Format a metric float to 3 decimals, or '—' when None."""
    return "—" if value is None else f"{value:.3f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary and per-field table ready to paste."""
    lines = [
        "# PathologySFT Colab Ablation Report",
        "",
        f"- **Evaluation kind:** `{report['evaluation_kind']}` (repaired rule silver labels, not clinician gold)",
        f"- **Total prompt pool:** `{report['n_prompts']}`",
        "",
        "## Summary Comparison",
        "",
        "| Run | Scored n | Silver Fact Cov | ROUGE-L | Clinical Fact Cov | Omission Rate | Unsupported # Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    systems = report.get("systems") or {}
    for name, metrics in systems.items():
        silver = metrics["silver_fact_coverage"]
        overlap = metrics["reference_overlap"]
        lines.append(
            "| `{name}` | {n} | {fact} | {rouge} | {clin} | {omit} | {unsup} |".format(
                name=name,
                n=metrics["n_scored"],
                fact=_fmt(silver.get("fact_coverage")),
                rouge=_fmt(overlap.get("rouge_l")),
                clin=_fmt(overlap.get("clinical_fact_coverage")),
                omit=_fmt(overlap.get("important_omission_rate")),
                unsup=_fmt(silver.get("unsupported_number_rate")),
            )
        )

    lines.extend(
        [
            "",
            "## Per-Field Silver Coverage",
            "",
            "| Run | " + " | ".join(SUMMARY_FIELDS) + " |",
            "| --- | " + " | ".join(["---:"] * len(SUMMARY_FIELDS)) + " |",
        ]
    )
    for name, metrics in systems.items():
        fields = metrics["silver_fact_coverage"]["fields"]
        vals = [f"{fields[f]['coverage']:.3f}" if f in fields and fields[f]["coverage"] is not None else "—" for f in SUMMARY_FIELDS]
        lines.append(f"| `{name}` | " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


def score_ablation_suite(
    prompts_path: str | Path,
    suite_dir: str | Path,
    out_json: str | Path,
    out_md: str | Path,
    size_tolerance_cm: float = 0.15,
) -> dict[str, Any]:
    """Score every prediction JSONL in suite_dir and write JSON + Markdown reports."""
    all_cases = load_prompt_cases(prompts_path)
    pred_files = discover_prediction_files(suite_dir)
    report: dict[str, Any] = {
        "project_version": PROJECT_VERSION,
        "evaluation_kind": "repaired_rule_silver",
        "clinical_validity": False,
        "n_prompts": len(all_cases),
        "systems": {},
    }

    for name, pred_path in pred_files.items():
        summaries = load_summary_outputs(pred_path)
        active_cases = [case for case in all_cases if case["report_id"] in summaries]
        if not active_cases:
            continue
        reports_lookup = {case["report_id"]: case["text"] for case in active_cases}
        records = [
            {
                "report_id": case["report_id"],
                "output": summaries.get(case["report_id"], ""),
                "reference": case["reference"],
            }
            for case in active_cases
        ]
        report["systems"][name] = {
            "n_scored": len(active_cases),
            "prediction_path": str(pred_path),
            "silver_fact_coverage": score_summary_lookup(active_cases, summaries, size_tolerance_cm),
            "reference_overlap": score_summary_records(records, reports_lookup),
        }

    out_json_path = Path(out_json)
    out_md_path = Path(out_md)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_json_path, report)
    out_md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Colab ablation prediction JSONLs (MLX-free).")
    parser.add_argument("--prompts", required=True, help="Path to internal_test_summaries.jsonl.")
    parser.add_argument("--suite-dir", required=True, help="Directory containing <run>/predictions.jsonl outputs.")
    parser.add_argument("--out-json", required=True, help="Output JSON report path.")
    parser.add_argument("--out-md", required=True, help="Output Markdown report path.")
    parser.add_argument("--size-tolerance-cm", type=float, default=0.15)
    args = parser.parse_args()

    report = score_ablation_suite(
        prompts_path=args.prompts,
        suite_dir=args.suite_dir,
        out_json=args.out_json,
        out_md=args.out_md,
        size_tolerance_cm=args.size_tolerance_cm,
    )
    print(f"Scored {len(report['systems'])} runs -> {args.out_md}")


if __name__ == "__main__":
    main()
