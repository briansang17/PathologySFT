"""Scan `tts/results/**/*.summary.json` and render or update `tts/EXPERIMENTS.md`.

Modeled on `JustinaChano04/tts-finance/experiments/summarize_results.py`, replacing
the block between `<!-- RESULTS_TABLE_START -->` and `<!-- RESULTS_TABLE_END -->`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python tts/experiments/summarize_results.py --write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

TTS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = TTS_ROOT / "results"
DEFAULT_EXPERIMENTS_MD = TTS_ROOT / "EXPERIMENTS.md"
START_MARKER = "<!-- RESULTS_TABLE_START -->"
END_MARKER = "<!-- RESULTS_TABLE_END -->"


def _fmt(val: Any, digits: int = 3) -> str:
    """Format float or None cleanly for Markdown tables."""
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def collect_summaries(results_dir: Path) -> list[dict[str, Any]]:
    """Load all `*.summary.json` artifacts sorted by split, prompt, and experiment_id."""
    paths = sorted(results_dir.rglob("*.summary.json"))
    items: list[dict[str, Any]] = []
    for p in tqdm(paths, desc="Reading summary JSONs", unit="run"):
        try:
            items.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    items.sort(
        key=lambda d: (
            str(d.get("dataset", {}).get("split", "")),
            str(d.get("dataset", {}).get("prompt_version", "")),
            str(d.get("experiment_id", "")),
        )
    )
    return items


def render_markdown_table(summaries: list[dict[str, Any]]) -> str:
    """Render a compact Markdown comparison table across all recorded runs."""
    if not summaries:
        return "_No experiment runs recorded yet._"

    headers = [
        "Experiment ID",
        "Model",
        "Split (n)",
        "Prompt",
        "Strategy",
        "Canon Acc",
        "Macro F1",
        "Micro F1",
        "NOT_REP Acc",
        "ABSENT Acc",
        "Exact Quote",
        "Unsup Rate",
        "Schema Valid",
        "Calls/Rep",
        "Out tok/s",
        "Peak GB",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for s in summaries:
        ds = s.get("dataset") or {}
        hl = (s.get("overall") or {}).get("headline") or {}
        st = (s.get("overall") or {}).get("status_separation") or {}
        ev = (s.get("overall") or {}).get("evidence_grounding") or {}
        fr = (s.get("overall") or {}).get("format_reliability") or {}
        cp = s.get("compute") or {}
        row = [
            f"`{s.get('experiment_id', '')}`",
            str(s.get("model_label", "")),
            f"`{ds.get('split', '')}` ({ds.get('n_examples', 0)})",
            f"`{ds.get('prompt_version', '')}`",
            f"`{(s.get('strategy') or {}).get('name', '')}`",
            _fmt(hl.get("canonical_field_accuracy")),
            _fmt(hl.get("macro_claim_f1")),
            _fmt(hl.get("micro_claim_f1")),
            _fmt(st.get("not_reported_accuracy")),
            _fmt(st.get("absent_accuracy")),
            _fmt(ev.get("exact_substring_rate")),
            _fmt(ev.get("unsupported_extraction_rate")),
            _fmt(fr.get("schema_validity_rate")),
            _fmt(cp.get("mean_total_calls"), 2),
            _fmt(cp.get("output_tokens_per_sec"), 1),
            _fmt(cp.get("peak_memory_gb"), 2),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def update_experiments_md(md_path: Path, table_md: str) -> None:
    """Replace content between `RESULTS_TABLE_START` and `RESULTS_TABLE_END` markers."""
    content = md_path.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        raise ValueError(f"Markers {START_MARKER} / {END_MARKER} missing in {md_path}")
    before, rest = content.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    updated = f"{before}{START_MARKER}\n\n{table_md}\n\n{END_MARKER}{after}"
    md_path.write_text(updated, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for summarizing results and optionally writing `EXPERIMENTS.md`."""
    parser = argparse.ArgumentParser(description="Summarize Pathology-TTS experiment runs.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--experiments-md", default=str(DEFAULT_EXPERIMENTS_MD))
    parser.add_argument("--write", action="store_true", help="Write table into EXPERIMENTS.md.")
    args = parser.parse_args(argv)

    summaries = collect_summaries(Path(args.results_dir))
    table_md = render_markdown_table(summaries)
    print(table_md)
    if args.write:
        update_experiments_md(Path(args.experiments_md), table_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
