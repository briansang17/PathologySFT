"""Multi-strategy TTS sweep runner that keeps at most one model resident in RAM.

Groups YAML configs by `(backend, model.name, model.adapter_path)` in order so
multiple TTS strategies on the same model share one resident `LLM` load, then
explicitly calls `llm.close()` (`mx.clear_cache()`) before loading the next model!

Example:
    PYTHONPATH=tts/src:src .venv/bin/python tts/experiments/run_tts_sweep.py \
        --configs tts/configs/pilot-tts-20r/*.yaml \
        --write-experiments-md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tts.models.base import LLM
from tts.runner import build_llm_from_config, load_yaml_config, run_experiment


def _model_identity_key(model_cfg: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(backend, model_name, adapter_path_or_NONE)` tuple for safe reuse."""
    return (
        str(model_cfg.get("backend", "mlx")).lower(),
        str(model_cfg.get("name", "")),
        str(model_cfg.get("adapter_path") or "NONE"),
    )


def run_sweep(config_paths: list[str | Path]) -> list[dict[str, Any]]:
    """Execute a list of YAML configs sequentially, reusing `LLM` only across identical model keys."""
    summaries: list[dict[str, Any]] = []
    active_key: tuple[str, str, str] | None = None
    active_llm: LLM | None = None

    try:
        for cfg_path in tqdm(config_paths, desc="TTS Strategy Sweep", unit="config"):
            cfg = load_yaml_config(cfg_path)
            m_key = _model_identity_key(cfg.get("model") or {})
            if active_llm is None or m_key != active_key:
                if active_llm is not None:
                    active_llm.close()
                    active_llm = None
                active_llm = build_llm_from_config(cfg["model"])
                active_key = m_key

            summary = run_experiment(cfg, llm_override=active_llm)
            summaries.append(summary)
    finally:
        if active_llm is not None:
            active_llm.close()

    return summaries


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running a sequential multi-strategy TTS sweep."""
    parser = argparse.ArgumentParser(description="Run a sequential Pathology-TTS strategy sweep.")
    parser.add_argument("--configs", nargs="+", required=True, help="Ordered YAML config paths.")
    parser.add_argument("--summary-out", default=None, help="Optional JSON summary list path.")
    parser.add_argument(
        "--write-experiments-md",
        action="store_true",
        help="Refresh tts/EXPERIMENTS.md table after sweep completes.",
    )
    args = parser.parse_args(argv)

    summaries = run_sweep(args.configs)
    compact = [
        {
            "experiment_id": s["experiment_id"],
            "model_label": s["model_label"],
            "prompt_version": s["dataset"]["prompt_version"],
            "strategy": s["strategy"]["name"],
            "canonical_field_accuracy": s["overall"]["headline"]["canonical_field_accuracy"],
            "macro_claim_f1": s["overall"]["headline"]["macro_claim_f1"],
            "micro_claim_f1": s["overall"]["headline"]["micro_claim_f1"],
            "not_reported_accuracy": s["overall"]["status_separation"]["not_reported_accuracy"],
            "absent_accuracy": s["overall"]["status_separation"]["absent_accuracy"],
            "exact_substring_rate": s["overall"]["evidence_grounding"]["exact_substring_rate"],
            "unsupported_extraction_rate": s["overall"]["evidence_grounding"]["unsupported_extraction_rate"],
            "mean_total_calls": s["compute"]["mean_total_calls"],
            "mean_total_tokens": s["compute"]["mean_total_tokens"],
            "mean_latency_sec": s["compute"]["mean_latency_sec"],
            "output_tokens_per_sec": s["compute"]["output_tokens_per_sec"],
        }
        for s in summaries
    ]
    if args.summary_out:
        out_p = Path(args.summary_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")

    if args.write_experiments_md:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from summarize_results import (
            DEFAULT_EXPERIMENTS_MD,
            DEFAULT_RESULTS_DIR,
            collect_summaries,
            render_markdown_table,
            update_experiments_md,
        )

        update_experiments_md(
            DEFAULT_EXPERIMENTS_MD,
            render_markdown_table(collect_summaries(DEFAULT_RESULTS_DIR)),
        )
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
