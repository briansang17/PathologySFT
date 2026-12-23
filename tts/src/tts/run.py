"""CLI entrypoint for running a single Pathology-TTS experiment from YAML.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/smoke-dev-3r/a0_smoke.yaml
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import yaml

from tts.runner import load_yaml_config, run_experiment


def _apply_override(cfg: dict[str, Any], dotted_kv: str) -> None:
    """Apply `section.key=yaml_value` CLI override onto nested dict `cfg`."""
    if "=" not in dotted_kv:
        raise ValueError(f"Expected key=value override, got {dotted_kv!r}")
    dotted, raw_v = dotted_kv.split("=", 1)
    parts = dotted.strip().split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = yaml.safe_load(raw_v)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI flags, run the experiment, and print headline metrics JSON."""
    parser = argparse.ArgumentParser(description="Run a Pathology-TTS experiment from YAML.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Optional dotted override (e.g., output.use_cache=false).",
    )
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    for item in args.override:
        _apply_override(cfg, item)

    summary = run_experiment(cfg)
    headline_report = {
        "experiment_id": summary["experiment_id"],
        "split": summary["dataset"]["split"],
        "prompt_version": summary["dataset"]["prompt_version"],
        "headline": summary["overall"]["headline"],
        "evidence_grounding": summary["overall"]["evidence_grounding"],
        "format_reliability": summary["overall"]["format_reliability"],
        "compute": {
            "mean_latency_sec": summary["compute"]["mean_latency_sec"],
            "output_tokens_per_sec": summary["compute"]["output_tokens_per_sec"],
            "peak_memory_gb": summary["compute"]["peak_memory_gb"],
        },
        "summary_json": summary["artifacts"]["summary_json"],
    }
    print(json.dumps(headline_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
