"""Local greedy generation with MLX-LM. Batch size is one.

Example:
    python -m training.inference --config configs/eval.yaml --data data/processed/mlx/multitask/test.jsonl --limit 2 --execute
"""

import json
from pathlib import Path

from tqdm import tqdm

from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.memory import host_memory, mlx_peak_gb
from utils.version import PROJECT_VERSION

LOGGER = get_logger("inference")


def generate_records(config: dict, data_path: Path, output_path: Path, limit: int, execute: bool, adapter_path: str | None) -> dict:
    """Generate completions for a JSONL split and save every output, including failures."""
    status = {
        "project_version": PROJECT_VERSION,
        "executed": False,
        "model": config.get("model"),
        "data": str(data_path),
        "limit": limit,
        "host_memory": host_memory(),
        "temperature": config.get("temperature", 0.0),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        status["reason"] = f"missing_data:{data_path}"
        write_json(output_path.with_suffix(".status.json"), status)
        raise PipelineError(status["reason"])
    if not execute:
        status["reason"] = "dry_run"
        write_json(output_path.with_suffix(".status.json"), status)
        return status

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(config["model"], adapter_path=adapter_path) if adapter_path else load(config["model"])
    # mlx-lm 0.32 passes temperature through a sampler. temp= is rejected.
    sampler = make_sampler(temp=float(config.get("temperature", 0.0)))
    failures = 0
    written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for record in tqdm(iter_jsonl(data_path), desc="Generating", unit="example"):
            if written >= limit:
                break
            prompt = record["prompt"]
            if hasattr(tokenizer, "apply_chat_template"):
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    return_dict=False,
                )
            else:
                rendered = prompt
            try:
                text = generate(
                    model,
                    tokenizer,
                    prompt=rendered,
                    max_tokens=int(config.get("max_tokens", 512)),
                    sampler=sampler,
                    verbose=False,
                )
                error = None
            except Exception as exc:
                text = ""
                error = f"{type(exc).__name__}: {exc}"
                failures += 1
            handle.write(
                json.dumps(
                    {
                        "report_id": record.get("report_id"),
                        "task": record.get("task"),
                        "patient_id": record.get("patient_id"),
                        "prompt": prompt,
                        "reference": record.get("reference"),
                        "output": text,
                        "error": error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    status.update(
        {
            "executed": True,
            "written": written,
            "failures": failures,
            "output": str(output_path),
            "peak_memory_gb": mlx_peak_gb(),
        }
    )
    write_json(output_path.with_suffix(".status.json"), status)
    LOGGER.info("Wrote %s generations (%s failures)", written, failures)
    return status


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run local MLX generation.")
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    status = generate_records(
        load_config(args.config),
        resolve_path(args.data),
        resolve_path(args.output),
        args.limit,
        args.execute,
        args.adapter_path,
    )
    print(json.dumps({"executed": status["executed"], "reason": status.get("reason"), "written": status.get("written")}))


if __name__ == "__main__":
    main()
