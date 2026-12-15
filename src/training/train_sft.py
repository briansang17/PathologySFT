"""LoRA SFT through the installed MLX-LM CLI.

The command is assembled from keys that exist in this install. Full fine-tuning
is refused. A run is recorded as executed only after the process returns.

Example:
    python -m training.train_sft --config configs/sft_multitask.yaml
    python -m training.train_sft --config configs/sft_debug_0.5b.yaml --execute
"""

import json
import subprocess
import sys
from pathlib import Path

import yaml

from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("train_sft")


def count_jsonl(path: Path) -> int:
    """Count JSONL rows without building a list."""
    if not path.exists():
        return 0
    return sum(1 for _ in iter_jsonl(path))


def build_mlx_config(config: dict) -> dict:
    """Translate a PathologySFT config into mlx-lm  keys and compute iterations."""
    from mlx_lm.lora import CONFIG_DEFAULTS

    if "mlx" not in config:
        raise PipelineError("SFT config is missing the mlx block")
    mlx_config = dict(config["mlx"])
    if mlx_config.get("fine_tune_type") != "lora":
        raise PipelineError("Refusing to run: fine_tune_type must be lora. Full fine-tuning is disabled.")
    if int(mlx_config.get("batch_size", 1)) != 1 and not config.get("allow_batch_override"):
        raise PipelineError("Refusing batch size other than 1 on the 16 GB machine.")
    data_dir = resolve_path(config["data"])
    train_path = data_dir / "train.jsonl"
    n_train = count_jsonl(train_path)
    if n_train == 0:
        raise PipelineError(f"Training JSONL is missing or empty: {train_path}")
    epochs = int(config.get("epochs", 1))
    iters = n_train * epochs
    if config.get("max_iters") is not None:
        iters = min(iters, int(config["max_iters"]))
    if iters < 1:
        raise PipelineError("Resolved iteration count is zero")
    mlx_config.update(
        {
            "model": config["model"],
            "data": str(data_dir),
            "adapter_path": str(resolve_path(config["adapter_path"])),
            "iters": iters,
            "train": True,
        }
    )
    unknown = sorted(key for key in mlx_config if key not in CONFIG_DEFAULTS)
    if unknown:
        raise PipelineError(f"These keys are not in the installed mlx-lm CONFIG_DEFAULTS: {unknown}")
    mlx_config["_resolved"] = {
        "n_train": n_train,
        "epochs": epochs,
        "experiment": config.get("experiment"),
        "project_version": PROJECT_VERSION,
    }
    return mlx_config


def write_resolved_config(config: dict, destination: Path) -> dict:
    """Write the mlx-lm YAML that will be passed to the CLI."""
    resolved = build_mlx_config(config)
    notes = resolved.pop("_resolved")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    return {"mlx": resolved, "notes": notes, "path": str(destination)}


def train_sft(config: dict, execute: bool) -> dict:
    """Prepare the MLX-LM command and run it only when execute is true."""
    experiment = config.get("experiment", "sft")
    result_dir = Path("results") / experiment
    result_dir.mkdir(parents=True, exist_ok=True)
    prepared = write_resolved_config(config, result_dir / "resolved_lora.yaml")
    command = [sys.executable, "-m", "mlx_lm", "lora", "-c", prepared["path"]]
    status = {
        "project_version": PROJECT_VERSION,
        "experiment": experiment,
        "executed": False,
        "command": command,
        "resolved": prepared,
        "returncode": None,
    }
    if not execute:
        status["reason"] = "dry_run"
        write_json(result_dir / "status.json", status)
        LOGGER.info("Dry run only. Training was not executed.")
        return status
    status["reason"] = "running"
    write_json(result_dir / "status.json", status)
    log_path = result_dir / "train.log"
    LOGGER.info("Starting MLX-LM LoRA: %s", " ".join(command))
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    status["returncode"] = completed.returncode
    status["executed"] = completed.returncode == 0
    status["log_path"] = str(log_path)
    status["reason"] = "completed" if completed.returncode == 0 else "mlx_lm_lora_failed"
    write_json(result_dir / "status.json", status)
    return status


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run or preview MLX-LM LoRA SFT.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--execute", action="store_true", help="Actually start training. Omit for a dry run.")
    args = parser.parse_args()
    status = train_sft(load_config(args.config), execute=args.execute)
    print(json.dumps({"executed": status["executed"], "returncode": status["returncode"], "reason": status.get("reason")}))
    if args.execute and not status["executed"]:
        sys.exit(status["returncode"] or 1)


if __name__ == "__main__":
    main()
