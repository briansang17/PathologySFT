"""Record what the installed MLX-LM build can actually do.

Example:
    python -m training.mlx_capabilities
"""

import json
import platform

from utils.logging import write_json
from utils.memory import host_memory
from utils.version import PROJECT_VERSION


def probe() -> dict:
    """Inspect MLX-LM without starting a training run."""
    info = {
        "project_version": PROJECT_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "host_memory": host_memory(),
        "mlx_importable": False,
        "mlx_version": None,
        "mlx_lm_version": None,
        "lora_config_keys": [],
        "lora_help_has_dpo": False,
        "lora_help_has_orpo": False,
        "native_dpo": False,
        "dpo_decision": None,
        "error": None,
    }
    try:
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.lora import CONFIG_DEFAULTS, build_parser

        info["mlx_importable"] = True
        info["mlx_version"] = getattr(mx, "__version__", None)
        info["mlx_lm_version"] = getattr(mlx_lm, "__version__", None)
        info["lora_config_keys"] = sorted(CONFIG_DEFAULTS)
        parser = build_parser()
        help_text = parser.format_help().lower()
        info["lora_help_has_dpo"] = "dpo" in help_text
        info["lora_help_has_orpo"] = "orpo" in help_text
        info["native_dpo"] = info["lora_help_has_dpo"]
        if info["native_dpo"]:
            info["dpo_decision"] = "use_native_mlx_lm_dpo"
        else:
            info["dpo_decision"] = (
                "mlx-lm has LoRA/QLoRA but no DPO command in this build. "
                "PathologySFT uses a separate MLX DPO trainer with cached reference "
                "log-probabilities and does not substitute SFT for DPO."
            )
        try:
            info["mlx_peak_gb"] = round(mx.get_peak_memory() / 1e9, 3)
        except Exception:
            info["mlx_peak_gb"] = None
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["dpo_decision"] = "mlx_unavailable"
    return info


def main() -> None:
    info = probe()
    write_json(__import__("pathlib").Path("results/environment.json"), info)
    print(json.dumps({key: info[key] for key in ("mlx_lm_version", "native_dpo", "dpo_decision", "error")}))


if __name__ == "__main__":
    main()
