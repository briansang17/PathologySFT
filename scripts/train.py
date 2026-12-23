#!/usr/bin/env python3
"""Unified LoRA SFT training entry point for PathologySFT (Apple M1 16 GB).

Dry-run by default; pass --execute to launch MLX-LM LoRA training.
DPO is archived (see experiments/archived/dpo/WHY_NOT_USED.md) and not run here.

Usage:
    python scripts/train.py --config configs/v3/sft_v3_multitask_seed42.yaml
    python scripts/train.py --config configs/v3/sft_v3_multitask_seed42.yaml --execute
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from models import detect_hardware_profile
from training.train_sft import train_sft
from utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PathologySFT LoRA SFT training (dry-run unless --execute).")
    parser.add_argument("--config", default="configs/v3/sft_v3_multitask_seed42.yaml")
    parser.add_argument("--execute", action="store_true", help="Actually execute MLX-LM LoRA training.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hw = detect_hardware_profile()
    status = train_sft(cfg, execute=args.execute)
    print(
        json.dumps(
            {
                "hardware": hw,
                "experiment": cfg.get("experiment"),
                "executed": status.get("executed"),
                "reason": status.get("reason"),
                "returncode": status.get("returncode"),
                "resolved_config": status.get("resolved_config"),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
