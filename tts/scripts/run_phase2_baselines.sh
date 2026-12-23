#!/usr/bin/env bash
# Reproducible Phase 2 Greedy Baselines & Prompt-Fairness 2x2 Pilot (dev_smoke + dev_pilot)
# NOTE: Keeps dev_cal (n=60) and TCGA-242 final (n=119) strictly untouched.
#
# How to run from repository root (/Users/briansang/Desktop/pathology_text):
#   bash tts/scripts/run_phase2_baselines.sh
#   # Optional on macOS laptops to prevent idle sleep during MLX inference:
#   caffeinate -i bash tts/scripts/run_phase2_baselines.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="tts/src:src:tts/tests"

echo "[1/4] Running offline unit tests..."
.venv/bin/python -m pytest tts/tests -m "not mlx_hw" -q

echo "[2/4] Running A0 vs B0 smoke test (n=3) + greedy determinism check..."
.venv/bin/python tts/experiments/run_baseline.py \
  --config-a tts/configs/smoke-dev-3r/a0_smoke.yaml \
  --config-b tts/configs/smoke-dev-3r/b0_smoke.yaml \
  --check-determinism \
  --out tts/results/smoke-dev-3r/ab_comparison_smoke_v1.json

echo "[3/4] Running A0 vs B0 primary equal-prompt (v1) 20-report pilot..."
.venv/bin/python tts/experiments/run_baseline.py \
  --config-a tts/configs/pilot-dev-20r/a0_pilot_v1.yaml \
  --config-b tts/configs/pilot-dev-20r/b0_pilot_v1.yaml \
  --out tts/results/pilot-dev-20r/ab_comparison_pilot_v1.json

echo "[4/4] Running A0 vs B0 SFT-native prompt (v1_sft_native) 20-report sensitivity pilot..."
.venv/bin/python tts/experiments/run_baseline.py \
  --config-a tts/configs/pilot-dev-20r/a0_pilot_sft_native.yaml \
  --config-b tts/configs/pilot-dev-20r/b0_pilot_sft_native.yaml \
  --out tts/results/pilot-dev-20r/ab_comparison_pilot_sft_native.json

.venv/bin/python tts/experiments/summarize_results.py --write
echo "Phase 2 baselines complete. Summary written to tts/EXPERIMENTS.md"
