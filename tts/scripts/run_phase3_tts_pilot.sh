#!/usr/bin/env bash
# Reproducible Phase 3 Test-Time Scaling Strategy & Verifier Pilot (S2-S8 on dev_pilot, n=20)
# Evaluates:
#   - Model A (Pretrained Qwen2.5-1.5B-Instruct-4bit) under primary prompt v1 (S2..S8)
#   - Model B (PathologySFT Qwen2.5-1.5B-Instruct-4bit LoRA) under primary equal prompt v1 (S2..S8)
#   - Model B (PathologySFT Qwen2.5-1.5B-Instruct-4bit LoRA) under best-case SFT-native prompt v1_sft_native (S2..S8)
# NOTE: Keeps dev_cal (n=60) and TCGA-242 final (n=119) strictly untouched.
#
# How to run from repository root (/Users/briansang/Desktop/pathology_text):
#   bash tts/scripts/run_phase3_tts_pilot.sh
#   # Optional on macOS laptops to prevent idle sleep during multi-strategy sweeps:
#   caffeinate -i bash tts/scripts/run_phase3_tts_pilot.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="tts/src:src:tts/tests"

echo "[1/2] Running offline unit tests (Phase 2 + Phase 3 strategies & verifiers)..."
.venv/bin/python -m pytest tts/tests -m "not mlx_hw" -q

echo "[2/2] Running Phase 3 TTS 20-report pilot sweep (Model A v1, Model B v1, Model B v1_sft_native)..."
.venv/bin/python tts/experiments/run_tts_sweep.py \
  --configs \
    tts/configs/pilot-tts-20r/a_s2_schema_retry_v1.yaml \
    tts/configs/pilot-tts-20r/a_s3_sc3_v1.yaml \
    tts/configs/pilot-tts-20r/a_s4_ewsc3_v1.yaml \
    tts/configs/pilot-tts-20r/a_s5_bon3_v1.yaml \
    tts/configs/pilot-tts-20r/a_s6_refine1_v1.yaml \
    tts/configs/pilot-tts-20r/a_s7_chunked_v1.yaml \
    tts/configs/pilot-tts-20r/a_s8_adaptive_v1.yaml \
    tts/configs/pilot-tts-20r/b_s2_schema_retry_v1.yaml \
    tts/configs/pilot-tts-20r/b_s3_sc3_v1.yaml \
    tts/configs/pilot-tts-20r/b_s4_ewsc3_v1.yaml \
    tts/configs/pilot-tts-20r/b_s5_bon3_v1.yaml \
    tts/configs/pilot-tts-20r/b_s6_refine1_v1.yaml \
    tts/configs/pilot-tts-20r/b_s7_chunked_v1.yaml \
    tts/configs/pilot-tts-20r/b_s8_adaptive_v1.yaml \
    tts/configs/pilot-tts-20r/b_s2_schema_retry_sft_native.yaml \
    tts/configs/pilot-tts-20r/b_s3_sc3_sft_native.yaml \
    tts/configs/pilot-tts-20r/b_s4_ewsc3_sft_native.yaml \
    tts/configs/pilot-tts-20r/b_s5_bon3_sft_native.yaml \
    tts/configs/pilot-tts-20r/b_s6_refine1_sft_native.yaml \
    tts/configs/pilot-tts-20r/b_s7_chunked_sft_native.yaml \
    tts/configs/pilot-tts-20r/b_s8_adaptive_sft_native.yaml \
  --summary-out tts/results/pilot-tts-20r/phase3_pilot_sweep_summary.json \
  --write-experiments-md

echo "Phase 3 TTS pilot sweep complete. Updated tts/EXPERIMENTS.md"
