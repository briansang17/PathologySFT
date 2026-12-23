#!/usr/bin/env bash
# Resumable Phase 4 validation run (TCGA-242 dev, n=120 reports / 119 unique patients).
# Strictly uses dev ONLY; TCGA-242 final (test) is NEVER touched.
# Every raw generation, seed, prompt ID/SHA-256, latency, token count, and git commit
# is flushed immediately to JSONL so the script can be safely stopped and restarted.

set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=".:src"
mkdir -p ensemble_benchmark/results/raw

PY=".venv/bin/python"
RAW="ensemble_benchmark/results/raw"

echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] Phase 4 dev run starting (caffeinate active) ==="

# --- 1. E3 / E0 candidates: 4 distinct base SLMs, prompt P1, greedy (t=0.0) ---
echo "--- 1/6 gemma3_1b_base P1 ---"
"$PY" -m ensemble_benchmark.src.run_mlx_inference \
  --model-key gemma3_1b_base \
  --hf-id mlx-community/gemma-3-1b-it-qat-4bit \
  --model-type base --split dev --prompt-id P1 --temperature 0.0 --seed 42 \
  --output "$RAW/dev_gemma3_1b_base_P1_t0.0_s42.jsonl"

echo "--- 2/6 qwen25_15b_base P1 ---"
"$PY" -m ensemble_benchmark.src.run_mlx_inference \
  --model-key qwen25_15b_base \
  --hf-id mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --model-type base --split dev --prompt-id P1 --temperature 0.0 --seed 42 \
  --output "$RAW/dev_qwen25_15b_base_P1_t0.0_s42.jsonl"

echo "--- 3/6 llama32_1b_base P1 ---"
"$PY" -m ensemble_benchmark.src.run_mlx_inference \
  --model-key llama32_1b_base \
  --hf-id mlx-community/Llama-3.2-1B-Instruct-4bit \
  --model-type base --split dev --prompt-id P1 --temperature 0.0 --seed 42 \
  --output "$RAW/dev_llama32_1b_base_P1_t0.0_s42.jsonl"

echo "--- 4/6 qwen25_3b_base P1 ---"
"$PY" -m ensemble_benchmark.src.run_mlx_inference \
  --model-key qwen25_3b_base \
  --hf-id mlx-community/Qwen2.5-3B-Instruct-4bit \
  --model-type base --split dev --prompt-id P1 --temperature 0.0 --seed 42 \
  --output "$RAW/dev_qwen25_3b_base_P1_t0.0_s42.jsonl"

# --- 2. E2: equivalent prompts P2-P5 on qwen25_15b_base (fastest high-validity SLM) ---
for PID in P2 P3 P4 P5; do
  echo "--- 5/6 E2 qwen25_15b_base ${PID} ---"
  "$PY" -m ensemble_benchmark.src.run_mlx_inference \
    --model-key qwen25_15b_base \
    --hf-id mlx-community/Qwen2.5-1.5B-Instruct-4bit \
    --model-type base --split dev --prompt-id "$PID" --temperature 0.0 --seed 42 \
    --output "$RAW/dev_qwen25_15b_base_${PID}_t0.0_s42.jsonl"
done

# --- 3. E5: 2-stage Qwen Evidence Agent (find_evidence + 3 diverse-prompt voters) ---
echo "--- 6/6 E5 qwen25_15b_evidence_agent ---"
"$PY" -m ensemble_benchmark.src.run_evidence_agent \
  --model-key qwen25_15b_evidence_agent \
  --hf-id mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --split dev --seed 42 \
  --output "$RAW/dev_qwen25_15b_evidence_agent_s42.jsonl"

echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] Phase 4 dev run COMPLETE ==="
