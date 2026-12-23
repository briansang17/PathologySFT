"""Compute and latency aggregation across InferenceResult records (Section 9).

Tracks mean/median/p95 latency, calls per report, input/output/total tokens,
output & total tokens/sec, cache hit rate, and peak memory in GiB.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.evaluation.compute_tracker import summarize_compute; print(summarize_compute([]))"
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tts.schemas import InferenceResult


def summarize_compute(results: list[InferenceResult]) -> dict[str, Any]:
    """Summarize call counts, tokens, latency percentiles, tok/s, and peak memory."""
    if not results:
        return {
            "n_reports": 0,
            "mean_total_calls": 0.0,
            "mean_input_tokens": 0.0,
            "mean_output_tokens": 0.0,
            "mean_total_tokens": 0.0,
            "mean_latency_sec": 0.0,
            "p50_latency_sec": 0.0,
            "p95_latency_sec": 0.0,
            "output_tokens_per_sec": 0.0,
            "total_tokens_per_sec": 0.0,
            "peak_memory_gb": 0.0,
            "cache_hit_rate": 0.0,
        }

    n = len(results)
    gen_calls = [r.compute.generation_calls for r in results]
    ver_calls = [r.compute.verifier_calls for r in results]
    ref_calls = [r.compute.refinement_calls for r in results]
    tot_calls = [r.compute.total_calls for r in results]
    in_toks = [r.compute.input_tokens for r in results]
    out_toks = [r.compute.output_tokens for r in results]
    tot_toks = [r.compute.total_tokens for r in results]
    lats = [r.compute.latency_sec for r in results]
    walls = [r.compute.wall_clock_sec for r in results]
    peaks = [r.compute.peak_memory_gb for r in results]
    hits = sum(r.compute.cache_hits for r in results)
    sum_calls = sum(tot_calls)
    sum_lat = sum(lats)

    return {
        "n_reports": n,
        "mean_generation_calls": round(float(np.mean(gen_calls)), 3),
        "mean_verifier_calls": round(float(np.mean(ver_calls)), 3),
        "mean_refinement_calls": round(float(np.mean(ref_calls)), 3),
        "mean_total_calls": round(float(np.mean(tot_calls)), 3),
        "total_input_tokens": int(sum(in_toks)),
        "total_output_tokens": int(sum(out_toks)),
        "total_tokens": int(sum(tot_toks)),
        "mean_input_tokens": round(float(np.mean(in_toks)), 1),
        "mean_output_tokens": round(float(np.mean(out_toks)), 1),
        "mean_total_tokens": round(float(np.mean(tot_toks)), 1),
        "total_compute_latency_sec": round(sum_lat, 3),
        "total_wall_clock_sec": round(sum(walls), 3),
        "mean_latency_sec": round(float(np.mean(lats)), 3),
        "p50_latency_sec": round(float(np.percentile(lats, 50)), 3),
        "p95_latency_sec": round(float(np.percentile(lats, 95)), 3),
        "output_tokens_per_sec": round(sum(out_toks) / sum_lat, 2) if sum_lat > 0 else 0.0,
        "total_tokens_per_sec": round(sum(tot_toks) / sum_lat, 2) if sum_lat > 0 else 0.0,
        "peak_memory_gb": round(max(peaks) if peaks else 0.0, 4),
        "cache_hits": int(hits),
        "cache_hit_rate": round(hits / sum_calls, 4) if sum_calls > 0 else 0.0,
    }
