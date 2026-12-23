"""Wall-clock latency per report: with vs without the evidence check, single answer vs voting.

Every step is timed on the SAME report, then each pipeline's latency is the sum of the
steps it actually uses (the steps run one after another, so this equals the end-to-end time):

  greedy            1 greedy generation
  samples           k temperature samples (batched MLX call, or a loop if batching fails)
  check_greedy      evidence check (deterministic verifier) of the greedy answer, 13 fields
  check_rest        evidence check of the k sampled answers
  plain_vote        parse all answers + unweighted per-field vote (no evidence check)
  vote              evidence-weighted decision rules (all arms of evaluation.order_test)

Pipelines:
  greedy_no_check   greedy
  greedy_check      greedy + check_greedy
  vote_no_check     greedy + samples + plain_vote
  check_then_vote   greedy + samples + check_greedy + check_rest + vote
  vote_then_check   same steps as check_then_vote (verifier cost is per answer either way)
  escalate_field    greedy + check_greedy, then (only if a greedy field fails) samples + check_rest + vote

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.latency_test --config configs/v3/latency_test.yaml
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import defaultdict
from typing import Any

import numpy as np
import yaml
from tqdm import tqdm

from data.compact_targets import COMPACT_FIELDS
from evaluation.order_test import build_ballots, field_decisions
from training.self_consistency import _parse_samples_extraction, _value_key
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl

PIPELINES = {
    "greedy_no_check": ["greedy"],
    "greedy_check": ["greedy", "check_greedy"],
    "vote_no_check": ["greedy", "samples", "plain_vote"],
    "check_then_vote": ["greedy", "samples", "check_greedy", "check_rest", "vote"],
    "vote_then_check": ["greedy", "samples", "check_greedy", "check_rest", "vote"],
}


def timed(fn, *args, **kwargs) -> tuple[Any, float]:
    """Run fn and return (result, seconds)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def sample_k(model, tokenizer, ids: list[int], cfg: dict) -> tuple[list[str], str]:
    """k temperature samples; returns (texts, 'batch' or 'loop') so we know which path ran."""
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=float(cfg["temperature"]), top_p=float(cfg["top_p"]))
    k, mt = int(cfg["k"]), int(cfg["max_tokens"])
    if cfg.get("try_batch", True):
        try:
            from mlx_lm import batch_generate

            return list(batch_generate(model, tokenizer, [list(ids)] * k, max_tokens=mt, sampler=sampler).texts), "batch"
        except Exception as exc:   # noqa: BLE001
            sample_k.last_error = repr(exc)[:200]
    return [generate(model, tokenizer, prompt=ids, max_tokens=mt, sampler=sampler, verbose=False) for _ in range(k)], "loop"


def plain_vote(texts: list[str]) -> dict[str, tuple]:
    """Unweighted per-field majority vote with no evidence check (the 'without check' baseline)."""
    payloads = [p for p in _parse_samples_extraction(texts) if p]
    out = {}
    for f in COMPACT_FIELDS:
        counts: dict[tuple, int] = defaultdict(int)
        for p in payloads:
            cand = p.get(f) if isinstance(p.get(f), dict) else {"status": "unknown"}
            counts[_value_key(f, cand)] += 1
        out[f] = max(counts.items(), key=lambda kv: kv[1])[0] if counts else ("unknown", "")
    return out


def greedy_flagged(ballots: list[dict | None]) -> bool:
    """True if the greedy answer fails the check: unparseable, or any claim without a verified quote."""
    g = ballots[0]
    return g is None or any(g[f][0][0] != "unknown" and g[f][2] != "verified" for f in COMPACT_FIELDS)


def time_report(model, tokenizer, rec: dict, i: int, cfg: dict, oc: dict) -> dict[str, Any]:
    """Time every step for one report and return step times + whether the greedy answer escalates."""
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(int(cfg["seed"]) + i)
    ids = tokenizer.apply_chat_template([{"role": "user", "content": rec["prompt"]}], add_generation_prompt=True, return_dict=False)
    t: dict[str, float] = {}
    greedy, t["greedy"] = timed(generate, model, tokenizer, prompt=ids, max_tokens=int(cfg["max_tokens"]), sampler=make_sampler(temp=0.0), verbose=False)
    (samples, path), t["samples"] = timed(sample_k, model, tokenizer, ids, cfg)
    g_ballots, t["check_greedy"] = timed(build_ballots, {"prompt": rec["prompt"], "samples": [greedy]})
    r_ballots, t["check_rest"] = timed(build_ballots, {"prompt": rec["prompt"], "samples": samples})
    _, t["plain_vote"] = timed(plain_vote, [greedy] + samples)
    _, t["vote"] = timed(field_decisions, g_ballots + r_ballots, oc, 1.0)
    return {"report_id": rec["report_id"], "steps": t, "escalate": greedy_flagged(g_ballots), "sample_path": path}


def pipeline_latency(r: dict) -> dict[str, float]:
    """Sum the step times each pipeline uses for one report."""
    t = r["steps"]
    out = {name: sum(t[s] for s in steps) for name, steps in PIPELINES.items()}
    out["escalate_field"] = t["greedy"] + t["check_greedy"] + ((t["samples"] + t["check_rest"] + t["vote"]) if r["escalate"] else 0.0)
    return out


def stats(xs: list[float]) -> dict[str, float]:
    """Mean / median / p90 / min / max in seconds."""
    a = np.array(xs)
    return {"mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3), "p90": round(float(np.percentile(a, 90)), 3),
            "min": round(float(a.min()), 3), "max": round(float(a.max()), 3)}


def main() -> None:
    """Load the model once, warm up, time n reports, and write JSON + markdown + the config used."""
    ap = argparse.ArgumentParser(description="Latency: evidence check vs no check, greedy vs voting.")
    ap.add_argument("--config", default="configs/v3/latency_test.yaml")
    ap.add_argument("--n-reports", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(resolve_path(args.config))
    if args.n_reports:
        cfg["n_reports"] = args.n_reports
    oc = load_config(resolve_path(cfg["order_test_config"]))
    from mlx_lm import load

    model, tokenizer = load(cfg["model"], adapter_path=str(resolve_path(cfg["adapter_path"])))
    recs = list(iter_jsonl(resolve_path(cfg["prompts"])))
    warm, n = int(cfg["warmup"]), int(cfg["n_reports"])
    for i, rec in enumerate(tqdm(recs[:warm], desc="Warmup", unit="report")):
        time_report(model, tokenizer, rec, i, cfg, oc)
    rows = [time_report(model, tokenizer, rec, warm + i, cfg, oc) for i, rec in enumerate(tqdm(recs[warm:warm + n], desc="Timing", unit="report"))]

    lat = defaultdict(list)
    for r in rows:
        for k_, v in pipeline_latency(r).items():
            lat[k_].append(v)
    base = np.mean(lat["greedy_no_check"])
    res = {"n_reports": len(rows), "machine": platform.platform(), "sample_paths": dict(zip(*np.unique([r["sample_path"] for r in rows], return_counts=True))),
           "batch_error": getattr(sample_k, "last_error", None), "escalation_rate": round(float(np.mean([r["escalate"] for r in rows])), 3),
           "steps_mean_s": {s: round(float(np.mean([r["steps"][s] for r in rows])), 4) for s in rows[0]["steps"]},
           "pipelines_s": {k_: {**stats(v), "x_greedy": round(float(np.mean(v) / base), 2)} for k_, v in lat.items()}, "per_report": rows}
    res["sample_paths"] = {str(k_): int(v) for k_, v in res["sample_paths"].items()}

    out = resolve_path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    L = [f"# Latency per report (n={len(rows)}, {cfg['adapter_path']}, k={cfg['k']}, {res['machine']})", "",
         f"Sampling path: {res['sample_paths']}; greedy answers escalated: {res['escalation_rate']}", "",
         "| pipeline | mean s | median s | p90 s | x greedy |", "|---|---|---|---|---|"]
    for k_, s in res["pipelines_s"].items():
        L.append(f"| {k_} | {s['mean']} | {s['median']} | {s['p90']} | {s['x_greedy']} |")
    L += ["", "| step | mean s |", "|---|---|"] + [f"| {s} | {v} |" for s, v in res["steps_mean_s"].items()]
    (out / "latency.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
