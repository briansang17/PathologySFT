"""Self-consistency (majority voting) inference with verifier-weighted votes.

Instead of one greedy answer, sample k answers at temperature T (one batched MLX
call per prompt) and aggregate:

  * extraction: per-field vote over (status, normalized value). Each vote is
    weighted by the deterministic verifier: verified quote = 1.0, unverifiable =
    0.5, rejected (quote not in context / wrong polarity / wrong number) = 0.0,
    "unknown" = abstain weight. Optional extra voter: the rule extractor (tool).
    If the winning claim's share < `min_agreement`, the field becomes unknown
    (selective prediction: answer only when the samples agree).
  * qa / uncertainty: vote over the status (+ normalized answer); grounded votes
    count more.
  * summarization: minimum-Bayes-risk pick, i.e. the sample most similar to the
    others (the "consensus" summary).

Every output row stores `samples` and per-field `agreement`, so the evaluator can
draw a risk-coverage curve (accuracy vs. fraction of answers kept).

Example:
    PYTHONPATH=src .venv/bin/python -m training.self_consistency --config configs/v3/self_consistency.yaml \
        --task extraction --data results/v3/prompts/final_ext_prompts.jsonl \
        --output results/v3/preds/final_ext_v3_seed42_vote5.jsonl --adapter-path adapters/v3/multitask_seed42 --execute
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from data.compact_targets import COMPACT_FIELDS, looks_compact, parse_compact, render_compact
from evaluation.common import parse_json_object
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from utils.logging import write_json
from utils.version import PROJECT_VERSION


def _context_of(prompt: str) -> str:
    return prompt.split("Report:\n", 1)[-1]


def _squash(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def _value_key(field: str, cand: dict) -> tuple[str, str]:
    """Vote key: status plus a normalized value (sizes rounded to 1 mm)."""
    status = str(cand.get("status") or "unknown")
    if status == "unknown":
        return ("unknown", "")
    val = cand.get("value")
    if field == "tumor_size" and val is not None:
        try:
            val = f"{round(float(val), 1)}"
        except (TypeError, ValueError):
            pass
    return (status, _squash(val))


def _parse_samples_extraction(texts: list[str]) -> list[dict[str, dict] | None]:
    """Parse each sampled output (compact or JSON) into a per-field payload."""
    out = []
    for t in texts:
        if looks_compact(t):
            payload, _ = parse_compact(t)
        else:
            parsed, err = parse_json_object(t)
            payload = parsed if not err and isinstance(parsed, dict) else None
        out.append(payload)
    return out


def vote_extraction(texts: list[str], context: str, cfg: dict) -> tuple[str, dict[str, float]]:
    """Verifier-weighted per-field majority vote. Returns (compact output, agreement per field)."""
    from verification.verifier import verify_field_extraction

    w = cfg.get("weights") or {}
    w_ver, w_unv, w_rej, w_abs = float(w.get("verified", 1.0)), float(w.get("unverifiable", 0.5)), float(w.get("rejected", 0.0)), float(w.get("abstain", 1.0))
    payloads = _parse_samples_extraction(texts)
    voters: list[tuple[dict, float]] = [(p, 1.0) for p in payloads if p]
    if cfg.get("rules_voter"):
        from data.extract import normalize_report_text
        from data.extract_v2 import extract_report_v2, to_v1_payload

        voters.append((to_v1_payload(extract_report_v2(normalize_report_text(context))), float(cfg.get("rules_weight", 1.0))))

    final: dict[str, Any] = {}
    agreement: dict[str, float] = {}
    for f in COMPACT_FIELDS:
        tally: dict[tuple[str, str], float] = defaultdict(float)
        best_cand: dict[tuple[str, str], tuple[float, dict]] = {}
        for payload, voter_w in voters:
            cand = payload.get(f) if isinstance(payload.get(f), dict) else {"status": "unknown"}
            key = _value_key(f, cand)
            if key[0] == "unknown":
                weight = w_abs
            else:
                ver = verify_field_extraction(f, cand, context)
                weight = {"verified": w_ver, "unverifiable": w_unv}.get(ver.verifier_status, w_rej)
            weight *= voter_w
            tally[key] += weight
            if key not in best_cand or weight > best_cand[key][0]:
                best_cand[key] = (weight, cand)
        total = sum(tally.values())
        if not tally or total <= 0:
            final[f] = {"status": "unknown", "value": None, "evidence": None}
            agreement[f] = 0.0
            continue
        key, score = max(tally.items(), key=lambda kv: kv[1])
        share = score / total
        agreement[f] = round(share, 3)
        if key[0] != "unknown" and share < float(cfg.get("min_agreement", 0.5)):
            final[f] = {"status": "unknown", "value": None, "evidence": None}
            continue
        final[f] = best_cand[key][1]
    return render_compact(final), agreement


def vote_label(texts: list[str], context: str, label_key: str) -> tuple[str, float]:
    """Majority vote for QA (`status`) or uncertainty (`documentation_state`) JSON outputs."""
    tally: dict[tuple[str, str], float] = defaultdict(float)
    rep: dict[tuple[str, str], str] = {}
    ctx = _squash(context)
    for t in texts:
        parsed, err = parse_json_object(t)
        if err or not isinstance(parsed, dict):
            continue
        label = str(parsed.get(label_key) or "")
        ans = _squash(parsed.get("answer"))[:24] if label_key == "status" and label == "explicit" else ""
        quote = _squash(parsed.get("quotation"))
        grounded = bool(quote) and quote in ctx
        weight = 1.0 if (label == "not_mentioned" or grounded) else 0.5
        key = (label, ans)
        tally[key] += weight
        rep.setdefault(key, t)
    if not tally:
        return (texts[0] if texts else ""), 0.0
    key, score = max(tally.items(), key=lambda kv: kv[1])
    return rep[key], round(score / sum(tally.values()), 3)


def mbr_summary(texts: list[str]) -> tuple[str, float]:
    """Pick the summary with the highest mean Jaccard similarity to the other samples."""
    sets = [set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", t.lower())) for t in texts]
    if len(texts) <= 1:
        return (texts[0] if texts else ""), 1.0
    best, best_score = 0, -1.0
    for i, si in enumerate(sets):
        sims = [len(si & sj) / max(1, len(si | sj)) for j, sj in enumerate(sets) if j != i]
        score = sum(sims) / len(sims)
        if score > best_score:
            best, best_score = i, score
    return texts[best], round(best_score, 3)


def _sample_k(model, tokenizer, prompt_ids: list[int], k: int, max_tokens: int, temp: float, top_p: float) -> list[str]:
    """k samples for one prompt in a single batched MLX call (falls back to a loop)."""
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=temp, top_p=top_p)
    try:
        from mlx_lm import batch_generate

        resp = batch_generate(model, tokenizer, [list(prompt_ids)] * k, max_tokens=max_tokens, sampler=sampler)
        return list(resp.texts)
    except Exception:
        return [generate(model, tokenizer, prompt=prompt_ids, max_tokens=max_tokens, sampler=sampler, verbose=False) for _ in range(k)]


def run_self_consistency(cfg: dict, task: str, data_path: Path, out_path: Path, adapter_path: str | None, limit: int, execute: bool) -> dict:
    """Generate k samples (+ optional greedy) per prompt, aggregate, and write evaluator-ready rows."""
    tcfg = (cfg.get("tasks") or {}).get(task, {})
    k = int(tcfg.get("k", cfg.get("k", 5)))
    status: dict[str, Any] = {"project_version": PROJECT_VERSION, "executed": False, "task": task, "k": k, "adapter_path": adapter_path, "config": cfg}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not execute:
        status["reason"] = "dry_run"
        write_json(out_path.with_suffix(".status.json"), status)
        return status

    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(cfg["model"], adapter_path=adapter_path) if adapter_path else load(cfg["model"])
    greedy = make_sampler(temp=0.0)
    done = {json.loads(l)["report_id"] for l in out_path.open()} if out_path.exists() and cfg.get("resume", True) else set()
    rows = [r for r in iter_jsonl(data_path)][:limit]
    with out_path.open("a", encoding="utf-8") as fh:
        for i, rec in enumerate(tqdm(rows, desc=f"Self-consistency {task} (k={k})", unit="prompt")):
            if rec["report_id"] in done:
                continue
            mx.random.seed(int(cfg.get("seed", 42)) + i)
            ids = tokenizer.apply_chat_template([{"role": "user", "content": rec["prompt"]}], add_generation_prompt=True, return_dict=False)
            max_tokens = int(tcfg.get("max_tokens", 256))
            samples = _sample_k(model, tokenizer, ids, k, max_tokens, float(cfg.get("temperature", 0.7)), float(cfg.get("top_p", 0.95)))
            if cfg.get("include_greedy", True):
                samples = [generate(model, tokenizer, prompt=ids, max_tokens=max_tokens, sampler=greedy, verbose=False)] + samples
            ctx = _context_of(rec["prompt"])
            agreement: Any
            if task == "extraction":
                output, agreement = vote_extraction(samples, ctx, cfg)
            elif task == "qa":
                output, agreement = vote_label(samples, ctx, "status")
            elif task == "uncertainty":
                output, agreement = vote_label(samples, ctx, "documentation_state")
            else:
                output, agreement = mbr_summary(samples)
            fh.write(json.dumps({**{k_: rec.get(k_) for k_ in ("report_id", "task", "patient_id", "reference")}, "prompt": rec["prompt"],
                                 "output": output, "agreement": agreement, "samples": samples}, ensure_ascii=False) + "\n")
            fh.flush()
    status.update({"executed": True, "written": len(rows), "output": str(out_path)})
    write_json(out_path.with_suffix(".status.json"), status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-consistency / majority-vote inference (MLX).")
    parser.add_argument("--config", default="configs/v3/self_consistency.yaml")
    parser.add_argument("--task", required=True, choices=["extraction", "qa", "summarization", "uncertainty"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--rules-voter", action="store_true", help="Add the deterministic rule extractor as one extra voter.")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.rules_voter:
        cfg["rules_voter"] = True
    st = run_self_consistency(cfg, args.task, resolve_path(args.data), resolve_path(args.output), args.adapter_path, args.limit, args.execute)
    print(json.dumps({"executed": st["executed"], "reason": st.get("reason"), "written": st.get("written")}))


if __name__ == "__main__":
    main()
