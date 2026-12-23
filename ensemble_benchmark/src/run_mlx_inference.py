"""Resumable MLX-LM strict-JSON inference runner for PathologySFT ensemble benchmark.

Saves EVERY raw generation along with:
  - report_id, patient_id, split
  - model_key, hf_id, adapter_path, model_type (base vs sft)
  - prompt_id, prompt_sha256
  - seed, temperature, top_p, max_tokens
  - latency_sec, prompt_tokens, completion_tokens, total_tokens
  - git_commit, timestamp_utc
  - raw_output, json_valid, parse_error

Requires Metal GPU on Apple Silicon (run outside sandbox if sandbox blocks Metal).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ensemble_benchmark.src.normalize import parse_strict_json
from ensemble_benchmark.src.prompts import PROMPTS
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split
from retrieval.cue_trim import cue_trim
from ensemble_benchmark.src.prompts import SCORED_FIELDS


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _load_done_keys(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with out_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(str(rec["report_id"]))
            except Exception:
                continue
    return done


def _format_chat(tokenizer: Any, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model-type", choices=["base", "sft"], required=True)
    ap.add_argument("--split", choices=["dev", "final"], default="dev")
    ap.add_argument("--prompt-id", choices=list(PROMPTS.keys()), default="P1")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=450)
    ap.add_argument("--max-chars", type=int, default=2200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_done_keys(out_path)

    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    split_cases = sorted(filter_cases_by_split(cases, split, args.split), key=lambda x: x["report_id"])
    if args.limit is not None:
        split_cases = split_cases[: args.limit]
    todo = [c for c in split_cases if c["report_id"] not in done_ids]

    print(f"[{args.model_key}] split={args.split} prompt={args.prompt_id} temp={args.temperature} seed={args.seed} todo={len(todo)}/{len(split_cases)}")
    if not todo:
        print("Nothing to do (all records already written).")
        return

    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(args.seed)
    load_kwargs: dict[str, Any] = {}
    if args.adapter:
        load_kwargs["adapter_path"] = str(ROOT / args.adapter) if not Path(args.adapter).is_absolute() else args.adapter
    model, tokenizer = load(args.hf_id, **load_kwargs)
    sampler = make_sampler(temp=args.temperature, top_p=args.top_p) if args.temperature > 0 else make_sampler(temp=0.0)
    prompt_tmpl = PROMPTS[args.prompt_id]
    commit = _git_commit()

    with out_path.open("a") as f:
        for idx, case in enumerate(todo, start=1):
            ctx = cue_trim(case["text"], SCORED_FIELDS, max_chars=args.max_chars, field_coverage_k=1).context
            user_prompt = prompt_tmpl.render(ctx)
            full_prompt = _format_chat(tokenizer, user_prompt)
            prompt_sha = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()
            prompt_tokens = len(tokenizer.encode(full_prompt))

            mx.random.seed(args.seed + idx)
            t0 = time.perf_counter()
            raw_output = generate(
                model,
                tokenizer,
                prompt=full_prompt,
                max_tokens=args.max_tokens,
                sampler=sampler,
                verbose=False,
            )
            latency_sec = time.perf_counter() - t0
            comp_tokens = len(tokenizer.encode(raw_output))
            ok, _, parse_err = parse_strict_json(raw_output)

            rec = {
                "report_id": case["report_id"],
                "patient_id": case["patient_id"],
                "split": args.split,
                "model_key": args.model_key,
                "hf_id": args.hf_id,
                "adapter_path": args.adapter,
                "model_type": args.model_type,
                "prompt_id": args.prompt_id,
                "prompt_sha256": prompt_sha,
                "seed": args.seed + idx,
                "base_seed": args.seed,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "max_chars": args.max_chars,
                "latency_sec": round(latency_sec, 4),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "total_tokens": prompt_tokens + comp_tokens,
                "json_valid": ok,
                "parse_error": parse_err,
                "git_commit": commit,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "raw_output": raw_output,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if idx % 20 == 0 or idx == len(todo):
                print(f"  {idx}/{len(todo)} done (last={latency_sec:.2f}s, valid={ok})")


if __name__ == "__main__":
    main()
