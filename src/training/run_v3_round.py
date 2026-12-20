"""Resumable orchestrator for the v3 training round (data -> train -> infer -> vote -> eval -> viz).

Dry-run by default: prints every command it would run. With --execute it runs one
MLX job per subprocess (so the 16 GB M1's unified memory is released between jobs)
and skips any step whose output already exists.

Example:
    PYTHONPATH=src .venv/bin/python -m training.run_v3_round                      # dry run
    PYTHONPATH=src .venv/bin/python -m training.run_v3_round --execute            # everything
    PYTHONPATH=src .venv/bin/python -m training.run_v3_round --execute --steps train infer --seeds 42
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml
from tqdm import tqdm

from utils.config import ROOT, load_config, resolve_path

TASK_SHORT = {"extraction": "ext", "qa": "qa", "summarization": "sum", "uncertainty": "unc"}


def _run(cmd: list[str], execute: bool) -> None:
    """Print and (optionally) run one subprocess with PYTHONPATH=src."""
    print(f"{'[EXEC]' if execute else '[DRY] '} {' '.join(cmd)}", flush=True)
    if not execute:
        return
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE", "1"))
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _done(path: str | Path) -> bool:
    p = resolve_path(path)
    st = p.with_suffix(".status.json")
    if not p.exists():
        return False
    if st.exists():
        try:
            return bool(json.loads(st.read_text()).get("executed"))
        except Exception:
            return False
    return True


def _infer_cfg(plan: dict, task: str) -> str:
    """Write a per-task inference YAML (training.inference expects a scalar max_tokens)."""
    base = load_config(plan["infer_config"])
    out = resolve_path(f"results/v3/resolved/infer_{task}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"model": base["model"], "temperature": base.get("temperature", 0.0), "max_tokens": int(base["max_tokens"][task])}), encoding="utf-8")
    return str(out.relative_to(ROOT))


def step_data(plan: dict, ex: bool) -> None:
    """Build v3 SFT data (CueTrim contexts + compact targets + balanced states)."""
    out = resolve_path(load_config(plan["data_config"])["output_dir"]) / "train.jsonl"
    if not out.exists():
        _run([sys.executable, "-m", "data.build_dataset_v3", "--config", plan["data_config"]], ex)


def step_prompts(plan: dict, ex: bool) -> None:
    """Build CueTrim evaluation prompts for each eval split."""
    pdir = load_config(plan["eval_config"])["prompts_dir"]
    for split in plan["eval_splits"]:
        if not resolve_path(f"{pdir}/{split}_ext_prompts.jsonl").exists():
            _run([sys.executable, "-m", "evaluation.eval_v3", "--config", plan["eval_config"], "--build-prompts", "--split", split], ex)


def step_rules(plan: dict, ex: bool) -> None:
    """Write the rule-extractor ('tool') reference predictions."""
    for split in plan["eval_splits"]:
        if not resolve_path(f"results/v3/preds/{split}_ext_rules_v2.jsonl").exists():
            _run([sys.executable, "-m", "evaluation.eval_v3", "--config", plan["eval_config"], "--rules-preds", "--split", split], ex)


def _train_finished(sft: dict) -> bool:
    """A seed is finished only when train_sft recorded a successful run (not just a checkpoint file)."""
    st = resolve_path(sft["result_dir"]) / "status.json"
    try:
        s = json.loads(st.read_text())
        return bool(s.get("executed")) and s.get("reason") == "completed"
    except Exception:
        return False


def _latest_checkpoint(adp: Path) -> tuple[int, Path | None]:
    """Highest NNNNNNN_adapters.safetensors in the adapter dir (iterations of the current part)."""
    best = (0, None)
    for p in adp.glob("[0-9]*_adapters.safetensors"):
        n = int(p.name.split("_")[0])
        if n > best[0]:
            best = (n, p)
    return best


def _cosine_lr(step: int, init: float, decay: int, end: float, warmup: int, warmup_init: float) -> float:
    """Learning rate of the warmup + cosine schedule at optimizer update `step` (matches mlx_lm)."""
    if step < warmup:
        return warmup_init + (init - warmup_init) * step / max(1, warmup)
    s = min(step - warmup, decay)
    return end + 0.5 * (init - end) * (1 + math.cos(math.pi * s / decay))


def _resume_config(sft_path: str, sft: dict, seed: int, tag: str | None = None) -> str | None:
    """Write a resume config continuing from the newest checkpoint, or None if there is none.

    Checkpoints of the crashed part are moved to ckpt_part{n}/ and progress is accumulated in
    resume_state.json, because mlx_lm restarts its iteration counter at 0 on resume. The LR schedule
    continues from where it stopped (no second warmup) and the shuffle seed changes so the resumed
    part does not replay the same first rows.
    """
    adp = resolve_path(sft["adapter_path"])
    rdir = resolve_path(sft["result_dir"])
    state_path = rdir / "resume_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done_iters": 0, "parts": 0}
    n_ckpt, ckpt = _latest_checkpoint(adp)
    if ckpt is None and state["done_iters"] == 0:
        return None
    if ckpt is not None:
        part_dir = adp / f"ckpt_part{state['parts']}"
        part_dir.mkdir(exist_ok=True)
        for p in adp.glob("[0-9]*_adapters.safetensors"):
            shutil.move(str(p), part_dir / p.name)
        state["done_iters"] += n_ckpt
        state["resume_file"] = str((part_dir / ckpt.name).relative_to(ROOT))
        state["parts"] += 1
        if (rdir / "train.log").exists():
            shutil.copy(rdir / "train.log", rdir / f"train_part{state['parts'] - 1}.log")
        state_path.write_text(json.dumps(state, indent=2))

    n_train = sum(1 for _ in open(resolve_path(sft["data"]) / "train.jsonl"))
    total = min(n_train * int(sft.get("epochs", 1)), int(sft.get("max_iters") or 10**9))
    remaining = total - state["done_iters"]
    if remaining <= 0:
        return None
    mlx = copy.deepcopy(sft["mlx"])
    accum = int(mlx.get("grad_accumulation_steps", 1))
    sched = mlx.get("lr_schedule")
    if sched and sched.get("name") == "cosine_decay":
        init, decay, end = sched["arguments"]
        lr_now = _cosine_lr(state["done_iters"] // accum, init, decay, end, int(sched.get("warmup", 0)), float(sched.get("warmup_init", 0.0)))
        left = max(1, decay + int(sched.get("warmup", 0)) - state["done_iters"] // accum)
        mlx["lr_schedule"] = {"name": "cosine_decay", "arguments": [lr_now, left, end]}
    mlx["resume_adapter_file"] = str(resolve_path(state["resume_file"]))
    mlx["seed"] = int(mlx.get("seed", seed)) + 1000 * state["parts"]
    cfg = dict(sft, mlx=mlx, max_iters=remaining)
    out = resolve_path(f"results/v3/resolved/sft_resume_{tag or f'seed{seed}'}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[resume] seed {seed}: {state['done_iters']}/{total} iters done, {remaining} left, from {state['resume_file']}", flush=True)
    return str(out.relative_to(ROOT))


def train_with_retries(sft_path: str, ex: bool, retries: int, seed: int, tag: str | None = None) -> None:
    """Train one SFT config; resume from the newest checkpoint and retry transient Metal crashes."""
    sft = load_config(sft_path)
    if _train_finished(sft):
        return
    for attempt in range(retries + 1):
        cfg_path = (_resume_config(sft_path, sft, seed, tag) if ex else None) or sft_path
        try:
            _run([sys.executable, "-m", "training.train_sft", "--config", cfg_path, "--execute"], ex)
            return
        except subprocess.CalledProcessError:
            if attempt == retries:
                raise
            print(f"[retry] {tag or f'seed {seed}'} training crashed (attempt {attempt + 1}/{retries}); resuming from last checkpoint in 30 s", flush=True)
            time.sleep(30)


def step_train(plan: dict, ex: bool, seeds: list[int]) -> None:
    """LoRA SFT for each seed (see train_with_retries)."""
    retries = int(plan.get("train_retries", 3))
    for seed in seeds:
        train_with_retries(plan["sft_config_pattern"].format(seed=seed), ex, retries, seed)


def step_infer(plan: dict, ex: bool, seeds: list[int]) -> None:
    """Greedy predictions for every seed x split x task."""
    pdir = load_config(plan["eval_config"])["prompts_dir"]
    jobs = [(s, sp, t) for s in seeds for sp in plan["eval_splits"] for t in TASK_SHORT]
    for seed, split, task in tqdm(jobs, desc="Greedy inference jobs", unit="job", disable=not ex):
        sh = TASK_SHORT[task]
        out = f"results/v3/preds/{split}_{sh}_v3_seed{seed}_greedy.jsonl"
        if _done(out):
            continue
        _run([sys.executable, "-m", "training.inference", "--config", _infer_cfg(plan, task), "--data", f"{pdir}/{split}_{sh}_prompts.jsonl",
              "--output", out, "--limit", str(plan.get("limit", 500)), "--adapter-path", plan["adapter_pattern"].format(seed=seed), "--execute"], ex)


def step_vote(plan: dict, ex: bool) -> None:
    """Self-consistency (k samples + greedy, verifier-weighted vote) for the chosen seeds/splits."""
    pdir = load_config(plan["eval_config"])["prompts_dir"]
    k = int(load_config(plan["vote_config"]).get("k", 5))
    for seed in plan.get("vote_seeds", [42]):
        for split in plan.get("vote_splits", ["final"]):
            for task, sh in TASK_SHORT.items():
                out = f"results/v3/preds/{split}_{sh}_v3_seed{seed}_vote{k}.jsonl"
                if _done(out):
                    continue
                cmd = [sys.executable, "-m", "training.self_consistency", "--config", plan["vote_config"], "--task", task,
                       "--data", f"{pdir}/{split}_{sh}_prompts.jsonl", "--output", out,
                       "--adapter-path", plan["adapter_pattern"].format(seed=seed), "--limit", str(plan.get("limit", 500)), "--execute"]
                if task == "extraction" and plan.get("vote_rules_voter"):
                    cmd.append("--rules-voter")
                _run(cmd, ex)


def step_eval(plan: dict, ex: bool) -> None:
    """Score v1/v2 (final only) + v3 systems with the v3 scorecard."""
    for split in plan["eval_splits"]:
        preset = "all" if split == "final" else "v3"
        _run([sys.executable, "-m", "evaluation.eval_v3", "--config", plan["eval_config"], "--preset", preset, "--split", split], ex)


def step_viz(plan: dict, ex: bool) -> None:
    """Figures: scorecard bars, per-field heatmap, confusion matrices, embedding maps, risk-coverage."""
    _run([sys.executable, "-m", "evaluation.visualize_v3", "--config", plan["eval_config"], "--scorecard", "results/v3/eval/all_final/scorecard.json"], ex)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the v3 training round.")
    parser.add_argument("--plan", default="configs/v3/round_v3.yaml")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--steps", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    args = parser.parse_args()
    plan = load_config(args.plan)
    steps = args.steps or plan["steps"]
    seeds = args.seeds or plan["seeds"]
    table = {
        "data": lambda: step_data(plan, args.execute),
        "prompts": lambda: step_prompts(plan, args.execute),
        "rules": lambda: step_rules(plan, args.execute),
        "train": lambda: step_train(plan, args.execute, seeds),
        "infer": lambda: step_infer(plan, args.execute, seeds),
        "vote": lambda: step_vote(plan, args.execute),
        "eval": lambda: step_eval(plan, args.execute),
        "viz": lambda: step_viz(plan, args.execute),
    }
    for name in steps:
        print(f"=== step: {name} ===", flush=True)
        table[name]()


if __name__ == "__main__":
    main()
