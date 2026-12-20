"""DCLM-style data ablation: fixed recipe, short proxy runs, rank data variants on dev.

DataComp-LM's protocol: hold the model, recipe and compute fixed, change only the training
data, and rank candidate datasets with cheap small-scale runs (rankings transfer to scale).
Here every variant is trained with the identical v3 seed-42 recipe for `proxy.max_iters`
iterations, decoded greedily on the TCGA-242 dev half, and scored with eval_v3. The ranking
uses one "core score" = mean of the four headline metrics. The final half is not touched
until `--full <variant>` trains the winner at the full budget.

Steps (resumable; finished adapters and prediction files are skipped):
  configs : write one SFT config per variant (results/v3/ablation/configs/)
  train   : proxy LoRA runs (auto-resume + retry on Metal crashes)
  infer   : greedy dev predictions for the 4 tasks
  eval    : dev scorecard + core-score ranking (results/v3/ablation/ablation_dev.md)

Example:
    PYTHONPATH=src .venv/bin/python -m training.run_data_ablation                        # dry run
    PYTHONPATH=src .venv/bin/python -m training.run_data_ablation --execute              # all variants
    PYTHONPATH=src .venv/bin/python -m training.run_data_ablation --execute --variants lq70 random70
    PYTHONPATH=src .venv/bin/python -m training.run_data_ablation --execute --full lq70  # winner, full budget, dev+final
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

from training.run_v3_round import TASK_SHORT, _done, _infer_cfg, _run, train_with_retries
from utils.config import ROOT, load_config, resolve_path
from utils.logging import write_json

CORE = ["Extraction F1 (verified)", "QA balanced acc", "Summary fact F1", "Uncertainty macro-F1"]


def variant_sft_config(plan: dict, name: str, full: bool = False) -> str:
    """Write the SFT config for one variant: base recipe + variant data + proxy (or full) budget."""
    base = load_config(plan["base_sft_config"])
    cfg = copy.deepcopy(base)
    tag = f"{name}_full" if full else name
    cfg.update({
        "experiment": f"v3_ablation_{tag}",
        "data": f"{plan['variants_dir']}/{name}",
        "adapter_path": f"adapters/v3/ablation/{tag}",
        "result_dir": f"results/v3/runs/ablation_{tag}",
    })
    budget = plan["full"] if full else plan["proxy"]
    cfg["epochs"] = int(budget.get("epochs", 1))
    cfg["max_iters"] = int(budget["max_iters"])
    mlx = cfg["mlx"]
    accum = int(mlx.get("grad_accumulation_steps", 1))
    updates = max(1, cfg["max_iters"] // accum)
    warm = int(budget.get("warmup_updates", 25))
    if mlx.get("lr_schedule", {}).get("name") == "cosine_decay":
        init, _decay, end = mlx["lr_schedule"]["arguments"]
        mlx["lr_schedule"] = {"name": "cosine_decay", "warmup": warm, "warmup_init": mlx["lr_schedule"].get("warmup_init", 1e-7),
                              "arguments": [init, max(1, updates - warm), end]}
    mlx["save_every"] = int(budget.get("save_every", 250))
    mlx["steps_per_eval"] = int(budget.get("steps_per_eval", 250))
    mlx["seed"] = int(plan.get("seed", 42))
    out = resolve_path(f"{plan['out_dir']}/configs/sft_{tag}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(out.relative_to(ROOT))


def system_paths(plan: dict, tag: str, split: str) -> dict[str, str]:
    """Prediction file per task for one variant on one split."""
    return {t: f"{plan['out_dir']}/preds/{split}_{sh}_{tag}.jsonl" for t, sh in TASK_SHORT.items()}


def infer_variant(plan: dict, tag: str, split: str, ex: bool) -> None:
    """Greedy predictions for the 4 tasks of one trained variant."""
    pdir = load_config(plan["eval_config"])["prompts_dir"]
    for task, out in system_paths(plan, tag, split).items():
        if _done(out):
            continue
        _run([sys.executable, "-m", "training.inference", "--config", _infer_cfg(plan, task),
              "--data", f"{pdir}/{split}_{TASK_SHORT[task]}_prompts.jsonl", "--output", out,
              "--limit", str(plan.get("limit", 500)), "--adapter-path", f"adapters/v3/ablation/{tag}", "--execute"], ex)


def core_score(row: dict) -> float | None:
    """Mean of the four headline metrics (the single number used to rank variants)."""
    from evaluation.eval_v3 import HEADLINES

    get = {label: (task, fn) for label, task, _d, fn in HEADLINES}
    vals = []
    for label in CORE:
        task, fn = get[label]
        try:
            vals.append(float(fn(row[task])))
        except (KeyError, TypeError, ValueError):
            return None
    return round(sum(vals) / len(vals), 4)


def evaluate(plan: dict, tags: list[str], split: str, name: str) -> dict:
    """Score variants + reference systems on `split`; write scorecard and a ranked table."""
    from evaluation.eval_v3 import HEADLINES, score_systems, write_scorecard_md

    eval_cfg = load_config(plan["eval_config"])
    systems = {t: system_paths(plan, t, split) for t in tags if all(resolve_path(p).exists() for p in system_paths(plan, t, split).values())}
    for ref, paths in (plan.get("reference_systems") or {}).items():
        resolved = {t: p.format(split=split) for t, p in paths.items()}
        if all(resolve_path(p).exists() for p in resolved.values()):
            systems[ref] = resolved
    card = score_systems(eval_cfg, split, systems)
    out = resolve_path(plan["out_dir"])
    write_json(out / f"{name}_scorecard.json", {"split": split, "systems": card})
    write_scorecard_md(card, out / f"{name}_scorecard.md", split, [f"Data ablation ({name}); proxy budget {plan['proxy']['max_iters']} iters unless tagged _full."])
    get = {label: (task, fn) for label, task, _d, fn in HEADLINES}
    rows = []
    for sys_name, r in card.items():
        cells = []
        for label in CORE:
            task, fn = get[label]
            try:
                cells.append(f"{float(fn(r[task])):.3f}")
            except (KeyError, TypeError, ValueError):
                cells.append("-")
        rows.append((core_score(r), sys_name, cells))
    rows.sort(key=lambda x: -(x[0] if x[0] is not None else -1))
    lines = [f"# Data ablation ranking ({split})", "", "| rank | system | core score | " + " | ".join(CORE) + " |", "|---|---|---:|" + "---:|" * len(CORE)]
    for i, (cs, sys_name, cells) in enumerate(rows, 1):
        lines.append(f"| {i} | {sys_name} | {cs if cs is not None else '-'} | " + " | ".join(cells) + " |")
    lines += ["", "Core score = mean of the four headline metrics. Proxy runs share recipe, seed, compute and dev prompts;",
              "differences under ~0.02 are within seed noise (v3 full-run seed spread on dev was about 0.02-0.04 per metric)."]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLM-style data ablation with proxy runs.")
    parser.add_argument("--plan", default="configs/v3/data_ablation.yaml")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--steps", nargs="*", default=["configs", "train", "infer", "eval"])
    parser.add_argument("--full", default=None, help="Train this variant at the full budget and score it on dev + final.")
    args = parser.parse_args()
    plan = load_config(args.plan)
    retries = int(plan.get("train_retries", 3))
    seed = int(plan.get("seed", 42))

    if args.full:
        tag = f"{args.full}_full"
        cfg_path = variant_sft_config(plan, args.full, full=True)
        train_with_retries(cfg_path, args.execute, retries, seed, tag=f"ablation_{tag}")
        for split in ("dev", "final"):
            infer_variant(plan, tag, split, args.execute)
            if args.execute:
                evaluate(plan, [tag], split, f"full_{args.full}_{split}")
        return

    names = args.variants or plan["variants"]
    cfgs = {}
    if "configs" in args.steps or "train" in args.steps:
        cfgs = {n: variant_sft_config(plan, n) for n in names}
        print(f"configs: {json.dumps(cfgs, indent=1)}")
    if "train" in args.steps:
        for n in tqdm(names, desc="Proxy training", unit="variant", disable=not args.execute):
            train_with_retries(cfgs[n], args.execute, retries, seed, tag=f"ablation_{n}")
    if "infer" in args.steps:
        for n in tqdm(names, desc="Dev inference", unit="variant", disable=not args.execute):
            infer_variant(plan, n, plan.get("eval_split", "dev"), args.execute)
    if "eval" in args.steps:
        if args.execute:
            evaluate(plan, names, plan.get("eval_split", "dev"), "ablation_dev")
        else:
            print("[DRY]  evaluate variants on dev ->", f"{plan['out_dir']}/ablation_dev.md")


if __name__ == "__main__":
    main()
