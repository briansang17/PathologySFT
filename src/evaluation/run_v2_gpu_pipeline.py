"""Resumable sequential GPU (MLX) & evaluation runner for Stages 3, 4, and 5.

Always runs ONE MLX training or inference job per subprocess so unified memory on
the 16 GB Apple M1 resets cleanly between runs. Never runs DPO. Supports `--dry-run`
(default) so CPU-only preparation can validate the full job queue without touching GPU.

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.run_v2_gpu_pipeline --stage all --dry-run
    PYTHONPATH=src .venv/bin/python -m evaluation.run_v2_gpu_pipeline --stage 3 --execute
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from utils.config import ROOT, load_config, resolve_path


def _run(cmd: list[str], execute: bool, env_extra: dict[str, str] | None = None) -> None:
    printable = " ".join(cmd)
    print(f"{'[EXEC]' if execute else '[DRY] '} {printable}", flush=True)
    if not execute:
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    if env_extra:
        env.update(env_extra)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _needs_adapter(adapter_dir: Path) -> bool:
    return not (adapter_dir / "adapters.safetensors").exists()


def _needs_preds(out_jsonl: Path) -> bool:
    status_path = out_jsonl.with_suffix(".status.json")
    if not out_jsonl.exists() or not status_path.exists():
        return True
    try:
        st = json.loads(status_path.read_text(encoding="utf-8"))
        return not bool(st.get("executed"))
    except Exception:
        return True


def _sft_cmd(cfg_path: str) -> list[str]:
    return [sys.executable, "-m", "training.train_sft", "--config", cfg_path, "--execute"]


def _infer_cmd(infer_cfg: str, data_path: str, out_path: str, adapter_path: str | None = None, limit: int = 500) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "training.inference",
        "--config",
        infer_cfg,
        "--data",
        data_path,
        "--output",
        out_path,
        "--limit",
        str(limit),
        "--execute",
    ]
    if adapter_path:
        cmd.extend(["--adapter-path", adapter_path])
    return cmd


def _stage3_winner() -> tuple[str, str, str]:
    """Return (winner_name, adapter_path, data_dir) from filtering_ablation.json if available."""
    ab_path = resolve_path("results/v2/stage3/filtering_ablation.json")
    if not ab_path.exists():
        return ("filter_weighted", "adapters/v2/stage3_filter_weighted", "data/processed/v2/stage3_filter_weighted")
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    syss = ab.get("systems") or {}
    fn = syss.get("filter_none") or {}
    fw = syss.get("filter_weighted") or {}
    fn_cov = float((fn.get("gold_metrics") or {}).get("fact_coverage", 0.0))
    fw_cov = float((fw.get("gold_metrics") or {}).get("fact_coverage", 0.0))
    fn_uns = float((fn.get("gold_metrics") or {}).get("unsupported_number_rate", 1.0))
    fw_uns = float((fw.get("gold_metrics") or {}).get("unsupported_number_rate", 1.0))
    # Weighted wins unless it drops coverage meaningfully (>0.01) or raises unsupported rate
    if fw_cov >= fn_cov - 0.01 and fw_uns <= fn_uns + 0.005:
        return ("filter_weighted", "adapters/v2/stage3_filter_weighted", "data/processed/v2/stage3_filter_weighted")
    return ("filter_none", "adapters/v2/stage3_filter_none", "data/processed/v2/stage3_filter_none")


def run_stage3(execute: bool) -> None:
    print("=== STAGE 3: Quality Filtering Ablation ===")
    cfgs = ["configs/v2/sft_stage3_filter_none.yaml", "configs/v2/sft_stage3_filter_weighted.yaml"]
    if resolve_path("configs/v2/sft_stage3_filter_current_ceoa.yaml").exists():
        cfgs.append("configs/v2/sft_stage3_filter_current_ceoa.yaml")
    for cfg in cfgs:
        loaded = load_config(resolve_path(cfg))
        if _needs_adapter(resolve_path(loaded["adapter_path"])):
            _run(_sft_cmd(cfg), execute)

    models = [
        ("gemma_base", None),
        ("e1_gemma3_ceoa", "adapters/e1_gemma3_ceoa"),
        ("filter_none", "adapters/v2/stage3_filter_none"),
        ("filter_weighted", "adapters/v2/stage3_filter_weighted"),
    ]
    if resolve_path("configs/v2/sft_stage3_filter_current_ceoa.yaml").exists():
        models.append(("filter_current_ceoa", "adapters/v2/stage3_filter_current_ceoa"))

    audit_pairs: list[str] = []
    for name, adapter in models:
        out_jsonl = f"results/v2/stage3/dev_sum_{name}.jsonl"
        audit_pairs.append(f"{name}={out_jsonl}")
        if _needs_preds(resolve_path(out_jsonl)):
            _run(_infer_cmd("configs/v2/infer_summary.yaml", "results/v2/stage4/dev_sum_prompts.jsonl", out_jsonl, adapter, 500), execute)

    ceoa_py = str(ROOT / "clinical-evidence-omission-auditor/.venv/bin/python")
    if execute or not resolve_path("results/v2/stage3/ceoa_dev_summaries.jsonl").exists():
        _run(
            [
                ceoa_py,
                "-m",
                "filtering.filter_v2",
                "--audit-preds",
                *audit_pairs,
                "--audit-split",
                "dev",
                "--audit-output",
                "results/v2/stage3/ceoa_dev_summaries.jsonl",
            ],
            execute,
        )
    _run([sys.executable, "-m", "evaluation.stage3_eval"], execute)


def run_stage4(execute: bool) -> None:
    print("=== STAGE 4: Task Mix & Task-Specific Adapters (Budget A & B) ===")
    winner_name, winner_adapter, winner_data = _stage3_winner()
    apply_filter = winner_name == "filter_weighted"

    if execute:
        prep_cmd = [sys.executable, "-m", "evaluation.stage4_runner", "--prep-40-25"]
        if apply_filter:
            prep_cmd.append("--apply-filter")
        _run(prep_cmd, True)
    else:
        _run([sys.executable, "-m", "evaluation.stage4_runner", "--prep-40-25", "--apply-filter"], False)

    # Ensure 40/25/20/15 SFT config exists then train
    if _needs_adapter(resolve_path("adapters/v2/stage4_multitask_40_25_20_15")):
        _run(_sft_cmd("configs/v2/sft_stage4_multitask_40_25_20_15.yaml"), execute)

    # Generate dev predictions for baselines & both mixes
    task_cfgs = [
        ("ext", "configs/v2/infer_extraction.yaml", "results/v2/stage4/dev_ext_prompts.jsonl"),
        ("qa", "configs/v2/infer_qa_unc.yaml", "results/v2/stage4/dev_qa_prompts.jsonl"),
        ("sum", "configs/v2/infer_summary.yaml", "results/v2/stage4/dev_sum_prompts.jsonl"),
        ("unc", "configs/v2/infer_qa_unc.yaml", "results/v2/stage4/dev_unc_prompts.jsonl"),
    ]
    mix_models = [
        ("gemma_base", None),
        ("e1_gemma3_ceoa", "adapters/e1_gemma3_ceoa"),
        ("mix_30_20_35_15", winner_adapter),
        ("mix_40_25_20_15", "adapters/v2/stage4_multitask_40_25_20_15"),
    ]
    for m_name, adapter in mix_models:
        for t_short, icfg, ppath in task_cfgs:
            # Reuse Stage 3 dev summaries where already generated
            if t_short == "sum" and m_name in {"gemma_base", "e1_gemma3_ceoa"}:
                s3_sum = resolve_path(f"results/v2/stage3/dev_sum_{m_name}.jsonl")
                dst_sum = resolve_path(f"results/v2/stage4/dev_{t_short}_{m_name}.jsonl")
                if execute and s3_sum.exists() and not dst_sum.exists():
                    dst_sum.write_text(s3_sum.read_text(encoding="utf-8"), encoding="utf-8")
                    if s3_sum.with_suffix(".status.json").exists():
                        dst_sum.with_suffix(".status.json").write_text(s3_sum.with_suffix(".status.json").read_text(encoding="utf-8"), encoding="utf-8")
                elif s3_sum.exists():
                    continue
            if t_short == "sum" and m_name == "mix_30_20_35_15":
                s3_w = resolve_path(f"results/v2/stage3/dev_sum_{winner_name}.jsonl")
                dst_w = resolve_path(f"results/v2/stage4/dev_sum_{m_name}.jsonl")
                if execute and s3_w.exists() and not dst_w.exists():
                    dst_w.write_text(s3_w.read_text(encoding="utf-8"), encoding="utf-8")
                    if s3_w.with_suffix(".status.json").exists():
                        dst_w.with_suffix(".status.json").write_text(s3_w.with_suffix(".status.json").read_text(encoding="utf-8"), encoding="utf-8")
                elif s3_w.exists():
                    continue
            out_p = f"results/v2/stage4/dev_{t_short}_{m_name}.jsonl"
            if _needs_preds(resolve_path(out_p)):
                _run(_infer_cmd(icfg, ppath, out_p, adapter, 500), execute)

    # Score task mix comparison
    if execute:
        from evaluation.stage4_runner import score_task_mix_comparison, write_stage4_sft_configs

        mix_cmp = score_task_mix_comparison(
            mix_30_paths={
                "extraction": "results/v2/stage4/dev_ext_mix_30_20_35_15.jsonl",
                "qa": "results/v2/stage4/dev_qa_mix_30_20_35_15.jsonl",
                "summarization": "results/v2/stage4/dev_sum_mix_30_20_35_15.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_mix_30_20_35_15.jsonl",
            },
            mix_40_paths={
                "extraction": "results/v2/stage4/dev_ext_mix_40_25_20_15.jsonl",
                "qa": "results/v2/stage4/dev_qa_mix_40_25_20_15.jsonl",
                "summarization": "results/v2/stage4/dev_sum_mix_40_25_20_15.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_mix_40_25_20_15.jsonl",
            },
            base_paths={
                "extraction": "results/v2/stage4/dev_ext_gemma_base.jsonl",
                "qa": "results/v2/stage4/dev_qa_gemma_base.jsonl",
                "summarization": "results/v2/stage4/dev_sum_gemma_base.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_gemma_base.jsonl",
            },
            legacy_paths={
                "extraction": "results/v2/stage4/dev_ext_e1_gemma3_ceoa.jsonl",
                "qa": "results/v2/stage4/dev_qa_e1_gemma3_ceoa.jsonl",
                "summarization": "results/v2/stage4/dev_sum_e1_gemma3_ceoa.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_e1_gemma3_ceoa.jsonl",
            },
            split_path=resolve_path("data/splits/tcga242_split_v1.json"),
            eval_cfg_path=resolve_path("configs/eval.yaml"),
            out_dir=resolve_path("results/v2/stage4"),
        )
        winning_mix = mix_cmp["winning_mix"]
        _run(
            [sys.executable, "-m", "evaluation.stage4_runner", "--prep-winning-tasks", winner_data, "--winning-mix", winning_mix],
            True,
        )
    else:
        winning_mix = "30_20_35_15"
        _run([sys.executable, "-m", "evaluation.stage4_runner", "--prep-winning-tasks", winner_data, "--winning-mix", winning_mix], False)

    # Train Budget A & Budget B adapters sequentially + evaluate on own task
    for budget in ("a", "b"):
        for task, (t_short, icfg, ppath) in zip(
            ("extraction", "qa", "summarization", "uncertainty"), task_cfgs
        ):
            cfg_p = f"configs/v2/sft_stage4_{task}_budget_{budget}.yaml"
            adp_p = f"adapters/v2/stage4_{task}_budget_{budget}"
            if _needs_adapter(resolve_path(adp_p)):
                _run(_sft_cmd(cfg_p), execute)
            out_p = f"results/v2/stage4/dev_{t_short}_budget_{budget}.jsonl"
            if _needs_preds(resolve_path(out_p)):
                _run(_infer_cmd(icfg, ppath, out_p, adp_p, 500), execute)

    if execute:
        from evaluation.stage4_runner import score_stage4_adapter_comparison

        mt_tag = "mix_30_20_35_15" if winning_mix == "30_20_35_15" else "mix_40_25_20_15"
        mt_adp = winner_adapter if winning_mix == "30_20_35_15" else "adapters/v2/stage4_multitask_40_25_20_15"
        score_stage4_adapter_comparison(
            winning_mix=winning_mix,
            winning_multitask_adapter=mt_adp,
            multitask_paths={
                "extraction": f"results/v2/stage4/dev_ext_{mt_tag}.jsonl",
                "qa": f"results/v2/stage4/dev_qa_{mt_tag}.jsonl",
                "summarization": f"results/v2/stage4/dev_sum_{mt_tag}.jsonl",
                "uncertainty": f"results/v2/stage4/dev_unc_{mt_tag}.jsonl",
            },
            budget_a_paths={
                "extraction": "results/v2/stage4/dev_ext_budget_a.jsonl",
                "qa": "results/v2/stage4/dev_qa_budget_a.jsonl",
                "summarization": "results/v2/stage4/dev_sum_budget_a.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_budget_a.jsonl",
            },
            budget_b_paths={
                "extraction": "results/v2/stage4/dev_ext_budget_b.jsonl",
                "qa": "results/v2/stage4/dev_qa_budget_b.jsonl",
                "summarization": "results/v2/stage4/dev_sum_budget_b.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_budget_b.jsonl",
            },
            base_paths={
                "extraction": "results/v2/stage4/dev_ext_gemma_base.jsonl",
                "qa": "results/v2/stage4/dev_qa_gemma_base.jsonl",
                "summarization": "results/v2/stage4/dev_sum_gemma_base.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_gemma_base.jsonl",
            },
            legacy_paths={
                "extraction": "results/v2/stage4/dev_ext_e1_gemma3_ceoa.jsonl",
                "qa": "results/v2/stage4/dev_qa_e1_gemma3_ceoa.jsonl",
                "summarization": "results/v2/stage4/dev_sum_e1_gemma3_ceoa.jsonl",
                "uncertainty": "results/v2/stage4/dev_unc_e1_gemma3_ceoa.jsonl",
            },
            split_path=resolve_path("data/splits/tcga242_split_v1.json"),
            eval_cfg_path=resolve_path("configs/eval.yaml"),
            out_dir=resolve_path("results/v2/stage4"),
        )


def _write_seed_cfg(base_cfg_path: Path, exp_name: str, adapter_path: str, result_dir: str, seed: int, dst_cfg_path: Path) -> None:
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    cfg["experiment"] = exp_name
    cfg["stage"] = "stage5"
    cfg["adapter_path"] = adapter_path
    cfg["result_dir"] = result_dir
    cfg["mlx"]["seed"] = seed
    dst_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    dst_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def run_stage5(execute: bool) -> None:
    print("=== STAGE 5: Frozen TCGA-242 Final Half (3 Seeds) + HANCOCK + Internal Test ===")
    winner_name, winner_adapter, _winner_data = _stage3_winner()
    mix_cmp_path = resolve_path("results/v2/stage4/task_mix_comparison.json")
    winning_mix = json.loads(mix_cmp_path.read_text(encoding="utf-8"))["winning_mix"] if mix_cmp_path.exists() else "30_20_35_15"

    if winning_mix == "30_20_35_15":
        mt_base_cfg = resolve_path(f"configs/v2/sft_stage3_{winner_name}.yaml")
        mt_seed42_adp = winner_adapter
    else:
        mt_base_cfg = resolve_path("configs/v2/sft_stage4_multitask_40_25_20_15.yaml")
        mt_seed42_adp = "adapters/v2/stage4_multitask_40_25_20_15"

    router_path = resolve_path("results/v2/stage4/router_config.json")
    router_map: dict[str, str] = {}
    if router_path.exists():
        router_cfg = json.loads(router_path.read_text(encoding="utf-8"))
        router_map = router_cfg.get("routes") or router_cfg.get("adapters") or {}

    # Train extra seeds 137 & 2026 for winning multitask and any winning dedicated task adapter
    mt_adapters = {42: mt_seed42_adp}
    routed_adapters: dict[int, dict[str, str]] = {42: dict(router_map)}
    for seed in (137, 2026):
        adp = f"adapters/v2/stage5_multitask_seed{seed}"
        cfg_p = f"configs/v2/sft_stage5_multitask_seed{seed}.yaml"
        if execute and not resolve_path(cfg_p).exists() and mt_base_cfg.exists():
            _write_seed_cfg(mt_base_cfg, f"v2_stage5_multitask_seed{seed}", adp, f"results/v2/stage5/runs/multitask_seed{seed}", seed, resolve_path(cfg_p))
        if _needs_adapter(resolve_path(adp)):
            _run(_sft_cmd(cfg_p), execute)
        mt_adapters[seed] = adp
        routed_adapters[seed] = {}
        for task, sel_adp in router_map.items():
            if sel_adp == mt_seed42_adp or not sel_adp:
                routed_adapters[seed][task] = adp
            else:
                stem = Path(sel_adp).name
                t_base_cfg = resolve_path(f"configs/v2/sft_{stem}.yaml")
                t_adp = f"adapters/v2/stage5_{task}_seed{seed}"
                t_cfg = f"configs/v2/sft_stage5_{task}_seed{seed}.yaml"
                if execute and not resolve_path(t_cfg).exists() and t_base_cfg.exists():
                    _write_seed_cfg(t_base_cfg, f"v2_stage5_{task}_seed{seed}", t_adp, f"results/v2/stage5/runs/{task}_seed{seed}", seed, resolve_path(t_cfg))
                if _needs_adapter(resolve_path(t_adp)):
                    _run(_sft_cmd(t_cfg), execute)
                routed_adapters[seed][task] = t_adp

    # Build frozen final prompts & internal slice (only when Stage 5 executes!)
    if execute or not resolve_path("results/v2/final_eval/final_sum_prompts.jsonl").exists():
        _run([sys.executable, "-m", "evaluation.final_eval", "--build-final", "--build-internal-slice"], execute)

    final_tasks = [
        ("ext", "extraction", "configs/v2/infer_extraction.yaml", "results/v2/final_eval/final_ext_prompts.jsonl"),
        ("qa", "qa", "configs/v2/infer_qa_unc.yaml", "results/v2/final_eval/final_qa_prompts.jsonl"),
        ("sum", "summarization", "configs/v2/infer_summary.yaml", "results/v2/final_eval/final_sum_prompts.jsonl"),
        ("unc", "uncertainty", "configs/v2/infer_qa_unc.yaml", "results/v2/final_eval/final_unc_prompts.jsonl"),
    ]

    # Baselines + 3-seed multitask + 3-seed routed (skip duplicate routed inference when adapter matches multitask)
    sys_runs: list[tuple[str, str | None]] = [
        ("gemma_base", None),
        ("e1_gemma3_ceoa", "adapters/e1_gemma3_ceoa"),
    ]
    for s in (42, 137, 2026):
        sys_runs.append((f"v2_multitask_seed{s}", mt_adapters[s]))

    sum_audit_pairs: list[str] = []
    for sys_name, adp in sys_runs:
        for t_short, _t_full, icfg, ppath in final_tasks:
            out_p = f"results/v2/final_eval/final_{t_short}_{sys_name}.jsonl"
            if t_short == "sum":
                sum_audit_pairs.append(f"{sys_name}={out_p}")
            if _needs_preds(resolve_path(out_p)):
                _run(_infer_cmd(icfg, ppath, out_p, adp, 500), execute)

    for s in (42, 137, 2026):
        for t_short, t_full, icfg, ppath in final_tasks:
            r_adp = routed_adapters[s].get(t_full)
            mt_rel = f"results/v2/final_eval/final_{t_short}_v2_multitask_seed{s}.jsonl"
            r_rel = f"results/v2/final_eval/final_{t_short}_v2_routed_seed{s}.jsonl"
            mt_p = resolve_path(mt_rel)
            r_p = resolve_path(r_rel)
            if r_adp == mt_adapters[s]:
                if execute and mt_p.exists() and not r_p.exists():
                    r_p.write_text(mt_p.read_text(encoding="utf-8"), encoding="utf-8")
                    if mt_p.with_suffix(".status.json").exists():
                        r_p.with_suffix(".status.json").write_text(mt_p.with_suffix(".status.json").read_text(encoding="utf-8"), encoding="utf-8")
                if t_short == "sum":
                    sum_audit_pairs.append(f"v2_routed_seed{s}={r_rel}")
                continue
            if _needs_preds(r_p):
                _run(_infer_cmd(icfg, ppath, r_rel, r_adp, 500), execute)
            if t_short == "sum":
                sum_audit_pairs.append(f"v2_routed_seed{s}={r_rel}")

    # HANCOCK grade-choice & Internal test 300-row slice
    for tag, adp in (("gemma_base", None), ("e1_gemma3_ceoa", "adapters/e1_gemma3_ceoa"), ("v2_multitask_seed42", mt_adapters[42])):
        h_out = f"results/v2/final_eval/hancock_grade_{tag}.jsonl"
        if _needs_preds(resolve_path(h_out)):
            _run(_infer_cmd("configs/v2/infer_choice.yaml", "results/predictions/hancock_grade_choice.jsonl", h_out, adp, 500), execute)
        i_out = f"results/v2/final_eval/internal_sum_{tag}.jsonl"
        if _needs_preds(resolve_path(i_out)):
            _run(_infer_cmd("configs/v2/infer_summary.yaml", "results/v2/final_eval/internal_test_prompts_300.jsonl", i_out, adp, 500), execute)

    # CPU-only CEOA audit of final summaries + aggregate scoring
    ceoa_py = str(ROOT / "clinical-evidence-omission-auditor/.venv/bin/python")
    _run(
        [
            ceoa_py,
            "-m",
            "filtering.filter_v2",
            "--audit-preds",
            *sum_audit_pairs,
            "--audit-split",
            "final",
            "--audit-output",
            "results/v2/final_eval/ceoa_final_summaries.jsonl",
        ],
        execute,
    )
    _run([sys.executable, "-m", "evaluation.final_eval", "--score-final"], execute)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential Stages 3-5 MLX GPU pipeline.")
    parser.add_argument("--stage", default="all", choices=["3", "4", "5", "all"])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    execute = bool(args.execute) and not bool(args.dry_run)

    if args.stage in {"3", "all"}:
        run_stage3(execute)
    if args.stage in {"4", "all"}:
        run_stage4(execute)
    if args.stage in {"5", "all"}:
        run_stage5(execute)


if __name__ == "__main__":
    main()
