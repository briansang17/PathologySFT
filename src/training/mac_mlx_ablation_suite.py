"""Sequential Apple Silicon (MLX) 3-SLM Benchmark + 3 Ablations runner.

Runs each stage as its own subprocess so MLX releases all 16 GB unified memory
between models and phases. Saves checkpoints every `--save-every` iterations,
auto-resumes interrupted SFT/DPO/prediction stages, and scores every completed
run into `ablation_report.json` and `ablation_report.md`.

Dry-run by default; pass `--execute` to run on the local Mac GPU.

Example:
    PYTHONPATH=src .venv/bin/python -m training.mac_mlx_ablation_suite --execute
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from evaluation.score_colab_ablations import score_ablation_suite
from utils.io import iter_jsonl

MODELS: list[tuple[str, str]] = [
    ("gemma3_1b", "mlx-community/gemma-3-1b-it-qat-4bit"),
    ("qwen25_15b", "mlx-community/Qwen2.5-1.5B-Instruct-4bit"),
    ("llama32_1b", "mlx-community/Llama-3.2-1B-Instruct-4bit"),
]

CKPT_PATTERN = re.compile(r"^(\d+)_adapters\.safetensors$")


def find_latest_mlx_adapter(adapter_dir: Path) -> tuple[int, Path] | None:
    """Return `(step, path)` for the highest-step `0000XXX_adapters.safetensors` file."""
    if not adapter_dir.exists():
        return None
    matches: list[tuple[int, Path]] = []
    for child in adapter_dir.iterdir():
        if not child.is_file():
            continue
        m = CKPT_PATTERN.match(child.name)
        if m:
            matches.append((int(m.group(1)), child))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[-1]


def count_jsonl(path: Path) -> int:
    """Count non-empty JSONL lines."""
    if not path.exists():
        return 0
    return sum(1 for line in path.open("r", encoding="utf-8") if line.strip())


def prepare_eval_prompts(source_prompts: Path, dest_prompts: Path, predict_limit: int) -> int:
    """Write the deterministic eval prompt subset and return row count."""
    dest_prompts.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with source_prompts.open("r", encoding="utf-8") as src, dest_prompts.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            if predict_limit > 0 and written >= predict_limit:
                break
            dst.write(line)
            written += 1
    return written


def prepare_omission_only_prefs(src_dir: Path, dst_dir: Path) -> Path:
    """Filter DPO summary preference pairs to `false_not_documented:` rows only."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train.jsonl", "valid.jsonl"):
        src = src_dir / split
        dst = dst_dir / split
        with dst.open("w", encoding="utf-8") as handle:
            for row in iter_jsonl(src):
                if str(row.get("perturbation", "")).startswith("false_not_documented:"):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dst_dir


def prepare_fitted_sft_data(
    src_dir: Path,
    dst_dir: Path,
    model_id: str,
    max_seq_length: int,
    execute: bool,
) -> Path:
    """Fit SFT prompt/completion lengths to the target model's tokenizer and window."""
    if (dst_dir / "fit_summary.json").exists() and (dst_dir / "train.jsonl").exists():
        print(f"[skip] sequence-fitted data already exists at {dst_dir}")
        return dst_dir
    cmd = [
        sys.executable,
        "-m",
        "training.fit_sequences",
        "--src",
        str(src_dir),
        "--dst",
        str(dst_dir),
        "--limit",
        str(max_seq_length),
        "--model",
        model_id,
        "--splits",
        "train.jsonl,valid.jsonl",
    ]
    _run(cmd, execute=execute, label=f"fit:{max_seq_length}")
    return dst_dir


def _run(cmd: list[str], execute: bool, label: str) -> None:
    print(f"[{label}] {' '.join(cmd)}")
    if execute:
        subprocess.run(cmd, check=True)


def resolve_sft_resume_state(adapter_dir: Path, target_iters: int) -> dict[str, Any]:
    """Resolve SFT resume state without losing progress if interrupted before a new save.

    Writes `resume_init.safetensors` and `resume_state.json` before clearing old
    numbered checkpoints, and falls back to `resume_init.safetensors` + `offset`
    if interrupted before the next `save_every` checkpoint is written.
    """
    done_marker = adapter_dir / "TRAINING_COMPLETE"
    state_path = adapter_dir / "resume_state.json"
    prev_offset = 0
    if state_path.exists():
        prev_offset = int(json.loads(state_path.read_text(encoding="utf-8")).get("offset", 0))

    latest = find_latest_mlx_adapter(adapter_dir)
    resume_copy = adapter_dir / "resume_init.safetensors"
    if latest is not None:
        step, ckpt_path = latest
        cumulative = prev_offset + step
        if cumulative >= target_iters:
            shutil.copy2(ckpt_path, adapter_dir / "adapters.safetensors")
            done_marker.write_text("ok\n", encoding="utf-8")
            return {
                "status": "complete",
                "cumulative": cumulative,
                "resume_file": None,
                "remaining_iters": 0,
            }
        shutil.copy2(ckpt_path, resume_copy)
        state_path.write_text(
            json.dumps({"offset": cumulative, "resume_file": str(resume_copy)}) + "\n",
            encoding="utf-8",
        )
        # Clear numbered checkpoints only after resume_init.safetensors & state are safely written.
        for child in adapter_dir.iterdir():
            if child.is_file() and CKPT_PATTERN.match(child.name):
                child.unlink()
        return {
            "status": "resume",
            "cumulative": cumulative,
            "resume_file": str(resume_copy),
            "remaining_iters": max(1, target_iters - cumulative),
        }

    if prev_offset > 0 and resume_copy.exists():
        if prev_offset >= target_iters:
            shutil.copy2(resume_copy, adapter_dir / "adapters.safetensors")
            done_marker.write_text("ok\n", encoding="utf-8")
            return {
                "status": "complete",
                "cumulative": prev_offset,
                "resume_file": None,
                "remaining_iters": 0,
            }
        return {
            "status": "resume",
            "cumulative": prev_offset,
            "resume_file": str(resume_copy),
            "remaining_iters": max(1, target_iters - prev_offset),
        }

    return {
        "status": "fresh",
        "cumulative": 0,
        "resume_file": None,
        "remaining_iters": target_iters,
    }


def run_sft_stage(
    *,
    run_name: str,
    model_id: str,
    sft_data: Path,
    adapter_dir: Path,
    work_dir: Path,
    max_seq_length: int,
    num_layers: int,
    rank: int,
    save_every: int,
    max_iters: int | None,
    seed: int,
    execute: bool,
) -> Path:
    """Run one MLX-LM LoRA SFT stage with checkpoint auto-resume."""
    done_marker = adapter_dir / "TRAINING_COMPLETE"
    if done_marker.exists() and (adapter_dir / "adapters.safetensors").exists():
        print(f"[skip] {run_name} SFT already complete at {adapter_dir}")
        return adapter_dir

    adapter_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    model_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_id)
    fitted_dir = prepare_fitted_sft_data(
        sft_data,
        work_dir / f"data_{model_tag}_{max_seq_length}",
        model_id,
        max_seq_length,
        execute=execute,
    )
    train_jsonl = fitted_dir / "train.jsonl"
    n_train = count_jsonl(train_jsonl) if train_jsonl.exists() else count_jsonl(sft_data / "train.jsonl")
    target_iters = min(n_train, max_iters) if max_iters else n_train
    if target_iters < 1:
        raise ValueError(f"No training rows found in {sft_data / 'train.jsonl'}")

    resume_info = resolve_sft_resume_state(adapter_dir, target_iters)
    if resume_info["status"] == "complete":
        print(f"[skip] {run_name} SFT reached {resume_info['cumulative']}/{target_iters} steps")
        return adapter_dir
    resume_file: str | None = resume_info["resume_file"]
    remaining_iters = int(resume_info["remaining_iters"])
    if resume_info["status"] == "resume":
        print(f"[resume] {run_name} SFT from cumulative step {resume_info['cumulative']}/{target_iters}")

    lora_cfg: dict[str, Any] = {
        "model": model_id,
        "train": True,
        "fine_tune_type": "lora",
        "optimizer": "adamw",
        "data": str(fitted_dir),
        "adapter_path": str(adapter_dir),
        "iters": remaining_iters,
        "batch_size": 1,
        "num_layers": num_layers,
        "learning_rate": 2.0e-5,
        "grad_accumulation_steps": 4,
        "max_seq_length": max_seq_length,
        "grad_checkpoint": True,
        "clear_cache_threshold": 2147483648,
        "mask_prompt": True,
        "steps_per_report": 10,
        "steps_per_eval": 50,
        "save_every": save_every,
        "val_batches": 25,
        "seed": seed,
        "lora_parameters": {"rank": rank, "dropout": 0.0, "scale": 20.0},
    }
    if resume_file:
        lora_cfg["resume_adapter_file"] = resume_file

    cfg_path = work_dir / f"{run_name}_lora.yaml"
    cfg_path.write_text(yaml.safe_dump(lora_cfg, sort_keys=False), encoding="utf-8")
    _run([sys.executable, "-m", "mlx_lm", "lora", "-c", str(cfg_path)], execute=execute, label=f"sft:{run_name}")
    if execute:
        done_marker.write_text("ok\n", encoding="utf-8")
    return adapter_dir


def run_dpo_stage(
    *,
    run_name: str,
    model_id: str,
    sft_adapter_dir: Path,
    dpo_adapter_dir: Path,
    pref_dir: Path,
    work_dir: Path,
    seed: int,
    execute: bool,
) -> Path:
    """Run two-phase MLX DPO (cache-reference then train) in separate subprocesses."""
    done_marker = dpo_adapter_dir / "TRAINING_COMPLETE"
    if done_marker.exists() and (dpo_adapter_dir / "adapters.safetensors").exists():
        print(f"[skip] {run_name} DPO already complete at {dpo_adapter_dir}")
        return dpo_adapter_dir

    work_dir.mkdir(parents=True, exist_ok=True)
    ref_cache = work_dir / f"{run_name}_reference_logps.jsonl"
    dpo_cfg = {
        "experiment": run_name,
        "model": model_id,
        "sft_adapter_path": str(sft_adapter_dir),
        "adapter_path": str(dpo_adapter_dir),
        "preference_dir": str(pref_dir),
        "reference_cache": str(ref_cache),
        "max_seq_length": 512,
        "batch_size": 1,
        "grad_accumulation_steps": 4,
        "learning_rate": 1.0e-5,
        "beta": 0.1,
        "epochs": 1,
        "num_layers": 8,
        "lora_rank": 8,
        "lora_dropout": 0.0,
        "lora_scale": 20.0,
        "grad_checkpoint": True,
        "seed": seed,
        "optimizer": "adamw",
    }
    cfg_path = work_dir / f"{run_name}_dpo.yaml"
    cfg_path.write_text(yaml.safe_dump(dpo_cfg, sort_keys=False), encoding="utf-8")

    if ref_cache.exists() and count_jsonl(ref_cache) > 0:
        print(f"[skip] {run_name} DPO reference cache already exists")
    else:
        _run(
            [sys.executable, "-m", "training.train_dpo", "--config", str(cfg_path), "--phase", "cache-reference", "--execute"],
            execute=execute,
            label=f"dpo-ref:{run_name}",
        )

    _run(
        [sys.executable, "-m", "training.train_dpo", "--config", str(cfg_path), "--phase", "train", "--execute"],
        execute=execute,
        label=f"dpo-train:{run_name}",
    )
    if execute:
        done_marker.write_text("ok\n", encoding="utf-8")
    return dpo_adapter_dir


def run_predict_stage(
    *,
    run_name: str,
    model_id: str,
    eval_prompts: Path,
    n_eval: int,
    pred_out: Path,
    work_dir: Path,
    adapter_dir: Path | None,
    execute: bool,
) -> Path:
    """Run greedy MLX inference and skip if predictions.jsonl already has all rows."""
    if pred_out.exists() and count_jsonl(pred_out) >= n_eval:
        print(f"[skip] {run_name} predictions already complete ({n_eval} rows)")
        return pred_out

    work_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = {"model": model_id, "temperature": 0.0, "max_tokens": 160}
    cfg_path = work_dir / f"{run_name}_eval.yaml"
    cfg_path.write_text(yaml.safe_dump(eval_cfg, sort_keys=False), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "training.inference",
        "--config",
        str(cfg_path),
        "--data",
        str(eval_prompts),
        "--output",
        str(pred_out),
        "--limit",
        str(n_eval),
        "--execute",
    ]
    if adapter_dir is not None:
        cmd.extend(["--adapter-path", str(adapter_dir)])
    _run(cmd, execute=execute, label=f"predict:{run_name}")
    return pred_out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sequential Mac MLX 3-SLM benchmark and ablation suite.")
    parser.add_argument("--suite-dir", default="results/mac_ablation_suite")
    parser.add_argument("--sft-data", default="data/processed/mlx/multitask_gemma_ceoa_1024")
    parser.add_argument("--dpo-dir", default="data/preferences_ceoa_summary")
    parser.add_argument("--prompts", default="results/predictions/internal_test_summaries.jsonl")
    parser.add_argument("--predict-limit", type=int, default=250, help="Eval rows per run (0 for all rows).")
    parser.add_argument("--max-iters", type=int, default=None, help="Optional cap on SFT iterations per run.")
    parser.add_argument("--save-every", type=int, default=50, help="Save MLX LoRA checkpoint every N steps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", default="", help="Comma-separated subset of slugs: gemma3_1b,qwen25_15b,llama32_1b")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument(
        "--allow-dpo",
        action="store_true",
        help="Explicitly enable DPO stages (disabled by default; SFT-only).",
    )
    parser.add_argument("--execute", action="store_true", help="Actually run training/inference (dry-run otherwise).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    suite_dir = Path(args.suite_dir)
    sft_data = Path(args.sft_data)
    dpo_dir = Path(args.dpo_dir)
    work_dir = suite_dir / "_configs"
    adapters_root = suite_dir / "_adapters"

    eval_prompts = suite_dir / "eval_prompts.jsonl"
    n_eval = prepare_eval_prompts(Path(args.prompts), eval_prompts, args.predict_limit)
    print(f"Prepared {n_eval} eval prompts at {eval_prompts} (execute={args.execute})")

    selected = {m.strip() for m in args.models.split(",") if m.strip()}
    models = [(slug, mid) for slug, mid in MODELS if not selected or slug in selected]

    # 1) 3-SLM Sequential Benchmark: Base -> SFT -> SFT+DPO
    for slug, model_id in models:
        sft_adapter = adapters_root / slug / "sft"
        dpo_adapter = adapters_root / slug / "dpo"

        run_predict_stage(
            run_name=f"{slug}_base",
            model_id=model_id,
            eval_prompts=eval_prompts,
            n_eval=n_eval,
            pred_out=suite_dir / f"{slug}_base" / "predictions.jsonl",
            work_dir=work_dir,
            adapter_dir=None,
            execute=args.execute,
        )
        run_sft_stage(
            run_name=f"{slug}_sft",
            model_id=model_id,
            sft_data=sft_data,
            adapter_dir=sft_adapter,
            work_dir=work_dir,
            max_seq_length=1024,
            num_layers=8,
            rank=8,
            save_every=args.save_every,
            max_iters=args.max_iters,
            seed=args.seed,
            execute=args.execute,
        )
        run_predict_stage(
            run_name=f"{slug}_sft",
            model_id=model_id,
            eval_prompts=eval_prompts,
            n_eval=n_eval,
            pred_out=suite_dir / f"{slug}_sft" / "predictions.jsonl",
            work_dir=work_dir,
            adapter_dir=sft_adapter,
            execute=args.execute,
        )
        if args.allow_dpo:
            run_dpo_stage(
                run_name=f"{slug}_sft_dpo",
                model_id=model_id,
                sft_adapter_dir=sft_adapter,
                dpo_adapter_dir=dpo_adapter,
                pref_dir=dpo_dir,
                work_dir=work_dir,
                seed=args.seed,
                execute=args.execute,
            )
            run_predict_stage(
                run_name=f"{slug}_sft_dpo",
                model_id=model_id,
                eval_prompts=eval_prompts,
                n_eval=n_eval,
                pred_out=suite_dir / f"{slug}_sft_dpo" / "predictions.jsonl",
                work_dir=work_dir,
                adapter_dir=dpo_adapter,
                execute=args.execute,
            )
        else:
            print(f"[skip-dpo] Skipping DPO for {slug} (pass --allow-dpo to enable)")

    # 2) 3 Focused MLX Ablations on Qwen2.5-1.5B-Instruct-4bit
    if not args.skip_ablations:
        qwen_slug, qwen_id = "qwen25_15b", "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

        # Ablation 1: 512 context vs 1024 context
        abl1 = f"{qwen_slug}_ablation_ctx512"
        abl1_adapter = adapters_root / abl1 / "sft"
        run_sft_stage(
            run_name=abl1,
            model_id=qwen_id,
            sft_data=sft_data,
            adapter_dir=abl1_adapter,
            work_dir=work_dir,
            max_seq_length=512,
            num_layers=8,
            rank=8,
            save_every=args.save_every,
            max_iters=args.max_iters,
            seed=args.seed,
            execute=args.execute,
        )
        run_predict_stage(
            run_name=abl1,
            model_id=qwen_id,
            eval_prompts=eval_prompts,
            n_eval=n_eval,
            pred_out=suite_dir / abl1 / "predictions.jsonl",
            work_dir=work_dir,
            adapter_dir=abl1_adapter,
            execute=args.execute,
        )

        # Ablation 2: LoRA rank 4 & 4 layers vs rank 8 & 8 layers
        abl2 = f"{qwen_slug}_ablation_lora_r4_l4"
        abl2_adapter = adapters_root / abl2 / "sft"
        run_sft_stage(
            run_name=abl2,
            model_id=qwen_id,
            sft_data=sft_data,
            adapter_dir=abl2_adapter,
            work_dir=work_dir,
            max_seq_length=1024,
            num_layers=4,
            rank=4,
            save_every=args.save_every,
            max_iters=args.max_iters,
            seed=args.seed,
            execute=args.execute,
        )
        run_predict_stage(
            run_name=abl2,
            model_id=qwen_id,
            eval_prompts=eval_prompts,
            n_eval=n_eval,
            pred_out=suite_dir / abl2 / "predictions.jsonl",
            work_dir=work_dir,
            adapter_dir=abl2_adapter,
            execute=args.execute,
        )

        # Ablation 3: Omission-only DPO vs Omission + Numeric-Hallucination DPO
        if args.allow_dpo:
            abl3 = f"{qwen_slug}_ablation_dpo_omission_only"
            abl3_adapter = adapters_root / abl3 / "dpo"
            omission_pref_dir = prepare_omission_only_prefs(dpo_dir, work_dir / "prefs_omission_only")
            run_dpo_stage(
                run_name=abl3,
                model_id=qwen_id,
                sft_adapter_dir=adapters_root / qwen_slug / "sft",
                dpo_adapter_dir=abl3_adapter,
                pref_dir=omission_pref_dir,
                work_dir=work_dir,
                seed=args.seed,
                execute=args.execute,
            )
            run_predict_stage(
                run_name=abl3,
                model_id=qwen_id,
                eval_prompts=eval_prompts,
                n_eval=n_eval,
                pred_out=suite_dir / abl3 / "predictions.jsonl",
                work_dir=work_dir,
                adapter_dir=abl3_adapter,
                execute=args.execute,
            )
        else:
            print("[skip-dpo] Skipping Ablation 3 DPO (pass --allow-dpo to enable)")

    # 3) Score all completed prediction runs
    if args.execute:
        out_json = suite_dir / "ablation_report.json"
        out_md = suite_dir / "ablation_report.md"
        score_ablation_suite(eval_prompts, suite_dir, out_json, out_md)
        print("\n" + out_md.read_text(encoding="utf-8"))
    else:
        print("\nDry run complete. Re-run with --execute to train and score on your Mac GPU.")


if __name__ == "__main__":
    main()
