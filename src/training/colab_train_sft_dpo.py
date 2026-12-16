"""GPU LoRA SFT, TRL DPO, and prediction export for Google Colab / google-colab-cli.

Consumes PathologySFT's existing JSONL files:
  - SFT: {"prompt": ..., "completion": ...}
  - DPO: {"prompt": ..., "chosen": ..., "rejected": ...}
  - Prediction prompts: {"report_id": ..., "patient_id": ..., "task": ..., "prompt": ..., "reference": ...}

Example (via google-colab-cli):
    colab run --gpu A100 python src/training/colab_train_sft_dpo.py \\
      --stage all \\
      --model google/gemma-3-4b-it \\
      --sft-train data/processed/mlx/multitask_repaired/train.jsonl \\
      --sft-valid data/processed/mlx/multitask_repaired/valid.jsonl \\
      --dpo-train data/preferences_ceoa_summary/train.jsonl \\
      --dpo-valid data/preferences_ceoa_summary/valid.jsonl \\
      --predict-prompts results/predictions/internal_test_summaries.jsonl \\
      --output-dir outputs/gemma3_4b_sft_dpo
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path, limit: int = 0) -> list[dict[str, Any]]:
    """Load rows from a UTF-8 JSONL file."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def load_yaml_defaults(path: str | None) -> dict[str, Any]:
    """Load optional YAML config defaults without requiring PyYAML if absent."""
    if not path:
        return {}
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _filter_kwargs(cls: Any, candidate: dict[str, Any]) -> dict[str, Any]:
    """Keep only keyword arguments supported by the installed TRL/Transformers version."""
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in candidate.items() if k in sig.parameters and v is not None}


def _load_model_and_tokenizer(model_name: str, load_in_4bit: bool, use_bf16: bool):
    """Load base causal LM (optionally 4-bit NF4 QLoRA) and tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dtype = torch.bfloat16 if (use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    quant_config = None
    if load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    return model, tokenizer, dtype


def _format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    """Format a user prompt with the model's chat template when available."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def _find_latest_checkpoint(out_dir: Path) -> str | None:
    """Return the highest-step checkpoint-* directory inside out_dir, if any."""
    if not out_dir.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in out_dir.iterdir():
        if not child.is_dir() or not child.name.startswith("checkpoint-"):
            continue
        suffix = child.name.split("checkpoint-", 1)[1]
        if suffix.isdigit():
            candidates.append((int(suffix), child))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return str(candidates[-1][1])


def run_sft(args: argparse.Namespace) -> Path:
    """Train a 4096-context all-linear LoRA SFT adapter using TRL SFTTrainer."""
    sft_out = Path(args.output_dir) / "sft_adapter"
    sft_out.mkdir(parents=True, exist_ok=True)
    done_marker = sft_out / "TRAINING_COMPLETE"
    if args.auto_resume and done_marker.exists():
        print(f"Skipping SFT; already completed at {sft_out}")
        return sft_out

    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    train_rows = load_jsonl(args.sft_train, limit=args.limit)
    valid_rows = load_jsonl(args.sft_valid, limit=max(1, args.limit // 5) if args.limit else 0)

    def to_sft_record(row: dict[str, Any]) -> dict[str, str]:
        return {
            "prompt": _format_chat_prompt(tokenizer, row["prompt"]),
            "completion": row["completion"],
        }

    model, tokenizer, dtype = _load_model_and_tokenizer(args.model, args.load_in_4bit, use_bf16=True)
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    train_ds = Dataset.from_list([to_sft_record(r) for r in train_rows])
    valid_ds = Dataset.from_list([to_sft_record(r) for r in valid_rows]) if valid_rows else None

    target_modules: str | list[str] = args.target_modules
    if "," in target_modules:
        target_modules = [m.strip() for m in target_modules.split(",") if m.strip()]

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    use_bf16 = str(dtype) == "torch.bfloat16"
    sft_kwargs = _filter_kwargs(
        SFTConfig,
        {
            "output_dir": str(sft_out),
            "max_length": args.max_seq_length,
            "max_seq_length": args.max_seq_length,
            "completion_only_loss": True,
            "per_device_train_batch_size": args.sft_batch_size,
            "per_device_eval_batch_size": args.sft_batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "learning_rate": args.sft_lr,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "num_train_epochs": args.sft_epochs,
            "bf16": use_bf16,
            "fp16": not use_bf16,
            "gradient_checkpointing": True,
            "logging_steps": 10,
            "eval_strategy": "steps" if valid_ds is not None else "no",
            "eval_steps": 50 if valid_ds is not None else None,
            "save_strategy": "steps",
            "save_steps": args.save_steps,
            "save_total_limit": args.save_total_limit,
            "seed": args.seed,
            "report_to": "none",
        },
    )
    trainer_kwargs = _filter_kwargs(
        SFTTrainer,
        {
            "model": model,
            "args": SFTConfig(**sft_kwargs),
            "train_dataset": train_ds,
            "eval_dataset": valid_ds,
            "peft_config": lora_config,
            "processing_class": tokenizer,
            "tokenizer": tokenizer,
        },
    )
    trainer = SFTTrainer(**trainer_kwargs)
    last_ckpt = _find_latest_checkpoint(sft_out) if args.auto_resume else None
    if last_ckpt:
        print(f"Resuming SFT from checkpoint: {last_ckpt}")
        trainer.train(resume_from_checkpoint=last_ckpt)
    else:
        trainer.train()
    trainer.model.save_pretrained(str(sft_out))
    tokenizer.save_pretrained(str(sft_out))
    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"Saved SFT adapter to {sft_out}")
    return sft_out


def run_dpo(args: argparse.Namespace, sft_adapter_dir: Path) -> Path:
    """Run TRL DPOTrainer initialized from the SFT LoRA adapter (ref_model=None)."""
    dpo_out = Path(args.output_dir) / "dpo_adapter"
    dpo_out.mkdir(parents=True, exist_ok=True)
    done_marker = dpo_out / "TRAINING_COMPLETE"
    if args.auto_resume and done_marker.exists():
        print(f"Skipping DPO; already completed at {dpo_out}")
        return dpo_out

    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from trl import DPOConfig, DPOTrainer

    train_rows = load_jsonl(args.dpo_train)
    valid_rows = load_jsonl(args.dpo_valid)
    if args.dpo_filter == "omission_only":
        train_rows = [r for r in train_rows if str(r.get("perturbation", "")).startswith("false_not_documented:")]
        valid_rows = [r for r in valid_rows if str(r.get("perturbation", "")).startswith("false_not_documented:")]
    if args.limit:
        train_rows = train_rows[: args.limit]
        valid_rows = valid_rows[: max(1, args.limit // 5)]

    model, tokenizer, dtype = _load_model_and_tokenizer(args.model, args.load_in_4bit, use_bf16=True)
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(model, str(sft_adapter_dir), is_trainable=True)

    def to_dpo_record(row: dict[str, Any]) -> dict[str, str]:
        return {
            "prompt": _format_chat_prompt(tokenizer, row["prompt"]),
            "chosen": row["chosen"],
            "rejected": row["rejected"],
        }

    train_ds = Dataset.from_list([to_dpo_record(r) for r in train_rows])
    valid_ds = Dataset.from_list([to_dpo_record(r) for r in valid_rows]) if valid_rows else None

    use_bf16 = str(dtype) == "torch.bfloat16"
    dpo_kwargs = _filter_kwargs(
        DPOConfig,
        {
            "output_dir": str(dpo_out),
            "beta": args.beta,
            "max_length": args.max_seq_length,
            "max_prompt_length": max(512, args.max_seq_length - 512),
            "per_device_train_batch_size": args.dpo_batch_size,
            "per_device_eval_batch_size": args.dpo_batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "learning_rate": args.dpo_lr,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "num_train_epochs": args.dpo_epochs,
            "bf16": use_bf16,
            "fp16": not use_bf16,
            "gradient_checkpointing": True,
            "logging_steps": 10,
            "eval_strategy": "steps" if valid_ds is not None else "no",
            "eval_steps": 50 if valid_ds is not None else None,
            "save_strategy": "steps",
            "save_steps": args.save_steps,
            "save_total_limit": args.save_total_limit,
            "seed": args.seed,
            "report_to": "none",
        },
    )
    trainer_kwargs = _filter_kwargs(
        DPOTrainer,
        {
            "model": model,
            "ref_model": None,
            "args": DPOConfig(**dpo_kwargs),
            "train_dataset": train_ds,
            "eval_dataset": valid_ds,
            "processing_class": tokenizer,
            "tokenizer": tokenizer,
        },
    )
    trainer = DPOTrainer(**trainer_kwargs)
    last_ckpt = _find_latest_checkpoint(dpo_out) if args.auto_resume else None
    if last_ckpt:
        print(f"Resuming DPO from checkpoint: {last_ckpt}")
        trainer.train(resume_from_checkpoint=last_ckpt)
    else:
        trainer.train()
    trainer.model.save_pretrained(str(dpo_out))
    tokenizer.save_pretrained(str(dpo_out))
    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"Saved DPO adapter to {dpo_out}")
    return dpo_out


def run_predict(args: argparse.Namespace, adapter_dir: Path | None) -> Path:
    """Generate deterministic predictions matching PathologySFT's evaluation schema."""
    out_path = Path(args.predict_output) if args.predict_output else Path(args.output_dir) / "predictions.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(args.predict_prompts, limit=args.limit)

    done_ids: set[str] = set()
    if args.auto_resume and out_path.exists():
        for existing in out_path.read_text(encoding="utf-8").splitlines():
            existing = existing.strip()
            if not existing:
                continue
            try:
                done_ids.add(str(json.loads(existing)["report_id"]))
            except Exception:
                continue
        if len(done_ids) >= len(rows):
            print(f"Skipping prediction; {len(done_ids)}/{len(rows)} rows already in {out_path}")
            return out_path
        print(f"Resuming prediction from {len(done_ids)}/{len(rows)} existing rows in {out_path}")

    import torch
    from peft import PeftModel

    model, tokenizer, _ = _load_model_and_tokenizer(args.model, args.load_in_4bit, use_bf16=True)
    if adapter_dir is not None and adapter_dir.exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    max_input_tokens = max(512, args.max_seq_length - args.max_new_tokens)
    file_mode = "a" if (args.auto_resume and done_ids) else "w"
    with out_path.open(file_mode, encoding="utf-8") as handle:
        for idx, row in enumerate(rows):
            if str(row["report_id"]) in done_ids:
                continue
            formatted = _format_chat_prompt(tokenizer, row["prompt"])
            inputs = tokenizer(
                formatted,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            ).to(model.device)
            output_text = ""
            error = None
            try:
                with torch.no_grad():
                    gen = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                new_tokens = gen[0][inputs["input_ids"].shape[1] :]
                output_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            except Exception as exc:  # pragma: no cover - GPU runtime fallback
                error = str(exc)
            payload = {
                "report_id": row["report_id"],
                "task": row.get("task", "summarization"),
                "patient_id": row.get("patient_id"),
                "prompt": row["prompt"],
                "reference": row.get("reference"),
                "output": output_text,
                "error": error,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
            if (idx + 1) % 100 == 0:
                print(f"Predicted {idx + 1}/{len(rows)}")
    print(f"Wrote predictions to {out_path}")
    return out_path


def build_parser(defaults: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser with optional YAML defaults."""
    defaults = defaults or {}
    lora = defaults.get("lora", {})
    sft = defaults.get("sft", {})
    dpo = defaults.get("dpo", {})
    predict = defaults.get("predict", {})

    parser = argparse.ArgumentParser(description="PathologySFT Colab GPU SFT + DPO runner.")
    parser.add_argument("--config", default=None, help="Optional YAML defaults (e.g. configs/colab_gpu_train.yaml).")
    parser.add_argument("--stage", choices=["sft", "dpo", "predict", "all"], default="all")
    parser.add_argument("--model", default=defaults.get("model", "google/gemma-3-4b-it"))
    parser.add_argument("--sft-train", default="data/processed/mlx/multitask_repaired/train.jsonl")
    parser.add_argument("--sft-valid", default="data/processed/mlx/multitask_repaired/valid.jsonl")
    parser.add_argument("--dpo-train", default="data/preferences_ceoa_summary/train.jsonl")
    parser.add_argument("--dpo-valid", default="data/preferences_ceoa_summary/valid.jsonl")
    parser.add_argument("--predict-prompts", default="results/predictions/internal_test_summaries.jsonl")
    parser.add_argument("--sft-adapter-dir", default=None, help="Existing SFT adapter when running --stage dpo or predict.")
    parser.add_argument("--predict-adapter", default=None, help="Adapter path for --stage predict (use 'none' for zero-shot base).")
    parser.add_argument("--predict-output", default=None, help="Explicit output JSONL path for --stage predict.")
    parser.add_argument("--output-dir", default="outputs/colab_gemma3_4b")
    parser.add_argument("--max-seq-length", type=int, default=int(defaults.get("max_seq_length", 4096)))
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=bool(defaults.get("load_in_4bit", True)))
    parser.add_argument("--lora-r", type=int, default=int(lora.get("r", 16)))
    parser.add_argument("--lora-alpha", type=int, default=int(lora.get("lora_alpha", 32)))
    parser.add_argument("--lora-dropout", type=float, default=float(lora.get("lora_dropout", 0.05)))
    parser.add_argument("--target-modules", default=str(lora.get("target_modules", "all-linear")), help="'all-linear' or comma-separated list e.g. 'q_proj,v_proj'.")
    parser.add_argument("--dpo-filter", choices=["all", "omission_only"], default="all")
    parser.add_argument("--sft-batch-size", type=int, default=int(sft.get("per_device_train_batch_size", 2)))
    parser.add_argument("--dpo-batch-size", type=int, default=int(dpo.get("per_device_train_batch_size", 1)))
    parser.add_argument("--grad-accum", type=int, default=int(sft.get("gradient_accumulation_steps", 8)))
    parser.add_argument("--sft-lr", type=float, default=float(sft.get("learning_rate", 1e-4)))
    parser.add_argument("--dpo-lr", type=float, default=float(dpo.get("learning_rate", 5e-6)))
    parser.add_argument("--sft-epochs", type=float, default=float(sft.get("num_train_epochs", 1.0)))
    parser.add_argument("--dpo-epochs", type=float, default=float(dpo.get("num_train_epochs", 1.0)))
    parser.add_argument("--beta", type=float, default=float(dpo.get("beta", 0.1)))
    parser.add_argument("--save-steps", type=int, default=int(sft.get("save_steps", 10)), help="Save a LoRA checkpoint every N optimizer steps.")
    parser.add_argument("--save-total-limit", type=int, default=int(sft.get("save_total_limit", 2)), help="Max checkpoints to keep per stage.")
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True, help="Auto-resume from latest checkpoint-* or completed predictions.")
    parser.add_argument("--max-new-tokens", type=int, default=int(predict.get("max_new_tokens", 160)))
    parser.add_argument("--seed", type=int, default=int(defaults.get("seed", 42)))
    parser.add_argument("--limit", type=int, default=0, help="Optional row cap for quick smoke tests.")
    return parser


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    pre_args, _ = pre_parser.parse_known_args()
    defaults = load_yaml_defaults(pre_args.config)

    args = build_parser(defaults).parse_args()
    sft_dir = Path(args.sft_adapter_dir) if args.sft_adapter_dir else Path(args.output_dir) / "sft_adapter"
    final_adapter: Path | None = sft_dir

    if args.stage in {"sft", "all"}:
        sft_dir = run_sft(args)
        final_adapter = sft_dir
    if args.stage in {"dpo", "all"}:
        final_adapter = run_dpo(args, sft_dir)
    if args.stage in {"predict", "all"}:
        if args.predict_adapter is not None:
            final_adapter = None if args.predict_adapter.strip().lower() in {"", "none"} else Path(args.predict_adapter)
        run_predict(args, final_adapter)


if __name__ == "__main__":
    main()
