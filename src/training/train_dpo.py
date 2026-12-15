"""Memory-conscious DPO on one 4-bit MLX model.

mlx-lm 0.32.2 does not ship a DPO command. This trainer caches reference
log-probabilities first, then optimizes the LoRA policy with the DPO loss.
It will not fall back to supervised fine-tuning.

The reference pass and the training pass are separate so only one model is
resident. On a 16 GB machine the default context is 512 tokens.

Example:
    python -m training.train_dpo --config configs/dpo.yaml --phase cache-reference --execute
    python -m training.train_dpo --config configs/dpo.yaml --phase train --execute
"""

import json
import shutil
from pathlib import Path

from tqdm import tqdm

from training.dpo_loss import dpo_loss
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.memory import host_memory, mlx_peak_gb
from utils.seed import set_seed
from utils.version import PROJECT_VERSION

LOGGER = get_logger("train_dpo")


def _require_sft_adapter(config: dict) -> Path:
    adapter = resolve_path(config["sft_adapter_path"])
    weights = adapter / "adapters.safetensors"
    if not weights.exists():
        raise PipelineError(
            f"DPO requires the SFT adapter at {weights}. "
            "SFT will not be substituted for this phase."
        )
    return adapter


def _tokenize(tokenizer, prompt: str, answer: str, max_seq_length: int) -> tuple[list[int], int] | None:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    tokens = tokenizer.apply_chat_template(messages, return_dict=False)
    offset = len(
        tokenizer.apply_chat_template(
            messages[:-1],
            add_generation_prompt=True,
            return_dict=False,
        )
    )
    tokens = list(tokens)
    if len(tokens) > max_seq_length:
        return None
    if offset <= 0 or offset >= len(tokens):
        return None
    return tokens, int(offset)


def _completion_logprob(model, tokens: list[int], offset: int):
    """Sum log-probabilities of completion tokens. The prompt is context only."""
    import mlx.core as mx

    array = mx.array([tokens])
    logits = model(array[:, :-1])
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    targets = array[:, 1:]
    token_logprobs = mx.take_along_axis(logprobs, targets[:, :, None], axis=-1).squeeze(-1)
    positions = mx.arange(token_logprobs.shape[1])
    mask = positions >= (offset - 1)
    return (token_logprobs * mask).sum()


def _load_policy(config: dict):
    """Load the 4-bit base model and the frozen SFT adapter as the DPO initialization."""
    from mlx_lm import load
    from mlx_lm.tuner.utils import load_adapters

    model, tokenizer = load(config["model"])
    model.freeze()
    load_adapters(model, str(_require_sft_adapter(config)))
    return model, tokenizer


def cache_reference(config: dict, execute: bool) -> dict:
    """Score chosen and rejected completions with the frozen SFT model."""
    result_dir = Path("results") / config.get("experiment", "e3_dpo")
    result_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "project_version": PROJECT_VERSION,
        "phase": "cache-reference",
        "executed": False,
        "host_memory": host_memory(),
        "algorithm": "dpo",
    }
    try:
        _require_sft_adapter(config)
    except PipelineError as exc:
        status["reason"] = str(exc)
        write_json(result_dir / "reference_status.json", status)
        if execute:
            raise
        return status
    if not execute:
        status["reason"] = "dry_run"
        write_json(result_dir / "reference_status.json", status)
        return status

    import mlx.core as mx

    set_seed(int(config.get("seed", 42)))
    model, tokenizer = _load_policy(config)
    model.eval()
    cache_path = resolve_path(config["reference_cache"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    skipped = 0
    written = 0
    max_seq = int(config.get("max_seq_length", 512))
    with cache_path.open("w", encoding="utf-8") as handle:
        rows = list(iter_jsonl(resolve_path(config["preference_dir"]) / "train.jsonl"))
        for index, row in enumerate(tqdm(rows, desc="Caching reference log-probabilities", unit="pair")):
            chosen = _tokenize(tokenizer, row["prompt"], row["chosen"], max_seq)
            rejected = _tokenize(tokenizer, row["prompt"], row["rejected"], max_seq)
            if chosen is None or rejected is None:
                skipped += 1
                continue
            chosen_logp = _completion_logprob(model, chosen[0], chosen[1])
            rejected_logp = _completion_logprob(model, rejected[0], rejected[1])
            mx.eval(chosen_logp, rejected_logp)
            handle.write(
                json.dumps(
                    {
                        "index": index,
                        "report_id": row.get("report_id"),
                        "chosen_tokens": chosen[0],
                        "chosen_offset": chosen[1],
                        "rejected_tokens": rejected[0],
                        "rejected_offset": rejected[1],
                        "ref_chosen_logp": float(chosen_logp.item()),
                        "ref_rejected_logp": float(rejected_logp.item()),
                    }
                )
                + "\n"
            )
            written += 1
    status.update(
        {
            "executed": True,
            "written": written,
            "skipped_for_length": skipped,
            "cache_path": str(cache_path),
            "peak_memory_gb": mlx_peak_gb(),
        }
    )
    write_json(result_dir / "reference_status.json", status)
    return status


def train_dpo(config: dict, execute: bool) -> dict:
    """Optimize the SFT LoRA policy with DPO. Reference scores stay cached."""
    result_dir = Path("results") / config.get("experiment", "e3_dpo")
    result_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "project_version": PROJECT_VERSION,
        "phase": "train",
        "executed": False,
        "algorithm": "dpo",
        "substituted_sft": False,
        "host_memory": host_memory(),
    }
    cache_path = resolve_path(config["reference_cache"])
    try:
        adapter = _require_sft_adapter(config)
        if execute and not cache_path.exists():
            raise PipelineError(
                "Reference log-probabilities are missing. Run --phase cache-reference --execute first."
            )
    except PipelineError as exc:
        status["reason"] = str(exc)
        write_json(result_dir / "status.json", status)
        if execute:
            raise
        return status
    if not execute:
        status["reason"] = "dry_run"
        write_json(result_dir / "status.json", status)
        return status

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    set_seed(int(config.get("seed", 42)))
    model, _tokenizer = _load_policy(config)
    rows = list(iter_jsonl(cache_path))
    if not rows:
        raise PipelineError("Reference cache is empty, so DPO cannot start.")
    beta = float(config.get("beta", 0.1))
    epochs = int(config.get("epochs", 1))
    accumulation = int(config.get("grad_accumulation_steps", 4))
    learning_rate = float(config.get("learning_rate", 1e-5))
    optimizer = optim.AdamW(learning_rate=learning_rate)

    def loss_fn(mdl, row):
        policy_chosen = _completion_logprob(mdl, row["chosen_tokens"], row["chosen_offset"])
        policy_rejected = _completion_logprob(mdl, row["rejected_tokens"], row["rejected_offset"])
        logits = (policy_chosen - policy_rejected) - (
            row["ref_chosen_logp"] - row["ref_rejected_logp"]
        )
        scaled = beta * logits
        # Stable -log(sigmoid(scaled)).
        loss = mx.logaddexp(mx.array(0.0), -scaled)
        return loss, policy_chosen, policy_rejected

    grad_fn = nn.value_and_grad(model, loss_fn)
    history = []
    step = 0
    pending = None
    model.train()
    adapter_out = resolve_path(config["adapter_path"])
    adapter_out.mkdir(parents=True, exist_ok=True)
    shutil.copy(adapter / "adapter_config.json", adapter_out / "adapter_config.json")
    for epoch in range(epochs):
        for row in tqdm(rows, desc=f"DPO epoch {epoch + 1}", unit="pair"):
            (loss, policy_chosen, policy_rejected), grads = grad_fn(model, row)
            pending = grads if pending is None else tree_map(lambda left, right: left + right, pending, grads)
            step += 1
            if step % accumulation == 0:
                pending = tree_map(lambda value: value / accumulation, pending)
                optimizer.update(model, pending)
                pending = None
                mx.eval(model.parameters(), optimizer.state)
            terms = dpo_loss(
                float(policy_chosen.item()),
                float(policy_rejected.item()),
                float(row["ref_chosen_logp"]),
                float(row["ref_rejected_logp"]),
                beta,
            )
            terms["step"] = step
            terms["mlx_loss"] = float(loss.item())
            history.append(terms)
    if pending is not None:
        pending = tree_map(lambda value: value / accumulation, pending)
        optimizer.update(model, pending)
        mx.eval(model.parameters(), optimizer.state)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(adapter_out / "adapters.safetensors"), weights)
    history_path = result_dir / "dpo_history.jsonl"
    with history_path.open("w", encoding="utf-8") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    status.update(
        {
            "executed": True,
            "steps": step,
            "pairs": len(rows),
            "history_path": str(history_path),
            "adapter_path": str(adapter_out),
            "peak_memory_gb": mlx_peak_gb(),
            "final_loss": history[-1]["mlx_loss"] if history else None,
            "preference_accuracy": (
                sum(1 for row in history if row["accuracy"]) / len(history) if history else None
            ),
        }
    )
    write_json(result_dir / "status.json", status)
    LOGGER.info("DPO finished. executed=%s steps=%s", status["executed"], step)
    return status


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Cache DPO reference scores or train with DPO.")
    parser.add_argument("--config", default="configs/dpo.yaml")
    parser.add_argument("--phase", choices=["cache-reference", "train"], required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        if args.phase == "cache-reference":
            status = cache_reference(config, execute=args.execute)
        else:
            status = train_dpo(config, execute=args.execute)
    except PipelineError as exc:
        print(json.dumps({"executed": False, "reason": str(exc)}))
        sys.exit(2)
    print(json.dumps({"executed": status["executed"], "reason": status.get("reason"), "phase": status["phase"]}))


if __name__ == "__main__":
    main()
