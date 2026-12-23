"""End-to-end experiment runner with config validation, caching, resume, and manifest logging.

Orchestrates:
  1. Config resolution & paired A/B parity verification (`validate_ab_config_parity`)
  2. Task loading (`PathologyTask`) + gold stripping before strategy execution
  3. Backend loading (`MLXLLM`, `LocalLLM`, or `ScriptedLLM`) + adapter assertion
  4. Content-addressed `GenerationCache` + interrupt-safe JSONL `RunCheckpointStore`
  5. `tqdm` progress bar execution & `Evaluator` scoring
  6. Side-by-side output persistence (`resolved_config.yaml`, `manifest.json`,
     `predictions.jsonl`, `summary.json`, `audit_sample.jsonl`) and `llm.close()`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m tts.run --config tts/configs/smoke-dev-3r/a0_smoke.yaml
"""

from __future__ import annotations

import copy
import datetime
import json
import uuid
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from tts.cache import GenerationCache, RunCheckpointStore, sha256_text
from tts.evaluation.evaluator import Evaluator
from tts.manifest import write_manifest_and_config
from tts.models.base import LLM
from tts.models.fake_llm import ScriptedLLM
from tts.schemas import (
    CandidateTrace,
    ComputeRecord,
    ExtractedField,
    ExtractionRecord,
    ExtractionStatus,
    Generation,
    InferenceResult,
    VerificationStatus,
)
from tts.strategies.base import InferenceStrategy
from tts.strategies.greedy import GreedyStrategy
from tts.tasks.pathology import REPO_ROOT, TTS_ROOT, PathologyTask, SchemaSpec

ALLOWED_AB_DIFF_PATHS = {
    ("experiment_id",),
    ("description",),
    ("model", "label"),
    ("model", "adapter_path"),
    ("output", "results_dir"),
}


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML configuration file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}")
    return data


def _diff_nested(
    a: Any,
    b: Any,
    prefix: tuple[str, ...] = (),
) -> list[tuple[tuple[str, ...], Any, Any]]:
    """Recursively list `(key_path, val_a, val_b)` differences between two config trees."""
    diffs: list[tuple[tuple[str, ...], Any, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a.keys()) | set(b.keys())):
            diffs.extend(_diff_nested(a.get(key), b.get(key), prefix + (str(key),)))
        return diffs
    if a != b:
        diffs.append((prefix, a, b))
    return diffs


def validate_ab_config_parity(
    cfg_a: dict[str, Any],
    cfg_b: dict[str, Any],
    *,
    allow_prompt_diff: bool = False,
) -> None:
    """Raise ValueError if Model A and Model B configs differ in any non-identity setting."""
    allowed = set(ALLOWED_AB_DIFF_PATHS)
    if allow_prompt_diff:
        allowed.add(("dataset", "prompt_version"))
    violations = [
        (".".join(path), va, vb)
        for path, va, vb in _diff_nested(cfg_a, cfg_b)
        if path not in allowed
    ]
    if violations:
        formatted = "; ".join(f"{k}: A={va!r} vs B={vb!r}" for k, va, vb in violations)
        raise ValueError(f"A/B config fairness parity check failed! Disallowed diffs: {formatted}")


def build_llm_from_config(model_cfg: dict[str, Any], *, llm_override: LLM | None = None) -> LLM:
    """Instantiate `MLXLLM`, `LocalLLM`, or `ScriptedLLM` from `config['model']`."""
    if llm_override is not None:
        llm_override.verify_adapter_state()
        return llm_override

    backend = str(model_cfg.get("backend", "mlx")).lower()
    model_name = str(model_cfg["name"])
    adapter_raw = model_cfg.get("adapter_path")
    adapter_path: str | None = None
    if adapter_raw:
        ap = Path(adapter_raw)
        if not ap.is_absolute():
            ap = (REPO_ROOT / ap) if (REPO_ROOT / ap).exists() else (TTS_ROOT / ap)
        adapter_path = str(ap)

    if backend == "mlx":
        from tts.models.mlx_llm import MLXLLM

        return MLXLLM(model_name, adapter_path=adapter_path)
    if backend == "transformers":
        from tts.models.local_llm import LocalLLM

        return LocalLLM(
            model_name,
            adapter_path=adapter_path,
            device=str(model_cfg.get("device", "auto")),
            dtype=str(model_cfg.get("dtype", "auto")),
        )
    if backend == "fake":
        responses = model_cfg.get("scripted_responses") or ["{}"]
        return ScriptedLLM(responses, model_name=model_name, adapter_path=adapter_path)
    raise ValueError(f"Unknown model backend: {backend!r}")


def build_strategy_from_config(
    strategy_cfg: dict[str, Any],
    *,
    llm: LLM,
    schema: SchemaSpec,
    cache: GenerationCache | None,
    seed: int,
) -> InferenceStrategy:
    """Instantiate any configured InferenceStrategy (`S1` through `S8`)."""
    from tts.strategies import (
        AdaptiveBudgetStrategy,
        BestOfNStrategy,
        ChunkedHierarchicalStrategy,
        EvidenceWeightedSCStrategy,
        IterativeRefinementStrategy,
        SchemaRetryAndGateStrategy,
        SelfConsistencyStrategy,
    )

    sname = str(strategy_cfg.get("name", "greedy")).lower()
    if sname == "greedy":
        return GreedyStrategy(
            llm,
            schema,
            max_new_tokens=int(strategy_cfg.get("max_new_tokens", 1280)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.0)),
            seed=seed,
            cache=cache,
        )
    if sname == "schema_retry":
        return SchemaRetryAndGateStrategy(
            llm,
            schema,
            max_retries=int(strategy_cfg.get("max_retries", 1)),
            max_new_tokens=int(strategy_cfg.get("max_new_tokens", 1280)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.0)),
            retry_repetition_penalty=float(strategy_cfg.get("retry_repetition_penalty", 1.08)),
            apply_verifier_gate=bool(strategy_cfg.get("apply_verifier_gate", True)),
            seed=seed,
            cache=cache,
        )
    if sname == "self_consistency":
        return SelfConsistencyStrategy(
            llm,
            schema,
            num_samples=int(strategy_cfg.get("num_samples", 4)),
            temperature=float(strategy_cfg.get("temperature", 0.6)),
            top_p=float(strategy_cfg.get("top_p", 0.95)),
            top_k=int(strategy_cfg.get("top_k", 50)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.05)),
            max_new_tokens=int(strategy_cfg.get("max_new_tokens", 960)),
            seed=seed,
            cache=cache,
        )
    if sname == "evidence_weighted_sc":
        return EvidenceWeightedSCStrategy(
            llm,
            schema,
            num_samples=int(strategy_cfg.get("num_samples", 4)),
            temperature=float(strategy_cfg.get("temperature", 0.6)),
            top_p=float(strategy_cfg.get("top_p", 0.95)),
            top_k=int(strategy_cfg.get("top_k", 50)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.05)),
            max_new_tokens=int(strategy_cfg.get("max_new_tokens", 960)),
            apply_verifier_gate=bool(strategy_cfg.get("apply_verifier_gate", True)),
            seed=seed,
            cache=cache,
        )
    if sname == "best_of_n":
        return BestOfNStrategy(
            llm,
            schema,
            num_samples=int(strategy_cfg.get("num_samples", 4)),
            temperature=float(strategy_cfg.get("temperature", 0.6)),
            top_p=float(strategy_cfg.get("top_p", 0.95)),
            top_k=int(strategy_cfg.get("top_k", 50)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.05)),
            max_new_tokens=int(strategy_cfg.get("max_new_tokens", 960)),
            use_llm_critic=bool(strategy_cfg.get("use_llm_critic", False)),
            critic_top_k=int(strategy_cfg.get("critic_top_k", 2)),
            apply_verifier_gate=bool(strategy_cfg.get("apply_verifier_gate", True)),
            seed=seed,
            cache=cache,
        )
    if sname == "iterative_refinement":
        return IterativeRefinementStrategy(
            llm,
            schema,
            max_rounds=int(strategy_cfg.get("max_rounds", 1)),
            use_llm_critic=bool(strategy_cfg.get("use_llm_critic", True)),
            apply_verifier_gate=bool(strategy_cfg.get("apply_verifier_gate", True)),
            max_new_tokens=int(strategy_cfg.get("max_new_tokens", 1280)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.0)),
            refine_repetition_penalty=float(strategy_cfg.get("refine_repetition_penalty", 1.08)),
            seed=seed,
            cache=cache,
        )
    if sname == "chunked_hierarchical":
        return ChunkedHierarchicalStrategy(
            llm,
            schema,
            chunk_trigger_chars=int(strategy_cfg.get("chunk_trigger_chars", 2600)),
            max_chunk_chars=int(strategy_cfg.get("max_chunk_chars", 2800)),
            max_chunks=int(strategy_cfg.get("max_chunks", 4)),
            max_new_tokens=int(strategy_cfg.get("max_new_tokens", 960)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.06)),
            apply_verifier_gate=bool(strategy_cfg.get("apply_verifier_gate", True)),
            seed=seed,
            cache=cache,
        )
    if sname == "adaptive_budget":
        return AdaptiveBudgetStrategy(
            llm,
            schema,
            min_accept_score=float(strategy_cfg.get("min_accept_score", 0.85)),
            long_report_token_threshold=int(strategy_cfg.get("long_report_token_threshold", 2400)),
            escalation_samples=int(strategy_cfg.get("escalation_samples", 4)),
            temperature=float(strategy_cfg.get("temperature", 0.6)),
            top_p=float(strategy_cfg.get("top_p", 0.95)),
            top_k=int(strategy_cfg.get("top_k", 50)),
            repetition_penalty=float(strategy_cfg.get("repetition_penalty", 1.05)),
            greedy_max_new_tokens=int(strategy_cfg.get("greedy_max_new_tokens", 1280)),
            sample_max_new_tokens=int(strategy_cfg.get("sample_max_new_tokens", 960)),
            apply_verifier_gate=bool(strategy_cfg.get("apply_verifier_gate", True)),
            seed=seed,
            cache=cache,
        )
    raise ValueError(f"Unsupported strategy={sname!r}")


def _deserialize_inference_result(row: dict[str, Any]) -> InferenceResult:
    """Rehydrate a saved JSONL prediction dict back into an `InferenceResult` on resume."""
    fp = row["final_prediction"]
    fields: dict[str, ExtractedField] = {}
    for fname, fd in fp["fields"].items():
        offs = tuple(fd["evidence_offsets"]) if fd.get("evidence_offsets") else None
        fields[fname] = ExtractedField(
            field_name=fname,
            status=ExtractionStatus(fd["status"]),
            raw_status=fd.get("raw_status"),
            raw_value=fd.get("raw_value"),
            normalized_value=fd.get("normalized_value"),
            unit=fd.get("unit"),
            evidence_text=fd.get("evidence_text"),
            evidence_offsets=offs,  # type: ignore[arg-type]
            exact_substring=bool(fd.get("exact_substring", False)),
            normalized_substring=bool(fd.get("normalized_substring", False)),
            confidence=fd.get("confidence"),
            calibrated=bool(fd.get("calibrated", False)),
            verification_status=VerificationStatus(fd.get("verification_status", "UNCHECKED")),
            verification_reasons=list(fd.get("verification_reasons") or []),
            verifier_scores=dict(fd.get("verifier_scores") or {}),
        )
    rec = ExtractionRecord(
        fields=fields,
        schema_valid=bool(fp.get("schema_valid", True)),
        parse_recovered=bool(fp.get("parse_recovered", False)),
        missing_keys=list(fp.get("missing_keys") or []),
        duplicate_keys=list(fp.get("duplicate_keys") or []),
        validation_flags=list(fp.get("validation_flags") or []),
    )
    cands: list[CandidateTrace] = []
    for cd in row.get("candidates") or []:
        gd = cd["generation"]
        gen = Generation(
            text=gd["text"],
            input_tokens=int(gd["input_tokens"]),
            output_tokens=int(gd["output_tokens"]),
            latency=float(gd["latency"]),
            truncated=bool(gd.get("truncated", False)),
            cached=True,
            wall_clock_sec=0.0,
        )
        cands.append(
            CandidateTrace(
                candidate_index=int(cd["candidate_index"]),
                stage=str(cd["stage"]),
                raw_response=str(cd["raw_response"]),
                extraction=None,
                verification=None,
                generation=gen,
                error_type=cd.get("error_type"),
                error_source=cd.get("error_source"),
            )
        )
    comp_d = row.get("compute") or {}
    comp = ComputeRecord(**{k: comp_d[k] for k in comp_d if k in ComputeRecord.__dataclass_fields__})
    return InferenceResult(
        example_id=str(row["example_id"]),
        patient_id=str(row["patient_id"]),
        final_prediction=rec,
        candidates=cands,
        verifier_decisions=dict(row.get("verifier_decisions") or {}),
        compute=comp,
        metadata=dict(row.get("metadata") or {}),
    )


def _resolve_dir(raw_path: str | Path) -> Path:
    """Resolve an output or cache path relative to `TTS_ROOT` if not absolute."""
    p = Path(raw_path)
    return p if p.is_absolute() else (TTS_ROOT / p)


def run_experiment(
    config: dict[str, Any],
    *,
    llm_override: LLM | None = None,
    task_override: PathologyTask | None = None,
) -> dict[str, Any]:
    """Execute a full configured experiment and return its summary dictionary."""
    cfg = copy.deepcopy(config)
    seed = int(cfg.get("seed", 42))
    ds_cfg = cfg.get("dataset") or {}
    model_cfg = cfg.get("model") or {}
    strat_cfg = cfg.get("strategy") or {}
    out_cfg = cfg.get("output") or {}

    base_exp_id = str(
        cfg.get("experiment_id")
        or f"{model_cfg.get('label', 'model')}_{strat_cfg.get('name', 'greedy')}_{ds_cfg.get('split', 'dev')}"
    )
    use_unique_suffix = bool(out_cfg.get("append_timestamp_uuid", False))
    if use_unique_suffix:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        experiment_id = f"{base_exp_id}_{ts}_{uuid.uuid4().hex[:6]}"
    else:
        experiment_id = base_exp_id

    out_dir = _resolve_dir(out_cfg.get("results_dir", "results/dev"))
    cache_dir = _resolve_dir(out_cfg.get("cache_dir", "results/cache"))
    resume = bool(out_cfg.get("resume", True))

    task = task_override or PathologyTask(
        dataset_name=str(ds_cfg.get("name", "tcga242")),
        split=str(ds_cfg.get("split", "dev_pilot")),
        prompt_version=str(ds_cfg.get("prompt_version", "v1")),
        schema_path=ds_cfg.get("schema_path"),
        start_example=int(ds_cfg.get("start_example", 0)),
        max_examples=ds_cfg.get("max_examples"),
        allow_final_split=bool(ds_cfg.get("allow_final_split", False)),
    )
    examples = task.load()
    if not examples:
        raise RuntimeError(f"Task loaded 0 examples for split={task.split!r}")

    llm = build_llm_from_config(model_cfg, llm_override=llm_override)
    try:
        model_meta = llm.model_metadata()
        adapter_sha = str((model_meta.get("adapter_state") or {}).get("weights_sha256", "NONE"))
        cache = GenerationCache(
            cache_dir,
            enabled=bool(out_cfg.get("use_cache", True)),
            backend=str(model_meta["backend"]),
            model_id=str(model_meta["model_name"]),
            model_revision=str(model_meta["model_revision"]),
            adapter_sha256=adapter_sha,
            quantization=str(model_meta["quantization"]),
            prompt_version=task.prompt_version,
        )
        strategy = build_strategy_from_config(
            strat_cfg,
            llm=llm,
            schema=task.schema,
            cache=cache,
            seed=seed,
        )

        cfg_path, manifest_path = write_manifest_and_config(
            out_dir=out_dir,
            experiment_id=experiment_id,
            resolved_config=cfg,
            model_meta=model_meta,
            prompt_sha256=sha256_text(task.prompt_template),
            example_ids=[ex.id for ex in examples],
            patient_ids=[ex.patient_id for ex in examples],
            repo_root=REPO_ROOT,
        )

        pred_path = out_dir / f"{experiment_id}.predictions.jsonl"
        ckpt = RunCheckpointStore(pred_path)
        completed_map = ckpt.load_completed() if resume else {}
        if not resume and pred_path.exists():
            pred_path.unlink()

        results: list[InferenceResult] = []
        pbar = tqdm(examples, desc=f"Running {experiment_id}", unit="report")
        for ex in pbar:
            if resume and ex.id in completed_map:
                res = _deserialize_inference_result(completed_map[ex.id])
                results.append(res)
                continue
            # Strip gold_fields BEFORE passing to strategy so ground truth cannot leak
            res = strategy.run(ex.without_gold(), task.build_prompt)
            ckpt.append(res.to_dict())
            results.append(res)
            pbar.set_postfix(
                tok_s=f"{res.compute.output_tokens_per_sec:.1f}",
                valid=int(res.final_prediction.schema_valid),
            )

        evaluator = Evaluator(task.schema)
        eval_summary, audit_rows = evaluator.evaluate(
            results,
            examples,
            audit_sample_size=int(out_cfg.get("audit_sample_size", 30)),
            seed=seed,
        )

        audit_path = out_dir / f"{experiment_id}.audit_sample.jsonl"
        with audit_path.open("w", encoding="utf-8") as ah:
            for row in audit_rows:
                ah.write(json.dumps(row, ensure_ascii=False) + "\n")

        full_summary = {
            "experiment_id": experiment_id,
            "description": cfg.get("description", ""),
            "model_label": model_cfg.get("label", model_meta["model_name"]),
            "model": model_meta,
            "dataset": {
                "name": task.dataset_name,
                "split": task.split,
                "prompt_version": task.prompt_version,
                "n_examples": len(examples),
                "n_unique_patients": len({ex.patient_id for ex in examples}),
            },
            "strategy": strat_cfg,
            "seed": seed,
            "artifacts": {
                "resolved_config": str(cfg_path),
                "manifest": str(manifest_path),
                "predictions_jsonl": str(pred_path),
                "audit_sample_jsonl": str(audit_path),
            },
            **eval_summary,
        }
        summary_path = out_dir / f"{experiment_id}.summary.json"
        summary_path.write_text(
            json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        full_summary["artifacts"]["summary_json"] = str(summary_path)
        return full_summary
    finally:
        if llm_override is None:
            llm.close()
