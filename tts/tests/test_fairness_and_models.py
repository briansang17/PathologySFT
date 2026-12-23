"""Tests for A/B fairness parity, explicit sampler checks, final-split lock, and MLX adapter isolation.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m pytest tts/tests/test_fairness_and_models.py -q
"""

from __future__ import annotations

import copy
import pytest

from tts.models.fake_llm import ScriptedLLM
from tts.runner import load_yaml_config, validate_ab_config_parity
from tts.schemas import GenConfig, PathologyExample
from tts.strategies.greedy import GreedyStrategy
from tts.tasks.pathology import REPO_ROOT, TTS_ROOT, PathologyTask, SchemaSpec
from conftest import make_clean_json_payload


def test_genconfig_requires_explicit_sampler_parameters() -> None:
    """GenConfig must reject None or invalid sampler bounds so backend defaults never leak."""
    cfg = GenConfig(
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=768,
        seed=42,
    )
    assert cfg.effective_seed() == 42
    with pytest.raises(ValueError, match="must be set explicitly"):
        GenConfig(None, 1.0, 0, 1.0, 768, 42)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperature"):
        GenConfig(-0.1, 1.0, 0, 1.0, 768, 42)
    with pytest.raises(ValueError, match="top_p"):
        GenConfig(0.5, 0.0, 0, 1.0, 768, 42)


def test_ab_config_parity_passes_on_paired_phase2_configs_and_catches_drift() -> None:
    """Paired Phase 2 YAML configs must satisfy strict fairness parity and fail on any drift."""
    pairs = [
        ("configs/smoke-dev-3r/a0_smoke.yaml", "configs/smoke-dev-3r/b0_smoke.yaml"),
        ("configs/pilot-dev-20r/a0_pilot_v1.yaml", "configs/pilot-dev-20r/b0_pilot_v1.yaml"),
        (
            "configs/pilot-dev-20r/a0_pilot_sft_native.yaml",
            "configs/pilot-dev-20r/b0_pilot_sft_native.yaml",
        ),
        ("configs/pilot-tts-20r/a_s2_schema_retry_v1.yaml", "configs/pilot-tts-20r/b_s2_schema_retry_v1.yaml"),
        ("configs/pilot-tts-20r/a_s3_sc3_v1.yaml", "configs/pilot-tts-20r/b_s3_sc3_v1.yaml"),
        ("configs/pilot-tts-20r/a_s4_ewsc3_v1.yaml", "configs/pilot-tts-20r/b_s4_ewsc3_v1.yaml"),
        ("configs/pilot-tts-20r/a_s5_bon3_v1.yaml", "configs/pilot-tts-20r/b_s5_bon3_v1.yaml"),
        ("configs/pilot-tts-20r/a_s6_refine1_v1.yaml", "configs/pilot-tts-20r/b_s6_refine1_v1.yaml"),
        ("configs/pilot-tts-20r/a_s7_chunked_v1.yaml", "configs/pilot-tts-20r/b_s7_chunked_v1.yaml"),
        ("configs/pilot-tts-20r/a_s8_adaptive_v1.yaml", "configs/pilot-tts-20r/b_s8_adaptive_v1.yaml"),
    ]
    for rel_a, rel_b in pairs:
        ca = load_yaml_config(TTS_ROOT / rel_a)
        cb = load_yaml_config(TTS_ROOT / rel_b)
        validate_ab_config_parity(ca, cb)

        drifted = copy.deepcopy(cb)
        drifted["strategy"]["max_new_tokens"] = 512
        with pytest.raises(ValueError, match="parity check failed"):
            validate_ab_config_parity(ca, drifted)

        prompt_drifted = copy.deepcopy(cb)
        prompt_drifted["dataset"]["prompt_version"] = "other_prompt"
        with pytest.raises(ValueError, match="parity check failed"):
            validate_ab_config_parity(ca, prompt_drifted)


def test_strategy_rejects_unstripped_gold_labels(
    schema_spec: SchemaSpec,
    synthetic_example: PathologyExample,
) -> None:
    """Strategies must refuse to run if gold_fields was not stripped beforehand."""
    llm = ScriptedLLM([make_clean_json_payload()])
    strat = GreedyStrategy(llm, schema_spec)
    with pytest.raises(AssertionError, match="gold_fields"):
        strat.run(synthetic_example, lambda ex: ex.report_text)

    res = strat.run(synthetic_example.without_gold(), lambda ex: ex.report_text)
    assert res.final_prediction.schema_valid is True


def test_tcga242_final_split_is_locked_by_default() -> None:
    """Loading TCGA-242 'final' must raise PermissionError unless explicitly unlocked."""
    with pytest.raises(PermissionError, match="final"):
        PathologyTask(split="final", allow_final_split=False)


@pytest.mark.mlx_hw
def test_mlx_adapter_isolation_behavioral_difference_and_greedy_determinism() -> None:
    """Verify Model A has 0 LoRA layers, Model B loads 3b6e7238..., differs behaviorally, and is deterministic."""
    from tts.models.mlx_llm import MLXLLM

    probe = (
        'Extract documented pathology findings as JSON only.\n\n'
        'Report:\nFINAL DIAGNOSIS: Right colon adenocarcinoma, moderately differentiated, '
        'tumor size 3.2 cm, margins uninvolved, 0 of 16 lymph nodes positive.'
    )
    gen_cfg = GenConfig(
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=256,
        seed=42,
    )

    llm_a = MLXLLM("mlx-community/Qwen2.5-1.5B-Instruct-4bit", adapter_path=None)
    try:
        state_a = llm_a.verify_adapter_state()
        assert state_a["lora_module_count"] == 0
        assert state_a["weights_sha256"] == "NONE"
        out_a1 = llm_a.generate(probe, gen_cfg)
        out_a2 = llm_a.generate(probe, gen_cfg)
        assert out_a1.text == out_a2.text
        assert out_a1.output_tokens == out_a2.output_tokens
        assert out_a1.output_tokens_per_sec > 0.0
    finally:
        llm_a.close()

    adapter_dir = REPO_ROOT / "results" / "mac_ablation_suite" / "_adapters" / "qwen25_15b" / "sft"
    llm_b = MLXLLM("mlx-community/Qwen2.5-1.5B-Instruct-4bit", adapter_path=adapter_dir)
    try:
        state_b = llm_b.verify_adapter_state()
        assert state_b["lora_module_count"] > 0
        assert state_b["weights_sha256"].startswith("3b6e72387773abd459ce3c75cd3af0fe")
        out_b1 = llm_b.generate(probe, gen_cfg)
        out_b2 = llm_b.generate(probe, gen_cfg)
        assert out_b1.text == out_b2.text
        assert out_b1.text != out_a1.text
    finally:
        llm_b.close()
