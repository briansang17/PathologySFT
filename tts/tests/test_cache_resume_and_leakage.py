"""Tests for GenerationCache key isolation, interrupt-safe resume, and split/leakage hygiene.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -m pytest tts/tests/test_cache_resume_and_leakage.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

from tts.cache import GenerationCache
from tts.models.fake_llm import ScriptedLLM
from tts.runner import run_experiment
from tts.schemas import GenConfig, Generation, PathologyExample
from tts.tasks.pathology import DEFAULT_SUBSPLITS_PATH, DEFAULT_TCGA_SPLIT_PATH, Task
from conftest import make_clean_json_payload


class _TinyMemoryTask(Task):
    """Two-example synthetic Task for testing cache and checkpoint resume offline."""

    prompt_version = "v1"
    prompt_template = "Extract JSON:\n{report_text}"
    dataset_name = "synthetic"
    split = "dev_smoke"

    def __init__(self, examples: list[PathologyExample], schema) -> None:
        self._examples = examples
        self.schema = schema

    def load(self) -> list[PathologyExample]:
        return list(self._examples)

    def build_prompt(self, example: PathologyExample) -> str:
        return self.prompt_template.format(report_text=example.report_text)


def test_cache_key_changes_when_any_identity_or_sampler_field_changes(tmp_path: Path) -> None:
    """Cache keys must never collide across models, adapters, prompts, seeds, or sample indices."""
    base_kwargs = dict(
        cache_dir=tmp_path / "cache",
        enabled=True,
        backend="mlx",
        model_id="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        model_revision="rev1",
        adapter_sha256="NONE",
        quantization="4bit_g64",
        prompt_version="v1",
    )
    c_a = GenerationCache(**base_kwargs)
    c_b = GenerationCache(**{**base_kwargs, "adapter_sha256": "3b6e7238"})
    gc0 = GenConfig(0.7, 0.95, 50, 1.0, 768, 42, sample_index=0)
    gc1 = GenConfig(0.7, 0.95, 50, 1.0, 768, 42, sample_index=1)
    gc_temp = GenConfig(0.3, 0.95, 50, 1.0, 768, 42, sample_index=0)

    k_a0 = c_a.make_key(report_id="r1", prompt="Prompt X", gen_config=gc0)
    k_b0 = c_b.make_key(report_id="r1", prompt="Prompt X", gen_config=gc0)
    k_a1 = c_a.make_key(report_id="r1", prompt="Prompt X", gen_config=gc1)
    k_at = c_a.make_key(report_id="r1", prompt="Prompt X", gen_config=gc_temp)
    k_ap = c_a.make_key(report_id="r1", prompt="Prompt Y", gen_config=gc0)

    assert len({k_a0, k_b0, k_a1, k_at, k_ap}) == 5

    c_a.put(k_a0, Generation("{}", input_tokens=10, output_tokens=2, latency=0.05))
    hit = c_a.get(k_a0)
    assert hit is not None and hit.cached is True and hit.wall_clock_sec == 0.0
    assert c_b.get(k_b0) is None


def test_runner_persists_artifacts_and_resumes_without_duplicate_llm_calls(
    tmp_path: Path,
    schema_spec,
    synthetic_example: PathologyExample,
) -> None:
    """Resume skips already-completed examples in predictions.jsonl without calling LLM again."""
    ex2 = PathologyExample(
        **{
            **synthetic_example.__dict__,
            "id": "synthetic_breast_02.txt",
            "patient_id": "TCGA-XX-0002",
        }
    )
    task = _TinyMemoryTask([synthetic_example, ex2], schema_spec)
    cfg = {
        "experiment_id": "unit_resume_test",
        "seed": 42,
        "model": {"backend": "fake", "label": "FakeA", "name": "fake/qwen"},
        "dataset": {"name": "synthetic", "split": "dev_smoke", "prompt_version": "v1"},
        "strategy": {"name": "greedy", "max_new_tokens": 256, "repetition_penalty": 1.0},
        "output": {
            "results_dir": str(tmp_path / "out"),
            "cache_dir": str(tmp_path / "cache"),
            "use_cache": False,
            "resume": True,
        },
    }

    llm1 = ScriptedLLM([make_clean_json_payload()])
    s1 = run_experiment(cfg, llm_override=llm1, task_override=task)
    assert len(llm1.calls) == 2
    assert Path(s1["artifacts"]["resolved_config"]).exists()
    assert Path(s1["artifacts"]["manifest"]).exists()
    assert Path(s1["artifacts"]["summary_json"]).exists()
    assert Path(s1["artifacts"]["audit_sample_jsonl"]).exists()

    llm2 = ScriptedLLM([make_clean_json_payload()])
    s2 = run_experiment(cfg, llm_override=llm2, task_override=task)
    assert len(llm2.calls) == 0
    assert s2["overall"]["headline"] == s1["overall"]["headline"]


def test_dev_subsplits_and_tcga242_split_have_zero_report_or_patient_leakage() -> None:
    """Verify zero report or patient overlap across dev_prompt, dev_cal, and final."""
    tcga = json.loads(DEFAULT_TCGA_SPLIT_PATH.read_text(encoding="utf-8"))
    sub = json.loads(DEFAULT_SUBSPLITS_PATH.read_text(encoding="utf-8"))

    dev_ids = set(tcga["dev_report_ids"])
    final_ids = set(tcga["final_report_ids"])
    prompt_ids = set(sub["dev_prompt_report_ids"])
    cal_ids = set(sub["dev_cal_report_ids"])
    pilot_ids = set(sub["dev_pilot_report_ids"])
    smoke_ids = set(sub["dev_smoke_report_ids"])

    assert dev_ids.isdisjoint(final_ids)
    assert prompt_ids.isdisjoint(cal_ids)
    assert (prompt_ids | cal_ids) == dev_ids
    assert pilot_ids.issubset(prompt_ids)
    assert smoke_ids.issubset(prompt_ids)
    assert set(sub["dev_prompt_patient_ids"]).isdisjoint(set(sub["dev_cal_patient_ids"]))
    assert set(tcga["dev_patient_ids"]).isdisjoint(set(tcga["final_patient_ids"]))
