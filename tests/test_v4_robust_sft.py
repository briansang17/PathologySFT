"""Unit tests for the v4 format-robust SFT recipe and cross-format promotion gate."""

from __future__ import annotations

import random
from pathlib import Path

from data.build_dataset_v4 import paraphrase_row_prompt
from data.prompts_v3 import EXTRACTION_V3, QA_V3
from data.prompts_v4 import EXTRACTION_TEMPLATES, QA_TEMPLATES, pick_template
from evaluation.cross_format_gate import score_choice_format_gate
from training.train_sft import build_mlx_config
from utils.config import load_config


def test_v4_paraphrasing_preserves_context_and_varies_header():
    rng = random.Random(42)
    seen = {pick_template(EXTRACTION_TEMPLATES, rng, canonical_prob=0.2) for _ in range(40)}
    assert len(seen) >= 2
    assert EXTRACTION_V3 in EXTRACTION_TEMPLATES
    assert QA_V3 in QA_TEMPLATES

    row = {"task": "qa", "prompt": f"{QA_V3}\n\nQuestion: What is the grade?\n\nReport:\nGrade 2."}
    updated = paraphrase_row_prompt(row, random.Random(7), canonical_prob=0.0)
    assert updated["prompt"].endswith("\n\nQuestion: What is the grade?\n\nReport:\nGrade 2.")
    assert updated["prompt_variant"] == "paraphrase_v4"
    assert not updated["prompt"].startswith(QA_V3)


def test_cross_format_gate_flags_v1_gemma_sft_vs_gemma_choice():
    sft_path = Path("results/predictions/hancock_grade_gemma_sft.jsonl")
    choice_path = Path("results/predictions/hancock_grade_gemma_choice.jsonl")
    if sft_path.exists():
        res_sft = score_choice_format_gate(sft_path)
        assert res_sft["passed"] is False
        assert res_sft["boilerplate_leak_rate"] > 0.5
    if choice_path.exists():
        res_choice = score_choice_format_gate(choice_path)
        assert res_choice["passed"] is True
        assert res_choice["format_valid_rate"] >= 0.99
        assert res_choice["boilerplate_leak_rate"] == 0.0


def test_v4_choice_cap_preserves_rows():
    import random

    from data.choice_sft import _cap_conflicts

    raw = [
        {"task": "choice", "choice_subtask": "grade", "target": "agree", "prompt": "p1", "completion": "1"},
        {"task": "choice", "choice_subtask": "grade", "target": "conflict", "prompt": "p2", "completion": "NONE"},
        {"task": "choice", "choice_subtask": "nodes", "target": "agree", "prompt": "p3", "completion": "1"},
    ]
    mapped = [dict(r, task=r["choice_subtask"]) for r in raw]
    capped = [dict(r, task="choice") for r in _cap_conflicts(mapped, random.Random(42))]
    assert len(capped) == 3
    assert all(r["task"] == "choice" for r in capped)


def test_v4_sft_configs_pass_mlx_validation(tmp_path):
    dummy_dir = tmp_path / "v4_dummy"
    dummy_dir.mkdir()
    (dummy_dir / "train.jsonl").write_text('{"prompt":"p","completion":"c"}\n', encoding="utf-8")
    for cfg_path in ("configs/training/sft_v4_gemma3_1b.yaml", "configs/training/sft_v4_qwen25_15b.yaml"):
        cfg = load_config(cfg_path)
        cfg["data"] = str(dummy_dir)
        resolved = build_mlx_config(cfg)
        assert resolved["fine_tune_type"] == "lora"
        assert resolved["batch_size"] == 1
        assert resolved["lora_parameters"]["scale"] == 10.0
        assert resolved["lora_parameters"]["dropout"] == 0.08
        assert resolved["save_every"] == 250
