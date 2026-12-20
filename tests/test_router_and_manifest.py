"""Unit tests for Stage 4 TaskAdapterRouter and truncation-safe fitting."""

from __future__ import annotations

import pytest

from data.extract_v2 import extract_report_v2
from data.prompts import summary_prompt
from filtering.filter_v2 import fit_row_truncation_safe
from training.router import TaskAdapterRouter
from training.train_sft import _parse_tokens_processed


class _CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(self, ids):
        return "".join(ids)

    def apply_chat_template(self, messages, add_generation_prompt=False, return_dict=False):
        txt = "".join(m["content"] for m in messages)
        if add_generation_prompt:
            txt += "<gen>"
        return list(txt)


def test_task_adapter_router_routes_by_task_and_never_merges():
    router = TaskAdapterRouter(
        {
            "extraction": "adapters/v2/stage4_extraction_budget_b",
            "qa": "adapters/v2/stage4_qa_budget_a",
            "summarization": "adapters/v2/stage4_summarization_budget_b",
            "uncertainty": None,
        }
    )
    assert router.adapter_for("extraction") == "adapters/v2/stage4_extraction_budget_b"
    assert router.adapter_for("qa") == "adapters/v2/stage4_qa_budget_a"
    assert router.adapter_for("summarization") == "adapters/v2/stage4_summarization_budget_b"
    assert router.adapter_for("uncertainty") is None
    assert router.to_dict()["merge_adapters"] is False
    with pytest.raises(ValueError):
        router.adapter_for("unknown_task")


def test_truncation_safe_fitter_preserves_completion_numbers():
    report = (
        "GROSS DESCRIPTION: " + ("unremarkable fatty tissue fragment. " * 40)
        + "\nFINAL DIAGNOSIS: Breast, left: Invasive ductal carcinoma, grade 2. "
        + "Tumor size: 2.3 cm. 1 of 4 lymph nodes positive."
    )
    v2 = extract_report_v2(report)
    row = {
        "task": "summarization",
        "prompt": summary_prompt(report),
        "completion": "Diagnosis/histology: invasive ductal carcinoma.\nTumor size: 2.3 cm.\nLymph nodes: 1 positive out of 4 examined.",
        "reference": {"extraction_v2": v2.model_dump(mode="json")},
    }
    fitted, status = fit_row_truncation_safe(row, _CharTokenizer(), limit=900)
    assert fitted is not None
    assert status == "truncated"
    assert "2.3" in fitted["prompt"]
    assert "1 of 4" in fitted["prompt"]


def test_parse_tokens_processed_handles_progress_bar(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        "  230    0.312 ▼       50    41.2k\n"
        "  240    0.295 ▼       52    43.5k\n"
        "save  0000240_adapters.safetensors\n"
        "train ██████████████████████████████ 100% · 240/240\n",
        encoding="utf-8",
    )
    assert _parse_tokens_processed(log) == 43500

    log2 = tmp_path / "train2.log"
    log2.write_text(
        "  4000    0.118 ▼       50    731.0k\n"
        "train ██████████████████████████████ 100% · 4,000/4,000\n",
        encoding="utf-8",
    )
    assert _parse_tokens_processed(log2) == 731000
