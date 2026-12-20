"""Tests for repaired invasion labels, summary targets, and truncation."""

import json

from data.extract import extract_report
from data.generate_summaries import render_summary, summary_example
from data.ceoa_summary_filter import summary_matches_extractor
from data.generate_summary_preferences import (
    preference_record,
    preference_records,
    rejected_numeric_hallucination,
    rejected_summary,
)
from data.summary_consistency import summary_omits_documented_field
from evaluation.score_colab_ablations import score_ablation_suite
from training.colab_train_sft_dpo import _find_latest_checkpoint
from training.fit_sequences import compact_report_body, fit_prompt
from training.mac_mlx_ablation_suite import find_latest_mlx_adapter


OCR_LVI = """
FINAL DIAGNOSIS: Breast, right:
Invasive ductal carcinoma.
NEGATIVE FOR LYMPHVASCULAR INVASION.
NO LYMPH VASCULAR INVASION IDENTIFIED.
Margins negative.
11 LYMPH NODES ARE NEGATIVE FOR TUMOR.
"""

COLON_VASCULAR = """
FINAL DIAGNOSIS: Colon:
Adenocarcinoma.
Vascular invasion: Negative.
Regional lymph nodes: 0/22.
"""

WORD_NODES = """
FINAL DIAGNOSIS: Breast, left:
Invasive ductal carcinoma.
SEVEN OF ELEVEN EXAMINED LYMPH NODES WITH METASTATIC CARCINOMA.
"""

LATE_DIAGNOSIS = (
    "GROSS DESCRIPTION: " + ("specimen received in formalin. " * 80)
    + "FINAL DIAGNOSIS: Breast, right: Invasive ductal carcinoma. "
    + "Negative for lymphovascular invasion. Margins negative."
)


class FakeTokenizer:
    """Character tokenizer used only to test window selection."""

    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(self, ids):
        return "".join(ids)

    def apply_chat_template(self, messages, add_generation_prompt=False, return_dict=False):
        text = "".join(message["content"] for message in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return list(text)


def test_ocr_lymphvascular_and_split_lymph_vascular_are_absent():
    payload = extract_report(OCR_LVI)[0].model_dump(mode="json")
    assert payload["lymphovascular_invasion"]["status"] == "absent"
    assert payload["lymph_nodes_positive"]["status"] == "absent"
    assert payload["lymph_nodes_examined"]["value"] == 11
    assert payload["laterality"]["value"] == "right"


def test_colon_vascular_invasion_negative_is_absent():
    payload = extract_report(COLON_VASCULAR)[0].model_dump(mode="json")
    assert payload["lymphovascular_invasion"]["status"] == "absent"
    assert payload["lymph_nodes_positive"]["status"] == "absent"
    assert payload["lymph_nodes_examined"]["value"] == 22


def test_word_node_counts_are_read_without_summing():
    payload = extract_report(WORD_NODES)[0].model_dump(mode="json")
    assert payload["lymph_nodes_positive"]["status"] == "present"
    assert payload["lymph_nodes_positive"]["value"] == 7
    assert payload["lymph_nodes_examined"]["value"] == 11


def test_space_invasion_cap_labels_and_synoptic_node_counts():
    space = extract_report("Lymphovascular space invasion: present.")[0].model_dump(mode="json")
    assert space["lymphovascular_invasion"]["status"] == "present"
    denied = extract_report("Perineural and lymphovascular invasion are not identified.")[0].model_dump(mode="json")
    assert denied["lymphovascular_invasion"]["status"] == "absent"
    suspicious = extract_report(
        "LYMPHATIC/VASCULAR INVASION: FEW FOCI SUSPICIOUS FOR LYMPHOVASCULAR. INVASION"
    )[0].model_dump(mode="json")
    assert suspicious["lymphovascular_invasion"]["status"] == "indeterminate"
    cap = extract_report("LYMPHATIC (SMALL VESSEL) INVASION (L): Present.")[0].model_dump(mode="json")
    assert cap["lymphovascular_invasion"]["status"] == "present"
    nodes = extract_report(
        "FIVE (5) PERIBRONCHIAL LYMPH NODES ARE NEGATIVE FOR METASTATIC CARCINOMA."
    )[0].model_dump(mode="json")
    assert nodes["lymph_nodes_positive"]["status"] == "absent"
    assert nodes["lymph_nodes_examined"]["value"] == 5
    synoptic = extract_report("Number examined: 21. Number involved: 4.")[0].model_dump(mode="json")
    assert synoptic["lymph_nodes_examined"]["value"] == 21
    assert synoptic["lymph_nodes_positive"]["value"] == 4
    bare = extract_report("there is deep myometrial invasion and lymphovascular. space invasion.")[0].model_dump(mode="json")
    assert bare["lymphovascular_invasion"]["status"] == "present"
    thirty = extract_report("Thirty-one left neck dissection lymph nodes, negative for tumor.")[0].model_dump(mode="json")
    assert thirty["lymph_nodes_positive"]["status"] == "absent"
    assert thirty["lymph_nodes_examined"]["value"] == 31
    free = extract_report("Lymph Nodes: Free of tumor. Number of nodes examined: 3.")[0].model_dump(mode="json")
    assert free["lymph_nodes_positive"]["status"] == "absent"
    assert free["lymph_nodes_examined"]["value"] == 3


def test_summary_states_documented_lvi_instead_of_listing_it_missing():
    payload = extract_report(OCR_LVI)[0].model_dump(mode="json")
    summary = render_summary(payload)
    assert "Lymphovascular invasion: explicitly absent." in summary
    assert "lymphovascular_invasion" not in summary.split("Not documented:")[-1]
    assert summary_omits_documented_field(OCR_LVI, summary) == []
    assert summary_omits_documented_field(OCR_LVI, "Not documented: lymphovascular_invasion.") == [
        "lymphovascular_invasion"
    ]
    assert summary_matches_extractor(OCR_LVI, summary, "Lymphovascular invasion")
    assert not summary_matches_extractor(OCR_LVI, "Lymphovascular invasion: present.", "Lymphovascular invasion")


def test_late_diagnosis_window_keeps_the_diagnosis_tail():
    tokenizer = FakeTokenizer()
    compacted = compact_report_body(LATE_DIAGNOSIS, tokenizer, 220)
    assert "FINAL DIAGNOSIS" in compacted
    assert "lymphovascular invasion" in compacted.lower()
    prompt = "Write a summary.\n\nReport:\n" + LATE_DIAGNOSIS
    fitted, status = fit_prompt(tokenizer, prompt, "Diagnosis/histology: invasive ductal carcinoma.", 280)
    assert status == "truncated"
    assert "FINAL DIAGNOSIS" in fitted
    assert "Negative for lymphovascular invasion" in fitted


def test_summary_preference_rejects_false_not_documented():
    report = {
        "report_id": "R",
        "patient_id": "TCGA-AA-0001",
        "text_sha256": "abc",
        "text_normalized": OCR_LVI,
    }
    record, reject = preference_record(report, 42)
    assert reject is None
    omitted_field = record["perturbation"].split(":", 1)[1]
    assert omitted_field in record["rejected"].split("Not documented:", 1)[1]
    assert "tumor_size" in record["rejected"].split("Not documented:", 1)[1]
    rewritten = rejected_summary(record["chosen"], omitted_field)
    assert rewritten == record["rejected"]
    preserved = rejected_summary(record["chosen"], "lymphovascular_invasion")
    assert preserved is not None
    assert "Not documented:" in preserved
    assert "tumor_size" in preserved.split("Not documented:", 1)[1]
    assert "lymphovascular_invasion" in preserved.split("Not documented:", 1)[1]
    example, summary_reject = summary_example(report, "train", 42)
    assert summary_reject is None
    assert "Not documented: lymphovascular_invasion" not in example.completion


def test_summary_preference_includes_numeric_hallucination_hard_negative():
    report_text = """
    FINAL DIAGNOSIS: Breast, right:
    Invasive ductal carcinoma, histologic grade 2.
    Tumor size: 2.3 cm in greatest dimension.
    NEGATIVE FOR LYMPHVASCULAR INVASION.
    11 LYMPH NODES ARE NEGATIVE FOR TUMOR.
    """
    report = {
        "report_id": "R_NUM",
        "patient_id": "TCGA-AA-0002",
        "text_sha256": "def",
        "text_normalized": report_text,
    }
    records, reject = preference_records(report, 42)
    assert reject is None
    perturbations = {row["perturbation"] for row in records}
    assert any(p.startswith("false_not_documented:") for p in perturbations)
    assert any(p.startswith("unsupported_number:") for p in perturbations)
    payload = extract_report(report_text)[0].model_dump(mode="json")
    chosen = render_summary(payload)
    corrupted = rejected_numeric_hallucination(chosen, report_text, payload)
    assert corrupted is not None
    bad_summary, field = corrupted
    assert bad_summary is not None
    assert field == "tumor_size"
    assert "3.5 cm" in bad_summary
    assert "3.5" not in report_text


def test_score_ablation_suite_writes_json_and_markdown(tmp_path):
    report_text = "FINAL DIAGNOSIS: Breast, right: Invasive ductal carcinoma, grade 2. Tumor size: 2.3 cm."
    extraction = extract_report(report_text)[0].model_dump(mode="json")
    summary = render_summary(extraction)
    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text(
        json.dumps(
            {
                "report_id": "R1",
                "patient_id": "TCGA-AA-0001",
                "task": "summarization",
                "prompt": f"Summarize.\n\nReport:\n{report_text}",
                "reference": {"extraction": extraction, "summary": summary},
                "text": report_text,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "suite" / "qwen15_sft"
    run_dir.mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text(
        json.dumps(
            {
                "report_id": "R1",
                "task": "summarization",
                "patient_id": "TCGA-AA-0001",
                "prompt": "p",
                "reference": {"extraction": extraction, "summary": summary},
                "output": summary,
                "error": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "ablation_report.json"
    out_md = tmp_path / "ablation_report.md"
    report = score_ablation_suite(prompts_path, tmp_path / "suite", out_json, out_md)
    assert "qwen15_sft" in report["systems"]
    assert report["systems"]["qwen15_sft"]["n_scored"] == 1
    assert out_json.exists() and out_md.exists()
    md_text = out_md.read_text(encoding="utf-8")
    assert "| `qwen15_sft` | 1 |" in md_text


def test_find_latest_checkpoint_picks_highest_step(tmp_path):
    assert _find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-10").mkdir()
    (tmp_path / "checkpoint-30").mkdir()
    (tmp_path / "checkpoint-20").mkdir()
    (tmp_path / "checkpoint-notes").mkdir()
    (tmp_path / "other_dir").mkdir()
    assert _find_latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-30")


def test_find_latest_mlx_adapter_picks_highest_step(tmp_path):
    assert find_latest_mlx_adapter(tmp_path) is None
    (tmp_path / "0000050_adapters.safetensors").write_text("a", encoding="utf-8")
    (tmp_path / "0000150_adapters.safetensors").write_text("b", encoding="utf-8")
    (tmp_path / "0000100_adapters.safetensors").write_text("c", encoding="utf-8")
    (tmp_path / "adapters.safetensors").write_text("final", encoding="utf-8")
    latest = find_latest_mlx_adapter(tmp_path)
    assert latest is not None
    step, path = latest
    assert step == 150
    assert path.name == "0000150_adapters.safetensors"
