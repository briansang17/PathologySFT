"""Metric and DPO-loss tests. These do not start model training."""

import json
import math

from evaluation.extraction import score_extraction_records
from evaluation.hallucination import preference_factuality, score_uncertainty_records
from evaluation.qa import score_qa_records
from evaluation.summarization import score_summary_records
from training.dpo_loss import dpo_loss
from training.train_dpo import cache_reference
from training.train_sft import build_mlx_config
from utils.metrics import rouge_l


def test_narrative_scores_a_stated_fact_and_a_blank_answer():
    from evaluation.narrative_tasks import answers_from_output, mentions_fact, qa_is_abstention, qa_is_correct

    nested = json.dumps({"histologic_grade": {"status": "explicit", "answer": "2", "quotation": "grade 2"}})
    assert answers_from_output(nested, ("histologic_grade", "tumor_size"))["histologic_grade"]["answer"] == "2"
    assert answers_from_output(nested, ("histologic_grade", "tumor_size"))["tumor_size"] is None
    assert answers_from_output("not json", ("histologic_grade",))["histologic_grade"] is None

    grade = {"status": "present", "value": "2"}
    assert qa_is_correct("histologic_grade", grade, {"status": "explicit", "answer": "2"}, 0.15)
    assert not qa_is_correct("histologic_grade", grade, {"status": "explicit", "answer": "3"}, 0.15)
    assert qa_is_abstention({"status": "not_mentioned", "answer": "Not documented in the report."})
    assert mentions_fact("Tumor size 1.7 cm.", "tumor_size", {"status": "present", "value": 1.7}, 0.15)
    assert not mentions_fact("Tumor size 4.0 cm.", "tumor_size", {"status": "present", "value": 1.7}, 0.15)
    assert mentions_fact("No lymphovascular invasion.", "lymphovascular_invasion", {"status": "absent", "value": None}, 0.15)
    assert not mentions_fact(
        "Lymphovascular invasion is present.",
        "lymphovascular_invasion",
        {"status": "absent", "value": None},
        0.15,
    )
    assert mentions_fact(
        "Lymphovascular invasion is present.",
        "lymphovascular_invasion",
        {"status": "present", "value": "present"},
        0.15,
    )
    assert not mentions_fact(
        "Not documented: lymphovascular_invasion.",
        "lymphovascular_invasion",
        {"status": "absent", "value": None},
        0.15,
    )
    assert qa_is_correct(
        "lymphovascular_invasion",
        {"status": "absent", "value": None},
        {"status": "absent", "answer": "The finding is explicitly absent."},
        0.15,
    )


def test_polarity_phrase_keeps_one_status_and_drops_a_conflict():
    from evaluation.polarity_tasks import phrase_polarity, polarity_candidates

    negative = phrase_polarity("margins", "All surgical margins are negative for tumor.")
    assert negative["status"] == "absent"
    conflict = phrase_polarity("margins", "The surgical margins are positive. Deep margins are negative.")
    assert conflict["status"] == "unknown"
    absent = phrase_polarity("lymphovascular_invasion", "No lymphovascular invasion.")
    assert absent["status"] == "absent"
    assert polarity_candidates("perineural_invasion", "No perineural invasion.")[0]["status"] == "absent"


def test_choice_conflicts_do_not_outnumber_agreements():
    import random

    from data.choice_sft import _cap_conflicts

    rows = [{"task": "size", "target": "conflict", "n": i} for i in range(5)]
    rows.append({"task": "size", "target": "agree", "n": 0})
    rows.append({"task": "grade", "target": "agree", "n": 1})
    kept = _cap_conflicts(rows, random.Random(42))
    size_conflicts = [row for row in kept if row["task"] == "size" and row["target"] == "conflict"]
    assert len(size_conflicts) == 1
    assert any(row["task"] == "grade" for row in kept)


def test_curated_choice_drops_specimen_size_and_keeps_the_resection_count():
    from data.choice_sft import choice_example

    size = choice_example(
        "size",
        "The specimen measures 12 cm. The tumor measures 1.5 cm in greatest dimension.",
        curate=True,
    )
    assert size["completion"] == "1"
    assert "specimen" not in size["prompt"].lower()
    grade = choice_example(
        "grade",
        "Section Code: G1: distal resection margin. Histologic grade: 3.",
        curate=True,
    )
    assert grade["completion"] == "1"
    assert "section code" not in grade["prompt"].lower()
    nodes = choice_example(
        "nodes",
        "Sentinel lymph node 0 of 1 negative. Lymph nodes 1 of 22 positive.",
        curate=True,
    )
    assert nodes["completion"] == "1"
    assert "0 of 1" not in nodes["prompt"]


def test_choice_target_is_a_line_number_or_none():
    from data.choice_sft import choice_example

    agreed = choice_example("grade", "Conclusion: cT2 cN0 G3 supraglottic carcinoma.")
    assert agreed["completion"] == "1"
    assert agreed["prompt"].splitlines()[2].startswith("1. ")
    conflict = choice_example("grade", "First called G2, later signed out as G3.")
    assert conflict["completion"] == "NONE"
    assert choice_example("grade", "Neck dissection, no grade written.") is None
    nodes = choice_example("nodes", "Sentinel lymph node 0 of 1 negative. Lymph nodes 1 of 22 positive.")
    assert nodes["completion"] == "NONE"
    same = choice_example("size", "The tumor measures 1.5 cm. Greatest dimension 1.5 cm.")
    assert same["completion"] == "1"


def test_hancock_grade_uses_g_codes_and_ignores_an_unstated_table_value():
    from evaluation.hancock_external import (
        apply_grade,
        note_states_grade,
        phrase_grade_hancock,
        score_grades,
    )

    stated = "Conclusion: extensive cT2 G3 supraglottic carcinoma."
    assert phrase_grade_hancock(stated)["value"] == "3"
    assert note_states_grade(stated, "3")
    assert phrase_grade_hancock("The vein is poorly patent distally.") is None
    conflict = "First called G2, later signed out as G3."
    assert phrase_grade_hancock(conflict) is None
    cases = [
        {"patient_id": "1", "text": stated, "gold_grade": "3"},
        {"patient_id": "2", "text": "Neck dissection, no grade written.", "gold_grade": "3"},
    ]
    predictions = {
        "1": apply_grade(stated, {"status": "unknown", "value": None}, phrase_grade_hancock(stated)),
        "2": {"status": "unknown", "value": None},
    }
    scored = score_grades(cases, predictions)
    assert scored["value_when_note_states_gold"] == 1.0
    assert scored["abstain_when_note_omits_gold"] == 1.0


def test_phrase_baselines_read_differentiation_and_negative_nodes():
    from evaluation.llm_tasks import phrase_grade, phrase_nodes

    grade = phrase_grade("Invasive ductal carcinoma, moderately differentiated.")
    assert grade["value"] == "2"
    nodes = phrase_nodes("11 lymph nodes are negative for tumor.")
    assert nodes["status"] == "absent"
    assert nodes["value"] == 0
    total = phrase_nodes("Sentinel lymph node 0 of 1 negative. Lymph nodes 1 of 22 positive for tumor.")
    assert total["value"] == 1


def test_size_choice_is_one_number_and_stays_inside_the_list():
    from evaluation.llm_repair import parse_size_choice, size_candidates

    assert parse_size_choice("3", 4) == 2
    assert parse_size_choice("NONE", 4) is None
    assert parse_size_choice("9", 4) is None
    report = (
        "fatty tissue measuring 9.0 x 8.0 x 3.0 cm. "
        "A firm mass, 1.7 cm in greatest dimension."
    )
    values = [item["value"] for item in size_candidates(report)]
    assert 1.7 in values
    assert 9.0 in values


def test_repair_keeps_a_quoted_size_and_rejects_a_guess():
    from evaluation.llm_repair import grounded_field, merge_repair

    report = "Invasive ductal carcinoma forming a multilobulated mass (1.5 x 1.2 x 1.0 cm)."
    accepted = grounded_field(
        report,
        "tumor_size",
        {"status": "present", "value": 9.0, "quotation": "mass (1.5 x 1.2 x 1.0 cm)"},
    )
    assert accepted["status"] == "present"
    assert accepted["value"] == 1.5
    rejected = grounded_field(
        report,
        "tumor_size",
        {"status": "present", "value": 1.5, "quotation": "tumor measures 1.5 cm"},
    )
    assert rejected is None
    rules = {
        "tumor_size": {"status": "unknown", "value": None},
        "histologic_grade": {"status": "present", "value": "2"},
    }
    from evaluation.tcga242_models import FIELDS

    payload = {name: {"status": "unknown", "value": None} for name in FIELDS}
    payload.update(rules)
    merged = merge_repair(
        payload,
        {"tumor_size": {"status": "present", "value": 1.5, "quotation": "mass (1.5 x 1.2 x 1.0 cm)"}},
        report,
    )
    assert merged["tumor_size"]["value"] == 1.5
    assert merged["histologic_grade"]["value"] == "2"


def test_model_json_failure_is_unknown_on_every_field():
    from evaluation.tcga242_models import parse_extraction_output

    parsed = parse_extraction_output("not json")
    assert parsed["tumor_size"]["status"] == "unknown"
    assert parsed["tumor_size"]["value"] is None
    parsed = parse_extraction_output('{"tumor_size": {"status": "present", "value": 1.5}}')
    assert parsed["tumor_size"]["value"] == 1.5
    assert parsed["histologic_grade"]["status"] == "unknown"


def test_dpo_loss_matches_the_bradley_terry_formula():
    neutral = dpo_loss(-10, -20, -10, -20, beta=0.1)
    assert math.isclose(neutral["loss"], math.log(2), rel_tol=1e-6)
    assert neutral["accuracy"] is False
    preferred = dpo_loss(-5, -20, -10, -20, beta=0.1)
    assert preferred["loss"] < neutral["loss"]
    assert preferred["accuracy"] is True
    assert preferred["chosen_reward"] > preferred["rejected_reward"]


def test_rouge_l_is_one_for_identical_text_and_lower_when_reordered():
    assert rouge_l("grade 2 tumor", "grade 2 tumor")["f1"] == 1.0
    assert rouge_l("grade 2 tumor", "tumor grade 2")["f1"] < 1.0
    assert rouge_l("", "tumor")["f1"] == 0.0


def test_extraction_json_validity_keeps_failures():
    reference = {
        "histologic_grade": {"status": "present", "value": "2", "evidence": "grade II"},
    }
    # The scorer only reads fields that exist on both sides; missing schema fields
    # are treated as unknown rather than dropping the row.
    records = [
        {"report_id": "a", "output": json.dumps(reference), "reference": reference},
        {"report_id": "b", "output": "not json", "reference": reference},
    ]
    scored = score_extraction_records(records)
    assert scored["json_validity"] == 0.5
    assert scored["failures"][0]["report_id"] == "b"
    assert scored["n"] == 2


def test_qa_unsupported_answer_is_counted():
    records = [
        {
            "report_id": "a",
            "output": json.dumps({"answer": "Grade 2", "status": "explicit", "quotation": "grade 9"}),
            "reference": {"status": "explicit", "quotation": "grade II"},
        }
    ]
    scored = score_qa_records(records, {"a": "Nuclear grade II is documented."})
    assert scored["answer_accuracy"] == 1.0
    assert scored["unsupported_answer_rate"] == 1.0


def test_summary_omits_undocumented_numbers():
    records = [
        {
            "report_id": "a",
            "output": "Tumor size: 9.9 cm.",
            "reference": {
                "summary": "Tumor size: 1.7 cm.",
                "extraction": {"tumor_size": {"status": "present", "value": 1.7, "unit": "cm"}},
            },
        }
    ]
    scored = score_summary_records(records, {"a": "Tumor size: 1.7 cm."})
    assert scored["unsupported_statement_rate"] > 0
    assert scored["clinical_fact_coverage"] == 0.0


def test_uncertainty_false_assertion():
    records = [
        {
            "report_id": "a",
            "output": json.dumps({"documentation_state": "absent", "answer": "absent"}),
            "reference": {"documentation_state": "not_mentioned"},
        }
    ]
    scored = score_uncertainty_records(records)
    assert scored["false_assertion_rate"] == 1.0
    assert scored["appropriate_abstention"] == 0.0


def test_preference_proxy_prefers_the_closer_fact_count():
    decision = preference_factuality(chosen_facts=4, rejected_facts=1, candidate_facts=4)
    assert decision["preferred_closer"] is True


def test_sft_config_uses_only_installed_mlx_keys(tmp_path):
    train = tmp_path / "train.jsonl"
    valid = tmp_path / "valid.jsonl"
    train.write_text(json.dumps({"prompt": "p", "completion": "c"}) + "\n", encoding="utf-8")
    valid.write_text(json.dumps({"prompt": "p", "completion": "c"}) + "\n", encoding="utf-8")
    config = {
        "experiment": "unit",
        "model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "data": str(tmp_path),
        "adapter_path": str(tmp_path / "adapter"),
        "epochs": 5,
        "max_iters": 3,
        "mlx": {
            "train": True,
            "fine_tune_type": "lora",
            "optimizer": "adamw",
            "mask_prompt": True,
            "num_layers": 4,
            "batch_size": 1,
            "learning_rate": 2e-5,
            "grad_accumulation_steps": 1,
            "max_seq_length": 512,
            "grad_checkpoint": True,
            "seed": 42,
            "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 20.0},
        },
    }
    resolved = build_mlx_config(config)
    assert resolved["iters"] == 3
    assert resolved["fine_tune_type"] == "lora"
    assert "_resolved" in resolved


def test_dpo_dry_run_does_not_claim_execution(tmp_path):
    config = {
        "experiment": "unit_dpo",
        "model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "sft_adapter_path": str(tmp_path / "missing"),
        "adapter_path": str(tmp_path / "out"),
        "preference_dir": str(tmp_path),
        "reference_cache": str(tmp_path / "cache.jsonl"),
        "max_seq_length": 512,
        "beta": 0.1,
        "seed": 42,
    }
    status = cache_reference(config, execute=False)
    assert status["executed"] is False
    assert status["algorithm"] == "dpo"
    assert "SFT will not be substituted" in status["reason"]
