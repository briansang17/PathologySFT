"""Tests for patient splits, task generation, and preference audits."""

import json
from pathlib import Path

from data.build_dataset import _allocate, generate_datasets
from data.extract import normalize_report_text
from data.generate_extraction import extraction_example
from data.generate_preferences import apply_perturbation, audit_pair, preference_record
from data.generate_qa import qa_examples
from data.generate_summaries import render_summary, summary_example
from data.generate_uncertainty import uncertainty_examples
from data.parse_reports import ingest_reports
from data.split_reports import allocation_counts, assign_patients, split_reports
from evaluation.robustness import abbreviate_invasion, compare_perturbation, swap_size_unit

RENAL = """
FINAL DIAGNOSIS: Kidney, left:
Renal cell carcinoma - Conventional (clear cell) type.
Fuhrman Nuclear Grade: Nuclear grade II/IV.
Tumor Size: Greatest diameter is 2.4 cm.
Lymphovascular invasion: Not identified.
Perineural invasion: Not identified.
Surgical Margins: Free of tumor.
0 of 5 lymph nodes positive.
Pathologic stage: Stage I.
"""


def _write_csv(path: Path) -> None:
    import csv

    rows = [
        ("TCGA-AA-0001.aaaa", RENAL),
        ("TCGA-AA-0001.bbbb", "Same patient, second report. FINAL DIAGNOSIS: Kidney, left: Renal cell carcinoma. Tumor size: 1.0 cm."),
        ("TCGA-AA-0002.cccc", RENAL),
        ("TCGA-BB-0003.dddd", "FINAL DIAGNOSIS: Breast, right: Invasive ductal carcinoma, moderately differentiated. Tumor size: 1.7 cm. Negative for lymphovascular invasion. Margins negative."),
        ("TCGA-BB-0004.eeee", "x"),
        ("TCGA-CC-0005.ffff", "FINAL DIAGNOSIS: Lung, left upper lobe: Adenocarcinoma. Lymphovascular invasion is identified. No lymphovascular invasion is seen."),
        ("TCGA-TH-0006.gggg", "FINAL DIAGNOSIS: Thyroid, right lobe: Papillary thyroid carcinoma. Maximum tumor size: 17 mm."),
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_filename", "text"])
        writer.writerows(rows)


def test_allocation_sums_to_n():
    assert allocation_counts(10, 0.7, 0.15) == (7, 1, 2)
    assert sum(allocation_counts(7, 0.7, 0.15)) == 7


def test_patient_reports_stay_together_and_heldout_is_isolated():
    patients = [
        {"patient_id": "P1", "cancer_type": "BRCA"},
        {"patient_id": "P2", "cancer_type": "BRCA"},
        {"patient_id": "P3", "cancer_type": "THCA"},
        {"patient_id": "P4", "cancer_type": "LUAD"},
    ]
    config = {
        "seed": 42,
        "train_ratio": 0.7,
        "val_ratio": 0.15,
        "held_out_cancer_types": ["THCA"],
    }
    assigned = assign_patients(patients, config, excluded={"P4"})
    assert assigned["P3"] == "cancer_heldout"
    assert assigned["P4"] == "external_reserved"
    assert assigned["P1"] in {"train", "validation", "test"}
    assert assigned["P2"] in {"train", "validation", "test"}


def test_ingest_split_and_tasks(tmp_path: Path):
    csv_path = tmp_path / "reports.csv"
    _write_csv(csv_path)
    manifest = tmp_path / "manifest.jsonl"
    config = {
        "raw_reports_csv": str(csv_path),
        "csv_member": None,
        "filename_column": "patient_filename",
        "text_column": "text",
        "cancer_type_csv": str(tmp_path / "missing.csv"),
        "manifest_path": str(manifest),
        "ingest_log_path": str(tmp_path / "ingest_log.jsonl"),
        "min_chars": 40,
        "seed": 42,
        "train_ratio": 0.7,
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "held_out_cancer_types": [],
        "exclude_benchmark_overlap": False,
        "overlap_report_path": str(tmp_path / "overlap.json"),
        "splits_path": str(tmp_path / "splits.jsonl"),
        "split_summary_path": str(tmp_path / "split_summary.json"),
        "target_train_examples": 20,
        "max_examples_cap": 10000,
        "task_proportions": {"extraction": 0.4, "qa": 0.25, "summarization": 0.2, "uncertainty": 0.15},
        "max_questions_per_report": 4,
        "output_dir": str(tmp_path / "processed"),
        "preference_dir": str(tmp_path / "preferences"),
        "max_preference_pairs": 10,
    }
    summary = ingest_reports(config)
    assert summary["counts"]["empty_or_short"] == 1
    assert summary["counts"]["duplicates"] == 1
    assert summary["counts"]["kept"] == 5
    split_summary = split_reports(config)
    assert split_summary["n_reports"] == 5
    patient_splits = {}
    for line in (tmp_path / "splits.jsonl").read_text().splitlines():
        row = json.loads(line)
        patient_splits.setdefault(row["patient_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in patient_splits.values())
    dataset = generate_datasets(config)
    assert dataset["rejected"] == 0
    train_path = tmp_path / "processed" / "mlx" / "multitask" / "train.jsonl"
    rows = [json.loads(line) for line in train_path.read_text().splitlines()]
    assert rows
    assert all("prompt" in row and "completion" in row for row in rows)
    assert all(row["provenance"]["ground_truth"] is False for row in rows)


def test_summary_does_not_invent_grade():
    report = {
        "report_id": "R",
        "patient_id": "TCGA-AA-0001",
        "text_sha256": "abc",
        "text_normalized": normalize_report_text(
            "FINAL DIAGNOSIS: Breast, right: Invasive ductal carcinoma, moderately differentiated. Tumor size: 1.7 cm."
        ),
    }
    example, reject = summary_example(report, "train", 42)
    assert reject is None
    assert "grade: 2" not in example.completion.lower()
    assert "moderately differentiated" not in example.completion.lower()
    assert "Not documented:" in example.completion
    assert "1.7 cm" in example.completion


def test_preference_corruption_is_audited():
    report = {
        "report_id": "R",
        "patient_id": "TCGA-AA-0001",
        "text_sha256": "abc",
        "text_normalized": normalize_report_text(RENAL),
    }
    record, reject = preference_record(report, "corrupt_grade", 42)
    assert reject is None
    chosen = json.loads(record["chosen"])
    rejected = json.loads(record["rejected"])
    assert chosen["histologic_grade"]["value"] == "2"
    assert rejected["histologic_grade"]["value"] == "3"
    assert audit_pair(report["text_normalized"], chosen, rejected, "corrupt_grade") is None
    omitted = apply_perturbation(chosen, "omission")
    assert omitted["histologic_grade"]["status"] == "unknown"


def test_qa_and_uncertainty_quote_the_report():
    report = {
        "report_id": "R",
        "patient_id": "TCGA-AA-0001",
        "text_sha256": "abc",
        "text_normalized": normalize_report_text(RENAL),
    }
    qa, reject = qa_examples(report, "train", 42, 4)
    assert reject is None
    for example in qa:
        completion = json.loads(example.completion)
        if completion["quotation"]:
            assert completion["quotation"] in report["text_normalized"]
    uncertain, reject = uncertainty_examples(report, "train", 42, 4)
    assert reject is None
    states = {json.loads(example.completion)["documentation_state"] for example in uncertain}
    assert "explicit" in states or "absent" in states


def test_abbreviation_and_unit_swap_keep_the_same_labels():
    text = normalize_report_text(RENAL)
    abbreviated = compare_perturbation(text, abbreviate_invasion(text))
    assert abbreviated["stable"]
    converted = compare_perturbation(text, swap_size_unit(text))
    assert "tumor_size" not in converted["changed_fields"]


def test_allocate_respects_pool_sizes():
    counts = _allocate(10, {"extraction": 0.4, "qa": 0.25, "summarization": 0.2, "uncertainty": 0.15}, {
        "extraction": 100,
        "qa": 1,
        "summarization": 100,
        "uncertainty": 100,
    })
    assert counts["qa"] == 1
    assert sum(counts.values()) <= 10


def test_extraction_example_rejects_nothing_on_supported_text():
    report = {
        "report_id": "R",
        "patient_id": "TCGA-AA-0001",
        "text_sha256": "abc",
        "text_normalized": normalize_report_text(RENAL),
    }
    example, reject = extraction_example(report, "train", 42)
    assert reject is None
    payload = json.loads(example.completion)
    assert payload["histologic_grade"]["value"] == "2"
    assert payload["tumor_size"]["value"] == 2.4
    summary = render_summary(payload)
    assert "Stage IV" not in summary
