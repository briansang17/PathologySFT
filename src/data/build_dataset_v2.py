"""Build versioned v2 silver labels and 4-task MLX JSONL datasets from extract_report_v2.

Preserves all existing v1 datasets untouched, validates 100% character-offset
evidence grounding, enforces zero TCGA-242 patient overlap, and writes a
RunManifest alongside `dataset_summary.json`.

Example:
    PYTHONPATH=src .venv/bin/python -m data.build_dataset_v2 --config configs/v2/data_mix_30_20_35_15.yaml
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from data.build_dataset import TASKS, TRAIN_SPLITS, _allocate, _sample, _write_jsonl
from data.examples import Example, dumps_completion, provenance
from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2, to_v1_payload
from data.generate_qa import QUESTION_PRIORITY, QUESTIONS, STATUS_TO_QA
from data.generate_uncertainty import TARGETS as UNCERTAINTY_TARGETS
from data.prompts import extraction_prompt, qa_prompt, summary_prompt, uncertainty_prompt
from data.schema import FIELD_NAMES, FindingStatus
from evaluation.tcga242_split import load_tcga242_split
from interfaces.contracts import ExtractionV2Result
from interfaces.manifest import create_run_manifest, write_run_manifest
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("data.build_dataset_v2")


def render_summary_v2(result: ExtractionV2Result) -> str:
    """Render a structured summary from ExtractionV2Result preserving terminology and units."""
    f = result.fields
    lines: list[str] = []

    if f["histology"].status == FindingStatus.present:
        lines.append(f"Diagnosis/histology: {f['histology'].normalized_value}.")
    if f["histologic_subtype"].status == FindingStatus.present:
        lines.append(f"Histologic subtype: {f['histologic_subtype'].normalized_value}.")
    if f["primary_site"].status == FindingStatus.present:
        lines.append(f"Primary site: {f['primary_site'].normalized_value}.")
    if f["laterality"].status == FindingStatus.present:
        lines.append(f"Laterality: {f['laterality'].normalized_value}.")

    grade = f["histologic_grade"]
    if grade.status == FindingStatus.present:
        lines.append(f"Histologic grade: {grade.normalized_value}.")
    elif grade.status == FindingStatus.indeterminate:
        lines.append("Histologic grade: conflicting or ambiguous statements are present.")

    size = f["tumor_size"]
    if size.status == FindingStatus.present:
        if size.unit == "mm" and size.original_value:
            lines.append(f"Tumor size: {size.normalized_value} {size.normalized_unit} ({size.original_value}).")
        else:
            lines.append(f"Tumor size: {size.normalized_value} {size.normalized_unit}.")
    elif size.status == FindingStatus.indeterminate:
        lines.append("Tumor size: conflicting or ambiguous statements are present.")

    for name, label in (
        ("lymphovascular_invasion", "Lymphovascular invasion"),
        ("perineural_invasion", "Perineural invasion"),
    ):
        field = f[name]
        if field.status == FindingStatus.present:
            lines.append(f"{label}: present.")
        elif field.status == FindingStatus.absent:
            lines.append(f"{label}: explicitly absent.")
        elif field.status == FindingStatus.indeterminate:
            lines.append(f"{label}: indeterminate.")

    margins = f["margins"]
    if margins.status == FindingStatus.present:
        sites = (margins.qualifier or {}).get("involved_sites") or []
        if sites:
            lines.append(f"Margins: involved ({', '.join(sites)}).")
        else:
            lines.append("Margins: involved.")
    elif margins.status == FindingStatus.absent:
        lines.append("Margins: explicitly uninvolved.")
    elif margins.status == FindingStatus.indeterminate:
        lines.append("Margins: indeterminate.")

    pos = f["lymph_nodes_positive"]
    exam = f["lymph_nodes_examined"]
    if pos.status in {FindingStatus.present, FindingStatus.absent} and exam.status == FindingStatus.present:
        pos_val = 0 if pos.status == FindingStatus.absent else pos.normalized_value
        lines.append(f"Lymph nodes: {pos_val} positive out of {exam.normalized_value} examined.")
    elif pos.status == FindingStatus.absent:
        lines.append("Lymph nodes: explicitly negative.")
    elif pos.status == FindingStatus.present:
        lines.append(f"Lymph nodes: {pos.normalized_value} positive.")
    elif pos.status == FindingStatus.indeterminate or exam.status == FindingStatus.indeterminate:
        lines.append("Lymph nodes: counts are conflicting or ambiguous.")

    stage = f["pathologic_stage"]
    if stage.status == FindingStatus.present:
        lines.append(f"Pathologic stage: {stage.normalized_value}.")
    elif stage.status == FindingStatus.indeterminate:
        lines.append("Pathologic stage: conflicting or ambiguous statements are present.")

    missing = [name for name in result.missing_fields if f[name].status == FindingStatus.unknown]
    if missing:
        lines.append("Not documented: " + ", ".join(missing) + ".")
    if not lines:
        lines.append("No standard synoptic findings were explicitly documented.")
    return "\n".join(lines)


def _check_v2_spans(normalized: str, result: ExtractionV2Result) -> list[str]:
    bad: list[str] = []
    for name in FIELD_NAMES:
        for ev in result.fields[name].evidence:
            if normalized[ev.char_start : ev.char_end] != ev.quote:
                bad.append(name)
    return bad


def _build_report_examples(
    report: dict[str, Any],
    result: ExtractionV2Result,
    v1_payload: dict[str, Any],
    split: str,
    seed: int,
    max_questions: int,
) -> tuple[Example, Example, list[Example], list[Example]]:
    """Build v2 extraction, summary, QA, and uncertainty examples for one report."""
    text = report["text_normalized"]
    rid = report["report_id"]
    pid = report["patient_id"]
    sha = report["text_sha256"]
    v2_dump = result.model_dump(mode="json")
    rules = result.rules_fired

    ext_ex = Example(
        task="extraction",
        report_id=rid,
        patient_id=pid,
        split=split,
        prompt=extraction_prompt(text),
        completion=dumps_completion(v1_payload),
        reference=v1_payload,
        provenance=provenance("build_dataset_v2.extraction", rules, report, seed),
        text_sha256=sha,
    )
    ext_rec = ext_ex.to_record()
    ext_rec["reference"]["extraction_v2"] = v2_dump

    summary_text = render_summary_v2(result)
    sum_ex = Example(
        task="summarization",
        report_id=rid,
        patient_id=pid,
        split=split,
        prompt=summary_prompt(text),
        completion=summary_text,
        reference={"extraction": v1_payload, "extraction_v2": v2_dump, "summary": summary_text},
        provenance=provenance("build_dataset_v2.summarization", rules, report, seed),
        text_sha256=sha,
    )

    # QA examples
    qa_list: list[Example] = []
    ordered = [name for name in QUESTION_PRIORITY if name in FIELD_NAMES]
    reserve_missing = 1 if v1_payload["missing_fields"] else 0
    for name in ordered[: max(0, max_questions - reserve_missing)]:
        field = v1_payload[name]
        f_v2 = result.fields[name]
        qa_status = STATUS_TO_QA[field["status"]]
        if f_v2.validation_status == "conflict" and name in {
            "histologic_grade",
            "lymphovascular_invasion",
            "perineural_invasion",
            "margins",
            "pathologic_stage",
        }:
            qa_status = "conflicting"
        if field["status"] == "unknown":
            answer = "Not documented in the report."
        elif field["status"] == "indeterminate":
            answer = "The report is ambiguous or contains conflicting statements."
        elif field["status"] == "absent":
            if name == "lymph_nodes_positive" and field.get("value") == 0:
                answer = "0 lymph nodes are positive."
            elif name == "margins":
                answer = "Margins are explicitly uninvolved."
            else:
                answer = "The finding is explicitly absent."
        elif name == "tumor_size":
            answer = f"{field['value']} {field['unit']}"
        else:
            answer = str(field.get("value"))

        comp = {
            "answer": answer,
            "status": qa_status,
            "quotation": field.get("evidence") or "",
            "explanation": (
                "The quotation is copied from the report."
                if field.get("evidence")
                else "No supporting statement was found, so the finding is not documented."
            ),
        }
        qa_list.append(
            Example(
                task="qa",
                report_id=rid,
                patient_id=pid,
                split=split,
                prompt=qa_prompt(text, QUESTIONS[name]),
                completion=dumps_completion(comp),
                reference={"field": name, "extraction": v1_payload, **comp},
                provenance=provenance("build_dataset_v2.qa", rules + [f"question.{name}"], report, seed),
                text_sha256=sha,
            )
        )
    if v1_payload["missing_fields"] and len(qa_list) < max_questions:
        miss_comp = {
            "answer": "Not documented: " + ", ".join(v1_payload["missing_fields"]),
            "status": "not_mentioned",
            "quotation": "",
            "explanation": "These schema fields have no explicit statement in the report.",
        }
        qa_list.append(
            Example(
                task="qa",
                report_id=rid,
                patient_id=pid,
                split=split,
                prompt=qa_prompt(text, "Which standard findings are not documented?"),
                completion=dumps_completion(miss_comp),
                reference={"field": "missing_fields", "extraction": v1_payload, **miss_comp},
                provenance=provenance("build_dataset_v2.qa", rules + ["question.missing_fields"], report, seed),
                text_sha256=sha,
            )
        )

    # Uncertainty examples
    grouped: dict[str, list[tuple[str, str, dict[str, Any], str]]] = {
        "explicit": [],
        "absent": [],
        "not_mentioned": [],
        "indeterminate": [],
        "conflicting": [],
    }
    for name, question in UNCERTAINTY_TARGETS:
        field = v1_payload[name]
        f_v2 = result.fields[name]
        if f_v2.validation_status == "conflict":
            state = "conflicting"
        else:
            state = {
                "present": "explicit",
                "absent": "absent",
                "unknown": "not_mentioned",
            }.get(field["status"], "indeterminate")
        grouped[state].append((name, question, field, state))

    chosen: list[tuple[str, str, dict[str, Any], str]] = []
    while len(chosen) < max_questions and any(grouped.values()):
        for state in ("explicit", "absent", "not_mentioned", "conflicting", "indeterminate"):
            if grouped[state] and len(chosen) < max_questions:
                chosen.append(grouped[state].pop(0))

    unc_list: list[Example] = []
    for name, question, field, state in chosen:
        if state == "explicit":
            ans = (
                f"Explicitly documented: {field['value']} {field['unit']}."
                if field.get("unit")
                else f"Explicitly documented: {field.get('value')}."
            )
        elif state == "absent":
            ans = "Explicitly documented as absent."
        elif state == "not_mentioned":
            ans = "Not mentioned. This is not evidence of absence."
        elif state == "conflicting":
            ans = "Conflicting statements are present. The finding is indeterminate."
        else:
            ans = "The documentation is ambiguous or indeterminate."

        comp = {
            "finding": name,
            "documentation_state": state,
            "answer": ans,
            "quotation": field.get("evidence") or "",
            "explanation": "The state is assigned only from explicit report text or from the absence of a statement.",
        }
        unc_list.append(
            Example(
                task="uncertainty",
                report_id=rid,
                patient_id=pid,
                split=split,
                prompt=uncertainty_prompt(text, question),
                completion=dumps_completion(comp),
                reference=comp,
                provenance=provenance("build_dataset_v2.uncertainty", rules + [f"uncertainty.{name}"], report, seed),
                text_sha256=sha,
            )
        )

    return ext_rec, sum_ex, qa_list[:max_questions], unc_list


def build_datasets_v2(config: dict[str, Any]) -> dict[str, Any]:
    """Generate versioned v2 silver-label datasets for all 4 tasks."""
    manifest_path = resolve_path(config["manifest_path"])
    splits_path = resolve_path(config["splits_path"])
    if not manifest_path.exists() or not splits_path.exists():
        raise PipelineError("Manifest and splits are required before task generation.")

    seed = int(config.get("seed", 42))
    rng = random.Random(seed)
    split_of = {row["report_id"]: row["split"] for row in iter_jsonl(splits_path)}

    tcga_forbidden: set[str] = set()
    if config.get("tcga242_split_path"):
        tcga_split = load_tcga242_split(config["tcga242_split_path"])
        tcga_forbidden.update(str(p).upper() for p in tcga_split.get("dev_patient_ids", []))
        tcga_forbidden.update(str(p).upper() for p in tcga_split.get("final_patient_ids", []))

    max_questions = int(config.get("max_questions_per_report", 4))
    pools: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    rejects: list[dict[str, Any]] = []
    kept_reports = 0
    span_failures = 0

    for report in tqdm(iter_jsonl(manifest_path), desc="Building v2 silver datasets", unit="report"):
        split = split_of.get(report["report_id"])
        if split not in {"train", "validation", "test", "cancer_heldout"}:
            continue
        if str(report["patient_id"]).upper() in tcga_forbidden:
            raise PipelineError(f"TCGA-242 patient leaked into internal split {split}: {report['patient_id']}")
        kept_reports += 1
        norm = normalize_report_text(report["text_normalized"])
        report = dict(report)
        report["text_normalized"] = norm

        try:
            result = extract_report_v2(norm, report_id=report["report_id"])
        except Exception as exc:
            rejects.append({"report_id": report["report_id"], "reason": "extract_v2_error", "detail": str(exc)})
            continue

        bad_spans = _check_v2_spans(norm, result)
        if bad_spans:
            span_failures += 1
            rejects.append({"report_id": report["report_id"], "reason": "span_mismatch", "fields": bad_spans})
            continue

        v1_payload = to_v1_payload(result)
        ext_rec, sum_ex, qa_list, unc_list = _build_report_examples(
            report, result, v1_payload, split, seed, max_questions
        )
        pools[split]["extraction"].append(ext_rec)
        pools[split]["summarization"].append(sum_ex.to_record())
        pools[split]["qa"].extend(item.to_record() for item in qa_list)
        pools[split]["uncertainty"].extend(item.to_record() for item in unc_list)

    output_dir = resolve_path(config["output_dir"])
    mlx_root = output_dir / "mlx"
    proportions = config["task_proportions"]
    target = min(int(config.get("target_train_examples", 4000)), int(config.get("max_examples_cap", 10000)))
    available = {task: len(pools["train"][task]) for task in TASKS}
    allocation = _allocate(min(target, sum(available.values())), proportions, available)

    train_records: list[dict[str, Any]] = []
    for task in TASKS:
        train_records.extend(_sample(pools["train"][task], allocation[task], rng))
    rng.shuffle(train_records)

    written: dict[str, int] = {}
    for split, filename in TRAIN_SPLITS.items():
        if split == "train":
            records = train_records
        else:
            records = [item for task in TASKS for item in pools[split][task]]
        _write_jsonl(mlx_root / "multitask" / f"{filename}.jsonl", records)
        written[f"multitask_{filename}"] = len(records)
        for task in TASKS:
            task_records = [item for item in records if item["task"] == task]
            _write_jsonl(mlx_root / task / f"{filename}.jsonl", task_records)
            written[f"{task}_{filename}"] = len(task_records)

    heldout = [item for task in TASKS for item in pools["cancer_heldout"][task]]
    _write_jsonl(mlx_root / "cancer_heldout" / "all.jsonl", heldout)
    written["cancer_heldout"] = len(heldout)

    _write_jsonl(output_dir / "rejected.jsonl", rejects)
    summary = {
        "project_version": PROJECT_VERSION,
        "data_version": config.get("data_version", "v2"),
        "seed": seed,
        "reports_considered": kept_reports,
        "span_grounding_failures": span_failures,
        "target_train_examples": target,
        "task_proportions": proportions,
        "train_allocation": allocation,
        "available_train": available,
        "written": written,
        "rejected": len(rejects),
        "annotation_status": "machine_generated_unverified",
        "ground_truth": False,
    }
    write_json(output_dir / "dataset_summary.json", summary)

    manifest = create_run_manifest(
        run_id=f"build_{config.get('data_version', 'v2')}",
        stage="stage1",
        data_version=str(config.get("data_version", "v2")),
        split="train + validation + test + cancer_heldout",
        output_dir=output_dir,
        config_path=config.get("_config_path"),
        resolved_config={k: v for k, v in config.items() if k != "_config_path"},
        seed=seed,
        reproduction_command=f"PYTHONPATH=src .venv/bin/python -m data.build_dataset_v2 --config {config.get('_config_path')}",
    )
    write_run_manifest(manifest, output_dir / "run_manifest.json")
    LOGGER.info("Built v2 dataset %s: allocation=%s span_failures=%d", output_dir, allocation, span_failures)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build versioned v2 pathology SFT datasets.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    summary = build_datasets_v2(load_config(args.config))
    print(json.dumps({k: summary[k] for k in ("data_version", "reports_considered", "span_grounding_failures", "train_allocation", "rejected")}, indent=2))


if __name__ == "__main__":
    main()
