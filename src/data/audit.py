"""Sample generated examples and re-check that quotations occur in the source report.

Example:
    python -m data.audit --config configs/data.yaml
"""

import json
import random

from datasets import load_dataset
from tqdm import tqdm

from data.schema import PathologyExtraction, evidence_supported
from utils.config import load_config, resolve_path
from utils.errors import PipelineError
from utils.io import iter_jsonl
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("audit")


def _report_text(manifest_path, needed: set[str]) -> dict[str, str]:
    texts = {}
    for record in iter_jsonl(manifest_path):
        if record["report_id"] in needed:
            texts[record["report_id"]] = record["text_normalized"]
            if len(texts) == len(needed):
                break
    return texts


def audit_file(path, manifest_path) -> tuple[list[dict], list[dict]]:
    """Return passing audit rows and error rows for one JSONL file."""
    records = list(iter_jsonl(path))
    texts = _report_text(manifest_path, {row["report_id"] for row in records})
    passed = []
    errors = []
    for record in tqdm(records, desc=f"Auditing {path.name}", unit="example"):
        text = texts.get(record["report_id"])
        problems = []
        if text is None:
            problems.append("missing_report_text")
        else:
            reference = record.get("reference") or {}
            extraction = reference.get("extraction", reference if record["task"] == "extraction" else None)
            if record["task"] == "extraction":
                extraction = reference
            if isinstance(extraction, dict) and "histologic_grade" in extraction:
                try:
                    model = PathologyExtraction.model_validate(extraction)
                except Exception as exc:
                    problems.append(f"schema:{exc}")
                else:
                    missing = evidence_supported(model, text)
                    if missing:
                        problems.append(f"evidence_not_in_report:{','.join(missing)}")
            quotation = None
            if record["task"] in {"qa", "uncertainty"}:
                try:
                    completion = json.loads(record["completion"])
                except json.JSONDecodeError:
                    problems.append("completion_not_json")
                    completion = {}
                quotation = completion.get("quotation") or ""
                if quotation and quotation not in text:
                    problems.append("quotation_not_in_report")
        row = {
            "report_id": record["report_id"],
            "task": record["task"],
            "patient_id": record["patient_id"],
            "annotation_status": record.get("provenance", {}).get("annotation_status"),
            "human_verdict": "",
            "problems": problems,
        }
        if problems:
            errors.append(row)
        else:
            passed.append(row)
    return passed, errors


def audit_datasets(config: dict) -> dict:
    """Audit the multitask training file and write a human-review sample."""
    output_dir = resolve_path(config["output_dir"])
    train_path = output_dir / "mlx" / "multitask" / "train.jsonl"
    if not train_path.exists():
        raise PipelineError(f"Training file not found: {train_path}")
    manifest_path = resolve_path(config["manifest_path"])
    passed, errors = audit_file(train_path, manifest_path)
    dataset = load_dataset("json", data_files=str(train_path), split="train")
    rng = random.Random(int(config.get("seed", 42)))
    sample_size = min(int(config.get("audit_sample_size", 50)), len(passed) + len(errors))
    population = passed + errors
    rng.shuffle(population)
    sample = population[:sample_size]
    audit_dir = output_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sample_path = audit_dir / "sample.jsonl"
    with sample_path.open("w", encoding="utf-8") as handle:
        for row in sample:
            handle.write(json.dumps(row) + "\n")
    error_path = audit_dir / "audit_errors.jsonl"
    with error_path.open("w", encoding="utf-8") as handle:
        for row in errors:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "project_version": PROJECT_VERSION,
        "hf_rows": len(dataset),
        "audited": len(passed) + len(errors),
        "passed": len(passed),
        "errors": len(errors),
        "sample_size": len(sample),
        "sample_path": str(sample_path),
        "annotation_status": "machine_generated_unverified",
    }
    write_json(audit_dir / "summary.json", summary)
    LOGGER.info("Audit passed=%s errors=%s", summary["passed"], summary["errors"])
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Audit generated pathology examples.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    print(json.dumps(audit_datasets(load_config(args.config))))


if __name__ == "__main__":
    main()
