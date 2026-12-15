"""Training-example records serialized for MLX-LM prompt/completion JSONL."""

import json
from dataclasses import dataclass, field

from utils.version import PROJECT_VERSION


@dataclass
class Example:
    """One supervised example grounded in a single report."""

    task: str
    report_id: str
    patient_id: str
    split: str
    prompt: str
    completion: str
    reference: dict
    provenance: dict
    text_sha256: str = ""
    extra: dict = field(default_factory=dict)

    def to_record(self) -> dict:
        """Serialize to the MLX-LM completions format plus audit metadata."""
        record = {
            "prompt": self.prompt,
            "completion": self.completion,
            "task": self.task,
            "report_id": self.report_id,
            "patient_id": self.patient_id,
            "split": self.split,
            "text_sha256": self.text_sha256,
            "reference": self.reference,
            "provenance": self.provenance,
        }
        record.update(self.extra)
        return record


def provenance(generator: str, rule_ids: list[str], report: dict, seed: int) -> dict:
    """Build the provenance block stored with every generated example."""
    return {
        "generator": generator,
        "rule_ids": rule_ids,
        "report_id": report["report_id"],
        "patient_id": report["patient_id"],
        "text_sha256": report["text_sha256"],
        "annotation_status": "machine_generated_unverified",
        "ground_truth": False,
        "seed": seed,
        "project_version": PROJECT_VERSION,
    }


def dumps_completion(payload: dict) -> str:
    """Serialize a completion object as one JSON line-safe string."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
