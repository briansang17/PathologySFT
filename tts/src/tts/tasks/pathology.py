"""Pathology extraction task loader reusing PathologySFT's TCGA-242 & split pipelines.

Supports:
  * Primary expert-gold slices (`tcga242`): `dev_smoke` (3), `dev_pilot` (20),
    `dev_prompt` (60), `dev_cal` (60), `dev` (120), and locked `final` (119).
  * Secondary machine-silver slice (`internal_silver_test`, explicitly labeled
    `label_kind='machine_silver'`).
  * Safety lock: loading `final` raises PermissionError unless `allow_final_split=True`
    is explicitly passed in Phase 5 configs.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "
    from tts.tasks.pathology import PathologyTask
    task = PathologyTask(split='dev_smoke', prompt_version='v1')
    exs = task.load()
    print(len(exs), exs[0].id, exs[0].cancer_category)
    "
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from data.extract import content_hash, normalize_report_text
from data.overlap import iter_benchmark_reports
from evaluation.benchmark import _gold_files, map_gold
from tts.schemas import ExtractedField, ExtractionStatus, PathologyExample
from tts.tasks.base import Task

TTS_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = TTS_ROOT.parent
PROMPTS_DIR = TTS_ROOT / "prompts" / "pathology"
DEFAULT_SCHEMA_PATH = TTS_ROOT / "configs" / "schemas" / "pathology_default.yaml"
DEFAULT_SUBSPLITS_PATH = TTS_ROOT / "configs" / "splits" / "tcga242_dev_subsplits_v1.json"
DEFAULT_TCGA_SPLIT_PATH = REPO_ROOT / "data" / "splits" / "tcga242_split_v1.json"
DEFAULT_BENCHMARK_ZIP = REPO_ROOT / "data" / "raw" / "tcga242.zip"

_SYNOPTIC_RE = re.compile(
    r"(?:\bsynoptic\b|\bpathologic\s+staging\b|\bprimary\s+tumor\s*\(pt\)|\bregional\s+lymph\s+nodes\s*\(pn\)|\bhistologic\s+type\s*:)",
    re.I,
)


@dataclass
class FieldSpec:
    """Configuration for a single extraction field loaded from schema YAML."""

    name: str
    category: str
    value_type: str
    scored_in_tcga242: bool = True
    allow_absent: bool = False
    canonical_unit: str | None = None
    tolerance: float = 0.15
    allowed_values: list[str] | None = None


@dataclass
class SchemaSpec:
    """Configurable extraction schema specification loaded from YAML."""

    schema_name: str
    schema_version: str
    size_tolerance_cm: float
    status_aliases: dict[str, ExtractionStatus]
    fields: dict[str, FieldSpec]

    @property
    def field_names(self) -> list[str]:
        """Ordered field names in schema definition order."""
        return list(self.fields.keys())

    @property
    def scored_field_names(self) -> list[str]:
        """Ordered subset of fields with expert gold annotations in TCGA-242."""
        return [name for name, spec in self.fields.items() if spec.scored_in_tcga242]


def load_schema_spec(schema_path: str | Path | None = None) -> SchemaSpec:
    """Load and validate an extraction schema YAML file."""
    path = Path(schema_path) if schema_path else DEFAULT_SCHEMA_PATH
    if not path.is_absolute():
        candidate = TTS_ROOT / path
        path = candidate if candidate.exists() else (REPO_ROOT / path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    aliases = {
        str(k).lower(): ExtractionStatus(str(v))
        for k, v in (raw.get("status_aliases") or {}).items()
    }
    fields: dict[str, FieldSpec] = {}
    for fname, fcfg in (raw.get("fields") or {}).items():
        fields[fname] = FieldSpec(
            name=fname,
            category=str(fcfg.get("category", "other")),
            value_type=str(fcfg.get("value_type", "categorical")),
            scored_in_tcga242=bool(fcfg.get("scored_in_tcga242", True)),
            allow_absent=bool(fcfg.get("allow_absent", False)),
            canonical_unit=fcfg.get("canonical_unit"),
            tolerance=float(fcfg.get("tolerance", raw.get("size_tolerance_cm", 0.15))),
            allowed_values=fcfg.get("allowed_values"),
        )
    return SchemaSpec(
        schema_name=str(raw.get("schema_name", "pathology_default")),
        schema_version=str(raw.get("schema_version", "1.0")),
        size_tolerance_cm=float(raw.get("size_tolerance_cm", 0.15)),
        status_aliases=aliases,
        fields=fields,
    )


def load_prompt_template(version: str, prompts_dir: Path = PROMPTS_DIR) -> tuple[str, Path]:
    """Load an immutable prompt template `<version>.txt` under prompts/pathology/."""
    path = prompts_dir / f"{version}.txt"
    if not path.exists():
        available = sorted(p.stem for p in prompts_dir.glob("*.txt"))
        raise ValueError(f"Unknown prompt_version={version!r}; available={available}")
    return path.read_text(encoding="utf-8"), path


def classify_report_format(report_text: str) -> str:
    """Classify report layout as 'synoptic' (checklist/CAP style) or 'narrative'."""
    hits = len(_SYNOPTIC_RE.findall(report_text))
    colon_lines = sum(1 for ln in report_text.splitlines() if ":" in ln[:40])
    if hits >= 2 or colon_lines >= 12:
        return "synoptic"
    return "narrative"


def extract_institution_tss(patient_id: str) -> str:
    """Extract 2-character TCGA Tissue Source Site code from `TCGA-XX-XXXX` barcode."""
    parts = str(patient_id or "").upper().split("-")
    if len(parts) >= 3 and parts[0] == "TCGA" and len(parts[1]) == 2:
        return parts[1]
    return "unknown"


def _map_gold_to_extracted_fields(
    mapped_gold: dict[str, dict[str, Any]],
    schema: SchemaSpec,
) -> dict[str, ExtractedField]:
    """Convert PathologySFT's `map_gold` dict onto canonical `ExtractedField` objects."""
    out: dict[str, ExtractedField] = {}
    for fname, fspec in schema.fields.items():
        if fname not in mapped_gold:
            continue
        g = mapped_gold[fname]
        raw_st = str(g.get("status") or "unknown").lower()
        canon_st = schema.status_aliases.get(raw_st, ExtractionStatus.NOT_REPORTED)
        val = g.get("value")
        unit = "cm" if (fname == "tumor_size" and canon_st == ExtractionStatus.PRESENT) else None
        if fname == "lymph_nodes_positive" and canon_st == ExtractionStatus.ABSENT and val is None:
            val = 0
        out[fname] = ExtractedField(
            field_name=fname,
            status=canon_st,
            raw_status=raw_st,
            raw_value=val,
            normalized_value=val,
            unit=unit,
            evidence_text=None,
            evidence_offsets=None,
        )
    return out


class PathologyTask(Task):
    """Loads pathology reports + gold labels and renders extraction prompts."""

    VALID_SPLITS = (
        "dev_smoke",
        "dev_pilot",
        "dev_prompt",
        "dev_cal",
        "dev",
        "final",
        "internal_silver_test",
    )

    def __init__(
        self,
        *,
        dataset_name: str = "tcga242",
        split: str = "dev_pilot",
        prompt_version: str = "v1",
        schema_path: str | Path | None = None,
        start_example: int = 0,
        max_examples: int | None = None,
        allow_final_split: bool = False,
        benchmark_zip: str | Path = DEFAULT_BENCHMARK_ZIP,
        tcga_split_path: str | Path = DEFAULT_TCGA_SPLIT_PATH,
        dev_subsplits_path: str | Path = DEFAULT_SUBSPLITS_PATH,
    ) -> None:
        """Configure dataset slice, prompt template, schema YAML, and final-split lock."""
        if split not in self.VALID_SPLITS:
            raise ValueError(f"Unsupported split={split!r}; expected one of {self.VALID_SPLITS}")
        if split == "final" and not allow_final_split:
            raise PermissionError(
                "TCGA-242 'final' test split is locked! Set dataset.allow_final_split=true "
                "only in frozen Phase 5 evaluation configs."
            )
        self.dataset_name = dataset_name
        self.split = split
        self.prompt_version = prompt_version
        self.prompt_template, self.prompt_path = load_prompt_template(prompt_version)
        self.schema = load_schema_spec(schema_path)
        self.start_example = int(start_example)
        self.max_examples = int(max_examples) if max_examples is not None else None
        self.allow_final_split = bool(allow_final_split)
        self.benchmark_zip = Path(benchmark_zip)
        self.tcga_split_path = Path(tcga_split_path)
        self.dev_subsplits_path = Path(dev_subsplits_path)

    def _resolve_tcga242_ids(self) -> list[str]:
        """Return ordered report filenames for the requested TCGA-242 slice."""
        tcga_split = json.loads(self.tcga_split_path.read_text(encoding="utf-8"))
        if self.split == "dev":
            return list(tcga_split["dev_report_ids"])
        if self.split == "final":
            return list(tcga_split["final_report_ids"])
        sub = json.loads(self.dev_subsplits_path.read_text(encoding="utf-8"))
        key_map = {
            "dev_smoke": "dev_smoke_report_ids",
            "dev_pilot": "dev_pilot_report_ids",
            "dev_prompt": "dev_prompt_report_ids",
            "dev_cal": "dev_cal_report_ids",
        }
        return list(sub[key_map[self.split]])

    def load(self) -> list[PathologyExample]:
        """Load PathologyExample list for the configured split and index slice."""
        if self.split == "internal_silver_test":
            return self._load_internal_silver()

        ordered_ids = self._resolve_tcga242_ids()
        stop = len(ordered_ids)
        if self.max_examples is not None:
            stop = min(self.start_example + self.max_examples, stop)
        selected_ids = ordered_ids[min(self.start_example, stop) : stop]

        reports = {
            Path(item["benchmark_path"]).name: item
            for item in iter_benchmark_reports(self.benchmark_zip)
        }
        with zipfile.ZipFile(self.benchmark_zip) as zf:
            gold_files = _gold_files(zf)

        examples: list[PathologyExample] = []
        for rid in selected_ids:
            rep = reports[rid]
            payload = gold_files[rid]
            mapped = map_gold(payload)
            if mapped is None:
                continue
            text = rep["text_normalized"]
            pid = str(rep["patient_id"]).upper()
            # Estimate chat prompt token length (~3.3 chars/token + ~145 instruction tokens)
            est_toks = int(len(text) / 3.3) + 145
            examples.append(
                PathologyExample(
                    id=rid,
                    patient_id=pid,
                    report_text=text,
                    report_sha256=rep["text_sha256"],
                    cancer_category=str(payload.get("cancer_category") or "unknown").lower(),
                    institution_tss=extract_institution_tss(pid),
                    report_format=classify_report_format(text),
                    char_length=len(text),
                    prompt_tokens_est=est_toks,
                    prompt_version=self.prompt_version,
                    label_kind="expert_human",
                    gold_fields=_map_gold_to_extracted_fields(mapped, self.schema),
                )
            )
        return examples

    def _load_internal_silver(self) -> list[PathologyExample]:
        """Load secondary internal test set (`ground_truth=false`, `label_kind='machine_silver'`)."""
        src_jsonl = REPO_ROOT / "data" / "processed" / "mlx" / "extraction_multitask_repaired" / "test.jsonl"
        manifest_path = REPO_ROOT / "data" / "processed" / "manifest.jsonl"
        manifest_meta = {}
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    row = json.loads(ln)
                    manifest_meta[row["report_id"]] = row

        rows: list[dict[str, Any]] = []
        with src_jsonl.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    rows.append(json.loads(ln))
        stop = len(rows) if self.max_examples is None else min(self.start_example + self.max_examples, len(rows))
        rows = rows[min(self.start_example, stop) : stop]

        examples: list[PathologyExample] = []
        for row in rows:
            rid = str(row["report_id"])
            pid = str(row.get("patient_id") or manifest_meta.get(rid, {}).get("patient_id") or rid)
            meta = manifest_meta.get(rid, {})
            text = normalize_report_text(meta.get("text_normalized") or row["prompt"].split("Report:\n", 1)[-1])
            ref = json.loads(row["completion"]) if isinstance(row.get("completion"), str) else (row.get("reference") or {})
            gold = _map_gold_to_extracted_fields(ref, self.schema)
            examples.append(
                PathologyExample(
                    id=rid,
                    patient_id=pid,
                    report_text=text,
                    report_sha256=content_hash(text),
                    cancer_category=str(meta.get("cancer_type_metadata") or "unknown").lower(),
                    institution_tss=extract_institution_tss(pid),
                    report_format=classify_report_format(text),
                    char_length=len(text),
                    prompt_tokens_est=int(len(text) / 3.3) + 145,
                    prompt_version=self.prompt_version,
                    label_kind="machine_silver",
                    gold_fields=gold,
                )
            )
        return examples

    def build_prompt(self, example: PathologyExample) -> str:
        """Render prompt template safely for one PathologyExample."""
        return self.prompt_template.format(report_text=example.report_text)
