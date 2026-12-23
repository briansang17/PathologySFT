"""Module D: Versioned, cancer-extensible pathology ontology loader.

Follows Flag-It's content-hash versioning pattern so every schema edit produces
a new traceable schema_hash without changing extraction engine code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from flagit_pathology.contracts import content_hash

DEFAULT_SCHEMA_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"


class VariableSpec(BaseModel):
    """Schema specification for one structured pathology variable."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    data_type: Literal["numeric", "categorical", "ordinal", "binary", "text"]
    unit: Optional[str] = None
    allowed_units: list[str] = Field(default_factory=list)
    allowed_values: list[str] = Field(default_factory=list)
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    normalization: str = "none"
    missingness_allowed: list[str] = Field(
        default_factory=lambda: [
            "reported",
            "explicitly_negative",
            "not_reported",
            "indeterminate",
            "not_applicable",
            "conflicting_evidence",
            "unsupported",
        ]
    )
    validation_rules: list[str] = Field(default_factory=list)
    priority_sections: list[str] = Field(default_factory=list)


class OntologySchema(BaseModel):
    """Resolved, versioned pathology extraction schema."""

    model_config = ConfigDict(frozen=True)

    schema_id: str
    version: str
    description: str = ""
    extends: Optional[str] = None
    schema_hash: str
    variables: dict[str, VariableSpec]

    def variable_names(self) -> list[str]:
        return list(self.variables.keys())

    def to_prompt_schema(self) -> dict[str, Any]:
        """Compact JSON-serializable schema description for LLM prompts."""
        out: dict[str, Any] = {}
        for name, spec in self.variables.items():
            entry: dict[str, Any] = {
                "description": spec.description,
                "type": spec.data_type,
            }
            if spec.unit:
                entry["unit"] = spec.unit
            if spec.allowed_values:
                entry["allowed_values"] = spec.allowed_values
            out[name] = entry
        return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid ontology YAML at {path}")
    return data


def load_ontology(
    schema_name_or_path: str | Path = "common",
    schema_dir: Path | None = None,
) -> OntologySchema:
    """Load a versioned ontology YAML, resolving single-level `extends` inheritance."""
    base_dir = Path(schema_dir) if schema_dir else DEFAULT_SCHEMA_DIR
    candidate = Path(schema_name_or_path)
    if not candidate.exists():
        stem = str(schema_name_or_path).removesuffix(".yaml")
        candidate = base_dir / f"{stem}.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"Ontology schema not found: {schema_name_or_path} (searched {base_dir})")

    raw = _read_yaml(candidate)
    variables: dict[str, VariableSpec] = {}
    extends = raw.get("extends")
    if extends:
        parent = load_ontology(extends, schema_dir=candidate.parent)
        variables.update(parent.variables)

    for var_name, var_def in raw.get("variables", {}).items():
        if not isinstance(var_def, dict):
            raise ValueError(f"Variable '{var_name}' in {candidate} must be a mapping")
        variables[var_name] = VariableSpec(name=var_name, **var_def)

    resolved_payload = {
        "schema_id": raw["schema_id"],
        "version": str(raw["version"]),
        "extends": extends,
        "variables": {k: v.model_dump() for k, v in variables.items()},
    }
    return OntologySchema(
        schema_id=raw["schema_id"],
        version=str(raw["version"]),
        description=raw.get("description", ""),
        extends=extends,
        schema_hash=content_hash(resolved_payload),
        variables=variables,
    )
