"""Module C: Configurable LLM extraction interface (MLX / Hugging Face / custom callable).

Supports:
- Structured JSON prompting from the versioned OntologySchema
- Local MLX-LM inference (Apple Silicon) with optional LoRA adapter
- Local Hugging Face Transformers inference with optional quantization/LoRA
- Deterministic JSON parsing with markdown-fence stripping and graceful failure handling
- Batch inference
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

from flagit_pathology.categorization.normalization import normalize_value
from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import (
    MissingnessStatus,
    PreprocessedReport,
    VariablePrediction,
    content_hash,
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)

PROMPT_VERSION = "structured_v2"

SYSTEM_INSTRUCTIONS = """You are a pathology information extraction engine.
Extract ONLY facts explicitly supported by the report text.
Return STRICT JSON mapping each requested variable name to an object with keys:
- "value": extracted normalized value or null
- "unit": unit string (e.g., "cm", "mm", "count") or null
- "status": one of ["reported", "explicitly_negative", "not_reported", "indeterminate", "not_applicable", "conflicting_evidence"]
- "evidence": EXACT verbatim substring copied from the report text supporting the value/status, or null if not_reported.

Rules:
1. NEVER convert missing information into a negative finding. Use "not_reported" when unmentioned.
2. NEVER paraphrase evidence. Copy the exact substring verbatim.
3. Return ONLY valid JSON with no extra commentary."""

EVIDENCE_FIRST_INSTRUCTIONS = """You are a careful clinical chart auditor extracting structured pathology fields.
For EVERY requested variable, FIRST copy the EXACT verbatim quote ("evidence") from the report, THEN assign "status", "value", and "unit".
Use keys in this exact order: "evidence", "status", "value", "unit".
Status must be one of ["reported", "explicitly_negative", "not_reported", "indeterminate", "not_applicable", "conflicting_evidence"].
Rules:
1. If a fact is not mentioned in the text, set evidence=null, value=null, status="not_reported".
2. Only use "explicitly_negative" when the report explicitly states absence/negative/free of tumor/not identified.
3. Return ONLY valid JSON with no extra commentary."""

MISSINGNESS_STRICT_INSTRUCTIONS = """You are a strict pathology data extractor focused on avoiding false negatives and hallucinations.
Return STRICT JSON mapping each requested variable name to {"value", "unit", "status", "evidence"}.
CRITICAL DISTINCTIONS:
- Missing/unmentioned -> status="not_reported", value=null, evidence=null.
- Explicitly stated negative/absent/0 -> status="explicitly_negative" with exact verbatim evidence.
- Numeric tumor_size MUST be a plain number (no unit inside "value"); put "cm" or "mm" in "unit".
- Return ONLY valid JSON with no prose."""


EVIDENCE_FINDER_INSTRUCTIONS = """You are a pathology evidence finder.
Do NOT classify, normalize, or compute values. ONLY copy EXACT verbatim quotes from the report for each requested variable.
Return STRICT JSON mapping each variable name to a list of exact verbatim quote strings (or [] if not mentioned).
Example: {"tumor_size": ["measures 2.4 cm"], "perineural_invasion": []}
Rules:
1. Every quote MUST be copied character-for-character from the report.
2. Never paraphrase. Never invent quotes.
3. Return ONLY valid JSON with no extra commentary."""


def build_evidence_finder_prompt(
    report: PreprocessedReport,
    target_variables: list[str],
) -> str:
    keys_json = json.dumps({k: [] for k in target_variables})
    return (
        f"{EVIDENCE_FINDER_INSTRUCTIONS}\n\n"
        f"KEYS TO FIND (fill each list with exact verbatim quotes, or [] if unmentioned):\n{keys_json}\n\n"
        f"PATHOLOGY REPORT:\n\"\"\"\n{report.original_text}\n\"\"\"\n\n"
        f"JSON OUTPUT:"
    )


def build_diverse_prompts(
    report: PreprocessedReport,
    schema: OntologySchema,
    target_variables: list[str],
) -> list[tuple[str, str]]:
    """Build 3 structurally diverse prompts for majority voting (order + framing diversity)."""
    # 1) Standard value-first, original field order
    p_std = build_extraction_prompt(
        report,
        schema,
        instructions=SYSTEM_INSTRUCTIONS,
        target_variables=target_variables,
    )
    # 2) Evidence-first, reversed field order (protects later fields from truncation/position bias)
    p_ev_rev = build_extraction_prompt(
        report,
        schema,
        instructions=EVIDENCE_FIRST_INSTRUCTIONS,
        target_variables=list(reversed(target_variables)),
    )
    # 3) Missingness-strict, midpoint-rotated field order
    mid = len(target_variables) // 2
    rotated = target_variables[mid:] + target_variables[:mid]
    p_miss = build_extraction_prompt(
        report,
        schema,
        instructions=MISSINGNESS_STRICT_INSTRUCTIONS,
        target_variables=rotated,
    )
    return [
        ("standard_value_first", p_std),
        ("evidence_first_reversed", p_ev_rev),
        ("missingness_strict_rotated", p_miss),
    ]


def build_extraction_prompt(
    report: PreprocessedReport,
    schema: OntologySchema,
    instructions: str = SYSTEM_INSTRUCTIONS,
    target_variables: Optional[list[str]] = None,
) -> str:
    """Build a structured JSON extraction prompt from report + versioned schema."""
    full_schema = schema.to_prompt_schema()
    if target_variables:
        sub_schema = {k: full_schema[k] for k in target_variables if k in full_schema}
    else:
        sub_schema = full_schema
    schema_json = json.dumps(sub_schema, indent=2)
    example_key = next(iter(sub_schema.keys()), "tumor_size")
    example_out = json.dumps({
        example_key: {
            "value": None,
            "unit": None,
            "status": "not_reported",
            "evidence": None,
        }
    })
    return (
        f"{instructions}\n\n"
        f"IMPORTANT: Do NOT repeat the schema descriptions or allowed_values. "
        f"Output ONLY extracted results matching this shape, e.g.: {example_out}\n\n"
        f"FIELDS TO EXTRACT ({schema.schema_id} v{schema.version}):\n{schema_json}\n\n"
        f"PATHOLOGY REPORT:\n\"\"\"\n{report.original_text}\n\"\"\"\n\n"
        f"JSON OUTPUT:"
    )


def prompt_hash(instructions: str = SYSTEM_INSTRUCTIONS) -> str:
    return f"{PROMPT_VERSION}-{content_hash(instructions)}"


def parse_llm_json(raw_output: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Parse JSON from an LLM completion, handling markdown code fences."""
    if not raw_output or not raw_output.strip():
        return None, "empty_output"
    text = raw_output.strip()
    m = _JSON_BLOCK_RE.search(text)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return None, "json_not_object"
        return parsed, None
    except json.JSONDecodeError as exc:
        return None, f"invalid_json:{exc.msg}"


class LLMExtractor:
    """Configurable local LLM extractor supporting MLX, HF, or injected generate_fn."""

    def __init__(
        self,
        model_name: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        *,
        backend: str = "mlx",
        adapter_path: Optional[str] = None,
        max_tokens: int = 768,
        temperature: float = 0.0,
        generate_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = f"{backend}:{model_name}"
        self.backend = backend
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._generate_fn = generate_fn
        self._loaded = False
        self._model = None
        self._tokenizer = None

    def _lazy_load(self) -> None:
        if self._loaded or self._generate_fn is not None:
            return
        if self.backend == "mlx":
            from mlx_lm import load

            kwargs: dict[str, Any] = {}
            if self.adapter_path:
                kwargs["adapter_path"] = self.adapter_path
            self._model, self._tokenizer = load(self.model_name, **kwargs)
            self._loaded = True
        elif self.backend == "hf":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self._loaded = True
        else:
            raise ValueError(f"Unsupported LLM backend: {self.backend}")

    def _generate(self, prompt: str) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(prompt)
        self._lazy_load()
        if self.backend == "mlx":
            from mlx_lm import generate

            formatted_prompt = prompt
            if hasattr(self._tokenizer, "apply_chat_template") and getattr(self._tokenizer, "chat_template", None):
                try:
                    formatted_prompt = self._tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    formatted_prompt = prompt
            gen_kwargs: dict[str, Any] = {"prompt": formatted_prompt, "max_tokens": self.max_tokens, "verbose": False}
            if self.temperature > 0.0:
                try:
                    from mlx_lm.sample_utils import make_sampler

                    gen_kwargs["sampler"] = make_sampler(temp=self.temperature)
                except Exception:
                    pass
            return generate(self._model, self._tokenizer, **gen_kwargs)
        if self.backend == "hf":
            inputs = self._tokenizer(prompt, return_tensors="pt")
            outputs = self._model.generate(**inputs, max_new_tokens=self.max_tokens)
            return self._tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        raise RuntimeError(f"Unsupported backend: {self.backend}")

    def extract(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
    ) -> dict[str, VariablePrediction]:
        return self.extract_fields(report, schema, target_variables=list(schema.variables.keys()))

    def _preds_from_parsed(
        self,
        parsed: Optional[dict[str, Any]],
        error: Optional[str],
        schema: OntologySchema,
        target_variables: list[str],
    ) -> dict[str, VariablePrediction]:
        preds: dict[str, VariablePrediction] = {}
        if error or parsed is None:
            for var in target_variables:
                preds[var] = VariablePrediction(
                    variable=var,
                    value=None,
                    status=MissingnessStatus.UNSUPPORTED,
                    confidence=0.0,
                    method="llm",
                    model_version=self.model_version,
                    notes=[error or "parse_failed"],
                )
            return preds

        for var in target_variables:
            spec = schema.variables.get(var)
            if spec is None:
                continue
            item = parsed.get(var)
            if not isinstance(item, dict):
                preds[var] = VariablePrediction(
                    variable=var,
                    value=None,
                    status=MissingnessStatus.NOT_REPORTED,
                    confidence=0.5,
                    method="llm",
                    model_version=self.model_version,
                )
                continue
            status_raw = str(item.get("status", "not_reported")).strip().lower()
            try:
                status = MissingnessStatus(status_raw)
            except ValueError:
                status = MissingnessStatus.UNSUPPORTED
            raw_val = item.get("value")
            unit = item.get("unit")
            norm_val, norm_unit = normalize_value(spec.normalization, raw_val, unit)
            evidence = item.get("evidence")
            if isinstance(evidence, str):
                evidence = evidence.strip() or None
            else:
                evidence = None
            preds[var] = VariablePrediction(
                variable=var,
                value=norm_val if norm_val is not None else (None if spec.normalization in ("length_to_cm", "length_to_mm", "integer_count") else raw_val),
                unit=norm_unit,
                raw_value=str(raw_val) if raw_val is not None else None,
                status=status,
                evidence=evidence,
                confidence=0.72 if evidence else 0.35,
                method="llm",
                model_version=self.model_version,
            )
        return preds

    def extract_fields(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
        target_variables: list[str],
    ) -> dict[str, VariablePrediction]:
        """Targeted surgical extraction for only the requested fields (saves tokens & latency)."""
        if not target_variables:
            return {}
        prompt = build_extraction_prompt(report, schema, target_variables=target_variables)
        raw = self._generate(prompt)
        parsed, error = parse_llm_json(raw)
        return self._preds_from_parsed(parsed, error, schema, target_variables)

    def find_evidence(
        self,
        report: PreprocessedReport,
        target_variables: list[str],
    ) -> dict[str, list[str]]:
        """Agent 1: Locate ONLY verbatim quotes per variable, then gate with substring verification."""
        prompt = build_evidence_finder_prompt(report, target_variables)
        raw = self._generate(prompt)
        parsed, error = parse_llm_json(raw)
        verified: dict[str, list[str]] = {v: [] for v in target_variables}
        if error or parsed is None:
            return verified
        low_text = report.original_text.lower()
        for var in target_variables:
            raw_quotes = parsed.get(var)
            if isinstance(raw_quotes, str):
                raw_quotes = [raw_quotes]
            if not isinstance(raw_quotes, list):
                continue
            for q in raw_quotes:
                if not isinstance(q, str):
                    continue
                qs = q.strip()
                if len(qs) >= 2 and qs.lower() in low_text and qs not in verified[var]:
                    verified[var].append(qs)
        return verified

    def extract_with_evidence_agent_voting(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
        target_variables: list[str],
        *,
        extra_voters: Optional[list[dict[str, VariablePrediction]]] = None,
        extra_voter_weight: float = 1.0,
    ) -> tuple[dict[str, VariablePrediction], dict[str, Any]]:
        """2-stage pure-LLM pipeline: Qwen Evidence Finder -> 3 diverse-prompt voters.

        - Agent 1 finds & substring-verifies verbatim quotes per variable.
        - Voter A (value-first) and Voter B (evidence-first reversed) read those verified snippets.
        - Voter C (missingness-strict rotated) reads the FULL report as a recall safety net.
        - Final answer uses verifier-weighted majority voting (1.0 verified, 0.5 not_reported, 0.0 unverified).
        """
        ev_map = self.find_evidence(report, target_variables)
        snippet_lines: list[str] = []
        n_vars_with_ev = 0
        for var in target_variables:
            quotes = ev_map.get(var) or []
            if quotes:
                n_vars_with_ev += 1
                joined = " | ".join(f'"{q}"' for q in quotes)
                snippet_lines.append(f"- {var}: {joined}")
            else:
                snippet_lines.append(f"- {var}: [no verbatim quote found]")
        evidence_doc = "VERIFIED EVIDENCE SNIPPETS FROM REPORT:\n" + "\n".join(snippet_lines)
        snippet_report = report.model_copy(update={"original_text": evidence_doc})

        prompts: list[tuple[str, str]] = [
            (
                "evidence_agent_value_first",
                build_extraction_prompt(
                    snippet_report,
                    schema,
                    instructions=SYSTEM_INSTRUCTIONS,
                    target_variables=target_variables,
                ),
            ),
            (
                "evidence_agent_ev_first_rev",
                build_extraction_prompt(
                    snippet_report,
                    schema,
                    instructions=EVIDENCE_FIRST_INSTRUCTIONS,
                    target_variables=list(reversed(target_variables)),
                ),
            ),
            (
                "full_report_missingness_safety",
                build_extraction_prompt(
                    report,
                    schema,
                    instructions=MISSINGNESS_STRICT_INSTRUCTIONS,
                    target_variables=target_variables[len(target_variables) // 2 :] + target_variables[: len(target_variables) // 2],
                ),
            ),
        ]

        voters: list[tuple[str, dict[str, VariablePrediction], float]] = []
        raw_text_low = report.original_text.lower()
        valid_json_voters = 0
        for pname, prompt in prompts:
            raw = self._generate(prompt)
            parsed, error = parse_llm_json(raw)
            if not error and parsed is not None:
                valid_json_voters += 1
            voters.append((pname, self._preds_from_parsed(parsed, error, schema, target_variables), 1.0))

        for idx, extra in enumerate(extra_voters or [], 1):
            voters.append((f"extra_voter_{idx}", extra, extra_voter_weight))

        merged = self._weighted_vote(voters, target_variables, raw_text_low, method="llm_evidence_agent_vote")
        stats = {
            "evidence_vars_found": n_vars_with_ev,
            "n_prompt_voters": len(prompts),
            "valid_json_voters": valid_json_voters,
            "n_extra_voters": len(extra_voters or []),
        }
        return merged, stats

    @staticmethod
    def _unwrap_evidence_quote(var: str, evidence: str) -> str:
        """Strip snippet-wrapper prefixes like `t_stage: "pT3"` copied from Stage 1's formatted doc."""
        s = evidence.strip()
        if s.startswith("- "):
            s = s[2:].strip()
        prefix = f"{var}:"
        if s.lower().startswith(prefix.lower()):
            s = s[len(prefix) :].strip()
        if len(s) >= 2 and s[0] in ('"', "'") and s[-1] == s[0]:
            s = s[1:-1].strip()
        return s

    def _weighted_vote(
        self,
        voters: list[tuple[str, dict[str, VariablePrediction], float]],
        target_variables: list[str],
        raw_text_low: str,
        *,
        method: str,
    ) -> dict[str, VariablePrediction]:
        merged: dict[str, VariablePrediction] = {}
        for var in target_variables:
            scores: dict[tuple[str, str], float] = {}
            best_pred: dict[tuple[str, str], tuple[float, VariablePrediction]] = {}
            total_weight = 0.0
            for _vname, preds, base_w in voters:
                p = preds.get(var)
                if p is None or p.status == MissingnessStatus.UNSUPPORTED:
                    continue
                if p.status == MissingnessStatus.NOT_REPORTED:
                    w = 0.5 * base_w
                    clean_ev = p.evidence
                elif p.evidence:
                    clean_ev = self._unwrap_evidence_quote(var, p.evidence)
                    w = 1.0 * base_w if (len(clean_ev) >= 2 and clean_ev.lower() in raw_text_low) else 0.0
                else:
                    w = 0.0
                    clean_ev = None
                if w <= 0.0:
                    continue
                if clean_ev != p.evidence:
                    p = p.model_copy(update={"evidence": clean_ev})
                key = (p.status.value, "" if p.value is None else str(p.value).lower())
                scores[key] = scores.get(key, 0.0) + w
                total_weight += w
                if key not in best_pred or w > best_pred[key][0]:
                    best_pred[key] = (w, p)

            if not scores:
                merged[var] = VariablePrediction(
                    variable=var,
                    value=None,
                    status=MissingnessStatus.NOT_REPORTED,
                    confidence=0.25,
                    method=method,
                    model_version=self.model_version,
                    notes=["no_verified_votes"],
                )
            else:
                winner_key = max(scores.items(), key=lambda kv: kv[1])[0]
                win_weight = scores[winner_key]
                agreement = round(win_weight / max(total_weight, 1e-9), 4)
                rep = best_pred[winner_key][1]
                merged[var] = rep.model_copy(
                    update={
                        "confidence": agreement,
                        "method": method,
                        "notes": list(rep.notes) + [f"vote_agreement={agreement}", f"voters={len(voters)}"],
                    }
                )
        return merged

    def extract_with_prompt_voting(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
        target_variables: list[str],
        *,
        extra_voters: Optional[list[dict[str, VariablePrediction]]] = None,
        extra_voter_weight: float = 1.0,
    ) -> tuple[dict[str, VariablePrediction], dict[str, Any]]:
        """Diverse-prompt verifier-weighted majority voting (inspired by self_consistency.yaml)."""
        prompts = build_diverse_prompts(report, schema, target_variables)
        voters: list[tuple[str, dict[str, VariablePrediction], float]] = []
        raw_text_low = report.original_text.lower()
        valid_json_voters = 0

        for pname, prompt in prompts:
            raw = self._generate(prompt)
            parsed, error = parse_llm_json(raw)
            if not error and parsed is not None:
                valid_json_voters += 1
            voters.append((pname, self._preds_from_parsed(parsed, error, schema, target_variables), 1.0))

        for idx, extra in enumerate(extra_voters or [], 1):
            voters.append((f"extra_voter_{idx}", extra, extra_voter_weight))

        merged = self._weighted_vote(voters, target_variables, raw_text_low, method="llm_prompt_vote")
        stats = {"n_prompt_voters": len(prompts), "valid_json_voters": valid_json_voters, "n_extra_voters": len(extra_voters or [])}
        return merged, stats

    def extract_batch(
        self,
        reports: list[PreprocessedReport],
        schema: OntologySchema,
    ) -> list[dict[str, VariablePrediction]]:
        return [self.extract(r, schema) for r in reports]
