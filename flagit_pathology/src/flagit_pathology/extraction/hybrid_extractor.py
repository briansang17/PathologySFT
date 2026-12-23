"""E8/E9: Hybrid extractor with surgical SLM rescue + strict evidence gating.

Strategy:
1. Run fast deterministic RegexExtractor first (100% verbatim citations).
2. If an LLM/SLM is configured, invoke it **only** for fields where regex
   returned `not_reported` or `conflicting_evidence` (surgical rescue).
3. Verify every SLM rescue span verbatim against `report.original_text`
   before accepting it. Paraphrased or ungrounded SLM guesses are REJECTED
   so the SLM can only increase verified recall—never inject hallucinations.
4. Combine with traditional ML probability agreement/disagreement signals
   for categorical/binary calibration and review routing.
"""

from __future__ import annotations

from typing import Optional

from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import MissingnessStatus, PreprocessedReport, VariablePrediction
from flagit_pathology.extraction.base import BaseExtractor
from flagit_pathology.extraction.classifier_extractor import TraditionalMLExtractor
from flagit_pathology.extraction.regex_extractor import RegexExtractor
from flagit_pathology.validation.evidence_validator import verify_evidence_span


class HybridExtractor:
    """Combines regex + surgical verified SLM rescue + optional traditional ML."""

    model_name = "hybrid_v1"
    model_version = "1.1.0"

    def __init__(
        self,
        regex_extractor: Optional[RegexExtractor] = None,
        ml_extractor: Optional[TraditionalMLExtractor] = None,
        llm_extractor: Optional[BaseExtractor] = None,
        *,
        surgical_rescue: bool = True,
    ) -> None:
        self.regex = regex_extractor or RegexExtractor()
        self.ml = ml_extractor
        self.llm = llm_extractor
        self.surgical_rescue = surgical_rescue
        self.rescue_stats = {"attempted": 0, "accepted": 0, "rejected_unverified": 0}

    def _run_llm(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
        r_preds: dict[str, VariablePrediction],
    ) -> dict[str, VariablePrediction]:
        if self.llm is None:
            return {}
        if self.surgical_rescue and hasattr(self.llm, "extract_fields"):
            missing_vars = [
                var
                for var in schema.variables
                if var not in r_preds
                or r_preds[var].status in (MissingnessStatus.NOT_REPORTED, MissingnessStatus.CONFLICTING_EVIDENCE)
            ]
            if not missing_vars:
                return {}
            return self.llm.extract_fields(report, schema, missing_vars)  # type: ignore[attr-defined]
        return self.llm.extract(report, schema)

    def extract(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
    ) -> dict[str, VariablePrediction]:
        r_preds = self.regex.extract(report, schema)
        m_preds = self.ml.extract(report, schema) if self.ml is not None else {}
        l_preds = self._run_llm(report, schema, r_preds)
        return self._merge(report, r_preds, m_preds, l_preds, schema)

    def extract_batch(
        self,
        reports: list[PreprocessedReport],
        schema: OntologySchema,
    ) -> list[dict[str, VariablePrediction]]:
        r_batch = [self.regex.extract(r, schema) for r in reports]
        m_batch = self.ml.extract_batch(reports, schema) if self.ml is not None else [{} for _ in reports]
        l_batch = [self._run_llm(r, schema, rp) for r, rp in zip(reports, r_batch)]
        return [self._merge(rep, r, m, l, schema) for rep, r, m, l in zip(reports, r_batch, m_batch, l_batch)]

    def _merge(
        self,
        report: PreprocessedReport,
        r_preds: dict[str, VariablePrediction],
        m_preds: dict[str, VariablePrediction],
        l_preds: dict[str, VariablePrediction],
        schema: OntologySchema,
    ) -> dict[str, VariablePrediction]:
        merged: dict[str, VariablePrediction] = {}
        for var, spec in schema.variables.items():
            rp = r_preds.get(var)
            mp = m_preds.get(var)
            lp = l_preds.get(var)

            primary = rp
            method = "hybrid"

            # Surgical verified SLM rescue on regex misses
            if lp and lp.status in (
                MissingnessStatus.REPORTED,
                MissingnessStatus.EXPLICITLY_NEGATIVE,
                MissingnessStatus.INDETERMINATE,
            ):
                if rp is None or rp.status == MissingnessStatus.NOT_REPORTED:
                    self.rescue_stats["attempted"] += 1
                    verified_lp, lp_flags = verify_evidence_span(lp, report, run_id="slm_rescue")
                    has_hard = any(f.severity.value == "hard" for f in lp_flags)
                    if not has_hard and verified_lp.status != MissingnessStatus.UNSUPPORTED:
                        primary = verified_lp.model_copy(
                            update={"notes": [*verified_lp.notes, "slm_rescued_verified"]}
                        )
                        method = "hybrid_slm_rescue"
                        self.rescue_stats["accepted"] += 1
                    else:
                        self.rescue_stats["rejected_unverified"] += 1
                        if rp is not None:
                            primary = rp.model_copy(
                                update={"notes": [*rp.notes, "slm_rescue_rejected_unverified"]}
                            )

            if primary is None:
                continue

            alts = list(primary.alternative_values)
            notes = list(primary.notes)
            conf = primary.confidence if primary.confidence is not None else 0.5
            status = primary.status

            # Incorporate ML classifier agreement/disagreement signal for categorical/binary vars
            if mp and mp.status != MissingnessStatus.NOT_APPLICABLE and spec.data_type in ("categorical", "binary", "ordinal"):
                ml_conf = mp.confidence if mp.confidence is not None else 0.5
                if primary.value == mp.value and primary.status == mp.status:
                    conf = min(0.98, 0.65 * conf + 0.35 * ml_conf + 0.08)
                    notes.append("ml_agrees")
                elif primary.status == MissingnessStatus.NOT_REPORTED and mp.value is not None and ml_conf >= 0.80:
                    alts.append({"source": mp.method, "value": mp.value, "confidence": round(ml_conf, 3)})
                    notes.append("ml_suggests_value_without_evidence_span")
                    conf = min(conf, 0.55)
                elif primary.value is not None and mp.value is not None and primary.value != mp.value:
                    alts.append({"source": mp.method, "value": mp.value, "confidence": round(ml_conf, 3)})
                    notes.append("ml_disagrees")
                    conf = max(0.25, conf - 0.18)

            merged[var] = primary.model_copy(
                update={
                    "confidence": round(conf, 4),
                    "status": status,
                    "method": method,
                    "alternative_values": alts,
                    "notes": notes,
                }
            )
        return merged
