"""E0: Evidence-grounded deterministic regex extractor.

Every non-missing extraction returns an exact substring from the original report
plus its EvidenceSpan offsets and source section. Explicitly negative statements
are distinguished from not_reported, indeterminate, and conflicting_evidence.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from flagit_pathology.categorization.normalization import (
    convert_length,
    normalize_grade,
    normalize_histology,
    normalize_tnm,
)
from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import (
    CitationKind,
    EvidenceSpan,
    MissingnessStatus,
    PreprocessedReport,
    SectionSpan,
    VariablePrediction,
)
from flagit_pathology.section_detection.detector import get_prioritized_sections

_MARGIN_LOCS = (
    "deep|superficial|lateral|medial|anterior|posterior|superior|inferior|"
    "radial|circumferential|bronchial|vascular|ureteral|parenchymal|proximal|distal|mucosal|serosal"
)

_TUMOR_SIZE_PATTERNS = [
    re.compile(r"tumor\s+size[^.\n]{0,40}?(\d+(?:\.\d+)?)\s*(?:x\s*\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)?\s*)?(cm|mm)\b", re.I),
    re.compile(r"(?:greatest\s+(?:dimension|diameter)|maximum\s+(?:dimension|diameter)|largest\s+dimension)[^.\n]{0,30}?(\d+(?:\.\d+)?)\s*(cm|mm)\b", re.I),
    re.compile(r"(?:measures?|measuring)\s+(?:at\s+least\s+)?(\d+(?:\.\d+)?)\s*(?:x\s*\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)?\s*)?(cm|mm)\s*(?:in\s+greatest\s+dimension|in\s+maximum\s+dimension)?", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*(?:x\s*\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)?\s*)?(cm|mm)\s+(?:tumor|mass|carcinoma|lesion|nodule|melanoma)\b", re.I),
]

_TUMOR_SIZE_INDET_RE = re.compile(
    r"tumor\s+size[^.\n]{0,45}?(cannot\s+be\s+(?:assessed|determined|measured)|not\s+measurable|indeterminate|fragmented)",
    re.I,
)

_HISTOLOGY_RE = re.compile(
    r"(?:(?:tumor|histologic(?:al)?)\s+(?:type|subtype|diagnosis)\s*[:\-]\s*([^\n.]{4,90}))"
    r"|((?:invasive\s+ductal\s+carcinoma|infiltrating\s+duct(?:al)?\s+carcinoma|invasive\s+lobular\s+carcinoma|"
    r"ductal\s+carcinoma\s+in\s+situ|renal\s+cell\s+carcinoma(?:\s*[-,]\s*[\w\s()]{3,40})?|"
    r"papillary\s+thyroid\s+carcinoma|follicular\s+carcinoma|squamous\s+cell\s+carcinoma|"
    r"hepatocellular\s+carcinoma|urothelial\s+carcinoma|endometrioid\s+(?:adeno)?carcinoma|"
    r"serous\s+(?:adeno)?carcinoma|adenocarcinoma|glioblastoma|oligodendroglioma|"
    r"astrocytoma|melanoma|sarcoma|lymphoma))",
    re.I,
)

_GRADE_PATTERNS = [
    re.compile(r"(?:fuhrman\s+(?:nuclear\s+)?grade|nottingham\s+grade|histologic\s+grade|nuclear\s+grade|tumor\s+grade)\s*[:\-]?\s*(?:nuclear\s+grade\s*)?(iv|iii|ii|i|[1-4]|gx)(?:\s*/\s*(?:3|4|iii|iv))?", re.I),
    re.compile(r"\b(well\s+differentiated|moderately\s+differentiated|poorly\s+differentiated|undifferentiated|high[- ]grade|low[- ]grade|intermediate[- ]grade)\b", re.I),
    re.compile(r"\bgrade\s+(iv|iii|ii|i|[1-4])(?:\s+of\s+(?:3|4)|\s*/\s*(?:3|4))?\b", re.I),
]

_LOCATION_RE = re.compile(
    r"(?:primary\s+site|tumor\s+site|tumor\s+location|specimen)\s*[:\-]\s*([^\n.]{3,80})",
    re.I,
)

_MARGIN_POS_RE = re.compile(
    rf"(?:(?:tumor(?:\s+cells)?|carcinoma|melanoma)\s+(?:is|are)?\s*(?:present|identified|seen)\s+at\s+(?:the\s+)?(?:(?:{_MARGIN_LOCS})\s+)?(?:surgical\s+|resection\s+)?margins?)"
    rf"|(?:(?:surgical|resection|all\s+surgical|all|{_MARGIN_LOCS})\s+margins?\s*(?:status)?\s*(?:is|are|[:\-])?\s*(?:positive|involved)(?:\s+(?:by|for|with)\s+(?:tumor|carcinoma))?)",
    re.I,
)
_MARGIN_NEG_RE = re.compile(
    rf"(?:(?:all\s+)?(?:surgical|resection|{_MARGIN_LOCS}|resected)?\s*margins?\s*(?:status)?\s*(?:is|are|[:\-])?\s*(?:free\s+of\s+(?:tumor|carcinoma|malignancy|invasive)|uninvolved|negative(?:\s+for\s+(?:tumor|carcinoma|malignancy))?|clear|benign|unremarkable|no\s+tumor))"
    r"|(?:no\s+(?:tumor|carcinoma|malignancy)\s+(?:is\s+)?(?:present|identified|seen)\s+at\s+(?:the\s+)?(?:surgical\s+|resection\s+)?margins?)"
    r"|(?:(?:closest|nearest)\s+(?:surgical\s+|resection\s+)?margin\s*(?:is|:)?\s*(?:negative|free|uninvolved|clear|>\s*\d|\d+(?:\.\d+)?\s*(?:cm|mm)))"
    r"|(?:with\s+benign\s+margin(?:s)?)"
    r"|(?:(?:\d{1,2}\s*o'?clock|[a-z]+)\s+margin\s*[:\-]\s*(?:negative|free|uninvolved|clear))",
    re.I,
)
_MARGIN_CLOSE_RE = re.compile(
    r"(?:close\s+(?:surgical\s+|resection\s+)?margin|margins?\s*(?:is|are|[:\-])\s*close)",
    re.I,
)
_MARGIN_INDET_RE = re.compile(
    r"(?:surgical\s+|resection\s+)?margins?\s*(?:is|are|[:\-])?\s*(?:indeterminate|cannot\s+be\s+assessed|equivocal|not\s+assessable)",
    re.I,
)
_MARGIN_LOC_RE = re.compile(rf"\b({_MARGIN_LOCS})\s+(?:surgical\s+|resection\s+)?margin(?:s)?\b", re.I)

_BINARY_PATTERNS: dict[str, dict[str, re.Pattern[str]]] = {
    "lymphovascular_invasion": {
        "neg": re.compile(
            r"(?:no\s+(?:definite\s+)?(?:ly(?:m|rn)phovascular|angiolymphatic|lymphatic\s*(?:or|and|/)\s*vascular|lymphatic|vascular|blood\s+vessel)\s+(?:space\s+)?invasion(?:\s+(?:is|are)\s+(?:identified|seen|present|noted))?)"
            r"|(?:(?:ly(?:m|rn)phovascular|angiolymphatic|lymphatic\s*(?:or|and|/)\s*vascular|lymphatic|vascular|blood\s+vessel|lvi)\s+(?:space\s+)?(?:invasion\s*)?(?:\([^)]*\)\s*)?[:\-]?\s*\n?\s*(?:not\s+identified|absent|negative|none|unidentified))",
            re.I,
        ),
        "pos": re.compile(
            r"(?:(?:ly(?:m|rn)phovascular|angiolymphatic|lymphatic\s*(?:or|and|/)\s*vascular|lymphatic|vascular|blood\s+vessel|lvi)\s+(?:space\s+)?(?:invasion\s*)?(?:\([^)]*\)\s*)?[:\-]?\s*\n?\s*(?:present|identified|positive|seen|noted|detected))",
            re.I,
        ),
        "ind": re.compile(
            r"(?:(?:ly(?:m|rn)phovascular|angiolymphatic|lvi)\s+(?:space\s+)?(?:invasion\s*)?[:\-]?\s*\n?\s*(?:indeterminate|cannot\s+be\s+(?:assessed|determined)|equivocal|suspicious))",
            re.I,
        ),
    },
    "perineural_invasion": {
        "neg": re.compile(
            r"(?:no\s+(?:definite\s+)?perineural\s+invasion(?:\s+(?:is|are)\s+(?:identified|seen|present|noted))?)"
            r"|(?:(?:perineural\s+invasion|pni)\s*[:\-]?\s*(?:not\s+identified|absent|negative|none|unidentified))",
            re.I,
        ),
        "pos": re.compile(
            r"(?:(?:perineural\s+invasion|pni)\s*[:\-]?\s*(?:present|identified|positive|seen|noted|detected))",
            re.I,
        ),
        "ind": re.compile(
            r"(?:(?:perineural\s+invasion|pni)\s*[:\-]?\s*(?:indeterminate|cannot\s+be\s+(?:assessed|determined)|equivocal|suspicious))",
            re.I,
        ),
    },
    "necrosis": {
        "neg": re.compile(
            r"(?:no\s+(?:tumor\s+)?necrosis(?:\s+(?:is|are)\s+(?:identified|seen|present|noted))?)"
            r"|(?:(?:tumor\s+)?necrosis\s*[:\-]?\s*(?:not\s+identified|absent|negative|none))",
            re.I,
        ),
        "pos": re.compile(
            r"(?:(?:tumor\s+)?necrosis\s*[:\-]?\s*(?:present|identified|positive|seen|noted|focal|extensive|marked))",
            re.I,
        ),
        "ind": re.compile(
            r"(?:(?:tumor\s+)?necrosis\s*[:\-]?\s*(?:indeterminate|cannot\s+be\s+(?:assessed|determined)|equivocal))",
            re.I,
        ),
    },
    "ulceration": {
        "neg": re.compile(
            r"(?:no\s+ulceration(?:\s+(?:is|are)\s+(?:identified|seen|present))?)|(?:ulceration\s*[:\-]?\s*(?:absent|not\s+identified|negative|none))",
            re.I,
        ),
        "pos": re.compile(r"(?:ulceration\s*[:\-]?\s*(?:present|identified|positive|seen))", re.I),
        "ind": re.compile(r"(?:ulceration\s*[:\-]?\s*(?:indeterminate|cannot\s+be\s+(?:assessed|determined)|equivocal))", re.I),
    },
}

_SMALL_WORDS = {
    "zero": 0, "no": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_WORD_NUM_ALT = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"


def _parse_count_token(tok: str) -> Optional[int]:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return _SMALL_WORDS.get(t)


_LN_FRACTION_RE = re.compile(
    r"(\d+)\s*(?:of|/)\s*(\d+)\s*(?:(?:regional|axillary|sentinel|non-?sentinel|mesenteric|perigastric|mediastinal|cervical|pelvic|paraesophageal|perirectal|hilar|portal|negative|positive|examined)\s+){0,2}(?:lymph\s+nodes?|nodes?)\s*(?:positive|involved|negative|with\s+metasta\w+)?",
    re.I,
)
_LN_WORD_FRACTION_RE = re.compile(
    rf"\b({_WORD_NUM_ALT})\s+of\s+({_WORD_NUM_ALT})\s+(?:(?:regional|axillary|sentinel|non-?sentinel|examined|negative|positive)\s+){{0,2}}(?:lymph\s+nodes?|nodes?)\s*(?:positive|involved|negative|with\s+metasta\w+|are\s+negative|are\s+positive)?",
    re.I,
)
_LN_ALL_NEG_COUNT_RE = re.compile(
    rf"\b({_WORD_NUM_ALT})\s+(?:(?:regional|axillary|sentinel|non-?sentinel)\s+)?lymph\s+nodes?\s+(?:are|is|were)?\s*negative\s+for\s+(?:tumor|carcinoma|malignancy|metasta\w+)",
    re.I,
)
_LN_AFTER_FRACTION_RE = re.compile(
    r"lymph\s+nodes?(?:[^\n.;()]{0,48}\(\s*(\d+)\s*(?:of|/)\s*(\d+)\s*\)|\s*[:\-]\s*(\d+)\s*(?:of|/)\s*(\d+))",
    re.I,
)
_LN_POS_NEG_RE = re.compile(
    r"(?:lymph\s+nodes?\s*[:\-]?\s*(?:not\s+identified|none\s+(?:identified|submitted)))|"
    r"(?:no\s+(?:metastatic\s+)?(?:tumor|carcinoma)\s+(?:in|identified\s+in)\s+(?:any\s+of\s+)?(?:the\s+)?(?:\d+\s+)?lymph\s+nodes?)|"
    r"(?:negative\s+for\s+metasta\w+.*lymph\s+nodes?)|"
    r"(?:(\d+)\s+(?:of|/)\s+(\d+)\s*lymph\s+nodes?\s+negative)",
    re.I,
)
_LN_POS_EXPLICIT_RE = re.compile(
    r"(\d+)\s+(?:regional\s+)?lymph\s+nodes?\s+(?:positive|involved|with\s+metasta\w+)",
    re.I,
)
_LN_EXAM_EXPLICIT_RE = re.compile(
    r"number\s+of\s+lymph\s+nodes?\s+examined\s*[:\-]?\s*(\d+)|(\d+)\s+(?:regional\s+)?lymph\s+nodes?\s+(?:examined|identified|submitted|recovered)",
    re.I,
)
_LN_POS_COUNT_LABEL_RE = re.compile(
    r"number\s+of\s+lymph\s+nodes?\s+involved\s*[:\-]?\s*(\d+)|positive\s+lymph\s+nodes?\s*[:\-]?\s*(\d+)",
    re.I,
)

_TNM_RE = {
    "t_stage": re.compile(r"(?<![A-Za-z0-9])([py]?T(?:is|[0-4OX][a-d]?))(?=$|[^A-Za-z0-9]|[NM])"),
    "n_stage": re.compile(r"(?<![A-Za-z])([py]?N(?:[0-3OX](?:mi|[a-c])?))(?=$|[^A-Za-z0-9]|M)"),
    "m_stage": re.compile(r"(?<![A-Za-z])([py]?M(?:[0-1OX][a-c]?))(?=$|[^A-Za-z0-9])"),
}

_DISTANT_MET_RE = re.compile(
    r"distant\s+metastasis(?:\s*\(p?M\))?\s*[:\-]\s*(cannot\s+be\s+assessed|not\s+applicable|not\s+identified|none|absent|present)",
    re.I,
)

_BIOMARKER_RE = {
    "er_status": re.compile(r"\b(?:ER|estrogen\s+receptor)\s*(?:status)?\s*[:\-]?\s*(positive|negative|low[- ]positive|equivocal|indeterminate)", re.I),
    "pr_status": re.compile(r"\b(?:PR|progesterone\s+receptor)\s*(?:status)?\s*[:\-]?\s*(positive|negative|low[- ]positive|equivocal|indeterminate)", re.I),
    "her2_status": re.compile(r"\bHER2(?:/neu)?\s*(?:status)?\s*[:\-]?\s*(positive|negative|equivocal|her2[- ]low|indeterminate)", re.I),
    "egfr_status": re.compile(r"\bEGFR\s*(?:mutation|status)?\s*[:\-]?\s*(mutated|positive|wild[- ]?type|negative|indeterminate|pending)", re.I),
    "pdl1_status": re.compile(r"\bPD[- ]?L1\s*(?:status|expression)?\s*[:\-]?\s*(positive|negative|high|low|indeterminate|pending)", re.I),
    "msi_status": re.compile(r"\b(?:MSI[- ]?H|MSI[- ]?L|MSS|dMMR|pMMR)\b", re.I),
    "kras_status": re.compile(r"\bKRAS\s*(?:mutation|status)?\s*[:\-]?\s*(mutated|positive|wild[- ]?type|negative|indeterminate|pending)", re.I),
}

_BRESLOW_RE = re.compile(
    r"breslow(?:\s+(?:thickness|depth))?\s*[:\-]?\s*(?:is\s*)?(\d+(?:\.\d+)?)\s*(mm|cm)\b",
    re.I,
)
_CLARK_RE = re.compile(r"clark(?:'s)?\s+level\s*[:\-]?\s*(V|IV|III|II|I)\b", re.I)


def _span_from_match(section: SectionSpan, match: re.Match[str], start_group: int = 0) -> EvidenceSpan:
    local_start = match.start(start_group)
    local_end = match.end(start_group)
    text = section.text[local_start:local_end]
    return EvidenceSpan(
        text=text,
        start=section.start + local_start,
        end=section.start + local_end,
        section=section.name,
        verified=True,
    )


def _not_reported(variable: str, model_version: str = "1.0.0") -> VariablePrediction:
    return VariablePrediction(
        variable=variable,
        value=None,
        status=MissingnessStatus.NOT_REPORTED,
        confidence=0.8,
        method="regex",
        model_version=model_version,
    )


def _make_pred(
    variable: str,
    value: Any,
    status: MissingnessStatus,
    span: EvidenceSpan,
    *,
    unit: Optional[str] = None,
    raw_value: Optional[str] = None,
    confidence: float = 0.85,
    alternatives: Optional[list[dict[str, Any]]] = None,
    notes: Optional[list[str]] = None,
    citations: Optional[list[EvidenceSpan]] = None,
    model_version: str = "1.0.0",
) -> VariablePrediction:
    anchored = span.model_copy(update={"rule_id": span.rule_id or f"regex:{variable}"})
    bundle = list(citations) if citations else [anchored]
    return VariablePrediction(
        variable=variable,
        value=value,
        unit=unit,
        raw_value=raw_value,
        status=status,
        evidence=anchored.text,
        evidence_span=anchored,
        citations=bundle,
        source_section=anchored.section,
        confidence=confidence,
        method="regex",
        model_version=model_version,
        alternative_values=alternatives or [],
        notes=notes or [],
    )


class RegexExtractor:
    """Deterministic regex extractor (E0) producing exact-span evidence."""

    model_name = "regex_v1"
    model_version = "1.0.0"

    def extract(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
    ) -> dict[str, VariablePrediction]:
        preds: dict[str, VariablePrediction] = {}
        sections = report.sections or [
            SectionSpan(
                name="final_diagnosis",
                heading=None,
                start=0,
                end=len(report.original_text),
                text=report.original_text,
                priority=2,
            )
        ]

        for var_name, spec in schema.variables.items():
            ordered = get_prioritized_sections(sections, spec.priority_sections)
            if var_name == "tumor_size":
                preds[var_name] = self._extract_tumor_size(ordered)
            elif var_name == "histologic_type":
                preds[var_name] = self._extract_histology(ordered)
            elif var_name == "tumor_grade":
                preds[var_name] = self._extract_grade(ordered)
            elif var_name == "tumor_location":
                preds[var_name] = self._extract_location(ordered)
            elif var_name == "margin_status":
                preds[var_name] = self._extract_margin_status(ordered)
            elif var_name == "margin_location":
                preds[var_name] = self._extract_margin_location(ordered)
            elif var_name in _BINARY_PATTERNS:
                preds[var_name] = self._extract_binary(var_name, ordered)
            elif var_name in ("lymph_node_status", "lymph_nodes_examined", "lymph_nodes_positive"):
                # Handled together below for consistency
                continue
            elif var_name in _TNM_RE:
                preds[var_name] = self._extract_tnm(var_name, ordered)
            elif var_name == "breslow_thickness":
                preds[var_name] = self._extract_breslow(ordered)
            elif var_name == "clark_level":
                preds[var_name] = self._extract_clark(ordered)
            elif var_name in _BIOMARKER_RE:
                preds[var_name] = self._extract_biomarker(var_name, ordered)
            elif var_name == "biomarker_status":
                preds[var_name] = self._extract_biomarker_summary(ordered)
            else:
                preds[var_name] = _not_reported(var_name, self.model_version)

        if any(k in schema.variables for k in ("lymph_node_status", "lymph_nodes_examined", "lymph_nodes_positive")):
            ln_preds = self._extract_lymph_nodes(get_prioritized_sections(sections))
            for k in ("lymph_node_status", "lymph_nodes_examined", "lymph_nodes_positive"):
                if k in schema.variables:
                    preds[k] = ln_preds[k]

        return preds

    def _extract_tumor_size(self, sections: list[SectionSpan]) -> VariablePrediction:
        candidates: list[tuple[float, str, EvidenceSpan]] = []
        for sec in sections:
            for pat in _TUMOR_SIZE_PATTERNS:
                for m in pat.finditer(sec.text):
                    val = float(m.group(1))
                    unit = m.group(2).lower()
                    cm = convert_length(val, unit, "cm")
                    span = _span_from_match(sec, m)
                    candidates.append((cm, f"{val} {unit}", span))
                    break
                if candidates and candidates[-1][2].section == sec.name:
                    break
            if candidates:
                break

        if not candidates:
            for sec in sections:
                m = _TUMOR_SIZE_INDET_RE.search(sec.text)
                if m:
                    return _make_pred(
                        "tumor_size",
                        None,
                        MissingnessStatus.INDETERMINATE,
                        _span_from_match(sec, m),
                        confidence=0.75,
                        model_version=self.model_version,
                    )
            return _not_reported("tumor_size", self.model_version)

        # Also check other sections for conflicting tumor sizes (> 0.5 cm delta)
        best_val, best_raw, best_span = candidates[0]
        alts: list[dict[str, Any]] = []
        for sec in sections:
            if sec.name == best_span.section and sec.start == best_span.start:
                continue
            for pat in _TUMOR_SIZE_PATTERNS:
                m = pat.search(sec.text)
                if m:
                    other_val = convert_length(float(m.group(1)), m.group(2).lower(), "cm")
                    if abs(other_val - best_val) > 0.5:
                        alts.append(
                            {
                                "value": other_val,
                                "unit": "cm",
                                "section": sec.name,
                                "evidence": m.group(0),
                            }
                        )
                    break
        status = MissingnessStatus.REPORTED
        conf = 0.88 if not alts else 0.62
        notes = ["conflicting_size_in_other_section"] if alts else []
        if alts and best_span.section in ("gross_description", "clinical_history", "preamble"):
            status = MissingnessStatus.CONFLICTING_EVIDENCE
        return _make_pred(
            "tumor_size",
            best_val,
            status,
            best_span,
            unit="cm",
            raw_value=best_raw,
            confidence=conf,
            alternatives=alts,
            notes=notes,
            model_version=self.model_version,
        )

    def _extract_histology(self, sections: list[SectionSpan]) -> VariablePrediction:
        for sec in sections:
            m = _HISTOLOGY_RE.search(sec.text)
            if m:
                raw = (m.group(1) or m.group(2) or "").strip()
                norm = normalize_histology(raw)
                if norm:
                    span = _span_from_match(sec, m)
                    return _make_pred(
                        "histologic_type",
                        norm,
                        MissingnessStatus.REPORTED,
                        span,
                        raw_value=raw,
                        confidence=0.84,
                        model_version=self.model_version,
                    )
        return _not_reported("histologic_type", self.model_version)

    def _extract_grade(self, sections: list[SectionSpan]) -> VariablePrediction:
        for sec in sections:
            for pat in _GRADE_PATTERNS:
                m = pat.search(sec.text)
                if m:
                    raw = m.group(0).strip()
                    norm = normalize_grade(raw)
                    if norm:
                        status = MissingnessStatus.INDETERMINATE if norm == "GX" else MissingnessStatus.REPORTED
                        return _make_pred(
                            "tumor_grade",
                            norm,
                            status,
                            _span_from_match(sec, m),
                            raw_value=raw,
                            confidence=0.86,
                            model_version=self.model_version,
                        )
        return _not_reported("tumor_grade", self.model_version)

    def _extract_location(self, sections: list[SectionSpan]) -> VariablePrediction:
        for sec in sections:
            m = _LOCATION_RE.search(sec.text)
            if m:
                raw = m.group(1).strip().rstrip(";,.")
                if raw:
                    return _make_pred(
                        "tumor_location",
                        raw.lower(),
                        MissingnessStatus.REPORTED,
                        _span_from_match(sec, m),
                        raw_value=raw,
                        confidence=0.78,
                        model_version=self.model_version,
                    )
        return _not_reported("tumor_location", self.model_version)

    def _extract_margin_status(self, sections: list[SectionSpan]) -> VariablePrediction:
        hits: list[tuple[str, MissingnessStatus, EvidenceSpan]] = []
        for sec in sections:
            for m_pos in _MARGIN_POS_RE.finditer(sec.text):
                hits.append(("positive", MissingnessStatus.REPORTED, _span_from_match(sec, m_pos)))
            for m_close in _MARGIN_CLOSE_RE.finditer(sec.text):
                hits.append(("close", MissingnessStatus.REPORTED, _span_from_match(sec, m_close)))
            for m_neg in _MARGIN_NEG_RE.finditer(sec.text):
                hits.append(("negative", MissingnessStatus.EXPLICITLY_NEGATIVE, _span_from_match(sec, m_neg)))
            for m_ind in _MARGIN_INDET_RE.finditer(sec.text):
                hits.append(("indeterminate", MissingnessStatus.INDETERMINATE, _span_from_match(sec, m_ind)))

        if not hits:
            return _not_reported("margin_status", self.model_version)

        # Deduplicate overlapping/identical evidence spans keeping highest-priority first
        seen_keys: set[tuple[int, int]] = set()
        dedup_hits: list[tuple[str, MissingnessStatus, EvidenceSpan]] = []
        for h in hits:
            key = (h[2].start, h[2].end)
            if key not in seen_keys:
                seen_keys.add(key)
                dedup_hits.append(h)

        distinct_vals = {h[0] for h in dedup_hits if h[0] in ("positive", "negative")}
        # Per-margin checklist logic: cite all contributing margin spans
        pos_hits = [h for h in dedup_hits if h[0] == "positive"]
        neg_hits = [h for h in dedup_hits if h[0] == "negative"]
        all_spans = [
            h[2].model_copy(update={"rule_id": "regex:margin_status"})
            for h in dedup_hits[:6]
        ]

        if len(distinct_vals) > 1:
            val, status, span = dedup_hits[0]
            alts = [{"value": h[0], "section": h[2].section, "evidence": h[2].text} for h in dedup_hits[1:4]]
            return _make_pred(
                "margin_status",
                val,
                MissingnessStatus.CONFLICTING_EVIDENCE,
                span,
                confidence=0.45,
                alternatives=alts,
                notes=["contradictory_margin_statements"],
                citations=all_spans,
                model_version=self.model_version,
            )
        if pos_hits:
            val, status, span = pos_hits[0]
            return _make_pred("margin_status", val, status, span, confidence=0.89, citations=all_spans, model_version=self.model_version)
        if neg_hits:
            val, status, span = neg_hits[0]
            return _make_pred("margin_status", val, status, span, confidence=0.88, citations=all_spans, model_version=self.model_version)
        val, status, span = dedup_hits[0]
        return _make_pred("margin_status", val, status, span, confidence=0.82, citations=all_spans, model_version=self.model_version)

    def _extract_margin_location(self, sections: list[SectionSpan]) -> VariablePrediction:
        for sec in sections:
            m = _MARGIN_LOC_RE.search(sec.text)
            if m:
                loc = m.group(1).lower()
                return _make_pred(
                    "margin_location",
                    loc,
                    MissingnessStatus.REPORTED,
                    _span_from_match(sec, m),
                    confidence=0.85,
                    model_version=self.model_version,
                )
        return _not_reported("margin_location", self.model_version)

    def _extract_binary(self, var_name: str, sections: list[SectionSpan]) -> VariablePrediction:
        pats = _BINARY_PATTERNS[var_name]
        hits: list[tuple[str, MissingnessStatus, EvidenceSpan]] = []
        for sec in sections:
            m_neg = pats["neg"].search(sec.text)
            m_pos = pats["pos"].search(sec.text)
            m_ind = pats["ind"].search(sec.text)
            if m_neg:
                hits.append(("absent", MissingnessStatus.EXPLICITLY_NEGATIVE, _span_from_match(sec, m_neg)))
            if m_pos:
                # Guard against overlapping with a negated phrase in the same sentence
                overlaps_neg = bool(
                    m_neg and not (m_pos.end() <= m_neg.start() or m_pos.start() >= m_neg.end())
                )
                preceding = sec.text[max(0, m_pos.start() - 20) : m_pos.start()].lower()
                preceded_by_neg = bool(re.search(r"\b(?:no|without|absent|negative\s+for)\s+(?:definite\s+)?$", preceding))
                if not overlaps_neg and not preceded_by_neg:
                    hits.append(("present", MissingnessStatus.REPORTED, _span_from_match(sec, m_pos)))
            if m_ind and not m_neg and not m_pos:
                hits.append((None, MissingnessStatus.INDETERMINATE, _span_from_match(sec, m_ind)))  # type: ignore[arg-type]

        if not hits:
            return _not_reported(var_name, self.model_version)

        polarities = {h[0] for h in hits if h[0] in ("present", "absent")}
        val, status, span = hits[0]
        if len(polarities) > 1:
            alts = [{"value": h[0], "section": h[2].section, "evidence": h[2].text} for h in hits[1:]]
            return _make_pred(
                var_name,
                val,
                MissingnessStatus.CONFLICTING_EVIDENCE,
                span,
                confidence=0.4,
                alternatives=alts,
                notes=[f"contradictory_{var_name}_statements"],
                model_version=self.model_version,
            )
        return _make_pred(var_name, val, status, span, confidence=0.88, model_version=self.model_version)

    def _extract_lymph_nodes(self, sections: list[SectionSpan]) -> dict[str, VariablePrediction]:
        out: dict[str, VariablePrediction] = {
            "lymph_node_status": _not_reported("lymph_node_status", self.model_version),
            "lymph_nodes_examined": _not_reported("lymph_nodes_examined", self.model_version),
            "lymph_nodes_positive": _not_reported("lymph_nodes_positive", self.model_version),
        }

        # Multi-station aggregation: collect ALL unique x/y fractions in highest-priority section
        # that contains lymph node fractions (avoid double-counting across final_dx + gross_desc,
        # same-line restatements like "Lymph nodes: 5/8 ... (Regional 5/8)", or duplicate summary lines).
        station_matches: list[tuple[int, int, EvidenceSpan]] = []
        chosen_sec_name: Optional[str] = None
        seen_ranges: list[tuple[int, int]] = []
        seen_line_fracs: set[tuple[int, int, int]] = set()
        seen_ctx_fracs: set[tuple[int, int, str]] = set()
        for sec in sections:
            raw_hits: list[tuple[int, int, int, int, re.Match[str]]] = []
            for m in _LN_FRACTION_RE.finditer(sec.text):
                raw_hits.append((m.start(), m.end(), int(m.group(1)), int(m.group(2)), m))
            for m in _LN_WORD_FRACTION_RE.finditer(sec.text):
                p_val = _parse_count_token(m.group(1))
                e_val = _parse_count_token(m.group(2))
                if p_val is not None and e_val is not None:
                    # Only count word fractions if the phrase indicates positive/metastatic or examined nodes
                    matched_low = m.group(0).lower()
                    tail_low = sec.text[m.end() : m.end() + 32].lower()
                    if any(k in matched_low or k in tail_low for k in ("positive", "involved", "metasta", "tumor", "carcinoma", "examined")):
                        if "negative" in matched_low or "negative" in tail_low[:16]:
                            raw_hits.append((m.start(), m.end(), 0, e_val, m))
                        else:
                            raw_hits.append((m.start(), m.end(), p_val, e_val, m))
            for m in _LN_ALL_NEG_COUNT_RE.finditer(sec.text):
                e_val = _parse_count_token(m.group(1))
                if e_val is not None:
                    raw_hits.append((m.start(), m.end(), 0, e_val, m))
            for m in _LN_AFTER_FRACTION_RE.finditer(sec.text):
                p_str = m.group(1) if m.group(1) is not None else m.group(3)
                e_str = m.group(2) if m.group(2) is not None else m.group(4)
                if p_str is not None and e_str is not None:
                    raw_hits.append((m.start(), m.end(), int(p_str), int(e_str), m))
            if not raw_hits:
                continue
            raw_hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
            if chosen_sec_name is None:
                chosen_sec_name = sec.name
            elif sec.name != chosen_sec_name:
                continue
            for start, end, pos, exam, m in raw_hits:
                # Sanity guard: ignore impossible fractions like dates or ratios > 200
                if exam == 0 or exam > 200 or pos > exam:
                    continue
                span = _span_from_match(sec, m)
                # Skip overlapping matches
                if any(not (span.end <= rs or span.start >= re_) for rs, re_ in seen_ranges):
                    continue
                # Skip exact same-line identical (pos, exam) restatements ONLY when no station
                # header (e.g., "B. LYMPH NODE ... C. LYMPH NODE ...") separates them.
                line_idx = sec.text.count("\n", 0, start)
                line_start = sec.text.rfind("\n", 0, start) + 1
                pre_start = max(line_start, start - 96)
                pre_ctx = re.sub(r"\s+", " ", sec.text[pre_start:start].lower()).strip()
                has_station_tag = bool(re.search(r"\b[a-z]\.\s+lymph\s+node|#\s*\d+|non-?sentin[ae]l\s*#?\d+|sentin[ae]l\s*#?\d+", pre_ctx))
                if not has_station_tag and (line_idx, pos, exam) in seen_line_fracs:
                    continue
                # Skip duplicate summary lines with identical normalized preceding context (96 chars
                # captures station identifiers like "B. ... #1" vs "C. ... #2" on single-line reports).
                norm_match = re.sub(r"\s+", " ", m.group(0).lower()).strip()
                ctx_key = (pos, exam, f"{pre_ctx}|{norm_match}")
                if ctx_key in seen_ctx_fracs:
                    continue
                seen_ranges.append((span.start, span.end))
                seen_line_fracs.add((line_idx, pos, exam))
                seen_ctx_fracs.add(ctx_key)
                station_matches.append((pos, exam, span))

        if station_matches:
            total_pos = sum(p for p, _, _ in station_matches)
            total_exam = sum(e for _, e, _ in station_matches)
            kind = CitationKind.DERIVED_AGGREGATION if len(station_matches) > 1 else CitationKind.EXACT_EXTRACTION
            cites = [
                sp.model_copy(update={"kind": kind, "rule_id": "regex:lymph_nodes_multi_station" if len(station_matches) > 1 else "regex:lymph_nodes"})
                for _, _, sp in station_matches
            ]
            primary_span = cites[0]
            notes = [f"summed_{len(station_matches)}_stations"] if len(station_matches) > 1 else []
            out["lymph_nodes_positive"] = _make_pred(
                "lymph_nodes_positive",
                total_pos,
                MissingnessStatus.EXPLICITLY_NEGATIVE if total_pos == 0 else MissingnessStatus.REPORTED,
                primary_span,
                unit="count",
                confidence=0.90 if len(station_matches) == 1 else 0.86,
                notes=notes,
                citations=cites,
                model_version=self.model_version,
            )
            out["lymph_nodes_examined"] = _make_pred(
                "lymph_nodes_examined",
                total_exam,
                MissingnessStatus.REPORTED,
                primary_span,
                unit="count",
                confidence=0.90 if len(station_matches) == 1 else 0.86,
                notes=notes,
                citations=cites,
                model_version=self.model_version,
            )
            out["lymph_node_status"] = _make_pred(
                "lymph_node_status",
                "positive" if total_pos > 0 else "negative",
                MissingnessStatus.REPORTED if total_pos > 0 else MissingnessStatus.EXPLICITLY_NEGATIVE,
                primary_span,
                confidence=0.90,
                notes=notes,
                citations=cites,
                model_version=self.model_version,
            )
            return out

        for sec in sections:
            m_pos_lbl = _LN_POS_COUNT_LABEL_RE.search(sec.text)
            if m_pos_lbl and out["lymph_nodes_positive"].status == MissingnessStatus.NOT_REPORTED:
                val = int(m_pos_lbl.group(1) or m_pos_lbl.group(2))
                span = _span_from_match(sec, m_pos_lbl)
                out["lymph_nodes_positive"] = _make_pred(
                    "lymph_nodes_positive",
                    val,
                    MissingnessStatus.EXPLICITLY_NEGATIVE if val == 0 else MissingnessStatus.REPORTED,
                    span,
                    unit="count",
                    confidence=0.86,
                    model_version=self.model_version,
                )
                out["lymph_node_status"] = _make_pred(
                    "lymph_node_status",
                    "positive" if val > 0 else "negative",
                    MissingnessStatus.REPORTED if val > 0 else MissingnessStatus.EXPLICITLY_NEGATIVE,
                    span,
                    confidence=0.85,
                    model_version=self.model_version,
                )
            m_exam = _LN_EXAM_EXPLICIT_RE.search(sec.text)
            if m_exam and out["lymph_nodes_examined"].status == MissingnessStatus.NOT_REPORTED:
                val = int(m_exam.group(1) or m_exam.group(2))
                out["lymph_nodes_examined"] = _make_pred(
                    "lymph_nodes_examined",
                    val,
                    MissingnessStatus.REPORTED,
                    _span_from_match(sec, m_exam),
                    unit="count",
                    confidence=0.86,
                    model_version=self.model_version,
                )
            m_pos_exp = _LN_POS_EXPLICIT_RE.search(sec.text)
            if m_pos_exp and out["lymph_nodes_positive"].status == MissingnessStatus.NOT_REPORTED:
                val = int(m_pos_exp.group(1))
                span = _span_from_match(sec, m_pos_exp)
                out["lymph_nodes_positive"] = _make_pred(
                    "lymph_nodes_positive",
                    val,
                    MissingnessStatus.REPORTED if val > 0 else MissingnessStatus.EXPLICITLY_NEGATIVE,
                    span,
                    unit="count",
                    confidence=0.84,
                    model_version=self.model_version,
                )
                out["lymph_node_status"] = _make_pred(
                    "lymph_node_status",
                    "positive" if val > 0 else "negative",
                    MissingnessStatus.REPORTED if val > 0 else MissingnessStatus.EXPLICITLY_NEGATIVE,
                    span,
                    confidence=0.84,
                    model_version=self.model_version,
                )

        if out["lymph_node_status"].status == MissingnessStatus.NOT_REPORTED:
            for sec in sections:
                m_neg = _LN_POS_NEG_RE.search(sec.text)
                if m_neg:
                    span = _span_from_match(sec, m_neg)
                    val = "not_identified" if "not identified" in m_neg.group(0).lower() or "none" in m_neg.group(0).lower() else "negative"
                    status = MissingnessStatus.NOT_APPLICABLE if val == "not_identified" else MissingnessStatus.EXPLICITLY_NEGATIVE
                    out["lymph_node_status"] = _make_pred(
                        "lymph_node_status",
                        val,
                        status,
                        span,
                        confidence=0.82,
                        model_version=self.model_version,
                    )
                    break

        return out

    def _extract_tnm(self, var_name: str, sections: list[SectionSpan]) -> VariablePrediction:
        axis = var_name[0].upper()
        pat = _TNM_RE[var_name]
        hits: list[tuple[str, EvidenceSpan]] = []
        for sec in sections:
            for m in pat.finditer(sec.text):
                raw_tok = m.group(1)
                # Targeted OCR repair strictly inside TNM token (e.g., pNO -> pN0, MO -> M0)
                if len(raw_tok) >= 2 and raw_tok[-1] == "O" and raw_tok[-2].upper() in ("T", "N", "M"):
                    repaired = raw_tok[:-1] + "0"
                else:
                    repaired = raw_tok
                norm = normalize_tnm(repaired, axis=axis)
                if norm:
                    hits.append((norm, _span_from_match(sec, m)))
                    break
            if var_name == "m_stage" and not hits:
                dm = _DISTANT_MET_RE.search(sec.text)
                if dm:
                    phrase = dm.group(1).lower()
                    val = "pMX" if "cannot" in phrase or "not applicable" in phrase else ("pM0" if ("not identified" in phrase or "none" in phrase or "absent" in phrase) else "pM1")
                    hits.append((val, _span_from_match(sec, dm)))
        if not hits:
            return _not_reported(var_name, self.model_version)
        best_val, best_span = hits[0]
        distinct = {v for v, _ in hits}
        if len(distinct) > 1:
            alts = [{"value": v, "section": s.section, "evidence": s.text} for v, s in hits[1:] if v != best_val]
            return _make_pred(
                var_name,
                best_val,
                MissingnessStatus.CONFLICTING_EVIDENCE,
                best_span,
                confidence=0.5,
                alternatives=alts,
                notes=[f"conflicting_{var_name}_values"],
                model_version=self.model_version,
            )
        return _make_pred(var_name, best_val, MissingnessStatus.REPORTED, best_span, confidence=0.87, model_version=self.model_version)

    def _extract_breslow(self, sections: list[SectionSpan]) -> VariablePrediction:
        for sec in sections:
            m = _BRESLOW_RE.search(sec.text)
            if m:
                val = convert_length(float(m.group(1)), m.group(2).lower(), "mm")
                return _make_pred(
                    "breslow_thickness",
                    val,
                    MissingnessStatus.REPORTED,
                    _span_from_match(sec, m),
                    unit="mm",
                    raw_value=f"{m.group(1)} {m.group(2)}",
                    confidence=0.9,
                    model_version=self.model_version,
                )
        return _not_reported("breslow_thickness", self.model_version)

    def _extract_clark(self, sections: list[SectionSpan]) -> VariablePrediction:
        for sec in sections:
            m = _CLARK_RE.search(sec.text)
            if m:
                return _make_pred(
                    "clark_level",
                    m.group(1).upper(),
                    MissingnessStatus.REPORTED,
                    _span_from_match(sec, m),
                    confidence=0.9,
                    model_version=self.model_version,
                )
        return _not_reported("clark_level", self.model_version)

    def _extract_biomarker(self, var_name: str, sections: list[SectionSpan]) -> VariablePrediction:
        pat = _BIOMARKER_RE[var_name]
        for sec in sections:
            m = pat.search(sec.text)
            if m:
                raw = m.group(1) if m.lastindex else m.group(0)
                val = raw.upper() if var_name == "msi_status" else raw.lower().replace(" ", "_").replace("-", "_")
                status = MissingnessStatus.EXPLICITLY_NEGATIVE if val in ("negative", "wild_type") else MissingnessStatus.REPORTED
                return _make_pred(
                    var_name,
                    val,
                    status,
                    _span_from_match(sec, m),
                    raw_value=raw,
                    confidence=0.86,
                    model_version=self.model_version,
                )
        return _not_reported(var_name, self.model_version)

    def _extract_biomarker_summary(self, sections: list[SectionSpan]) -> VariablePrediction:
        found = []
        first_span: Optional[EvidenceSpan] = None
        for bname, pat in _BIOMARKER_RE.items():
            for sec in sections:
                m = pat.search(sec.text)
                if m:
                    found.append(f"{bname}={m.group(1) if m.lastindex else m.group(0)}")
                    if first_span is None:
                        first_span = _span_from_match(sec, m)
                    break
        if not found or first_span is None:
            return _not_reported("biomarker_status", self.model_version)
        return _make_pred(
            "biomarker_status",
            "panel_reported" if len(found) > 1 else ("negative" if "negative" in found[0].lower() else "positive"),
            MissingnessStatus.REPORTED,
            first_span,
            notes=found,
            confidence=0.8,
            model_version=self.model_version,
        )
