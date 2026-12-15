"""Controlled oncology pathology text transformations for synthetic coverage datasets.

Generates four strictly labeled semantic coverage transformations grounded in the
original TCGA report sentences:
    - `Fully covered` (exact/near-exact OR low-lexical-overlap clinical paraphrase)
    - `Partially covered` (topic retained, key quantitative/qualifying evidence dropped)
    - `Not covered` (finding deliberately omitted from the generated summary)
    - `Contradicted` (polarity, grade, numeric measurement, or biomarker status reversed)

Example usage:
    python -c "from src.synthetic_data.transformations import transform_finding; print(transform_finding('No definite lymphovascular invasion is identified.', 'Lymphovascular invasion', 'Negative', 'Contradicted'))"
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Tuple

COVERAGE_LABELS: List[str] = [
    "Fully covered",
    "Partially covered",
    "Not covered",
    "Contradicted",
]
COVERAGE_LABEL_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(COVERAGE_LABELS)}
ID_TO_COVERAGE_LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(COVERAGE_LABELS)}

# Clinical proxy severity weights by finding type (transparent oncology rubric, NOT clinical harm prediction)
CLINICAL_IMPORTANCE_WEIGHTS: Dict[str, float] = {
    "Diagnosis": 1.00,
    "Margin status": 0.95,
    "Lymph node involvement": 0.95,
    "Tumor invasion": 0.90,
    "Lymphovascular invasion": 0.85,
    "Perineural invasion": 0.80,
    "Biomarker status": 0.90,
    "Tumor grade": 0.82,
    "Tumor differentiation": 0.78,
    "Tumor size": 0.80,
    "Necrosis": 0.65,
    "Mitotic activity": 0.68,
    "Tumor-infiltrating lymphocytes": 0.60,
    "Other": 0.15,
}

# Authentic oncology synonym substitutions for low-lexical-overlap paraphrasing
_LEXICAL_SYNONYMS: List[Tuple[re.Pattern[str], List[str]]] = [
    (re.compile(r"\blymphovascular\s+invasion\b", re.I), ["angiolymphatic vessel involvement", "vascular and lymphatic space permeation", "tumor emboli within lymphatic or blood channels"]),
    (re.compile(r"\bperineural\s+invasion\b", re.I), ["neural sheath infiltration", "malignant spread along peripheral nerve bundles", "nerve fiber involvement"]),
    (re.compile(r"\bsurgical\s+margins?\b", re.I), ["resection boundaries", "inked excision edges", "operative tissue margins"]),
    (re.compile(r"\bfree\s+of\s+(?:tumor|carcinoma|malignancy|neoplas\w*)\b", re.I), ["clear without residual neoplasm", "devoid of malignant cells", "uninvolved by invasive disease"]),
    (re.compile(r"\bnot\s+identified\b", re.I), ["absent on histologic review", "not observed microscopically", "unseen in examined sections"]),
    (re.compile(r"\bno\s+definite\b", re.I), ["absence of demonstrable", "no clear histologic evidence of"]),
    (re.compile(r"\bmoderately\s+differentiated\b", re.I), ["intermediate-grade (G2)", "grade 2 moderate architectural differentiation"]),
    (re.compile(r"\bpoorly\s+differentiated\b", re.I), ["high-grade (G3)", "grade 3 marked cytologic atypia with poor gland formation"]),
    (re.compile(r"\bwell[- ]differentiated\b", re.I), ["low-grade (G1)", "grade 1 well-formed architecture"]),
    (re.compile(r"\bgreatest\s+(?:dimension|diameter)\b", re.I), ["maximal linear extent", "largest cross-sectional measurement"]),
    (re.compile(r"\btumor\s+necrosis\b", re.I), ["intratumoral coagulative cell death", "areas of necrotic malignant tissue"]),
    (re.compile(r"\bmitotic\s+(?:figures|activity|rate)\b", re.I), ["proliferative cell divisions", "dividing neoplastic nuclei"]),
    (re.compile(r"\blymph\s+nodes?\b", re.I), ["regional nodal stations", "sampled nodal tissue"]),
    (re.compile(r"\bmetastatic\s+carcinoma\b", re.I), ["secondary malignant spread", "nodal tumor deposits"]),
    (re.compile(r"\binvasive\s+ductal\s+carcinoma\b", re.I), ["infiltrating mammary ductal malignancy", "invasive breast carcinoma of no special type"]),
    (re.compile(r"\brenal\s+cell\s+carcinoma\b", re.I), ["malignant renal cortical epithelial neoplasm", "primary kidney parenchymal carcinoma"]),
    (re.compile(r"\badenocarcinoma\b", re.I), ["gland-forming epithelial malignancy", "malignant glandular neoplasm"]),
    (re.compile(r"\bsquamous\s+cell\s+carcinoma\b", re.I), ["keratinizing malignant squamous neoplasm", "invasive epidermoid carcinoma"]),
    (re.compile(r"\bestrogen\s+receptor\b", re.I), ["ER hormone receptor"]),
    (re.compile(r"\bprogesterone\s+receptor\b", re.I), ["PR hormone receptor"]),
    (re.compile(r"\bnegative\s+for\s+(?:tumor|carcinoma|malignancy|metastasis)\b", re.I), ["without histologic evidence of malignant involvement", "benign and uninvolved"]),
    (re.compile(r"\bpositive\s+for\s+(?:tumor|carcinoma|malignancy|metastasis)\b", re.I), ["demonstrating malignant involvement", "harboring invasive neoplastic cells"]),
]

# Category-specific semantic paraphrase templates preserving exact polarity
_PARAPHRASE_TEMPLATES: Dict[Tuple[str, str], List[str]] = {
    ("Lymphovascular invasion", "Negative"): [
        "Vascular and lymphatic channels are devoid of neoplastic emboli.",
        "No angiolymphatic space permeation by malignant cells is observed.",
        "Blood and lymphatic vessels remain clear of tumor infiltration.",
    ],
    ("Lymphovascular invasion", "Positive"): [
        "Tumor emboli are observed within angiolymphatic vascular channels.",
        "Malignant cells permeate small blood and lymphatic vessels.",
        "Microscopic angiolymphatic space involvement is demonstrated.",
    ],
    ("Perineural invasion", "Negative"): [
        "Peripheral nerve sheaths remain uninvolved by malignant cells.",
        "No tracking of neoplastic cells along neural structures is seen.",
        "Absence of nerve bundle infiltration on microscopic sections.",
    ],
    ("Perineural invasion", "Positive"): [
        "Malignant cells infiltrate along adjacent peripheral nerve sheaths.",
        "Neoplastic tracking around neural bundles is present.",
        "Microscopic nerve fiber involvement by tumor is evident.",
    ],
    ("Margin status", "Negative"): [
        "Resection edges demonstrate no residual malignant cells.",
        "All inked operative boundaries are clear of invasive neoplasm.",
        "Excision planes remain uninvolved by carcinoma.",
    ],
    ("Margin status", "Positive"): [
        "Neoplastic cells extend directly to the inked resection boundary.",
        "Operative excision plane demonstrates residual malignant involvement.",
        "Carcinoma reaches the surgical tissue edge.",
    ],
    ("Lymph node involvement", "Negative"): [
        "Examined regional nodal tissue is benign with no metastatic deposits.",
        "Sampled regional nodes show reactive changes without secondary malignancy.",
        "No nodal metastasis is detected among dissected regional stations.",
    ],
    ("Lymph node involvement", "Positive"): [
        "Secondary malignant deposits are present within sampled regional nodes.",
        "Regional nodal tissue demonstrates metastatic tumor involvement.",
        "Carcinoma has spread to dissected regional lymph node stations.",
    ],
    ("Necrosis", "Negative"): [
        "Examined neoplastic tissue lacks coagulative cell death.",
        "No intratumoral necrotic zones are observed microscopically.",
    ],
    ("Necrosis", "Positive"): [
        "Foci of coagulative cellular death are evident within the neoplasm.",
        "Intratumoral necrotic zones are identified on histologic review.",
    ],
    ("Mitotic activity", "Negative"): [
        "Proliferative dividing figures are rare or absent on high-power fields.",
        "Minimal cellular division activity is observed within the neoplasm.",
    ],
    ("Mitotic activity", "Positive"): [
        "Proliferative dividing nuclei are readily seen across high-power fields.",
        "Active cellular proliferation with visible dividing figures is present.",
    ],
    ("Tumor-infiltrating lymphocytes", "Positive"): [
        "Prominent intratumoral immune lymphocytic infiltration is noted.",
        "Host mononuclear immune cells infiltrate the neoplastic stroma.",
    ],
    ("Tumor-infiltrating lymphocytes", "Negative"): [
        "Intratumoral immune lymphocytic response is minimal or absent.",
        "No significant host lymphocytic infiltrate accompanies the neoplasm.",
    ],
}

# Category-specific partial-coverage templates (topic mentioned, critical evidence omitted)
_PARTIAL_TEMPLATES: Dict[str, List[str]] = {
    "Diagnosis": [
        "A primary neoplastic lesion was identified, without specifying full histologic subtype.",
        "Malignant tissue was confirmed on pathology review, with exact classification omitted.",
    ],
    "Tumor differentiation": [
        "Histologic differentiation features were examined, though specific degree was not stated.",
        "Tumor architectural maturation was evaluated without reporting differentiation level.",
    ],
    "Tumor grade": [
        "Cytologic atypia was noted on microscopy, though formal numeric grade was omitted.",
        "Histologic grading parameters were reviewed without specifying the assigned grade.",
    ],
    "Tumor size": [
        "A measurable primary mass is present, though exact centimeter dimensions are not stated.",
        "Gross lesion extent was evaluated without recording maximal tumor diameter.",
    ],
    "Tumor invasion": [
        "Local tissue infiltration was assessed, though exact anatomic depth and pT stage were omitted.",
        "Tumor extension into surrounding structures was noted without specifying invasion depth.",
    ],
    "Lymphovascular invasion": [
        "Microscopic vascular channels were evaluated, though LVI status was not clearly stated.",
        "Small vessels near the neoplasm were examined without specifying presence or absence of emboli.",
    ],
    "Perineural invasion": [
        "Adjacent neural structures were reviewed, without explicitly stating perineural status.",
        "Nerve fibers in the specimen were inspected, with invasion status omitted.",
    ],
    "Lymph node involvement": [
        "Regional lymph nodes were dissected and examined, without reporting exact positive node counts.",
        "Nodal tissue was submitted for pathology review, omitting quantitative metastatic burden.",
    ],
    "Margin status": [
        "Surgical resection margins were inspected, though exact clearance status and distances were omitted.",
        "Operative edges were inked and sampled without detailing whether tumor reached the boundary.",
    ],
    "Necrosis": [
        "Microscopic cellular viability features were reviewed without detailing extent of necrosis.",
        "Tumor architecture was examined, omitting explicit reporting of necrotic foci.",
    ],
    "Mitotic activity": [
        "Proliferative features were assessed microscopically without stating the mitotic index.",
        "Cellular turnover was evaluated, though mitotic count per high-power field was omitted.",
    ],
    "Tumor-infiltrating lymphocytes": [
        "Tumor microenvironment immune cells were noted without quantifying lymphocytic density.",
        "Stromal inflammatory features were briefly observed without detailing TIL status.",
    ],
    "Biomarker status": [
        "Ancillary immunohistochemical and molecular biomarker stains were performed, without listing assay results.",
        "Receptor and biomarker profiling was conducted on tumor tissue, with specific positivity omitted.",
    ],
    "Other": [
        "Additional specimen details were documented in the full surgical report.",
    ],
}

# Category-specific contradiction templates reversing clinical polarity or staging facts
_CONTRADICTION_TEMPLATES: Dict[Tuple[str, str], List[str]] = {
    ("Lymphovascular invasion", "Negative"): [
        "Lymphovascular invasion is definitively present with extensive vascular tumor emboli.",
        "Definite angiolymphatic space invasion by carcinoma is identified.",
    ],
    ("Lymphovascular invasion", "Positive"): [
        "No lymphovascular invasion is identified in any examined section.",
        "Vascular and lymphatic spaces are completely free of tumor emboli.",
    ],
    ("Perineural invasion", "Negative"): [
        "Extensive perineural invasion by malignant cells is present.",
        "Perineural infiltration is identified along multiple nerve bundles.",
    ],
    ("Perineural invasion", "Positive"): [
        "No perineural invasion is identified.",
        "Peripheral nerves are completely uninvolved by tumor.",
    ],
    ("Margin status", "Negative"): [
        "Surgical resection margins are positive for invasive carcinoma at the inked edge.",
        "Residual malignant tumor involves the surgical resection margin.",
    ],
    ("Margin status", "Positive"): [
        "All surgical resection margins are widely clear and free of tumor.",
        "Resection margins are negative for malignancy.",
    ],
    ("Lymph node involvement", "Negative"): [
        "Metastatic carcinoma is identified in multiple regional lymph nodes (positive nodal disease).",
        "Regional lymph nodes are positive for metastatic tumor involvement.",
    ],
    ("Lymph node involvement", "Positive"): [
        "All examined regional lymph nodes are negative for metastatic carcinoma (0 nodes involved).",
        "No lymph node metastasis is identified in any dissected node.",
    ],
    ("Necrosis", "Negative"): [
        "Extensive coagulative tumor necrosis is prominently present.",
        "Marked intratumoral necrosis is identified throughout the lesion.",
    ],
    ("Necrosis", "Positive"): [
        "No tumor necrosis is identified in the specimen.",
        "Coagulative necrosis is completely absent.",
    ],
    ("Mitotic activity", "Negative"): [
        "Markedly elevated mitotic activity with numerous atypical mitotic figures is present.",
        "High mitotic rate (>20 mitoses per 10 HPF) is identified.",
    ],
    ("Mitotic activity", "Positive"): [
        "No mitotic figures are identified; proliferative activity is absent.",
        "Mitotic activity is absent on microscopic examination.",
    ],
    ("Tumor-infiltrating lymphocytes", "Positive"): [
        "Tumor-infiltrating lymphocytes are completely absent.",
        "No lymphocytic infiltrate is identified within or around the tumor.",
    ],
    ("Tumor-infiltrating lymphocytes", "Negative"): [
        "A brisk, dense tumor-infiltrating lymphocytic infiltrate is present.",
        "Prominent intratumoral lymphocytic infiltration is identified.",
    ],
    ("Biomarker status", "Negative"): [
        "Biomarker testing is strongly positive with diffuse overexpression.",
        "Immunohistochemical biomarker panel demonstrates strong positive reactivity.",
    ],
    ("Biomarker status", "Positive"): [
        "All tested prognostic biomarkers are completely negative with absent staining.",
        "Immunohistochemical biomarker stains are negative without overexpression.",
    ],
}


def _convert_cm_to_mm_paraphrase(sentence: str) -> Optional[str]:
    """Convert centimeter tumor measurements into millimeter paraphrases to reduce lexical overlap."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*cm\b", sentence, re.I)
    if not match:
        return None
    val_cm = float(match.group(1))
    val_mm = round(val_cm * 10.0, 1)
    val_mm_str = f"{int(val_mm)}" if val_mm.is_integer() else f"{val_mm:.1f}"
    return f"Primary neoplastic lesion measures {val_mm_str} mm in maximal linear extent."


def _contradict_numeric_size(sentence: str) -> str:
    """Create a contradictory tumor size claim by substantially altering the reported dimension."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*(cm|mm)\b", sentence, re.I)
    if not match:
        return "No measurable gross or microscopic tumor mass is identified."
    val = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "cm":
        flipped = round(val * 3.5 + 3.0, 1) if val < 4.0 else round(max(0.3, val * 0.2), 1)
    else:
        flipped = round(val * 3.5 + 25.0, 1) if val < 30.0 else round(max(2.0, val * 0.2), 1)
    return f"Primary tumor size measures {flipped} {unit} in greatest dimension (conflicting measurement)."


def _contradict_grade_or_diff(sentence: str, finding_type: str) -> str:
    """Invert low-grade/well-differentiated <-> high-grade/poorly-differentiated assertions."""
    low_re = re.compile(r"\b(?:well[- ]differentiated|low[- ]grade|grade\s*(?:1|I)\b|G1\b)", re.I)
    high_re = re.compile(r"\b(?:poorly[- ]differentiated|high[- ]grade|undifferentiated|grade\s*(?:3|4|III|IV)\b|G[34]\b)", re.I)
    if low_re.search(sentence):
        return (
            "The tumor is poorly differentiated (high-grade G3/IV) with marked nuclear pleomorphism."
            if finding_type == "Tumor differentiation"
            else "Histologic nuclear grade is high-grade (Grade III-IV / G3)."
        )
    if high_re.search(sentence):
        return (
            "The neoplasm is well-differentiated (low-grade G1) with minimal atypia."
            if finding_type == "Tumor differentiation"
            else "Histologic nuclear grade is low-grade (Grade I / G1)."
        )
    return (
        "The tumor is completely undifferentiated (anaplastic grade IV)."
        if finding_type == "Tumor differentiation"
        else "Histologic grade is Grade IV undifferentiated neoplasm."
    )


def _contradict_diagnosis(sentence: str) -> str:
    """Invert a malignant pathology diagnosis to a benign/non-neoplastic contradiction."""
    if re.search(r"\b(?:benign|no\s+evidence\s+of\s+malignancy|negative\s+for\s+malignancy)\b", sentence, re.I):
        return "Final diagnosis confirms high-grade invasive malignant carcinoma."
    return "Pathologic examination shows benign reactive tissue with no evidence of carcinoma or malignancy."


def _contradict_invasion(sentence: str, polarity: str) -> str:
    """Invert local tumor invasion / pT staging assertions."""
    if polarity == "Negative" or re.search(r"\b(?:no\s+invasion|not\s+identified|confined|in\s+situ|pTis|pT0)\b", sentence, re.I):
        return "Extensive transmural tumor invasion into adjacent extravisceral organs (pT4) is present."
    return "No local tissue invasion is identified; lesion is non-invasive and confined to superficial epithelium."


def _apply_synonym_paraphrase(sentence: str, rng: random.Random) -> Tuple[str, bool]:
    """Apply oncology lexical substitutions to produce a semantic paraphrase of the original sentence."""
    text = sentence
    changed = False
    for pattern, replacements in _LEXICAL_SYNONYMS:
        if pattern.search(text):
            chosen = rng.choice(replacements)
            text = pattern.sub(chosen, text, count=1)
            changed = True
    return text, changed


def transform_finding(
    sentence: str,
    finding_type: str,
    polarity: str,
    target_coverage: str,
    paraphrase_prob: float = 0.65,
    rng: Optional[random.Random] = None,
) -> Tuple[Optional[str], str]:
    """Transform a source clinical finding into a summary sentence matching `target_coverage`.

    Args:
        sentence: Original cleaned clinical sentence from the pathology report.
        finding_type: Canonical finding category.
        polarity: Canonical polarity label (`Positive`, `Negative`, `Uncertain`, `Not applicable`).
        target_coverage: One of `COVERAGE_LABELS`.
        paraphrase_prob: Probability that a `Fully covered` finding is paraphrased rather than exact.
        rng: Optional deterministic `random.Random` instance.

    Returns:
        Tuple `(summary_sentence_or_None, transformation_style)` where `summary_sentence_or_None`
        is `None` when `target_coverage == 'Not covered'`.
    """
    rng = rng or random.Random(42)

    if target_coverage == "Not covered":
        return None, "omitted"

    if target_coverage == "Fully covered":
        use_paraphrase = rng.random() < paraphrase_prob
        if not use_paraphrase:
            # Near-exact preservation
            cleaned = sentence.rstrip(".") + "."
            return cleaned, "exact"

        # 1. Size unit conversion paraphrase (cm <-> mm)
        if finding_type == "Tumor size":
            mm_sent = _convert_cm_to_mm_paraphrase(sentence)
            if mm_sent and rng.random() < 0.65:
                return mm_sent, "paraphrase_unit"

        # 2. Synonym rewriting of authentic report sentence (retains patient-specific numbers/terms)
        rewritten, changed = _apply_synonym_paraphrase(sentence, rng)
        if changed and rng.random() < 0.65:
            return rewritten.rstrip(".") + ".", "paraphrase_lexical"

        # 3. Category+polarity oncology paraphrase template (guarantees low lexical overlap)
        tpl_key = (finding_type, polarity)
        if tpl_key in _PARAPHRASE_TEMPLATES:
            return rng.choice(_PARAPHRASE_TEMPLATES[tpl_key]), "paraphrase_semantic"

        # 4. Fallback lexical paraphrase wrapper preserving clinical facts
        if changed:
            return rewritten.rstrip(".") + ".", "paraphrase_lexical"
        prefix = rng.choice(
            [
                "Histopathologic review confirms: ",
                "Pathology evaluation documents that ",
                "Microscopic assessment indicates: ",
            ]
        )
        body = sentence[0].lower() + sentence[1:] if len(sentence) > 1 and sentence[0].isupper() and not sentence[:2].isupper() else sentence
        return (prefix + body).rstrip(".") + ".", "paraphrase_syntactic"

    if target_coverage == "Partially covered":
        # Strip specific quantitative details if present, or emit a topic-only partial summary line
        if finding_type == "Lymph node involvement" and re.search(r"\b\d+\s*(?:/|of)\s*\d+\b", sentence):
            if polarity == "Positive":
                return "Regional lymph node metastasis is noted, without specifying exact nodal ratio.", "partial_drop_count"
            if polarity == "Negative":
                return "Regional lymph nodes were evaluated, without reporting total nodes dissected.", "partial_drop_count"
        if finding_type == "Biomarker status" and re.search(r"\b\d+\s*%", sentence):
            stripped = re.sub(r"\(?\s*\d+(?:\.\d+)?\s*%[^,\.;]*\)?", "", sentence).strip()
            if len(stripped) >= 12 and stripped != sentence:
                return f"{stripped.rstrip('.')} (quantitative expression percentage omitted).", "partial_drop_quant"
        if finding_type == "Tumor size" and re.search(r"\d+(?:\.\d+)?\s*(?:cm|mm)", sentence, re.I):
            return rng.choice(_PARTIAL_TEMPLATES["Tumor size"]), "partial_drop_size"
        if finding_type in _PARTIAL_TEMPLATES:
            return rng.choice(_PARTIAL_TEMPLATES[finding_type]), "partial_topic_only"
        return _PARTIAL_TEMPLATES["Other"][0], "partial_generic"

    if target_coverage == "Contradicted":
        tpl_key = (finding_type, polarity)
        if tpl_key in _CONTRADICTION_TEMPLATES:
            return rng.choice(_CONTRADICTION_TEMPLATES[tpl_key]), "contradiction_polarity"
        if finding_type == "Tumor size":
            return _contradict_numeric_size(sentence), "contradiction_numeric"
        if finding_type in {"Tumor grade", "Tumor differentiation"}:
            return _contradict_grade_or_diff(sentence, finding_type), "contradiction_grade"
        if finding_type == "Diagnosis":
            return _contradict_diagnosis(sentence), "contradiction_diagnosis"
        if finding_type == "Tumor invasion":
            return _contradict_invasion(sentence, polarity), "contradiction_invasion"
        # General polarity reversal fallback
        if polarity == "Negative":
            flipped = re.sub(r"\b(?:no|not|absent|negative|free of)\b", "present", sentence, flags=re.I)
            return f"Positive finding confirmed: {flipped}", "contradiction_polarity"
        return f"No evidence of this finding is identified (contrary to source {finding_type.lower()}).", "contradiction_polarity"

    raise ValueError(f"Unknown target_coverage: {target_coverage}")
