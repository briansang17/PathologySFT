"""Conservative, deterministic pathology extraction.

These rules are not expert ground truth. A field stays unknown unless a pattern
matches text in the report. Grade words such as "moderately differentiated" are
not converted into a numeric grade. Separate T and N statements are not combined
into a stage group.
"""

import re

from data.schema import blank_extraction, finalize_extraction
from data.schema import PathologyExtraction

ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}

SITE_PATTERNS = [
    ("kidney", r"\b(?:kidney|renal)\b", ["kidney", "renal"]),
    ("breast", r"\bbreast\b", ["breast"]),
    ("lung", r"\b(?:lung|pulmonary)\b", ["lung", "pulmonary"]),
    ("colon", r"\b(?:colon|colonic)\b", ["colon", "colonic"]),
    ("rectum", r"\b(?:rectum|rectal)\b", ["rectum", "rectal"]),
    ("liver", r"\b(?:liver|hepatic)\b", ["liver", "hepatic"]),
    ("prostate", r"\bprostate\b", ["prostate"]),
    ("thyroid", r"\bthyroid\b", ["thyroid"]),
    ("stomach", r"\b(?:stomach|gastric)\b", ["stomach", "gastric"]),
    ("pancreas", r"\b(?:pancreas|pancreatic)\b", ["pancreas", "pancreatic"]),
    ("ovary", r"\b(?:ovary|ovarian)\b", ["ovary", "ovarian"]),
    ("uterus", r"\b(?:uterus|uterine|endometrium|endometrial)\b", ["uterus", "uterine", "endometrium", "endometrial"]),
    ("bladder", r"\bbladder\b", ["bladder"]),
    ("esophagus", r"\b(?:esophagus|oesophagus|esophageal|oesophageal)\b", ["esophagus", "oesophagus", "esophageal", "oesophageal"]),
    ("skin", r"\b(?:skin|cutaneous)\b", ["skin", "cutaneous"]),
    ("brain", r"\b(?:brain|cerebral)\b", ["brain", "cerebral"]),
]

# More specific phrases are listed before shorter ones.
HISTOLOGY_PATTERNS = [
    ("clear cell renal cell carcinoma", r"clear cell renal cell carcinoma|conventional\s*\(\s*clear cell\s*\)"),
    ("invasive ductal carcinoma", r"infiltrating ductal carcinoma|invasive ductal carcinoma"),
    ("invasive lobular carcinoma", r"infiltrating lobular carcinoma|invasive lobular carcinoma"),
    ("ductal carcinoma in situ", r"ductal carcinoma in situ|\bDCIS\b"),
    ("hepatocellular carcinoma", r"hepatocellular carcinoma"),
    ("papillary thyroid carcinoma", r"papillary thyroid carcinoma"),
    ("renal cell carcinoma", r"renal cell carcinoma"),
    ("adenocarcinoma", r"adenocarcinoma"),
    ("squamous cell carcinoma", r"squamous cell carcinoma"),
    ("glioblastoma", r"glioblastoma"),
    ("melanoma", r"\bmelanoma\b"),
]

GRADE_PATTERNS = [
    re.compile(
        r"(?:fuhrman(?:'s|’s)?\s+)?(?:nuclear\s+)?grade\s*[:\-]?\s*(?:is\s+)?"
        r"(?:nuclear\s+grade\s*)?"
        r"([1-4]|iv|iii|ii|i)\b(?:\s*/\s*(?:iv|4|iii|3))?",
        re.I,
    ),
    re.compile(r"\bwho\s+grade\s*[:\-]?\s*([1-4]|iv|iii|ii|i)\b", re.I),
    re.compile(r"\bnottingham(?:\s+histologic)?\s+grade\s*[:\-]?\s*([1-3]|iii|ii|i)\b", re.I),
]

SIZE_PATTERNS = [
    re.compile(
        r"(?:maximum\s+tumor\s+size|tumor\s+size|tumour\s+size|"
        r"greatest\s+(?:tumor\s+)?(?:diameter|dimension))"
        r"\s*[:\-]?\s*(?:is\s+|of\s+)?"
        r"(\d+(?:\.\d+)?)\.?\s*(cm|mm)\b",
        re.I,
    ),
    re.compile(
        r"(\d+(?:\.\d+)?)\.?\s*(cm|mm)\s+in\s+(?:greatest\s+)?(?:dimension|diameter)",
        re.I,
    ),
    re.compile(
        r"greatest\s+diameter(?:\s+[a-z]+){0,8}?\s+is\s+"
        r"(\d+(?:\.\d+)?)\.?\s*(cm|mm)\b",
        re.I,
    ),
]
# A three-part measurement is the tumor size only when it describes the mass.
MASS_SIZE = re.compile(
    r"(?:tumor|tumour|mass|neoplasm|carcinoma)"
    r"[^.\n]{0,50}?"
    r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*[x×]\s*"
    r"(\d+(?:\.\d+)?)\s*\.?\s*(cm|mm)\b",
    re.I,
)

# TCGA OCR often drops the "o" or splits the phrase: LYMPHVASCULAR, LYMPH VASCULAR.
# Bare vascular/lymphatic must not rematch the tail of those longer names.
LVI_NAME = (
    r"(?:lympho[\s.\-]*vascular|lympha[\s.\-]*vascular|lymph[\s.\-]*vascular|"
    r"lymphatic\s*/\s*vascular|vascular\s*/\s*lymphatic|"
    r"angio[\s.\-]*lymphatic|"
    r"(?<!lympho)(?<!lympha)(?<!lymph)(?<!lymph\s)(?<![a-z])vascular|"
    r"(?<![a-z])lymphatic)"
)
# Reports also write lymphovascular space invasion, sometimes with an OCR period.
LVI_INVASION = rf"{LVI_NAME}(?:\.?\s+space)?\.?\s+invasion"
NEGATION_GUARD = r"(?<!no )(?<!no definite )(?<!no evidence of )(?<!negative for )(?<!without )"
LVI_POSITIVE = [
    re.compile(rf"{NEGATION_GUARD}{LVI_INVASION}\s*[:\-]?\s*(?:is|are)?\s*(?!not\b)(present|identified|positive)\b", re.I),
    re.compile(rf"{NEGATION_GUARD}{LVI_INVASION}\s+(?:is|are)\s+(?!not\b)(present|identified|positive)\b", re.I),
    re.compile(rf"positive for {LVI_INVASION}", re.I),
    re.compile(rf"{NEGATION_GUARD}{LVI_NAME}\s+and\s+perineural invasion\s+(?:is|are)?\s*(?!not\b)(present|identified)\b", re.I),
    re.compile(r"\bLVI\s*[:\-]?\s*(?!not\b)(present|identified|positive)\b", re.I),
    re.compile(r"venous\s*/\s*lymphatic invasion\s*[:\-]?\s*present\b", re.I),
    re.compile(r"lymphatic\s*\(\s*small vessel\s*\)\s*invasion(?:\s*\(\s*L\s*\))?\s*[:\-]?\s*(present|identified|positive)\b", re.I),
    re.compile(r"tumor emboli.{0,40}angiolymphatic", re.I),
    re.compile(r"(?<!no )(?<!no definite )angiolymphatic spaces", re.I),
    re.compile(r"(?<!no )(?<!no definite )angiolymphatic invasion\s+(?:is|are)\s+(?!not\b)(present|identified)\b", re.I),
    re.compile(r"angiolymphatic invasion\s*[:\-]\s*(?!not\b)(present|identified|positive)\b", re.I),
]
LVI_NEGATIVE = [
    re.compile(rf"{LVI_INVASION}\s*[:\-]?\s*(?:is|are)?\s*(not identified|absent|negative|none|not seen)\b", re.I),
    re.compile(rf"no(?:\s+evidence of)?(?:\s+definite)?\s+{LVI_INVASION}", re.I),
    re.compile(rf"negative for {LVI_INVASION}", re.I),
    re.compile(rf"without {LVI_INVASION}", re.I),
    re.compile(r"\bLVI\s*[:\-]?\s*(absent|negative|not identified)\b", re.I),
    re.compile(r"no(?:\s+definite)?\s+angiolymphatic invasion", re.I),
    re.compile(r"angiolymphatic invasion\s*[:\-]?\s*(not identified|absent|negative|none|not seen)\b", re.I),
    re.compile(r"lymphatic\s*\(\s*small vessel\s*\)\s*invasion(?:\s*\(\s*L\s*\))?\s*[:\-]?\s*(absent|negative|not identified)\b", re.I),
    re.compile(r"perineural and lymph[\s.\-]*vascular invasion\s+(?:is|are)\s+not identified", re.I),
]
LVI_POSITIVE.append(
    re.compile(rf"(?:there is|shows)\s+(?:[a-z]+\s+){{0,8}}{LVI_INVASION}\b", re.I)
)
LVI_INDETERMINATE = [
    re.compile(rf"{LVI_INVASION}\s*[:\-]?\s*(equivocal|indeterminate|suspicious|cannot be determined|cannot be assessed)\b", re.I),
    re.compile(rf"(?:few\s+foci\s+)?suspicious for {LVI_INVASION}", re.I),
    re.compile(rf"(?:possible|foci suspicious for)\s+{LVI_INVASION}", re.I),
    re.compile(rf"{LVI_INVASION}\s+(?:is|are)?\s*suggested\b", re.I),
    re.compile(r"\bLVI\s*[:\-]?\s*(equivocal|indeterminate|suspicious)\b", re.I),
]

PNI_POSITIVE = [
    re.compile(r"perineural invasion\s*[:\-]?\s*(?!not\b)(present|identified|positive)\b", re.I),
    re.compile(r"perineural invasion is (?!not\b)(present|identified)\b", re.I),
    re.compile(r"positive for perineural invasion", re.I),
    re.compile(r"\bPNI\s*[:\-]?\s*(?!not\b)(present|identified|positive)\b", re.I),
]
PNI_NEGATIVE = [
    re.compile(r"perineural invasion\s*[:\-]?\s*(not identified|absent|negative|none|not seen)\b", re.I),
    re.compile(r"no perineural invasion", re.I),
    re.compile(r"negative for perineural invasion", re.I),
    re.compile(r"without perineural invasion", re.I),
    re.compile(r"\bPNI\s*[:\-]?\s*(absent|negative|not identified)\b", re.I),
]
PNI_INDETERMINATE = [
    re.compile(r"perineural invasion\s*[:\-]?\s*(equivocal|indeterminate|suspicious|cannot be determined|cannot be assessed)\b", re.I),
    re.compile(r"suspicious for perineural invasion", re.I),
]

MARGIN_NEGATIVE = [
    re.compile(r"(?:surgical\s+)?margins?\s*(?:are\s+|:\s*)?(?:negative|uninvolved|free of tumor|clear)\b", re.I),
    re.compile(r"\bnegative margins?\b", re.I),
    re.compile(r"margins?\s+free of (?:tumor|carcinoma)", re.I),
]
MARGIN_POSITIVE = [
    re.compile(r"(?:surgical\s+)?margins?\s*(?:are\s+|:\s*)?(?:positive|involved)\b", re.I),
    re.compile(r"\bpositive margins?\b", re.I),
    re.compile(r"tumor\s+(?:is\s+)?present at (?:the\s+)?(?:surgical\s+)?margin", re.I),
]
MARGIN_INDETERMINATE = [
    re.compile(r"(?:surgical\s+)?margins?\s*(?:are\s+|:\s*)?(?:close|equivocal)\b", re.I),
]

COUNT_TOKEN = (
    r"(?:\d+|(?:twenty|thirty)-(?:one|two|three|four|five|six|seven|eight|nine)|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty)"
)
WORD_COUNTS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21,
    "twenty-two": 22,
    "twenty-three": 23,
    "twenty-four": 24,
    "twenty-five": 25,
    "twenty-six": 26,
    "twenty-seven": 27,
    "twenty-eight": 28,
    "twenty-nine": 29,
    "thirty": 30,
    "thirty-one": 31,
    "thirty-two": 32,
    "thirty-three": 33,
    "thirty-four": 34,
    "thirty-five": 35,
    "thirty-six": 36,
    "thirty-seven": 37,
    "thirty-eight": 38,
    "thirty-nine": 39,
}
NODE_OF = re.compile(
    rf"(?<![\w-])({COUNT_TOKEN})\s+of\s+({COUNT_TOKEN})\s+(?:examined\s+)?lymph\s+nodes?\b[^.\n]{{0,50}}",
    re.I,
)
NODE_SLASH = re.compile(
    r"lymph\s+nodes?\b[^.\n]{0,80}?\((\d+)\s*/\s*(\d+)\)",
    re.I,
)
NODE_SLASH_BEFORE = re.compile(
    r"\(?(\d+)\s*/\s*(\d+)\)?\s*(?:positive\s+)?(?:examined\s+)?lymph\s+nodes?",
    re.I,
)
NODE_SLASH_BARE = re.compile(
    r"lymph\s+nodes?\b[^.\n]{0,80}?(\d+)\s*/\s*(\d+)",
    re.I,
)
NODE_NEGATIVE_COUNT = re.compile(
    rf"(?<![\w-])({COUNT_TOKEN})\s*(?:\(\s*\d+\s*\))?\s+(?:negative\s+)?(?:[A-Za-z]+\s+){{0,5}}lymph\s+nodes?\s+(?:are\s+)?negative\b|"
    rf"(?<![\w-])({COUNT_TOKEN})\s+negative\s+lymph\s+nodes?\b|"
    rf"(?<![\w-])({COUNT_TOKEN})\s+(?:[A-Za-z]+\s+){{0,6}}lymph\s+nodes?,\s*negative\b",
    re.I,
)
NODE_EXAMINED = re.compile(
    r"(?:lymph\s+nodes?\s+examined|number(?:\s+of)?\s+(?:(?:lymph\s+)?nodes?\s+)?examined)\s*[:\-]?\s*(\d+)\b",
    re.I,
)
NODE_POSITIVE = re.compile(
    r"(?:positive\s+lymph\s+nodes?|lymph\s+nodes?\s+positive|number\s+(?:involved|positive))\s*[:\-]?\s*(\d+)\b",
    re.I,
)

STAGE_GROUP = re.compile(
    r"\b(?:pathologic(?:al)?\s+stage(?:\s+group)?|ajcc\s+stage|stage\s+group)\s*[:\-]?\s*"
    r"(?:stage\s+)?([1-4][abc]?|[ivx]{1,4}[abc]?)\b",
    re.I,
)
STAGE_BARE = re.compile(r"\bstage\s+([1-4][abc]?|[ivx]{1,3}[abc]?)\b", re.I)
STAGE_TNM = re.compile(r"\bp?(T[0-4][a-c]?)[\s,]*?(N[0-3][a-c]?)(?:[\s,]*?(M[0-1x]))?\b")

HEADER_RE = re.compile(
    r"(?im)^[ \t]*((?:clinical (?:diagnosis(?: &| and)? history|history)|"
    r"specimens? submitted|gross description|microscopic(?: description)?|"
    r"final diagnosis|diagnosis|comment|synoptic(?: summary)?|"
    r"pathologic staging|pathologic stage|addendum|frozen section(?: diagnosis)?))"
    r"\s*:?\s*$"
)
INLINE_HEADER_RE = re.compile(
    r"(?i)\b(final diagnosis|gross description|microscopic description|"
    r"clinical history|pathologic staging|pathologic stage|diagnosis)\s*:"
)


def normalize_report_text(text: str) -> str:
    """Normalize whitespace and compatibility characters without lowercasing.

    Example:
        python -c "from data.extract import normalize_report_text; print(repr(normalize_report_text('A  \\n\\n\\n B')))"
    """
    import unicodedata

    cleaned = unicodedata.normalize("NFKC", text or "")
    cleaned = cleaned.replace("\u00a0", " ").replace("\u200b", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def content_hash(text: str) -> str:
    """SHA-256 of normalized report text."""
    import hashlib

    return hashlib.sha256(normalize_report_text(text).encode("utf-8")).hexdigest()


def split_sections(text: str) -> dict[str, str]:
    """Split a report on common pathology headers. Unsectioned text stays in `body`.

    Example:
        python -c "from data.extract import split_sections; print(split_sections('FINAL DIAGNOSIS:\\nTumor.'))"
    """
    matches = list(HEADER_RE.finditer(text))
    if not matches:
        matches = list(INLINE_HEADER_RE.finditer(text))
        if not matches:
            return {"body": text}
    sections: dict[str, str] = {}
    if matches[0].start() > 0:
        sections["preamble"] = text[: matches[0].start()].strip()
    for index, match in enumerate(matches):
        name = re.sub(r"[^a-z0-9]+", "_", match.group(1).lower()).strip("_")
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunk = text[match.end() : end].strip()
        if name in sections:
            sections[name] = (sections[name] + "\n" + chunk).strip()
        else:
            sections[name] = chunk
    return {key: value for key, value in sections.items() if value}


def _negated_invasion_window(text: str, start: int) -> bool:
    """Return whether an invasion match sits inside a local negation."""
    window = text[max(0, start - 48) : start].lower()
    return bool(
        re.search(
            r"(?:\bno\b|\bnot\b|negative for|without|no evidence of|no definite)"
            r"(?:\s+[a-z]+){0,4}\s*$",
            window,
        )
    )


def _first_match(patterns: list[re.Pattern], text: str, skip_negated: bool = False):
    """Return the first pattern match, optionally skipping locally negated invasion hits."""
    for pattern in patterns:
        for match in pattern.finditer(text):
            if skip_negated and _negated_invasion_window(text, match.start()):
                continue
            return match
    return None


def _polarity(text: str, positive, negative, indeterminate) -> tuple[str, str | None, str]:
    """Return status, evidence quote, and a rule tag. Conflicts are indeterminate."""
    ind = _first_match(indeterminate, text)
    pos = _first_match(positive, text, skip_negated=True)
    neg = _first_match(negative, text)
    hits = [item for item in (ind, pos, neg) if item is not None]
    if ind is not None or (pos is not None and neg is not None):
        quote = hits[0].group(0)
        tag = "conflict" if pos is not None and neg is not None else "indeterminate"
        return "indeterminate", quote, tag
    if pos is not None:
        return "present", pos.group(0), "present"
    if neg is not None:
        return "absent", neg.group(0), "absent"
    return "unknown", None, "unknown"


def _normalize_grade(token: str) -> str | None:
    token = token.lower()
    if token in ROMAN:
        return ROMAN[token]
    if token in {"1", "2", "3", "4"}:
        return token
    return None


def _grades(text: str) -> list[tuple[str, str]]:
    found = []
    seen_spans = set()
    for pattern in GRADE_PATTERNS:
        for match in pattern.finditer(text):
            span = match.span()
            if span in seen_spans:
                continue
            # "nottingham score" is not a grade. The pattern requires the word grade.
            value = _normalize_grade(match.group(1))
            if value is None:
                continue
            seen_spans.add(span)
            found.append((value, match.group(0)))
    return found


def _to_cm(value: float, unit: str) -> float:
    if unit.lower() == "mm":
        return round(value / 10.0, 2)
    return round(value, 2)


def _sizes(text: str) -> list[tuple[float, str, str]]:
    """Collect tumor measurements. Specimen aggregates and margin distances are skipped."""
    found = []
    for pattern in SIZE_PATTERNS:
        for match in pattern.finditer(text):
            # A margin distance sits before the number. A later "margins negative"
            # sentence should not erase the tumor measurement.
            before = text[max(0, match.start() - 40) : match.start()]
            if re.search(r"margin", before, re.I):
                continue
            number = float(match.group(1))
            unit = match.group(2).lower()
            found.append((_to_cm(number, unit), unit, match.group(0)))
    for match in MASS_SIZE.finditer(text):
        window = text[match.start() : match.end() + 16]
        if re.search(r"in\s+aggregate|specimen\s+container", window, re.I):
            continue
        dims = [float(match.group(index)) for index in (1, 2, 3)]
        unit = match.group(4).lower()
        found.append((_to_cm(max(dims), unit), unit, match.group(0)))
    return found


def _parse_count(token: str) -> int | None:
    """Convert a digit or a small English count word into an integer."""
    raw = (token or "").strip().lower()
    if raw.isdigit():
        return int(raw)
    return WORD_COUNTS.get(raw)


def _node_pairs(text: str) -> list[tuple[int, int, str]]:
    """Collect documented positive/examined node counts without summing stations."""
    pairs = []
    for match in NODE_OF.finditer(text):
        window = match.group(0)
        positive = _parse_count(match.group(1))
        examined = _parse_count(match.group(2))
        if positive is None or examined is None:
            continue
        if re.search(r"positive|involved|metastatic|with metastatic", window, re.I) or re.search(
            r"negative", window, re.I
        ):
            pairs.append((positive, examined, match.group(0)))
        elif re.search(r"examined", window, re.I):
            pairs.append((positive, examined, match.group(0)))
    for match in (
        list(NODE_SLASH.finditer(text))
        + list(NODE_SLASH_BEFORE.finditer(text))
        + list(NODE_SLASH_BARE.finditer(text))
    ):
        pairs.append((int(match.group(1)), int(match.group(2)), match.group(0)))
    for match in NODE_NEGATIVE_COUNT.finditer(text):
        examined = _parse_count(match.group(1) or match.group(2) or match.group(3) or "")
        if examined is None:
            continue
        pairs.append((0, examined, match.group(0)))
    unique = []
    seen = set()
    for item in pairs:
        key = (item[0], item[1], item[2])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _stage_values(text: str) -> list[tuple[str, str]]:
    found = []
    for match in STAGE_TNM.finditer(text):
        # Require a nearby stage label or an explicit p prefix so "T2 weighted" is ignored.
        raw = match.group(0)
        prefix_ok = raw.lower().startswith("p") or bool(
            re.search(r"pathologic|staging|stage", text[max(0, match.start() - 30) : match.start()], re.I)
        )
        if not prefix_ok:
            continue
        stage = "p" + match.group(1).upper() + match.group(2).upper()
        if match.group(3):
            stage += match.group(3).upper()
        found.append((stage, raw))
    for pattern in (STAGE_GROUP, STAGE_BARE):
        for match in pattern.finditer(text):
            token = match.group(1).upper()
            if token in {"OF", "THE", "IS"}:
                continue
            found.append((token, match.group(0)))
    return found


def _set_coded(payload: dict, name: str, status: str, evidence: str | None, value: str | None, rules: list[str], rule: str) -> None:
    if status == "unknown":
        return
    field = {"status": status, "value": value if status == "present" else None, "evidence": evidence}
    payload[name] = field
    rules.append(f"{name}.{rule}")


def _histology(text: str) -> tuple[str | None, str | None, str | None, str | None]:
    """Return cancer_type, histology, subtype, and the evidence quote."""
    clear = re.search(r"clear cell|conventional\s*\(\s*clear cell\s*\)", text, re.I)
    rcc = re.search(r"renal cell carcinoma", text, re.I)
    if clear and rcc:
        quote = clear.group(0) if clear.start() < rcc.start() else rcc.group(0)
        # Prefer a single span that contains the diagnosis phrase when possible.
        combined = re.search(
            r"renal cell carcinoma\s*-?\s*conventional\s*\(\s*clear cell\s*\)\s*type|"
            r"clear cell renal cell carcinoma",
            text,
            re.I,
        )
        evidence = combined.group(0) if combined else rcc.group(0)
        return "renal cell carcinoma", "clear cell renal cell carcinoma", "clear cell", evidence
    for label, pattern in HISTOLOGY_PATTERNS:
        match = re.search(pattern, text, re.I)
        if not match:
            continue
        if label == "clear cell renal cell carcinoma":
            return "renal cell carcinoma", label, "clear cell", match.group(0)
        return label, label, None, match.group(0)
    return None, None, None, None


def _sites(text: str) -> list[tuple[str, str]]:
    found = []
    for canonical, pattern, _aliases in SITE_PATTERNS:
        match = re.search(pattern, text, re.I)
        if match:
            found.append((canonical, match.group(0)))
    # renal + kidney are one site.
    return found


def _site_aliases(site: str | None) -> list[str]:
    if site is None:
        return []
    for canonical, _pattern, aliases in SITE_PATTERNS:
        if canonical == site:
            return aliases
    return [site.split()[0]]


def _laterality(text: str, site: str | None) -> tuple[str, str | None, str | None]:
    if site is None:
        match = re.search(r"laterality\s*[:\-]\s*(left|right|bilateral)\b", text, re.I)
        if not match:
            return "unknown", None, None
        side = match.group(1).lower()
        return "present", side, match.group(0)
    sides = set()
    quotes = []
    for site_word in _site_aliases(site):
        for side in ("left", "right", "bilateral"):
            pattern = re.compile(
                rf"\b{side}\b.{{0,30}}\b{site_word}\b|\b{site_word}\b.{{0,30}}\b{side}\b",
                re.I,
            )
            match = pattern.search(text)
            if match:
                sides.add(side)
                quotes.append(match.group(0))
    labeled = re.search(r"laterality\s*[:\-]\s*(left|right|bilateral)\b", text, re.I)
    if labeled:
        sides.add(labeled.group(1).lower())
        quotes.append(labeled.group(0))
    if "bilateral" in sides:
        return "present", "bilateral", quotes[0]
    concrete = sides & {"left", "right"}
    if len(concrete) == 1:
        side = next(iter(concrete))
        return "present", side, quotes[0]
    if len(concrete) > 1:
        return "indeterminate", None, quotes[0]
    return "unknown", None, None


def extract_report(text: str) -> tuple[PathologyExtraction, list[str]]:
    """Extract documented findings. Returns the schema object and rule identifiers.

    Example:
        python -c "from data.extract import extract_report; print(extract_report('Tumor size: 2.4 cm.')[0].tumor_size)"
    """
    rules: list[str] = []
    payload = blank_extraction()
    normalized = normalize_report_text(text)

    cancer, histology, subtype, histology_quote = _histology(normalized)
    if cancer and histology_quote:
        _set_coded(payload, "cancer_type", "present", histology_quote, cancer, rules, "phrase")
        _set_coded(payload, "histology", "present", histology_quote, histology, rules, "phrase")
    if subtype and histology_quote:
        _set_coded(payload, "histologic_subtype", "present", histology_quote, subtype, rules, "phrase")

    sites = _sites(normalized)
    unique_sites = []
    seen_sites = set()
    for canonical, quote in sites:
        if canonical not in seen_sites:
            seen_sites.add(canonical)
            unique_sites.append((canonical, quote))
    if len(unique_sites) == 1:
        _set_coded(payload, "primary_site", "present", unique_sites[0][1], unique_sites[0][0], rules, "lexicon")
    elif len(unique_sites) > 1:
        _set_coded(payload, "primary_site", "indeterminate", unique_sites[0][1], None, rules, "multiple")

    site_for_side = unique_sites[0][0] if len(unique_sites) == 1 else None
    if site_for_side is None and unique_sites:
        found_sides = []
        for canonical, _quote in unique_sites:
            status, value, quote = _laterality(normalized, canonical)
            if status == "present" and value:
                found_sides.append((status, value, quote))
        unique_vals = {item[1] for item in found_sides}
        if len(unique_vals) == 1:
            side_status, side_value, side_quote = found_sides[0]
        elif len(unique_vals) > 1:
            side_status, side_value, side_quote = "indeterminate", None, found_sides[0][2]
        else:
            side_status, side_value, side_quote = _laterality(normalized, None)
    else:
        side_status, side_value, side_quote = _laterality(normalized, site_for_side)
    _set_coded(payload, "laterality", side_status, side_quote, side_value, rules, side_status)

    grades = _grades(normalized)
    unique_grades = []
    seen_grades = set()
    for value, quote in grades:
        if value not in seen_grades:
            seen_grades.add(value)
            unique_grades.append((value, quote))
    if len(unique_grades) == 1:
        _set_coded(payload, "histologic_grade", "present", unique_grades[0][1], unique_grades[0][0], rules, "explicit")
    elif len(unique_grades) > 1:
        _set_coded(payload, "histologic_grade", "indeterminate", unique_grades[0][1], None, rules, "conflict")

    sizes = _sizes(normalized)
    unique_sizes = {round(item[0], 2) for item in sizes}
    if len(unique_sizes) == 1:
        value, _unit, quote = sizes[0]
        payload["tumor_size"] = {
            "status": "present",
            "value": value,
            "unit": "cm",
            "raw": quote,
            "evidence": quote,
        }
        rules.append("tumor_size.explicit")
    elif len(unique_sizes) > 1 and max(unique_sizes) - min(unique_sizes) <= 0.2:
        value, _unit, quote = sizes[0]
        payload["tumor_size"] = {
            "status": "present",
            "value": value,
            "unit": "cm",
            "raw": quote,
            "evidence": quote,
        }
        rules.append("tumor_size.consistent")
    elif len(unique_sizes) > 1:
        payload["tumor_size"] = {
            "status": "indeterminate",
            "value": None,
            "unit": None,
            "raw": sizes[0][2],
            "evidence": sizes[0][2],
        }
        rules.append("tumor_size.conflict")

    for name, positive, negative, indeterminate in (
        ("lymphovascular_invasion", LVI_POSITIVE, LVI_NEGATIVE, LVI_INDETERMINATE),
        ("perineural_invasion", PNI_POSITIVE, PNI_NEGATIVE, PNI_INDETERMINATE),
    ):
        status, quote, tag = _polarity(normalized, positive, negative, indeterminate)
        value = "present" if status == "present" else None
        _set_coded(payload, name, status, quote, value, rules, tag)

    margin_status, margin_quote, margin_tag = _polarity(
        normalized, MARGIN_POSITIVE, MARGIN_NEGATIVE, MARGIN_INDETERMINATE
    )
    margin_value = "involved" if margin_status == "present" else None
    _set_coded(payload, "margins", margin_status, margin_quote, margin_value, rules, margin_tag)

    pairs = _node_pairs(normalized)
    distinct = {(pos, exam) for pos, exam, _quote in pairs}
    if len(distinct) == 1:
        positive, examined, quote = pairs[0]
        if positive == 0:
            payload["lymph_nodes_positive"] = {"status": "absent", "value": 0, "evidence": quote}
        else:
            payload["lymph_nodes_positive"] = {"status": "present", "value": positive, "evidence": quote}
        payload["lymph_nodes_examined"] = {"status": "present", "value": examined, "evidence": quote}
        rules.append("lymph_nodes.pair")
    elif len(distinct) > 1:
        quote = pairs[0][2]
        payload["lymph_nodes_positive"] = {"status": "indeterminate", "value": None, "evidence": quote}
        payload["lymph_nodes_examined"] = {"status": "indeterminate", "value": None, "evidence": quote}
        rules.append("lymph_nodes.conflict")
    else:
        examined_match = NODE_EXAMINED.search(normalized)
        positive_match = NODE_POSITIVE.search(normalized)
        if examined_match:
            payload["lymph_nodes_examined"] = {
                "status": "present",
                "value": int(examined_match.group(1)),
                "evidence": examined_match.group(0),
            }
            rules.append("lymph_nodes.examined")
        if positive_match:
            value = int(positive_match.group(1))
            if value == 0:
                payload["lymph_nodes_positive"] = {
                    "status": "absent",
                    "value": 0,
                    "evidence": positive_match.group(0),
                }
            else:
                payload["lymph_nodes_positive"] = {
                    "status": "present",
                    "value": value,
                    "evidence": positive_match.group(0),
                }
            rules.append("lymph_nodes.positive")
        elif (
            examined_match
            and re.search(r"lymph\s+nodes?\s*[:\-]?\s*(?:free of tumor|not involved|negative)", normalized, re.I)
        ):
            payload["lymph_nodes_positive"] = {
                "status": "absent",
                "value": 0,
                "evidence": examined_match.group(0),
            }
            rules.append("lymph_nodes.free")

    stages = _stage_values(normalized)
    unique_stage = []
    seen_stage = set()
    for value, quote in stages:
        if value not in seen_stage:
            seen_stage.add(value)
            unique_stage.append((value, quote))
    if len(unique_stage) == 1:
        _set_coded(payload, "pathologic_stage", "present", unique_stage[0][1], unique_stage[0][0], rules, "explicit")
    elif len(unique_stage) > 1:
        _set_coded(payload, "pathologic_stage", "indeterminate", unique_stage[0][1], None, rules, "conflict")

    extraction = finalize_extraction(payload)
    return extraction, rules
