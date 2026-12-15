"""Transparent oncology finding category and polarity tagger plus Phase 1 builder.

IMPORTANT SCIENTIFIC NOTE:
This module assigns *lexical/structural weak tags* (`finding_type`, `polarity`)
based strictly on explicit oncology terminology present in the sentence text.
It NEVER fabricates clinical assertions absent from the report, and weak tags
are explicitly distinguished from clinician-adjudicated ground truth.

Example usage:
    python -m src.annotation.finding_tagger --config configs/default_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

from src.config import load_config, resolve_path, save_config_snapshot
from src.ingestion.tcga_loader import load_raw_tcga_reports
from src.preprocessing.cleaner import clean_pathology_text
from src.preprocessing.sectionizer import split_into_sections
from src.preprocessing.sentence_splitter import split_clinical_sentences
from src.utils import save_json, set_seed, setup_logging

logger = logging.getLogger("ceoa.annotation")

# Exact 14 finding categories specified by CEOA requirements
FINDING_TYPES: List[str] = [
    "Diagnosis",
    "Tumor differentiation",
    "Tumor grade",
    "Tumor size",
    "Tumor invasion",
    "Lymphovascular invasion",
    "Perineural invasion",
    "Lymph node involvement",
    "Margin status",
    "Necrosis",
    "Mitotic activity",
    "Tumor-infiltrating lymphocytes",
    "Biomarker status",
    "Other",
]

# Exact 4 polarity labels specified by CEOA requirements
POLARITY_LABELS: List[str] = [
    "Positive",
    "Negative",
    "Uncertain",
    "Not applicable",
]

# Ordered specific-to-general patterns so specific invasion/biomarker/margin concepts
# match before broader Diagnosis or Tumor invasion terms.
_FINDING_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "Lymphovascular invasion",
        re.compile(
            r"\b(?:lymphovascular|lympho-vascular|angio-?lymphatic|vascular(?:/lymphatic)?|"
            r"lymphatic(?:\s+and\s+vascular|\s+or\s+vascular|\s+space|\s+vessel)?|venous|renal\s+vein)\s+"
            r"(?:invasion|involvement|emboli|permeation|space\s+invasion)|\bLVI\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Perineural invasion",
        re.compile(
            r"\b(?:perineural|peri-neural|neural)\s+(?:invasion|involvement|infiltration|spread)|\bPNI\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Margin status",
        re.compile(
            r"\b(?:surgical\s+margins?|resection\s+margins?|incision\s+lines?|margins?\s+of\s+resection|"
            r"inked\s+(?:margin|surface)|proximal\s+(?:and\s+distal\s+)?margins?|distal\s+margin|"
            r"deep\s+margin|radial\s+margin|circumferential\s+margin|closest\s+margin|"
            r"margins?\s*[:\-]|margins?\s+(?:are|is|free|clear|negative|positive|involved|uninvolved))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Lymph node involvement",
        re.compile(
            r"\b(?:lymph\s+nodes?|sentinel\s+node|nodal\s+(?:metastas|involve|status)|"
            r"lymphonod(?:is|ulitis)|pN[0-3x]\b|N[0-3]\b.*node|nodes?\s+(?:positive|negative|examined|identified|involved|free))",
            re.IGNORECASE,
        ),
    ),
    (
        "Biomarker status",
        re.compile(
            r"\b(?:estrogen\s+receptor|progesterone\s+receptor|\bER\b|\bPR\b|\bHER-?2(?:/neu)?\b|"
            r"\bKi-?67\b|\bPD-?L1\b|\bEGFR\b|\bKRAS\b|\bBRAF\b|\bALK\b|\bMSI\b|\bMMR\b|\bIDH1\b|"
            r"\bMGMT\b|\bBRCA[12]?\b|\bP53\b|\bTP53\b|\bP16\b|\bTTF-?1\b|\bCK7\b|\bCK20\b|"
            r"\bS-?100\b|\bCD\d{1,3}\b|immunohistochem|immunostain|hormone\s+receptor|"
            r"microsatellite\s+instability|FISH\s+(?:amplified|negative|positive))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Tumor-infiltrating lymphocytes",
        re.compile(
            r"\b(?:tumor[- ]infiltrating\s+lymphocytes?|\bTILs?\b|lymphocytic\s+infiltrat(?:e|ion)|"
            r"brisk\s+lymphocytic|non-?brisk\s+lymphocytic|intratumoral\s+lymphocytes?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Mitotic activity",
        re.compile(
            r"\b(?:mitotic\s+(?:rate|index|count|activity|figures?)|mitoses\s+per|"
            r"\d+\s*(?:mitoses|mitotic\s+figures?)\s*/\s*(?:\d+\s*)?(?:HPF|mm2|high[- ]power))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Necrosis",
        re.compile(
            r"\b(?:tumor\s+necrosis|coagulative\s+necrosis|comedo\s*necrosis|necrosis\s*(?::|is|present|absent|identified|not\s+identified)|"
            r"necrotic\s+(?:tumor|areas?|foci|debris|features?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Tumor grade",
        re.compile(
            r"\b(?:histologic(?:al)?\s+grade|nuclear\s+grade|Fuhrman\s+(?:nuclear\s+)?grade|"
            r"Nottingham\s+(?:grade|score)|Gleason\s+(?:score|grade|pattern)|WHO\s+grade|"
            r"FIGO\s+grade|grade\s*(?:I{1,3}V?|[1-4])\b|high[- ]grade|low[- ]grade|intermediate[- ]grade|"
            r"\bG[1-4]\b(?:\s|,|\.))",
            re.IGNORECASE,
        ),
    ),
    (
        "Tumor differentiation",
        re.compile(
            r"\b(?:well[- ]differentiated|moderately[- ](?:to[- ](?:poorly|well)[- ])?differentiated|"
            r"poorly[- ]differentiated|undifferentiated|anaplastic\s+differentiation|"
            r"differentiation\s*[:\-])\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Tumor size",
        re.compile(
            r"\b(?:tumor\s+size|greatest\s+(?:dimension|diameter)|maximum\s+(?:dimension|diameter|thickness)|"
            r"Breslow\s+(?:tumor\s+)?thickness|mass\s+measur(?:es|ing)|tumor\s+measur(?:es|ing)|"
            r"sized\s+\d+(?:\.\d+)?\s*(?:x\s*\d+(?:\.\d+)?\s*){0,2}(?:cm|mm)|"
            r"(?:tumor|lesion|nodule|carcinoma|mass)\b[^\.]{0,45}\b\d+(?:\.\d+)?\s*(?:cm|mm)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "Tumor invasion",
        re.compile(
            r"\b(?:local\s+invasion|capsular\s+invasion|extraprostatic\s+extension|"
            r"extranodal\s+extension|myometrial\s+invasion|serosal\s+(?:invasion|involvement)|"
            r"muscularis\s+(?:propria|invasion)|invad(?:es|ing)\s+(?:into|through)|"
            r"infiltrat(?:es|ing)\s+(?:the\s+)?(?:wall|muscularis|serosa|fat|adipose|parenchyma|capsule|stroma)|"
            r"depth\s+of\s+invasion|Clark\s+level|pathologic\s+stage|\bpT[0-4][a-c]?\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "Diagnosis",
        re.compile(
            r"\b(?:adenocarcinoma|carcinoma|melanoma|sarcoma|glioblastoma|astrocytoma|"
            r"oligodendroglioma|lymphoma|mesothelioma|seminoma|thymoma|pheochromocytoma|"
            r"paraganglioma|cholangiocarcinoma|hepatocellular|renal\s+cell|squamous\s+cell|"
            r"urothelial|invasive\s+ductal|invasive\s+lobular|papillary\s+thyroid|"
            r"malignant\s+neoplasm|histologic\s+type|tumor\s+type)\b",
            re.IGNORECASE,
        ),
    ),
]

# Polarity detection patterns (carefully distinguishing clinical negation vs uncertainty vs assertion)
_UNCERTAIN_RE = re.compile(
    r"\b(?:cannot\s+be\s+(?:excluded|ruled\s+out|determined|assessed|evaluated)|"
    r"indeterminate|equivocal|suspicious\s+for|suggestive\s+of|possible|possibly|"
    r"probable|probably|borderline|uncertain|questionable|favors?|consistent\s+with\s+possible|"
    r"not\s+specified|not\s+applicable|cannot\s+be\s+assessed|pNX|pTX)\b",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(
    r"\b(?:no\s+(?:definite\s+|evidence\s+of\s+|residual\s+|invasive\s+|metastatic\s+|significant\s+)?|"
    r"not\s+(?:identified|seen|present|detected|observed|involved|demonstrated|found)|"
    r"absent|absence\s+of|negative(?:\s+for)?|free\s+of(?:\s+tumor|\s+carcinoma|\s+malignancy|\s+neoplas|\s+cancer)?|"
    r"clear\s+of(?:\s+tumor|\s+neoplas|\s+carcinoma)?|uninvolved(?:\s+by)?|"
    r"without\s+(?:evidence\s+of\s+)?(?:invasion|metastas|tumor|necrosis|involvement)|"
    r"0\s*(?:/|of)\s*\d+\s*(?:lymph\s+)?nodes?|\bpN0\b|\(0/\d+\))",
    re.IGNORECASE,
)
_POSITIVE_RE = re.compile(
    r"\b(?:present|identified|positive(?:\s+for)?|detected|observed|demonstrated|"
    r"involved(?:\s+by)?|infiltrat(?:es|ing|ion)|invad(?:es|ing|ed)|metastat(?:ic|es|is)|"
    r"extensive|focal(?:ly)?\s+present|frequent|brisk|amplified|overexpressed|"
    r"carcinoma|adenocarcinoma|melanoma|sarcoma|glioblastoma|malignant|grade\s*(?:I{1,3}V?|[1-4])|"
    r"[1-9]\d*\s*(?:/|of)\s*\d+\s*(?:lymph\s+)?nodes?\s*(?:positive|involved|with\s+metastas)?|"
    r"\bpN[1-3]\b|\bpT[1-4][a-c]?\b)",
    re.IGNORECASE,
)

# Administrative / non-clinical noise patterns for transparent proxy salience filtering
_NON_SALIENT_LOGISTICS_RE = re.compile(
    r"\b(?:received\s+(?:fresh|in\s+formalin|labeled)|cassette(?:s)?\s+(?:key|summary)|"
    r"submitted\s+(?:in\s+formalin|for\s+tissue\s+procurement|in\s+block|entirely\s+in)|"
    r"block\s+[A-Z0-9]+:|container\s+(?:labeled|#)|frozen\s+section\s+consultation|"
    r"tissue\s+procurement|dictated\s+by|transcribed\s+by|accession\s+number|"
    r"not\s+specified\.?$|none\.?$)",
    re.IGNORECASE,
)

# High-value oncology synoptic sections
_HIGH_PRIORITY_SECTIONS = {
    "FINAL_DIAGNOSIS",
    "SYNOPTIC_SUMMARY",
    "IMMUNOHISTOCHEMISTRY",
    "ADDENDUM",
    "MICROSCOPIC_DESCRIPTION",
}


def classify_finding_type(sentence: str) -> str:
    """Assign one of the 14 canonical oncology finding categories using explicit lexical cues.

    Args:
        sentence: Cleaned clinical sentence.

    Returns:
        Canonical finding type string from `FINDING_TYPES`.
    """
    for finding_type, pattern in _FINDING_PATTERNS:
        if pattern.search(sentence):
            return finding_type
    return "Other"


def classify_polarity(sentence: str, finding_type: str) -> str:
    """Assign polarity (`Positive`, `Negative`, `Uncertain`, or `Not applicable`) from text cues.

    Args:
        sentence: Cleaned clinical sentence.
        finding_type: Assigned finding category.

    Returns:
        Canonical polarity string from `POLARITY_LABELS`.
    """
    if finding_type == "Other" and not (_NEGATIVE_RE.search(sentence) or _UNCERTAIN_RE.search(sentence)):
        return "Not applicable"

    # Quantitative-only descriptors like tumor dimensions or grades without negation
    if finding_type == "Tumor size":
        if _UNCERTAIN_RE.search(sentence):
            return "Uncertain"
        return "Not applicable" if not re.search(r"\d+(?:\.\d+)?\s*(?:cm|mm)", sentence, re.I) else "Positive"

    # Check explicit uncertainty first for "not specified" / "cannot be assessed"
    if re.search(r"\b(?:not\s+specified|not\s+applicable|cannot\s+be\s+(?:assessed|determined|evaluated)|pNX|pTX)\b", sentence, re.I):
        return "Uncertain"

    if _NEGATIVE_RE.search(sentence):
        # Guard against mixed positive/negative sentences (e.g., "ER positive, PR positive, HER2 negative")
        if finding_type == "Lymph node involvement" and re.search(r"\b[1-9]\d*\s*(?:/|of)\s*\d+\b", sentence):
            return "Positive"
        if finding_type == "Biomarker status":
            pos_hits = len(re.findall(r"\b(?:positive|amplified|overexpressed|present|mutated|detected)\b", sentence, re.I))
            neg_hits = len(re.findall(r"\b(?:negative|absent|wild[- ]?type|not\s+amplified|unmutated|no\s+mutation)\b", sentence, re.I))
            if pos_hits > 0 and pos_hits >= neg_hits:
                return "Positive"
        return "Negative"

    if _UNCERTAIN_RE.search(sentence):
        return "Uncertain"

    if _POSITIVE_RE.search(sentence):
        return "Positive"

    return "Not applicable"


def compute_cap_proxy_salience(
    sentence: str,
    section: str,
    finding_type: str,
    polarity: str,
) -> int:
    """Compute a transparent CAP-protocol-informed binary proxy salience label.

    This proxy label identifies clinically actionable pathology findings (diagnosis,
    staging/invasion, grade/differentiation, margins, lymph nodes, LVI/PNI, size,
    biomarkers, necrosis, mitoses, TILs) while excluding specimen-handling logistics,
    cassette keys, and pure administrative text. It is explicitly documented as a
    proxy training signal rather than clinician-adjudicated ground truth.

    Args:
        sentence: Cleaned clinical sentence.
        section: Canonical section name.
        finding_type: Lexical finding category.
        polarity: Lexical polarity label.

    Returns:
        1 if clinically salient under the CAP oncology rubric, else 0.
    """
    if _NON_SALIENT_LOGISTICS_RE.search(sentence):
        # Exception: synoptic/diagnosis lines that explicitly carry margins/nodes/diagnosis
        if section not in {"FINAL_DIAGNOSIS", "SYNOPTIC_SUMMARY"} or finding_type == "Other":
            return 0

    if finding_type == "Other":
        return 0

    # "Not specified" placeholders carry low clinical information value
    if re.search(r":\s*(?:not\s+specified|not\s+applicable|none)\s*\.?$", sentence, re.I):
        return 0

    # Core oncologic prognostic/staging elements are salient across clinical sections
    core_prognostic = {
        "Diagnosis",
        "Tumor grade",
        "Tumor differentiation",
        "Tumor size",
        "Tumor invasion",
        "Lymphovascular invasion",
        "Perineural invasion",
        "Lymph node involvement",
        "Margin status",
        "Biomarker status",
    }
    secondary_microscopic = {
        "Necrosis",
        "Mitotic activity",
        "Tumor-infiltrating lymphocytes",
    }

    if finding_type in core_prognostic:
        if section in {"SPECIMEN", "HEADER_PREAMBLE"} and finding_type == "Tumor size":
            # Specimen container / organ gross dimensions in SPECIMEN header are not tumor size
            if not re.search(r"\b(?:tumor|mass|lesion|nodule|carcinoma|breslow)\b", sentence, re.I):
                return 0
        return 1

    if finding_type in secondary_microscopic:
        if section in _HIGH_PRIORITY_SECTIONS or polarity in {"Positive", "Negative"}:
            return 1

    return 0


def assign_patient_splits(
    reports_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    heldout_cancer_types: List[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign strictly patient-level stratified splits and cross-cancer generalization splits.

    Splitting strictly by `patient_id` guarantees zero patient or report leakage
    across train, validation, and untouched test sets.

    Args:
        reports_df: DataFrame with `patient_id` and `cancer_type`.
        train_ratio: Fraction of in-domain patients assigned to train.
        val_ratio: Fraction assigned to validation.
        test_ratio: Fraction assigned to untouched test.
        heldout_cancer_types: Cancer types reserved for Experiment F cross-cancer generalization.
        seed: Random seed for deterministic assignment.

    Returns:
        DataFrame indexed by `patient_id` with `split` and `generalization_split` columns.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Split ratios must sum to 1.0"
    rng = np.random.default_rng(seed)
    heldout_set = set(heldout_cancer_types or [])

    patient_meta = reports_df[["patient_id", "cancer_type"]].drop_duplicates(subset=["patient_id"]).copy()
    patient_meta = patient_meta.sort_values("patient_id").reset_index(drop=True)

    split_map: Dict[str, str] = {}
    for cancer_type, group in patient_meta.groupby("cancer_type", sort=True):
        pids = group["patient_id"].to_numpy().copy()
        rng.shuffle(pids)
        n = len(pids)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1
        for i, pid in enumerate(pids):
            if i < n_train:
                split_map[pid] = "train"
            elif i < n_train + n_val:
                split_map[pid] = "val"
            else:
                split_map[pid] = "test"

    patient_meta["split"] = patient_meta["patient_id"].map(split_map)
    patient_meta["generalization_split"] = np.where(
        patient_meta["cancer_type"].isin(heldout_set),
        "heldout_cancer_test",
        patient_meta["split"],
    )
    return patient_meta[["patient_id", "split", "generalization_split"]]


def run_phase1_ingestion_and_preprocessing(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Phase 1 end-to-end: ingest TCGA-Reports, clean, sectionize, tag, split, and save Parquet.

    Args:
        cfg: Loaded configuration dictionary.

    Returns:
        Summary statistics dictionary for Phase 1 verification and reporting.
    """
    set_seed(cfg["project"]["seed"], cfg["project"]["num_threads"])
    processed_dir = resolve_path(cfg, "processed_dir")
    results_dir = resolve_path(cfg, "results_dir")
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    save_config_snapshot(cfg, results_dir / "resolved_config.yaml")

    raw_df = load_raw_tcga_reports(cfg)
    splits_df = assign_patient_splits(
        raw_df,
        train_ratio=cfg["ingestion"]["train_ratio"],
        val_ratio=cfg["ingestion"]["val_ratio"],
        test_ratio=cfg["ingestion"]["test_ratio"],
        heldout_cancer_types=cfg["ingestion"]["heldout_cancer_types"],
        seed=cfg["project"]["seed"],
    )
    raw_df = raw_df.merge(splits_df, on="patient_id", how="left")

    min_chars = int(cfg["ingestion"]["min_sentence_chars"])
    max_chars = int(cfg["ingestion"]["max_sentence_chars"])

    report_records: List[Dict[str, Any]] = []
    sentence_records: List[Dict[str, Any]] = []

    for row in tqdm(raw_df.itertuples(index=False), total=len(raw_df), desc="Phase 1: Preprocessing TCGA reports"):
        cleaned = clean_pathology_text(row.raw_text)
        if not cleaned:
            continue
        sections = split_into_sections(cleaned)
        report_sentences: List[Tuple[str, str]] = []
        for sec in sections:
            sents = split_clinical_sentences(sec.text, min_chars=min_chars, max_chars=max_chars)
            for s in sents:
                report_sentences.append((sec.section, s))

        if not report_sentences:
            continue

        total_sents = len(report_sentences)
        salient_count = 0
        for sid, (sec_name, sent_text) in enumerate(report_sentences):
            finding_type = classify_finding_type(sent_text)
            polarity = classify_polarity(sent_text, finding_type)
            proxy_salient = compute_cap_proxy_salience(sent_text, sec_name, finding_type, polarity)
            salient_count += proxy_salient

            sentence_records.append(
                {
                    "patient_id": row.patient_id,
                    "report_id": row.report_id,
                    "cancer_type": row.cancer_type,
                    "section": sec_name,
                    "sentence_id": sid,
                    "sentence": sent_text,
                    "finding_type": finding_type,
                    "polarity": polarity,
                    "source": row.source,
                    "relative_position": round(sid / max(1, total_sents - 1), 4) if total_sents > 1 else 0.0,
                    "num_report_sentences": total_sents,
                    "proxy_salient": proxy_salient,
                    "split": row.split,
                    "generalization_split": row.generalization_split,
                }
            )

        report_records.append(
            {
                "patient_id": row.patient_id,
                "report_id": row.report_id,
                "cancer_type": row.cancer_type,
                "cleaned_text": cleaned,
                "num_sections": len(sections),
                "num_sentences": total_sents,
                "num_proxy_salient": salient_count,
                "source": row.source,
                "split": row.split,
                "generalization_split": row.generalization_split,
            }
        )

    reports_pl = pl.DataFrame(report_records)
    sentences_pl = pl.DataFrame(sentence_records)

    reports_out = processed_dir / "tcga_reports.parquet"
    sentences_out = processed_dir / "tcga_sentences.parquet"
    reports_pl.write_parquet(reports_out)
    sentences_pl.write_parquet(sentences_out)

    # Verify strict patient-level disjointness across train/val/test
    split_sets = {
        sp: set(reports_pl.filter(pl.col("split") == sp)["patient_id"].to_list())
        for sp in ["train", "val", "test"]
    }
    leakage_pairs = {
        "train_val_overlap": len(split_sets["train"] & split_sets["val"]),
        "train_test_overlap": len(split_sets["train"] & split_sets["test"]),
        "val_test_overlap": len(split_sets["val"] & split_sets["test"]),
    }
    assert all(v == 0 for v in leakage_pairs.values()), f"Patient leakage detected: {leakage_pairs}"

    finding_dist = (
        sentences_pl.group_by("finding_type").len().sort("len", descending=True).to_dicts()
    )
    polarity_dist = (
        sentences_pl.group_by("polarity").len().sort("len", descending=True).to_dicts()
    )
    split_dist = (
        reports_pl.group_by("split").len().sort("split").to_dicts()
    )
    section_dist = (
        sentences_pl.group_by("section").len().sort("len", descending=True).to_dicts()
    )

    summary = {
        "phase": "phase1_ingestion_preprocessing",
        "num_reports": reports_pl.height,
        "num_unique_patients": reports_pl["patient_id"].n_unique(),
        "num_cancer_types": reports_pl["cancer_type"].n_unique(),
        "num_sentences": sentences_pl.height,
        "mean_sentences_per_report": round(sentences_pl.height / max(1, reports_pl.height), 2),
        "proxy_salient_rate": round(float(sentences_pl["proxy_salient"].mean()), 4),
        "patient_leakage_check": leakage_pairs,
        "split_report_counts": split_dist,
        "finding_type_distribution": finding_dist,
        "polarity_distribution": polarity_dist,
        "section_distribution": section_dist,
        "artifacts": {
            "reports_parquet": str(reports_out),
            "sentences_parquet": str(sentences_out),
        },
    }
    save_json(summary, results_dir / "phase1_summary.json")
    logger.info(
        "Phase 1 complete: %d reports, %d sentences saved to %s",
        summary["num_reports"],
        summary["num_sentences"],
        sentences_out,
    )
    return summary


def main() -> None:
    """CLI entry point for Phase 1 ingestion and preprocessing."""
    parser = argparse.ArgumentParser(description="Run Phase 1 TCGA-Reports ingestion & preprocessing.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg["project"]["log_level"])
    summary = run_phase1_ingestion_and_preprocessing(cfg)
    print(f"Phase 1 complete: {summary['num_reports']} reports, {summary['num_sentences']} sentences.")


if __name__ == "__main__":
    main()
