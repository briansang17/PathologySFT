"""Model C: LightGBM Omission Prioritization and Proxy Severity Ranking Model.

Combines Model A salience probability, Model B 4-class coverage probabilities,
model uncertainty/confidence features, finding category, polarity, source section,
and transparent clinical significance features to output:
    - Omission/issue probability
    - Proxy severity category (`None`, `Low`, `Moderate`, `High`, `Critical`)
    - Ranked priority score for ordering findings per report

DISCLAIMER: Severity is a proxy based on clinically informed oncology annotation
rules and does NOT claim to predict actual patient harm pending clinician validation.

Example usage:
    python -m src.training.train_prioritization --config configs/default_config.yaml
"""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.annotation.finding_tagger import FINDING_TYPES, POLARITY_LABELS
from src.models.salience_model import KNOWN_SECTIONS
from src.synthetic_data.dataset_builder import SEVERITY_LABELS
from src.synthetic_data.transformations import CLINICAL_IMPORTANCE_WEIGHTS

logger = logging.getLogger("ceoa.prioritization_model")

_NUMERIC_MEASURE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:cm|mm|%|/\s*\d+|of\s+\d+|HPF)\b", re.I)
_CORE_STAGING_TYPES = {
    "Diagnosis",
    "Margin status",
    "Lymph node involvement",
    "Tumor invasion",
    "Lymphovascular invasion",
    "Perineural invasion",
}


class PrioritizationFeatureBuilder:
    """Builds tabular features for Model C with native support for Experiment G ablations."""

    def __init__(
        self,
        use_salience: bool = True,
        use_coverage: bool = True,
        use_polarity: bool = True,
        use_section: bool = True,
        use_clinical_features: bool = True,
    ) -> None:
        self.use_salience = use_salience
        self.use_coverage = use_coverage
        self.use_polarity = use_polarity
        self.use_section = use_section
        self.use_clinical_features = use_clinical_features

        self.finding_to_idx = {f: i for i, f in enumerate(FINDING_TYPES)}
        self.polarity_to_idx = {p: i for i, p in enumerate(POLARITY_LABELS)}
        self.section_to_idx = {s: i for i, s in enumerate(KNOWN_SECTIONS)}

    def transform(
        self,
        df: pd.DataFrame,
        salience_probs: np.ndarray,
        coverage_probs: np.ndarray,
    ) -> pd.DataFrame:
        """Construct feature DataFrame aligned with `df` rows."""
        n = len(df)
        feats: Dict[str, Any] = {}

        sal = np.asarray(salience_probs, dtype=np.float64).reshape(-1)
        cov = np.asarray(coverage_probs, dtype=np.float64)
        p_full = cov[:, 0]
        p_part = cov[:, 1]
        p_not = cov[:, 2]
        p_contra = cov[:, 3]
        p_issue = np.clip(1.0 - p_full, 0.0, 1.0)
        cov_conf = np.max(cov, axis=1)
        cov_entropy = -np.sum(np.clip(cov, 1e-7, 1.0) * np.log(np.clip(cov, 1e-7, 1.0)), axis=1)

        if self.use_salience:
            feats["salience_prob"] = sal
            feats["salience_conf"] = np.maximum(sal, 1.0 - sal)

        if self.use_coverage:
            feats["cov_p_full"] = p_full
            feats["cov_p_partial"] = p_part
            feats["cov_p_not_covered"] = p_not
            feats["cov_p_contradicted"] = p_contra
            feats["cov_p_issue"] = p_issue
            feats["cov_confidence"] = cov_conf
            feats["cov_entropy"] = cov_entropy

        if self.use_salience and self.use_coverage:
            feats["salience_x_issue"] = sal * p_issue
            feats["salience_x_not_covered"] = sal * p_not
            feats["salience_x_contradicted"] = sal * p_contra

        # Finding type encoding
        ft_series = df["finding_type"].astype(str).tolist()
        feats["finding_type_id"] = [self.finding_to_idx.get(x, self.finding_to_idx["Other"]) for x in ft_series]

        if self.use_polarity:
            pol_series = df["polarity"].astype(str).tolist()
            feats["polarity_id"] = [self.polarity_to_idx.get(x, self.polarity_to_idx["Not applicable"]) for x in pol_series]
            feats["is_negative_finding"] = [1.0 if x == "Negative" else 0.0 for x in pol_series]
            feats["is_uncertain_finding"] = [1.0 if x == "Uncertain" else 0.0 for x in pol_series]

        if self.use_section:
            sec_series = df["section"].astype(str).tolist()
            feats["section_id"] = [self.section_to_idx.get(x, self.section_to_idx["OTHER"]) for x in sec_series]
            feats["relative_position"] = df["relative_position"].to_numpy(dtype=np.float64)

        if self.use_clinical_features:
            feats["clinical_weight"] = [CLINICAL_IMPORTANCE_WEIGHTS.get(x, 0.5) for x in ft_series]
            feats["is_core_staging_or_margin"] = [1.0 if x in _CORE_STAGING_TYPES else 0.0 for x in ft_series]
            feats["is_biomarker"] = [1.0 if x == "Biomarker status" else 0.0 for x in ft_series]
            src_col = "source_sentence" if "source_sentence" in df.columns else "sentence"
            feats["has_numeric_measurement"] = [
                1.0 if _NUMERIC_MEASURE_RE.search(str(s)) else 0.0 for s in df[src_col].tolist()
            ]
            feats["sentence_word_len"] = [float(len(str(s).split())) for s in df[src_col].tolist()]

        return pd.DataFrame(feats)


class OmissionPrioritizationModel:
    """LightGBM dual-head model predicting omission probability, proxy severity, and ranking score."""

    def __init__(
        self,
        feature_builder: Optional[PrioritizationFeatureBuilder] = None,
        lgb_params: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        self.feature_builder = feature_builder or PrioritizationFeatureBuilder()
        self.seed = seed
        params = lgb_params or {}
        common = {
            "n_estimators": int(params.get("n_estimators", 250)),
            "learning_rate": float(params.get("learning_rate", 0.05)),
            "num_leaves": int(params.get("num_leaves", 31)),
            "max_depth": int(params.get("max_depth", 6)),
            "subsample": float(params.get("subsample", 0.85)),
            "colsample_bytree": float(params.get("colsample_bytree", 0.85)),
            "min_child_samples": int(params.get("min_child_samples", 20)),
            "random_state": seed,
            "n_jobs": 1,
            "verbose": -1,
        }
        self.omission_clf = lgb.LGBMClassifier(objective="binary", **common)
        self.severity_clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(SEVERITY_LABELS),
            **common,
        )
        self.feature_names_: List[str] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        train_sal: np.ndarray,
        train_cov: np.ndarray,
        val_df: Optional[pd.DataFrame] = None,
        val_sal: Optional[np.ndarray] = None,
        val_cov: Optional[np.ndarray] = None,
    ) -> "OmissionPrioritizationModel":
        """Fit binary omission and 5-class proxy severity LightGBM models."""
        X_tr = self.feature_builder.transform(train_df, train_sal, train_cov)
        self.feature_names_ = list(X_tr.columns)
        y_omit_tr = train_df["is_omission_or_issue"].to_numpy(dtype=int)
        y_sev_tr = train_df["severity_id"].to_numpy(dtype=int)

        if val_df is not None and val_sal is not None and val_cov is not None:
            X_va = self.feature_builder.transform(val_df, val_sal, val_cov)
            y_omit_va = val_df["is_omission_or_issue"].to_numpy(dtype=int)
            y_sev_va = val_df["severity_id"].to_numpy(dtype=int)
            self.omission_clf.fit(
                X_tr, y_omit_tr,
                eval_set=[(X_va, y_omit_va)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            self.severity_clf.fit(
                X_tr, y_sev_tr,
                eval_set=[(X_va, y_sev_va)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
        else:
            self.omission_clf.fit(X_tr, y_omit_tr)
            self.severity_clf.fit(X_tr, y_sev_tr)
        return self

    def predict(
        self,
        df: pd.DataFrame,
        sal_probs: np.ndarray,
        cov_probs: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Predict omission probability, severity probabilities/labels, and continuous ranking score."""
        X = self.feature_builder.transform(df, sal_probs, cov_probs)
        omit_prob = self.omission_clf.predict_proba(X)[:, 1]
        sev_probs = self.severity_clf.predict_proba(X)
        sev_id = np.argmax(sev_probs, axis=1)
        sev_labels = np.array([SEVERITY_LABELS[i] for i in sev_id])

        # Expected severity grade in [0, 4] combined with omission probability for crisp top-K ranking
        grade_weights = np.arange(len(SEVERITY_LABELS), dtype=np.float64)
        expected_severity = sev_probs @ grade_weights
        rank_score = 0.55 * omit_prob + 0.45 * (expected_severity / 4.0)

        return {
            "omission_prob": omit_prob,
            "severity_probs": sev_probs,
            "severity_id": sev_id,
            "severity_label": sev_labels,
            "priority_score": rank_score,
        }

    def feature_importances(self) -> Dict[str, float]:
        """Return normalized feature importances from the omission LightGBM classifier."""
        imps = self.omission_clf.feature_importances_.astype(np.float64)
        total = max(1.0, float(np.sum(imps)))
        return {
            name: round(float(val / total), 4)
            for name, val in sorted(zip(self.feature_names_, imps), key=lambda kv: kv[1], reverse=True)
        }

    def save(self, path: Path) -> Path:
        """Persist trained LightGBM prioritizer to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)
        return path

    @classmethod
    def load(cls, path: Path) -> "OmissionPrioritizationModel":
        """Load a persisted LightGBM prioritizer from disk."""
        with path.open("rb") as fh:
            return pickle.load(fh)
