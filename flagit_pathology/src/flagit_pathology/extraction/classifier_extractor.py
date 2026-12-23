"""Module G: Traditional ML baselines for categorical/binary pathology variables.

Supports:
- tfidf_logreg: TF-IDF + LogisticRegression (calibrated probabilities)
- tfidf_svm: TF-IDF + CalibratedClassifierCV(LinearSVC)
- tfidf_lgbm: TF-IDF + LightGBM (or scikit-learn HistGradientBoosting fallback if lightgbm unavailable)
- tfidf_catboost: TF-IDF + CatBoost (optional dependency)

Uses separate per-variable classifiers and never forces ML onto numeric extraction.
"""

from __future__ import annotations

import importlib.util
import re
from typing import Any, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import (
    CitationKind,
    EvidenceSpan,
    MissingnessStatus,
    PreprocessedReport,
    VariablePrediction,
)

NOT_REPORTED_LABEL = "__not_reported__"
_ATTR_SENT_RE = re.compile(r"[^\n.!?]+[.!?]?")


def _find_section_name(report: PreprocessedReport, start: int) -> Optional[str]:
    for sec in report.sections:
        if sec.start <= start < sec.end:
            return sec.name
    return None


def _attribution_sentence_citation(
    pipe: Any,
    class_idx: int,
    report: PreprocessedReport,
    rule_id: str,
) -> Optional[EvidenceSpan]:
    """Locate the highest-contributing verbatim sentence via linear TF-IDF weights.

    Clearly tagged CitationKind.ATTRIBUTION so downstream validation never
    mistakes statistical feature correlation for direct clinical extraction.
    """
    original = report.original_text
    if not original or not isinstance(pipe, Pipeline) or "tfidf" not in pipe.named_steps or "clf" not in pipe.named_steps:
        return None
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None
    coef = clf.coef_
    if coef.shape[0] == 1:
        weights = coef[0] if class_idx == 1 else -coef[0]
    elif class_idx < coef.shape[0]:
        weights = coef[class_idx]
    else:
        return None

    vocab = vec.vocabulary_
    best_score = 0.0
    best_span: Optional[EvidenceSpan] = None
    for m in _ATTR_SENT_RE.finditer(original):
        raw_sent = m.group(0)
        sent = raw_sent.strip()
        if len(sent) < 8:
            continue
        lead_ws = len(raw_sent) - len(raw_sent.lstrip())
        start = m.start() + lead_ws
        end = start + len(sent)
        tokens = re.findall(r"\b\w\w+\b", sent.lower())
        score = 0.0
        for tok in tokens:
            idx = vocab.get(tok)
            if idx is not None and weights[idx] > 0:
                score += float(weights[idx])
        for i in range(len(tokens) - 1):
            idx = vocab.get(f"{tokens[i]} {tokens[i + 1]}")
            if idx is not None and weights[idx] > 0:
                score += float(weights[idx]) * 1.2
        if score > best_score:
            best_score = score
            best_span = EvidenceSpan(
                text=sent[:240],
                start=start,
                end=min(end, start + 240),
                section=_find_section_name(report, start),
                verified=True,
                kind=CitationKind.ATTRIBUTION,
                rule_id=rule_id,
            )
    return best_span


def available_ml_backends() -> dict[str, bool]:
    """Report which optional traditional ML backends are installed."""
    return {
        "tfidf_logreg": True,
        "tfidf_svm": True,
        "lightgbm": importlib.util.find_spec("lightgbm") is not None,
        "catboost": importlib.util.find_spec("catboost") is not None,
        "histgb_fallback": True,
    }


def _build_classifier(backend: str, seed: int = 42, max_features: int = 10000) -> tuple[Any, str]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)
    if backend == "tfidf_logreg":
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)
        return Pipeline([("tfidf", vec), ("clf", clf)]), "tfidf_logreg"
    if backend == "tfidf_svm":
        base = LinearSVC(C=1.0, class_weight="balanced", random_state=seed)
        clf = CalibratedClassifierCV(base, cv=3)
        return Pipeline([("tfidf", vec), ("clf", clf)]), "tfidf_svm"
    if backend == "tfidf_lgbm":
        if importlib.util.find_spec("lightgbm") is not None:
            import lightgbm as lgb

            clf = lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=31,
                random_state=seed,
                verbose=-1,
            )
            return Pipeline([("tfidf", vec), ("clf", clf)]), "tfidf_lgbm"
        # Transparently fall back to sklearn HistGradientBoosting via TruncatedSVD
        from sklearn.decomposition import TruncatedSVD
        from sklearn.ensemble import HistGradientBoostingClassifier

        svd = TruncatedSVD(n_components=32, random_state=seed)
        clf = HistGradientBoostingClassifier(max_iter=50, max_depth=5, random_state=seed)
        return Pipeline([("tfidf", vec), ("svd", svd), ("clf", clf)]), "tfidf_histgb_fallback"
    if backend == "tfidf_catboost":
        if importlib.util.find_spec("catboost") is None:
            raise RuntimeError("catboost is not installed in this environment")
        from catboost import CatBoostClassifier

        clf = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.1, random_seed=seed, verbose=0)
        return Pipeline([("tfidf", vec), ("clf", clf)]), "tfidf_catboost"
    raise ValueError(f"Unknown traditional ML backend: {backend}")


class TraditionalMLExtractor:
    """Per-variable TF-IDF classifier ensemble."""

    def __init__(
        self,
        backend: str = "tfidf_logreg",
        *,
        target_variables: Optional[list[str]] = None,
        seed: int = 42,
        max_features: int = 10000,
    ) -> None:
        self.requested_backend = backend
        self.model_name = backend
        self.model_version = "1.0.0"
        self.target_variables = target_variables or [
            "margin_status",
            "lymphovascular_invasion",
            "perineural_invasion",
            "necrosis",
            "lymph_node_status",
            "tumor_grade",
            "histologic_type",
        ]
        self.seed = seed
        self.max_features = max_features
        self.models: dict[str, Any] = {}
        self.constant_labels: dict[str, str] = {}
        self.classes_: dict[str, list[str]] = {}
        self.actual_backend = backend

    def fit(
        self,
        texts: list[str],
        labels_by_var: dict[str, list[Optional[str]]],
    ) -> "TraditionalMLExtractor":
        """Train one classifier per categorical/binary variable."""
        for var in self.target_variables:
            if var not in labels_by_var:
                continue
            y = [str(v) if v is not None else NOT_REPORTED_LABEL for v in labels_by_var[var]]
            unique = sorted(set(y))
            if len(unique) < 2:
                self.constant_labels[var] = unique[0] if unique else NOT_REPORTED_LABEL
                continue
            # Ensure CV folds exist for CalibratedClassifierCV
            min_count = min(y.count(c) for c in unique)
            backend_for_var = self.requested_backend
            if backend_for_var == "tfidf_svm" and min_count < 3:
                backend_for_var = "tfidf_logreg"
            pipe, actual = _build_classifier(backend_for_var, seed=self.seed, max_features=self.max_features)
            self.actual_backend = actual
            self.model_name = actual
            pipe.fit(texts, y)
            self.models[var] = pipe
            self.classes_[var] = list(pipe.classes_)
        return self

    def extract(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
    ) -> dict[str, VariablePrediction]:
        preds: dict[str, VariablePrediction] = {}
        text = report.normalized_text or report.original_text
        for var in schema.variables:
            if var not in self.models and var not in self.constant_labels:
                preds[var] = VariablePrediction(
                    variable=var,
                    value=None,
                    status=MissingnessStatus.NOT_APPLICABLE,
                    confidence=0.0,
                    method=self.model_name,
                    model_version=self.model_version,
                    notes=["not_modeled_by_classifier"],
                )
                continue
            if var in self.constant_labels:
                lbl = self.constant_labels[var]
                status = MissingnessStatus.NOT_REPORTED if lbl == NOT_REPORTED_LABEL else MissingnessStatus.REPORTED
                preds[var] = VariablePrediction(
                    variable=var,
                    value=None if lbl == NOT_REPORTED_LABEL else lbl,
                    status=status,
                    confidence=1.0,
                    method=self.model_name,
                    model_version=self.model_version,
                )
                continue

            pipe = self.models[var]
            proba = pipe.predict_proba([text])[0]
            best_idx = int(np.argmax(proba))
            label = str(pipe.classes_[best_idx])
            conf = float(proba[best_idx])
            attr_span = None
            if label != NOT_REPORTED_LABEL:
                attr_span = _attribution_sentence_citation(pipe, best_idx, report, f"{self.model_name}:{var}")

            if label == NOT_REPORTED_LABEL:
                preds[var] = VariablePrediction(
                    variable=var,
                    value=None,
                    status=MissingnessStatus.NOT_REPORTED,
                    confidence=conf,
                    method=self.model_name,
                    model_version=self.model_version,
                )
            elif label == "absent" or (var == "margin_status" and label == "negative"):
                preds[var] = VariablePrediction(
                    variable=var,
                    value=label,
                    status=MissingnessStatus.EXPLICITLY_NEGATIVE,
                    evidence=attr_span.text if attr_span else None,
                    evidence_span=attr_span,
                    citations=[attr_span] if attr_span else [],
                    source_section=attr_span.section if attr_span else None,
                    confidence=conf,
                    method=self.model_name,
                    model_version=self.model_version,
                )
            else:
                preds[var] = VariablePrediction(
                    variable=var,
                    value=label,
                    status=MissingnessStatus.REPORTED,
                    evidence=attr_span.text if attr_span else None,
                    evidence_span=attr_span,
                    citations=[attr_span] if attr_span else [],
                    source_section=attr_span.section if attr_span else None,
                    confidence=conf,
                    method=self.model_name,
                    model_version=self.model_version,
                )
        return preds

    def extract_batch(
        self,
        reports: list[PreprocessedReport],
        schema: OntologySchema,
    ) -> list[dict[str, VariablePrediction]]:
        """Vectorized batch prediction for fast evaluation."""
        if not reports:
            return []
        texts = [r.normalized_text or r.original_text for r in reports]
        per_var_probs: dict[str, tuple[list[str], np.ndarray]] = {}
        for var, pipe in self.models.items():
            per_var_probs[var] = (list(pipe.classes_), pipe.predict_proba(texts))

        results: list[dict[str, VariablePrediction]] = []
        for i in range(len(reports)):
            preds: dict[str, VariablePrediction] = {}
            for var in schema.variables:
                if var in per_var_probs:
                    classes, mat = per_var_probs[var]
                    row = mat[i]
                    best_idx = int(np.argmax(row))
                    label = str(classes[best_idx])
                    conf = float(row[best_idx])
                    attr_span = None
                    if label != NOT_REPORTED_LABEL:
                        attr_span = _attribution_sentence_citation(pipe := self.models[var], best_idx, reports[i], f"{self.model_name}:{var}")
                    if label == NOT_REPORTED_LABEL:
                        status = MissingnessStatus.NOT_REPORTED
                        val = None
                    elif label == "absent" or (var == "margin_status" and label == "negative"):
                        status = MissingnessStatus.EXPLICITLY_NEGATIVE
                        val = label
                    else:
                        status = MissingnessStatus.REPORTED
                        val = label
                    preds[var] = VariablePrediction(
                        variable=var,
                        value=val,
                        status=status,
                        evidence=attr_span.text if attr_span else None,
                        evidence_span=attr_span,
                        citations=[attr_span] if attr_span else [],
                        source_section=attr_span.section if attr_span else None,
                        confidence=conf,
                        method=self.model_name,
                        model_version=self.model_version,
                    )
                elif var in self.constant_labels:
                    lbl = self.constant_labels[var]
                    status = MissingnessStatus.NOT_REPORTED if lbl == NOT_REPORTED_LABEL else MissingnessStatus.REPORTED
                    preds[var] = VariablePrediction(
                        variable=var,
                        value=None if lbl == NOT_REPORTED_LABEL else lbl,
                        status=status,
                        confidence=1.0,
                        method=self.model_name,
                        model_version=self.model_version,
                    )
                else:
                    preds[var] = VariablePrediction(
                        variable=var,
                        value=None,
                        status=MissingnessStatus.NOT_APPLICABLE,
                        confidence=0.0,
                        method=self.model_name,
                        model_version=self.model_version,
                        notes=["not_modeled_by_classifier"],
                    )
            results.append(preds)
        return results
