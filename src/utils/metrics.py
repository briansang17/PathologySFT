"""Deterministic metrics. No model is used as a judge."""

import re
from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+|\d+(?:\.\d+)?", text.lower())


def lcs_length(left: list[str], right: list[str]) -> int:
    """Length of the token longest common subsequence."""
    if not left or not right:
        return 0
    prev = [0] * (len(right) + 1)
    for tok in left:
        curr = [0]
        for j, other in enumerate(right, start=1):
            if tok == other:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l(prediction: str, reference: str) -> dict:
    """ROUGE-L precision, recall, and F1 on whitespace/word tokens.

    Example:
        python -c "from utils.metrics import rouge_l; print(rouge_l('grade 2 tumor', 'tumor grade 2'))"
    """
    pred = _tokens(prediction)
    ref = _tokens(reference)
    if not pred and not ref:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    match = lcs_length(pred, ref)
    precision = match / len(pred)
    recall = match / len(ref)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def safe_div(numerator: float, denominator: float) -> float:
    """Divide, returning 0 when the denominator is 0."""
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def classification_report(gold: list[str], pred: list[str], labels: list[str]) -> dict:
    """Precision, recall, macro-F1, and a confusion matrix for a closed label set."""
    if not gold:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "macro_f1": 0.0,
            "per_label": {},
            "confusion_matrix": [],
            "labels": labels,
            "support": 0,
        }
    precision, recall, f1, support = precision_recall_fscore_support(
        gold,
        pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        gold,
        pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    matrix = confusion_matrix(gold, pred, labels=labels).tolist()
    per_label = {}
    for index, label in enumerate(labels):
        per_label[label] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
    return {
        "precision": float(macro_p),
        "recall": float(macro_r),
        "macro_f1": float(macro_f),
        "per_label": per_label,
        "confusion_matrix": matrix,
        "labels": labels,
        "support": int(len(gold)),
    }


def exact_match_rate(gold: list[str], pred: list[str]) -> float:
    """Fraction of pairs that are identical."""
    if not gold:
        return 0.0
    hits = sum(g == p for g, p in zip(gold, pred))
    return safe_div(hits, len(gold))


def field_label(status: str, value) -> str:
    """Canonical label used for exact field comparison."""
    if value is None:
        return f"{status}|"
    return f"{status}|{value}"


def numbers_in_text(text: str) -> list[str]:
    """Return numeric strings, including decimals."""
    return re.findall(r"\d+(?:\.\d+)?", text)


def bertscore_optional(predictions: list[str], references: list[str]) -> dict:
    """Return BERTScore when the package is installed. It is not a project dependency.

    A missing package is reported. It is not treated as a score of zero.
    """
    try:
        import bert_score  # type: ignore
    except Exception as exc:
        return {"available": False, "reason": f"bert_score is not installed ({type(exc).__name__})"}
    precision, recall, f1 = bert_score.score(predictions, references, lang="en", verbose=False)
    return {
        "available": True,
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
    }


def label_counts(labels: list[str]) -> dict[str, int]:
    """Count labels for audit tables."""
    return dict(Counter(labels))


def mean_or_none(values: list[float]) -> float | None:
    """Mean of a list, or None when the list is empty."""
    if not values:
        return None
    return float(np.mean(values))
