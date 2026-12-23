"""Abstract Verifier interface (Section 8).

CRITICAL RULE: No `Verifier` subclass may ever accept or inspect gold labels.
Inputs are strictly `(ExtractionRecord, report_text, schema)`.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python -c "from tts.verifiers.base import Verifier; print(Verifier)"
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from tts.schemas import ExtractionRecord, VerificationResult


class Verifier(ABC):
    """Abstract test-time candidate verifier."""

    name: str = "abstract_verifier"

    @abstractmethod
    def verify(self, extraction: ExtractionRecord, report_text: str) -> VerificationResult:
        """Score and flag a candidate ExtractionRecord against the source report text only."""
