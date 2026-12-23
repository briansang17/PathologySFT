"""Common extractor protocol for interchangeable extraction backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from flagit_pathology.categorization.ontology import OntologySchema
from flagit_pathology.contracts import PreprocessedReport, VariablePrediction


class BaseExtractor(ABC):
    """Interface implemented by regex, traditional ML, LLM, and hybrid extractors."""

    model_name: str = "base"
    model_version: str = "1.0.0"

    @abstractmethod
    def extract(
        self,
        report: PreprocessedReport,
        schema: OntologySchema,
    ) -> dict[str, VariablePrediction]:
        """Extract structured variable predictions from a preprocessed report."""
