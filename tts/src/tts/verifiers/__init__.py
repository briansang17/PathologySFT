"""Test-time verification and field-normalization modules (zero ground-truth access)."""

from tts.verifiers.base import Verifier
from tts.verifiers.consistency_checker import CompositeVerifier, ConsistencyChecker
from tts.verifiers.deterministic_validator import DeterministicValidator
from tts.verifiers.evidence_grounder import EvidenceGrounder
from tts.verifiers.llm_critic import LLMCritic
from tts.verifiers.matching import (
    canonicalize_for_match,
    fields_compatible,
    fields_match_gold,
    locate_evidence_span,
    parse_extraction_response,
)

__all__ = [
    "Verifier",
    "DeterministicValidator",
    "EvidenceGrounder",
    "ConsistencyChecker",
    "CompositeVerifier",
    "LLMCritic",
    "canonicalize_for_match",
    "fields_compatible",
    "fields_match_gold",
    "locate_evidence_span",
    "parse_extraction_response",
]
