"""Inference strategies for Pathology-TTS (`S1` through `S8`)."""

from tts.strategies.adaptive_budget import AdaptiveBudgetStrategy
from tts.strategies.base import InferenceStrategy
from tts.strategies.best_of_n import BestOfNStrategy
from tts.strategies.chunked_hierarchical import ChunkedHierarchicalStrategy
from tts.strategies.evidence_weighted_sc import EvidenceWeightedSCStrategy
from tts.strategies.greedy import GreedyStrategy
from tts.strategies.iterative_refinement import IterativeRefinementStrategy
from tts.strategies.schema_retry import SchemaRetryAndGateStrategy
from tts.strategies.self_consistency import SelfConsistencyStrategy

__all__ = [
    "InferenceStrategy",
    "GreedyStrategy",
    "SchemaRetryAndGateStrategy",
    "SelfConsistencyStrategy",
    "EvidenceWeightedSCStrategy",
    "BestOfNStrategy",
    "IterativeRefinementStrategy",
    "ChunkedHierarchicalStrategy",
    "AdaptiveBudgetStrategy",
]
