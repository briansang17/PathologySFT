"""Model backend abstractions and implementations for Pathology-TTS."""

from tts.models.base import LLM
from tts.models.fake_llm import ScriptedLLM

__all__ = ["LLM", "ScriptedLLM"]
