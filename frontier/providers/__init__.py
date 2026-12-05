"""Local inference provider adapters."""

from .ollama import ModelDescriptor, OllamaProvider, ProviderError, StreamChunk
from .openai_compatible import OpenAICompatibleProvider

__all__ = ["ModelDescriptor", "OllamaProvider", "OpenAICompatibleProvider", "ProviderError", "StreamChunk"]
