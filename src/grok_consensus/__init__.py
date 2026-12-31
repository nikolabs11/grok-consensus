"""Deterministic, fail-closed multi-model consensus."""

from grok_consensus.consensus import (
    audit_consensus,
    json_consensus,
    vision_point_consensus,
)
from grok_consensus.providers import (
    AnthropicProvider,
    GeminiProvider,
    GrokProvider,
    MockProvider,
    OpenAICompatProvider,
    ProviderError,
    ProviderResult,
)

__version__ = "0.1.0"

__all__ = [
    "AnthropicProvider",
    "GeminiProvider",
    "GrokProvider",
    "MockProvider",
    "OpenAICompatProvider",
    "ProviderError",
    "ProviderResult",
    "audit_consensus",
    "json_consensus",
    "vision_point_consensus",
    "__version__",
]
