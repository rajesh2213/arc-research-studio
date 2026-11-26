"""ARC-owned model providers: contract, scripted, OpenAI-compatible, Anthropic, Gemini."""

from providers.anthropic import AnthropicProvider, anthropic_provider_from_config
from providers.base import (
    CallContext,
    Completion,
    ModelCall,
    ModelIdentity,
    ModelProvider,
    ProviderError,
    StructuredModel,
    StructuredOutput,
    StructuredResult,
    Usage,
    model_identity_label,
)
from providers.capabilities import (
    ADAPTER_IMPLEMENTS,
    MODEL_CAPABILITIES,
    PROVENANCE_CLASSES,
    adapter_implements,
    capability_path_problem,
)
from providers.gemini import GeminiProvider, gemini_provider_from_config
from providers.scripted import ScriptedExchange, ScriptedFailure, ScriptedModelProvider, ScriptedResponse

__all__ = [
    "ADAPTER_IMPLEMENTS",
    "AnthropicProvider",
    "CallContext",
    "Completion",
    "GeminiProvider",
    "MODEL_CAPABILITIES",
    "ModelCall",
    "ModelIdentity",
    "ModelProvider",
    "PROVENANCE_CLASSES",
    "ProviderError",
    "ScriptedExchange",
    "ScriptedFailure",
    "ScriptedModelProvider",
    "ScriptedResponse",
    "StructuredModel",
    "StructuredOutput",
    "StructuredResult",
    "Usage",
    "adapter_implements",
    "anthropic_provider_from_config",
    "capability_path_problem",
    "gemini_provider_from_config",
    "model_identity_label",
]
