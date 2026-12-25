"""LLM & Embedding providers package."""

from classic_rag.llm.anthropic_client import AnthropicClient
from classic_rag.llm.base import (
    PROVIDER_PRESETS,
    ChatModelOption,
    ChatProvider,
    EmbeddingProvider,
    ProviderPreset,
    RewriteResult,
    StreamEvent,
    TokenUsage,
    get_provider_preset,
)
from classic_rag.llm.factory import (
    MissingEmbeddingProvider,
    ProviderSelection,
    build_chat_provider,
    build_embedding_provider,
    resolve_providers,
)
from classic_rag.llm.gemini_client import GeminiClient, has_valid_server_key
from classic_rag.llm.openai_compat import OpenAICompatClient

__all__ = [
    "PROVIDER_PRESETS",
    "AnthropicClient",
    "ChatModelOption",
    "ChatProvider",
    "EmbeddingProvider",
    "GeminiClient",
    "MissingEmbeddingProvider",
    "OpenAICompatClient",
    "ProviderPreset",
    "ProviderSelection",
    "RewriteResult",
    "StreamEvent",
    "TokenUsage",
    "build_chat_provider",
    "build_embedding_provider",
    "get_provider_preset",
    "has_valid_server_key",
    "resolve_providers",
]
