"""Factory resolving ChatProvider and EmbeddingProvider from per-request BYOK headers or server settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from classic_rag.config import Settings
from classic_rag.config import settings as default_settings
from classic_rag.llm.anthropic_client import AnthropicClient
from classic_rag.llm.base import (
    ChatProvider,
    EmbeddingProvider,
    ProviderAuthError,
    ProviderBadRequestError,
    get_provider_preset,
    validate_custom_base_url,
)
from classic_rag.llm.gemini_client import GeminiClient, has_valid_server_key
from classic_rag.llm.openai_compat import OpenAICompatClient


@dataclass
class ProviderSelection:
    chat_provider: str = "gemini"
    chat_api_key: str = ""
    chat_base_url: str = ""
    embed_provider: str = "same"  # "same" | provider_id
    embed_api_key: str = ""
    embed_base_url: str = ""
    embed_model: str = ""


def resolve_default_chat_model_for_provider(
    provider_id: str,
    cfg: Settings | None = None,
) -> str:
    """Resolve server-side default chat model for a given provider without leaking gemini-* IDs to non-Gemini vendors."""
    c = cfg or default_settings
    pid = (provider_id or "gemini").strip().lower()
    if pid == "gemini":
        return (c.chat_model or "gemini-2.5-flash").strip()
    preset = get_provider_preset(pid)
    configured_pid = (c.chat_provider or "gemini").strip().lower()
    configured_model = (c.chat_model or "").strip()
    if (
        configured_pid == pid
        and configured_model
        and not configured_model.lower().startswith(("gemini-", "gemma-"))
    ):
        return configured_model
    return preset.default_chat_model if preset else ""


def has_server_chat_credential(cfg: Settings | None = None) -> bool:
    """Return True if server Settings (.env) provide usable credentials for its default chat_provider."""
    c = cfg or default_settings
    pid = (c.chat_provider or "gemini").strip().lower()
    preset = get_provider_preset(pid)
    if preset is None:
        return False
    if pid == "gemini":
        return has_valid_server_key(c)
    if not preset.requires_api_key:
        return True
    key = (c.chat_api_key or "").strip()
    if not key:
        return False
    return bool(pid != "openai_compatible" or (c.chat_base_url or "").strip())


def has_server_embed_credential(cfg: Settings | None = None) -> bool:
    """Return True if server Settings (.env) provide usable credentials for Embedding."""
    c = cfg or default_settings
    ep = (c.embed_provider or "same").strip().lower()
    chat_pid = (c.chat_provider or "gemini").strip().lower()
    if ep in ("", "same"):
        chat_preset = get_provider_preset(chat_pid)
        if chat_preset is not None and chat_preset.supports_embedding:
            return has_server_chat_credential(c)
        return has_valid_server_key(c)
    ep_preset = get_provider_preset(ep)
    if ep_preset is None or not ep_preset.supports_embedding:
        return False
    if ep == "gemini":
        return bool((c.embed_api_key or "").strip() or has_valid_server_key(c))
    if not ep_preset.requires_api_key:
        return True
    key = (c.embed_api_key or (c.chat_api_key if ep == chat_pid else "") or "").strip()
    if not key:
        return False
    return bool(ep != "openai_compatible" or (c.embed_base_url or "").strip())


def provider_selection_from_settings(cfg: Settings | None = None) -> ProviderSelection:
    """Build default ProviderSelection from server Settings (.env) for CLI, eval, and fallback."""
    c = cfg or default_settings
    chat_pid = (c.chat_provider or "gemini").strip().lower()
    chat_key = (c.chat_api_key or "").strip()
    if chat_pid == "gemini" and not chat_key:
        chat_key = (c.gemini_api_key or "").strip()
    embed_pid = (c.embed_provider or "same").strip().lower()
    default_embed_model = (
        c.embedding_model
        if (embed_pid == "gemini" or (embed_pid in ("", "same") and chat_pid == "gemini"))
        else (c.embedding_model if c.embedding_model != "gemini-embedding-001" else "")
    )
    return ProviderSelection(
        chat_provider=chat_pid,
        chat_api_key=chat_key,
        chat_base_url=(c.chat_base_url or "").strip(),
        embed_provider=embed_pid,
        embed_api_key=(c.embed_api_key or "").strip(),
        embed_base_url=(c.embed_base_url or "").strip(),
        embed_model=default_embed_model,
    )


class MissingEmbeddingProvider:
    """Placeholder EmbeddingProvider that allows Chat /models check while guiding user clearly on RAG/ingest."""

    def __init__(self, chat_provider_label: str) -> None:
        self.provider_id = "unconfigured"
        self._label = chat_provider_label

    @property
    def embedding_signature(self) -> str:
        return ""

    @property
    def recommended_max_vector_distance(self) -> float:
        return 0.45

    def validate_credentials(self) -> None:
        raise ProviderAuthError(
            f"当前对话服务商「{self._label}」不提供向量化（Embedding）接口。"
            "请在右上角「API Key 设置」中展开并配置独立的向量化服务商（如 硅基流动 BGE-M3、智谱 GLM、阿里百炼、Google Gemini、OpenAI 或本地 Ollama）。"
        )

    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        self.validate_credentials()
        return []

    async def embed_query(self, query: str) -> list[float]:
        self.validate_credentials()
        return []


def build_chat_provider(
    sel: ProviderSelection,
    cfg: Settings | None = None,
) -> ChatProvider:
    c = cfg or default_settings
    pid = (sel.chat_provider or "gemini").strip().lower()
    preset = get_provider_preset(pid)
    if preset is None:
        raise ProviderBadRequestError(f"不支持的模型服务商：{pid}")

    if preset.protocol == "gemini":
        return GeminiClient(c, api_key_override=sel.chat_api_key or None)

    raw_base = (sel.chat_base_url or preset.default_base_url).strip()
    if raw_base:
        raw_base = validate_custom_base_url(
            raw_base,
            provider_id=pid,
            allow_local_ollama=c.allow_local_ollama,
            allow_private_base_url=c.allow_private_base_url,
        )

    default_chat = resolve_default_chat_model_for_provider(pid, c)

    if preset.protocol == "anthropic":
        return AnthropicClient(
            api_key=sel.chat_api_key,
            base_url=raw_base,
            default_chat_model=default_chat or preset.default_chat_model,
            cfg=c,
        )

    return OpenAICompatClient(
        provider_id=pid,
        api_key=sel.chat_api_key,
        base_url=raw_base,
        default_chat_model=default_chat,
        default_embed_model=preset.default_embed_model,
        cfg=c,
    )


def build_embedding_provider(
    sel: ProviderSelection,
    chat_provider: ChatProvider | None = None,
    cfg: Settings | None = None,
) -> EmbeddingProvider:
    c = cfg or default_settings
    raw_ep = (sel.embed_provider or "same").strip().lower()
    chat_pid = (sel.chat_provider or "gemini").strip().lower()
    chat_preset = get_provider_preset(chat_pid)

    # 1. Follow Chat provider when embed_provider == "same"
    if raw_ep in ("", "same"):
        if chat_preset is not None and chat_preset.supports_embedding:
            if chat_preset.protocol == "gemini":
                if isinstance(chat_provider, GeminiClient) and not sel.embed_model:
                    return chat_provider
                return GeminiClient(
                    c,
                    api_key_override=sel.chat_api_key or None,
                    embedding_model_override=sel.embed_model or None,
                )
            raw_base = (sel.chat_base_url or chat_preset.default_base_url).strip()
            if raw_base:
                raw_base = validate_custom_base_url(
                    raw_base,
                    provider_id=chat_pid,
                    allow_local_ollama=c.allow_local_ollama,
                    allow_private_base_url=c.allow_private_base_url,
                )
            return OpenAICompatClient(
                provider_id=chat_pid,
                api_key=sel.chat_api_key,
                base_url=raw_base,
                default_chat_model=chat_preset.default_chat_model,
                default_embed_model=sel.embed_model or chat_preset.default_embed_model,
                cfg=c,
            )

        # Chat provider does not offer Embedding (e.g. DeepSeek, Anthropic, OpenRouter):
        # fallback to server's configured EMBED_PROVIDER or GEMINI_API_KEY if valid; otherwise guide user
        srv_ep = (c.embed_provider or "same").strip().lower()
        if srv_ep not in ("", "same") and has_server_embed_credential(c):
            srv_sel = provider_selection_from_settings(c)
            if sel.embed_model:
                srv_sel.embed_model = sel.embed_model
            return build_embedding_provider(srv_sel, chat_provider=None, cfg=c)
        if has_valid_server_key(c):
            return GeminiClient(c, embedding_model_override=sel.embed_model or None)
        label = chat_preset.label if chat_preset else chat_pid
        return MissingEmbeddingProvider(label)

    # 2. Independent Embedding provider explicitly selected
    ep_preset = get_provider_preset(raw_ep)
    if ep_preset is None or not ep_preset.supports_embedding:
        raise ProviderBadRequestError(
            f"服务商 {raw_ep} 不支持向量化（Embedding），请选择 智谱 GLM / 硅基流动 / 阿里百炼 / Gemini / OpenAI / Ollama / 自定义端点。"
        )

    if ep_preset.protocol == "gemini":
        effective_key = sel.embed_api_key or (sel.chat_api_key if chat_pid == "gemini" else "")
        return GeminiClient(
            c,
            api_key_override=effective_key or None,
            embedding_model_override=sel.embed_model or None,
        )

    effective_key = sel.embed_api_key or (sel.chat_api_key if raw_ep == chat_pid else "")
    raw_base = (sel.embed_base_url or ep_preset.default_base_url).strip()
    if raw_base:
        raw_base = validate_custom_base_url(
            raw_base,
            provider_id=raw_ep,
            allow_local_ollama=c.allow_local_ollama,
            allow_private_base_url=c.allow_private_base_url,
        )
    return OpenAICompatClient(
        provider_id=raw_ep,
        api_key=effective_key,
        base_url=raw_base,
        default_chat_model=ep_preset.default_chat_model,
        default_embed_model=sel.embed_model or ep_preset.default_embed_model,
        cfg=c,
    )


def resolve_providers(
    sel: ProviderSelection,
    cfg: Settings | None = None,
) -> tuple[ChatProvider, EmbeddingProvider]:
    chat = build_chat_provider(sel, cfg=cfg)
    embedder = build_embedding_provider(sel, chat_provider=chat, cfg=cfg)
    return chat, embedder
