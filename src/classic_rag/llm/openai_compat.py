"""OpenAI-Compatible async client covering OpenAI, DeepSeek, DashScope, SiliconFlow, OpenRouter, Ollama & custom endpoints."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from typing import Any

from openai import (
    APIStatusError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)

from classic_rag.config import Settings
from classic_rag.config import settings as default_settings
from classic_rag.llm.base import (
    COMPACT_SYSTEM_PROMPT,
    REWRITE_SYSTEM_PROMPT,
    ChatModelOption,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderUpstreamError,
    RewriteResult,
    StreamEvent,
    TokenUsage,
    estimate_tokens_heuristic,
    format_compact_prompt,
    format_rewrite_prompt,
    get_provider_preset,
    get_shared_async_http_client,
    infer_context_window_for_model,
    is_loopback_url,
    parse_rewrite_json,
    recommended_distance_for_embedding,
    sanitize_error_message,
    strip_thinking_blocks,
    validate_custom_base_url,
    validate_embedding_vectors,
)

logger = logging.getLogger(__name__)

_NON_CHAT_SUBSTRINGS = (
    "embedding",
    "embed-",
    "bge-",
    "rerank",
    "whisper",
    "tts-",
    "dall-e",
    "moderation",
    "omni-moderation",
    "realtime",
    "audio",
    "transcribe",
    "image",
    "sora",
    "veo",
    "lyria",
    "nano-banana",
    "glm-image",
    "cogview",
    "glm-ocr",
    "glm-asr",
    "glm-tts",
)

_PRIORITY_PREFIXES = (
    "gpt-5",
    "gpt-4.1",
    "gpt-4o",
    "o4",
    "o3",
    "deepseek-reasoner",
    "deepseek-chat",
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepSeek-V3",
    "glm-5",
    "glm-4",
    "kimi-",
    "moonshot-",
    "qwen-max",
    "qwen-plus",
    "qwen3",
    "qwen2.5",
    "claude-",
    "gemini-",
)


def _supports_reasoning_effort(model_id: str) -> bool:
    lower = (model_id or "").lower()
    return any(
        lower.startswith(p) or f"/{p}" in lower
        for p in (
            "o1",
            "o3",
            "o4",
            "gpt-5",
            "qwq",
            "glm-z1",
            "kimi-thinking",
            "gemini-2.5",
            "gemini-3",
            "gemini-4",
            "gemini-helium",
        )
    )


def _disallows_temperature(model_id: str) -> bool:
    lower = (model_id or "").lower()
    return any(
        lower.startswith(p) or f"/{p}" in lower
        for p in (
            "o1",
            "o3",
            "o4",
            "gpt-5",
            "qwq",
            "deepseek-reasoner",
            "deepseek-r1",
            "glm-z1",
            "kimi-thinking",
        )
    )


def _map_reasoning_effort(level: str | None) -> str | None:
    if level is None:
        return None
    up = level.strip().upper()
    if up in ("", "NONE", "OFF", "DISABLE", "DISABLED"):
        return None
    mapping = {
        "MINIMAL": "low",
        "LOW": "low",
        "MEDIUM": "medium",
        "HIGH": "high",
        "XHIGH": "high",
    }
    return mapping.get(up)


def _supported_efforts_openai(model_id: str) -> list[str]:
    if _supports_reasoning_effort(model_id):
        return ["LOW", "MEDIUM", "HIGH"]
    return []


class OpenAICompatClient:
    """Implements both ChatProvider and EmbeddingProvider via the official openai.AsyncOpenAI SDK."""

    def __init__(
        self,
        *,
        provider_id: str = "openai",
        api_key: str = "",
        base_url: str = "",
        default_chat_model: str = "",
        default_embed_model: str = "",
        cfg: Settings | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self.provider_id = (provider_id or "openai").strip().lower()
        preset = get_provider_preset(self.provider_id)
        self._preset = preset

        self._api_key = (api_key or "").strip()
        self._base_url = (base_url or (preset.default_base_url if preset else "")).strip().rstrip("/")
        self._default_chat_model = (
            default_chat_model or (preset.default_chat_model if preset else "")
        ).strip()
        self._default_embed_model = (
            default_embed_model or (preset.default_embed_model if preset else "")
        ).strip()
        self._injected_http_client = http_client
        self._client: AsyncOpenAI | None = None
        self._omit_dimensions = False

    @property
    def embedding_signature(self) -> str:
        model = self._default_embed_model or "text-embedding-3-small"
        # Normalize Gemini OpenAI-compat endpoint to match native Gemini embedding signature
        if "generativelanguage.googleapis.com" in self._base_url and "gemini-embedding" in model:
            return f"gemini:{model.removeprefix('models/')}"
        return f"{self.provider_id}:{model}"

    @property
    def recommended_max_vector_distance(self) -> float:
        if self.cfg.max_vector_distance is not None:
            return self.cfg.max_vector_distance
        return recommended_distance_for_embedding(self.embedding_signature)

    def validate_credentials(self) -> None:
        requires_key = self._preset.requires_api_key if self._preset else True
        if requires_key and not self._api_key:
            label = self._preset.label if self._preset else self.provider_id
            raise ProviderAuthError(f"未配置 {label} 的 API Key。请在右上角 API Key 设置中填写。")
        if not self._base_url:
            raise ProviderBadRequestError(
                "使用自定义 OpenAI 兼容端点时必须填写 Base URL（例如 https://api.openai.com/v1）。"
            )
        self._base_url = validate_custom_base_url(
            self._base_url,
            provider_id=self.provider_id,
            allow_local_ollama=self.cfg.allow_local_ollama,
            allow_private_base_url=self.cfg.allow_private_base_url,
        )

    def _get_client(self) -> AsyncOpenAI:
        self.validate_credentials()
        if self._client is None:
            key = self._api_key or "ollama"
            if self._injected_http_client is not None:
                self._client = AsyncOpenAI(
                    api_key=key,
                    base_url=self._base_url,
                    http_client=self._injected_http_client,
                    max_retries=1,
                )
            else:
                proxy = (self.cfg.https_proxy or self.cfg.http_proxy or "").strip() or None
                # Do not send localhost / loopback Ollama traffic through an external HTTP proxy
                if is_loopback_url(self._base_url):
                    proxy = None
                http_client = get_shared_async_http_client(
                    proxy=proxy,
                    allow_local_ollama=self.cfg.allow_local_ollama,
                    allow_private_base_url=self.cfg.allow_private_base_url,
                )
                self._client = AsyncOpenAI(
                    api_key=key,
                    base_url=self._base_url,
                    http_client=http_client,
                    max_retries=1,
                )
        return self._client

    def _resolve_chat_model(self, model_override: str | None) -> str:
        model = (model_override or self._default_chat_model).strip()
        if not model:
            raise ProviderBadRequestError("未指定对话模型 ID，请在顶部模型下拉框中选择或手动填写模型名称。")
        return model

    async def get_context_window_limit(self, model_override: str | None = None) -> int:
        if self.cfg.context_window_limit and self.cfg.context_window_limit > 0:
            return self.cfg.context_window_limit
        model = (model_override or self._default_chat_model).strip()
        return infer_context_window_for_model(model, provider_id=self.provider_id)

    def _fallback_preset_chat_models(self) -> list[ChatModelOption]:
        suggestions = self._preset.chat_model_suggestions if self._preset else ()
        return [
            ChatModelOption(
                id=mid,
                display_name=mid,
                input_token_limit=infer_context_window_for_model(mid, provider_id=self.provider_id),
                supported_efforts=_supported_efforts_openai(mid),
            )
            for mid in suggestions
        ]

    async def list_chat_models(self) -> list[ChatModelOption]:
        client = self._get_client()
        options: list[ChatModelOption] = []
        seen: set[str] = set()

        try:
            resp = await client.models.list()
        except APIStatusError as exc:
            # Providers like Zhipu BigModel do not expose /models (404/405);
            # keep 401/403 auth errors failing, and fall back to curated preset models on 404/405.
            if exc.status_code in (404, 405):
                fallback = self._fallback_preset_chat_models()
                if fallback:
                    return fallback
            raise

        for m in getattr(resp, "data", []) or []:
            raw_id = str(getattr(m, "id", "") or "").strip()
            model_id = raw_id.removeprefix("models/")
            if not model_id or model_id in seen:
                continue
            lower = model_id.lower()
            if any(bad in lower for bad in _NON_CHAT_SUBSTRINGS):
                continue
            seen.add(model_id)
            options.append(
                ChatModelOption(
                    id=model_id,
                    display_name=model_id,
                    input_token_limit=infer_context_window_for_model(
                        model_id, provider_id=self.provider_id
                    ),
                    supported_efforts=_supported_efforts_openai(model_id),
                )
            )

        def _sort_key(opt: ChatModelOption) -> tuple[int, str]:
            for idx, pref in enumerate(_PRIORITY_PREFIXES):
                if opt.id.lower().startswith(pref.lower()):
                    return (idx, opt.id)
            return (999, opt.id)

        options.sort(key=_sort_key)
        if not options:
            return self._fallback_preset_chat_models()
        return options

    async def count_chat_tokens(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        model_override: str | None = None,
    ) -> int:
        return estimate_tokens_heuristic(system_prompt, history)

    def _build_messages(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        current_user_prompt: str,
    ) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if system_prompt.strip():
            msgs.append({"role": "system", "content": system_prompt.strip()})
        for item in history:
            role = "assistant" if item.get("role") == "assistant" else "user"
            content = (item.get("content") or "").strip()
            if content:
                msgs.append({"role": role, "content": content})
        msgs.append({"role": "user", "content": current_user_prompt})
        return msgs

    async def rewrite_query(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> RewriteResult:
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        prompt = format_rewrite_prompt(question, history)
        messages = [
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        kwargs: dict[str, object] = {
            "model": model,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        if not _disallows_temperature(model):
            kwargs["temperature"] = 0.1

        try:
            resp = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        except BadRequestError:
            # Graceful fallback for endpoints/models rejecting response_format or temperature
            kwargs.pop("response_format", None)
            kwargs.pop("temperature", None)
            resp = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]

        text = ""
        if resp.choices and resp.choices[0].message:
            text = (resp.choices[0].message.content or "").strip()
        return parse_rewrite_json(text, fallback_question=question)

    async def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
        thinking_level_override: str | None = None,
    ) -> str:
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        messages = self._build_messages(system_prompt, [], user_prompt)

        kwargs: dict[str, object] = {"model": model, "messages": messages}
        if not _disallows_temperature(model):
            kwargs["temperature"] = 0.2
        effective_level = (
            thinking_level_override
            if thinking_level_override is not None
            else self.cfg.chat_thinking_level
        )
        effort = _map_reasoning_effort(effective_level) if _supports_reasoning_effort(model) else None
        if effort:
            kwargs["reasoning_effort"] = effort

        try:
            resp = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        except BadRequestError as exc:
            err_low = str(exc).lower()
            if "temperature" in err_low and "temperature" in kwargs:
                kwargs.pop("temperature", None)
            elif "reasoning_effort" in err_low and "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort", None)
            else:
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("temperature", None)
            resp = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]

        if resp.choices and resp.choices[0].message:
            return strip_thinking_blocks((resp.choices[0].message.content or "").strip())
        return ""

    async def stream_chat(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        current_user_prompt: str,
        model_override: str | None = None,
        thinking_level_override: str | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        messages = self._build_messages(system_prompt, history, current_user_prompt)

        kwargs: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not _disallows_temperature(model):
            kwargs["temperature"] = 0.2
        effective_level = (
            thinking_level_override
            if thinking_level_override is not None
            else self.cfg.chat_thinking_level
        )
        effort = _map_reasoning_effort(effective_level) if _supports_reasoning_effort(model) else None
        if effort:
            kwargs["reasoning_effort"] = effort

        try:
            stream = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        except BadRequestError as exc:
            # Degrade only the rejected optional parameter first so reasoning_effort & usage survive
            err_low = str(exc).lower()
            degraded = dict(kwargs)
            if "temperature" in err_low and "temperature" in degraded:
                degraded.pop("temperature", None)
            elif "reasoning_effort" in err_low and "reasoning_effort" in degraded:
                degraded.pop("reasoning_effort", None)
            elif ("stream_options" in err_low or "include_usage" in err_low) and "stream_options" in degraded:
                degraded.pop("stream_options", None)
            else:
                degraded.pop("stream_options", None)
                degraded.pop("reasoning_effort", None)
                degraded.pop("temperature", None)
            try:
                stream = await client.chat.completions.create(**degraded)  # type: ignore[arg-type]
            except BadRequestError:
                degraded.pop("stream_options", None)
                degraded.pop("reasoning_effort", None)
                degraded.pop("temperature", None)
                stream = await client.chat.completions.create(**degraded)  # type: ignore[arg-type]

        latest_usage: TokenUsage | None = None
        async for chunk in stream:
            if chunk.usage is not None:
                cached = 0
                details = getattr(chunk.usage, "prompt_tokens_details", None)
                if details is not None and getattr(details, "cached_tokens", None):
                    cached = int(details.cached_tokens)
                elif getattr(chunk.usage, "prompt_cache_hit_tokens", None):
                    cached = int(chunk.usage.prompt_cache_hit_tokens)
                latest_usage = TokenUsage(
                    prompt_tokens=int(getattr(chunk.usage, "prompt_tokens", 0) or 0),
                    cached_tokens=cached,
                    output_tokens=int(getattr(chunk.usage, "completion_tokens", 0) or 0),
                )
            if chunk.choices:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield StreamEvent(text=content)

        if latest_usage is not None:
            yield StreamEvent(usage=latest_usage)

    async def compact_history(
        self,
        existing_summary: str | None,
        messages_to_compact: list[dict[str, str]],
        model_override: str | None = None,
    ) -> str:
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        prompt = format_compact_prompt(existing_summary, messages_to_compact)
        kwargs: dict[str, object] = {
            "model": model,
            "messages": [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        if not _disallows_temperature(model):
            kwargs["temperature"] = 0.1
        try:
            resp = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        except BadRequestError:
            kwargs.pop("temperature", None)
            resp = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]

        if resp.choices and resp.choices[0].message:
            return strip_thinking_blocks((resp.choices[0].message.content or "").strip())
        return ""

    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        embed_model = self._default_embed_model
        if not embed_model:
            raise ProviderBadRequestError(
                f"当前向量化服务商（{self.provider_id}）未指定 Embedding 模型名，请在 API Key 设置中填写。"
            )

        all_vectors: list[list[float]] = []
        total = len(texts)
        batch_size = max(1, self.cfg.embed_batch_size)
        if progress_cb is not None:
            progress_cb(0, total)

        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            vectors = await self._embed_batch_with_retry(batch, embed_model)
            all_vectors.extend(vectors)
            if progress_cb is not None:
                progress_cb(len(all_vectors), total)
            if start + batch_size < total and self.cfg.embed_request_interval_sec > 0:
                await asyncio.sleep(self.cfg.embed_request_interval_sec)

        return all_vectors

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self.embed_texts([query], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    async def _embed_batch_with_retry(
        self,
        batch: list[str],
        embed_model: str,
    ) -> list[list[float]]:
        client = self._get_client()
        delay = 1.5
        last_exc: Exception | None = None

        for attempt in range(1, self.cfg.embed_max_retries + 1):
            try:
                if not self._omit_dimensions:
                    try:
                        resp = await client.embeddings.create(
                            model=embed_model,
                            input=batch,
                            dimensions=self.cfg.embedding_dim,
                        )
                    except BadRequestError as exc:
                        err_low = str(exc).lower()
                        model_low = embed_model.lower()
                        is_dim_unsupported = "dimension" in err_low or any(
                            tag in model_low for tag in ("bge-", "mxbai-")
                        )
                        if not is_dim_unsupported:
                            raise ProviderBadRequestError(
                                f"向量化请求参数被拒绝（{self.embedding_signature}）：{sanitize_error_message(exc)}"
                            ) from exc
                        # Fixed-1024 BGE-M3 / Ollama endpoints reject explicit `dimensions` param
                        self._omit_dimensions = True
                        resp = await client.embeddings.create(
                            model=embed_model,
                            input=batch,
                        )
                else:
                    resp = await client.embeddings.create(
                        model=embed_model,
                        input=batch,
                    )

                ordered = sorted(resp.data, key=lambda d: d.index)
                vectors = [list(item.embedding) for item in ordered]
                return validate_embedding_vectors(
                    vectors,
                    expected_dim=self.cfg.embedding_dim,
                    signature=self.embedding_signature,
                )
            except (ValueError, ProviderBadRequestError):
                raise
            except (AuthenticationError, PermissionDeniedError) as exc:
                raise ProviderAuthError(
                    f"向量化服务商 API Key 验证失败（{self.provider_id}）：{sanitize_error_message(exc)}"
                ) from exc
            except (BadRequestError, NotFoundError, UnprocessableEntityError) as exc:
                raise ProviderBadRequestError(
                    f"向量化请求或模型无效（{self.embedding_signature}）：{sanitize_error_message(exc)}"
                ) from exc
            except Exception as exc:
                last_exc = exc
                if attempt >= self.cfg.embed_max_retries:
                    break
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)

        if isinstance(last_exc, RateLimitError):
            raise ProviderRateLimitError(
                f"向量化触发频率或额度限制（{self.embedding_signature}）：{sanitize_error_message(last_exc)}"
            ) from last_exc
        raise ProviderUpstreamError(
            f"Embedding ({self.embedding_signature}) failed after {self.cfg.embed_max_retries} attempts: {sanitize_error_message(last_exc)}"
        ) from last_exc
