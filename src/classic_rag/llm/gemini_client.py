"""Google Gemini async client powered by google-genai SDK.

Handles:
1. Per-request BYOK API key override (never persisted on server) & non-polluting per-client HTTP proxy
2. Dynamic chat model listing & context window auto-discovery (models.get().input_token_limit)
3. Adaptive thinking config across Gemini 4/3 (thinking_level), Gemini 2.5 (thinking_budget), and Gemma
4. Context-aware Query Rewrite, Embeddings, multi-turn streaming chat, and compaction
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from typing import ClassVar

from google import genai
from google.genai import types

from classic_rag.config import Settings
from classic_rag.config import settings as default_settings
from classic_rag.llm.base import (
    COMPACT_SYSTEM_PROMPT,
    DEFAULT_FALLBACK_CONTEXT_WINDOW,
    DEFAULT_GEMINI_MAX_VECTOR_DISTANCE,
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
    infer_context_window_for_model,
    parse_rewrite_json,
    sanitize_error_message,
    validate_embedding_vectors,
)

logger = logging.getLogger(__name__)

_EXCLUDED_MODEL_SUBSTRINGS = (
    "embedding",
    "image",
    "nano-banana",
    "lyria",
    "tts",
    "omni",
    "deep-research",
    "antigravity",
    "argon",
)

_PRIORITY_MODEL_ORDER = [
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-helium",
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

_EFFORT_TO_BUDGET_25 = {
    "MINIMAL": 0,
    "LOW": 1024,
    "MEDIUM": 4096,
    "HIGH": 8192,
    "XHIGH": 16384,
}


def supported_efforts_for_model(model_name: str) -> list[str]:
    lower = model_name.lower()
    if lower.startswith("gemma"):
        return []
    if "2.5" in lower:
        return ["LOW", "MEDIUM", "HIGH"]
    return ["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"]


def is_supported_chat_model(model_id: str, supported_actions: list[str] | None = None) -> bool:
    lower = model_id.lower()
    if any(bad in lower for bad in _EXCLUDED_MODEL_SUBSTRINGS):
        return False
    if supported_actions is not None and "generateContent" not in supported_actions:
        return False
    return lower.startswith(("gemini-", "gemma-"))


_THINKING_DISABLED_VALUES = frozenset({"", "NONE", "OFF", "DISABLE", "DISABLED"})


def build_thinking_config(
    thinking_level: str | None = None,
    thinking_budget: int | None = None,
    model_name: str = "",
) -> types.ThinkingConfig | None:
    """Build ThinkingConfig adapting across Gemini 4/3 (thinking_level), Gemini 2.5 (thinking_budget), and Gemma."""
    lower = model_name.lower()
    if lower.startswith("gemma"):
        return None

    if thinking_level is not None and thinking_level.strip().upper() in _THINKING_DISABLED_VALUES:
        return None

    level = (thinking_level or "").strip().upper()

    if "2.5" in lower:
        if thinking_budget is not None:
            return types.ThinkingConfig(thinking_budget=thinking_budget)
        if level:
            budget = _EFFORT_TO_BUDGET_25.get(level, 4096)
            if "pro" in lower and budget < 128:
                budget = 128
            return types.ThinkingConfig(thinking_budget=budget)
        return None

    if level:
        return types.ThinkingConfig(thinking_level=level)
    if thinking_budget is not None:
        return types.ThinkingConfig(thinking_budget=thinking_budget)
    return None


def build_chat_contents(
    history: list[dict[str, str]],
    current_user_prompt: str,
) -> list[types.Content]:
    """Build prefix-cache-friendly multi-turn contents with guaranteed role alternation."""
    contents: list[types.Content] = []
    for item in history:
        role = "model" if item["role"] == "assistant" else "user"
        text = item.get("content", "").strip()
        if not text:
            continue
        if contents and contents[-1].role == role:
            contents[-1].parts.append(types.Part.from_text(text=text))
        else:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    if contents and contents[-1].role == "user":
        contents[-1].parts.append(types.Part.from_text(text=current_user_prompt))
    else:
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=current_user_prompt)]))
    return contents


def build_token_count_contents(
    system_prompt: str,
    history: list[dict[str, str]],
) -> list[types.Content]:
    """Build strictly alternating Content list for Gemini Developer API count_tokens."""
    contents: list[types.Content] = []
    for item in history:
        role = "model" if item["role"] == "assistant" else "user"
        text = item.get("content", "").strip()
        if not text:
            continue
        if contents and contents[-1].role == role:
            contents[-1].parts.append(types.Part.from_text(text=text))
        else:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    sys_text = system_prompt.strip()
    if sys_text:
        sys_part = types.Part.from_text(text=sys_text)
        if contents and contents[0].role == "user":
            contents[0].parts.insert(0, sys_part)
        else:
            contents.insert(0, types.Content(role="user", parts=[sys_part]))
    return contents


def has_valid_server_key(cfg: Settings | None = None) -> bool:
    c = cfg or default_settings
    key = (c.gemini_api_key or "").strip()
    if not key and (c.chat_provider or "gemini").strip().lower() == "gemini":
        key = (c.chat_api_key or "").strip()
    return bool(key and key != "your_gemini_api_key_here")


class GeminiClient:
    provider_id: str = "gemini"
    _context_limit_cache: ClassVar[dict[str, int]] = {}

    def __init__(
        self,
        cfg: Settings | None = None,
        api_key_override: str | None = None,
        embedding_model_override: str | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self._api_key_override = (api_key_override or "").strip() or None
        self._embedding_model_override = (embedding_model_override or "").strip() or None
        self._client: genai.Client | None = None

    @property
    def embedding_model_name(self) -> str:
        return self._embedding_model_override or self.cfg.embedding_model

    @property
    def embedding_signature(self) -> str:
        return f"gemini:{self.embedding_model_name.removeprefix('models/')}"

    @property
    def recommended_max_vector_distance(self) -> float:
        if self.cfg.max_vector_distance is not None:
            return self.cfg.max_vector_distance
        return DEFAULT_GEMINI_MAX_VECTOR_DISTANCE

    def validate_credentials(self) -> None:
        self._resolve_api_key()

    def _build_http_options(self) -> types.HttpOptions | None:
        proxy = (self.cfg.https_proxy or self.cfg.http_proxy or "").strip()
        if not proxy:
            return None
        return types.HttpOptions(
            client_args={"proxy": proxy},
            async_client_args={"proxy": proxy},
        )

    def _resolve_api_key(self) -> str:
        fallback_chat_key = (
            (self.cfg.chat_api_key or "").strip()
            if (self.cfg.chat_provider or "gemini").strip().lower() == "gemini"
            else ""
        )
        key = self._api_key_override or (self.cfg.gemini_api_key or "").strip() or fallback_chat_key
        if not key or key == "your_gemini_api_key_here":
            raise ProviderAuthError(
                "未配置 Gemini API Key。请在右上角 API Key 设置中填入你的密钥，或在服务端 .env 中配置 GEMINI_API_KEY。"
            )
        return key

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            http_opts = self._build_http_options()
            if http_opts is not None:
                self._client = genai.Client(api_key=self._resolve_api_key(), http_options=http_opts)
            else:
                self._client = genai.Client(api_key=self._resolve_api_key())
        return self._client

    async def get_context_window_limit(self, model_override: str | None = None) -> int:
        """Resolve context window limit: .env override -> API models.get() (cached) -> model-family inference."""
        if self.cfg.context_window_limit and self.cfg.context_window_limit > 0:
            return self.cfg.context_window_limit

        model_name = (model_override or self.cfg.chat_model).strip()
        if model_name in self._context_limit_cache:
            return self._context_limit_cache[model_name]

        try:
            self._resolve_api_key()
        except ProviderAuthError:
            return infer_context_window_for_model(model_name, provider_id="gemini")

        try:
            info = await self.client.aio.models.get(model=model_name)
            limit = getattr(info, "input_token_limit", None)
            if isinstance(limit, int) and limit > 0:
                self._context_limit_cache[model_name] = limit
                return limit
        except Exception as exc:
            logger.warning(
                "Failed to query context window for %s: %s",
                model_name,
                sanitize_error_message(exc),
            )

        return infer_context_window_for_model(model_name, provider_id="gemini")

    async def list_chat_models(self) -> list[ChatModelOption]:
        """List available chat-capable Gemini models with their real input_token_limit & efforts."""
        pager = await self.client.aio.models.list()
        options: list[ChatModelOption] = []
        seen: set[str] = set()

        async for m in pager:
            raw_name = getattr(m, "name", "") or ""
            model_id = raw_name.removeprefix("models/").strip()
            if not model_id or model_id in seen:
                continue
            actions = getattr(m, "supported_actions", None)
            if not is_supported_chat_model(model_id, actions):
                continue
            seen.add(model_id)
            limit = getattr(m, "input_token_limit", None)
            in_limit = limit if isinstance(limit, int) and limit > 0 else DEFAULT_FALLBACK_CONTEXT_WINDOW
            self._context_limit_cache[model_id] = in_limit
            display_name = (getattr(m, "display_name", "") or model_id).strip()
            options.append(
                ChatModelOption(
                    id=model_id,
                    display_name=display_name,
                    input_token_limit=in_limit,
                    supported_efforts=supported_efforts_for_model(model_id),
                )
            )

        priority_map = {name: idx for idx, name in enumerate(_PRIORITY_MODEL_ORDER)}
        options.sort(key=lambda o: (priority_map.get(o.id, 999), o.id))
        return options

    async def count_chat_tokens(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        model_override: str | None = None,
    ) -> int:
        """Count exact tokens for current system prompt + active history after compaction."""
        model_name = (model_override or self.cfg.chat_model).strip()
        contents = build_token_count_contents(system_prompt, history)
        if not contents:
            return 0
        try:
            resp = await self.client.aio.models.count_tokens(
                model=model_name,
                contents=contents,
            )
            return int(resp.total_tokens or 0)
        except Exception:
            return estimate_tokens_heuristic(system_prompt, history)

    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """Embed texts in batches with backoff retry for rate limits."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        total = len(texts)
        batch_size = max(1, self.cfg.embed_batch_size)

        if progress_cb is not None:
            progress_cb(0, total)

        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            vectors = await self._embed_batch_with_retry(batch, task_type=task_type)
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
        task_type: str,
    ) -> list[list[float]]:
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.cfg.embedding_dim,
        )
        delay = 1.5
        last_exc: Exception | None = None
        for attempt in range(1, self.cfg.embed_max_retries + 1):
            try:
                response = await self.client.aio.models.embed_content(
                    model=self.embedding_model_name,
                    contents=batch,
                    config=config,
                )
                vectors = [list(emb.values) for emb in response.embeddings]
                return validate_embedding_vectors(
                    vectors,
                    expected_dim=self.cfg.embedding_dim,
                    signature=self.embedding_signature,
                )
            except ProviderBadRequestError:
                raise
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                msg_low = str(exc).lower()
                if status in (401, 403) or "api_key_invalid" in msg_low or "api key not valid" in msg_low:
                    raise ProviderAuthError(f"Gemini API Key 无效或无权访问：{sanitize_error_message(exc)}") from exc
                if status in (400, 404, 422) or "invalid_argument" in msg_low or "not_found" in msg_low:
                    raise ProviderBadRequestError(
                        f"Gemini 向量化请求参数或模型无效（{self.embedding_signature}）：{sanitize_error_message(exc)}"
                    ) from exc
                if attempt >= self.cfg.embed_max_retries:
                    break
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)
        if last_exc is not None:
            status = getattr(last_exc, "code", None) or getattr(last_exc, "status_code", None)
            if status == 429 or "resource_exhausted" in str(last_exc).lower():
                raise ProviderRateLimitError(
                    f"Gemini 向量化触发限流，重试 {self.cfg.embed_max_retries} 次仍失败：{sanitize_error_message(last_exc)}"
                ) from last_exc
        raise ProviderUpstreamError(
            f"Embedding failed after {self.cfg.embed_max_retries} attempts: {sanitize_error_message(last_exc)}"
        ) from last_exc

    async def rewrite_query(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> RewriteResult:
        """Translate modern question (resolving multi-turn references) into classical theory terms."""
        rewrite_model = (model_override or self.cfg.rewrite_model).strip()
        thinking = build_thinking_config(
            thinking_level=self.cfg.rewrite_thinking_level,
            thinking_budget=self.cfg.rewrite_thinking_budget,
            model_name=rewrite_model,
        )
        config = types.GenerateContentConfig(
            system_instruction=REWRITE_SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
            thinking_config=thinking,
        )
        prompt = format_rewrite_prompt(question, history)

        response = await self.client.aio.models.generate_content(
            model=rewrite_model,
            contents=prompt,
            config=config,
        )
        raw_text = (response.text or "").strip()
        return self._parse_rewrite_json(raw_text, fallback_question=question)

    @staticmethod
    def _parse_rewrite_json(raw_text: str, fallback_question: str) -> RewriteResult:
        return parse_rewrite_json(raw_text, fallback_question=fallback_question)

    async def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
        thinking_level_override: str | None = None,
    ) -> str:
        model_name = (model_override or self.cfg.chat_model).strip()
        effective_level = (
            self.cfg.chat_thinking_level
            if thinking_level_override is None
            else thinking_level_override
        )
        thinking = build_thinking_config(
            thinking_level=effective_level,
            thinking_budget=self.cfg.chat_thinking_budget if thinking_level_override is None else None,
            model_name=model_name,
        )
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
            thinking_config=thinking,
        )
        response = await self.client.aio.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=config,
        )
        return (response.text or "").strip()

    async def stream_answer(
        self, system_prompt: str, user_prompt: str
    ) -> AsyncGenerator[str, None]:
        async for ev in self.stream_chat(system_prompt, [], user_prompt):
            if ev.text:
                yield ev.text

    async def stream_chat(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        current_user_prompt: str,
        model_override: str | None = None,
        thinking_level_override: str | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Multi-turn streaming chat yielding text deltas and final real usage_metadata."""
        model_name = (model_override or self.cfg.chat_model).strip()
        effective_level = (
            self.cfg.chat_thinking_level
            if thinking_level_override is None
            else thinking_level_override
        )
        thinking = build_thinking_config(
            thinking_level=effective_level,
            thinking_budget=self.cfg.chat_thinking_budget if thinking_level_override is None else None,
            model_name=model_name,
        )
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
            thinking_config=thinking,
        )
        contents = build_chat_contents(history, current_user_prompt)
        stream = await self.client.aio.models.generate_content_stream(
            model=model_name,
            contents=contents,
            config=config,
        )
        latest_usage: TokenUsage | None = None
        async for chunk in stream:
            if chunk.usage_metadata:
                latest_usage = TokenUsage(
                    prompt_tokens=int(chunk.usage_metadata.prompt_token_count or 0),
                    cached_tokens=int(chunk.usage_metadata.cached_content_token_count or 0),
                    output_tokens=int(chunk.usage_metadata.candidates_token_count or 0),
                )
            if chunk.text:
                yield StreamEvent(text=chunk.text)
        if latest_usage is not None:
            yield StreamEvent(usage=latest_usage)

    async def compact_history(
        self,
        existing_summary: str | None,
        messages_to_compact: list[dict[str, str]],
        model_override: str | None = None,
    ) -> str:
        """Compress earlier conversation turns (+ optional old summary) into a concise summary."""
        compact_model = (model_override or self.cfg.rewrite_model).strip()
        thinking = build_thinking_config(
            thinking_level=self.cfg.rewrite_thinking_level,
            thinking_budget=self.cfg.rewrite_thinking_budget,
            model_name=compact_model,
        )
        config = types.GenerateContentConfig(
            system_instruction=COMPACT_SYSTEM_PROMPT,
            temperature=0.1,
            thinking_config=thinking,
        )
        prompt = format_compact_prompt(existing_summary, messages_to_compact)

        response = await self.client.aio.models.generate_content(
            model=compact_model,
            contents=prompt,
            config=config,
        )
        return (response.text or "").strip()

    def list_available_models(self) -> list[str]:
        return sorted(m.name for m in self.client.models.list())
