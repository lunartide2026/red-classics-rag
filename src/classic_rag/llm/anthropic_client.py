"""Anthropic Claude native async client powered by the official anthropic SDK."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from typing import Any

from anthropic import AsyncAnthropic, BadRequestError

from classic_rag.config import Settings
from classic_rag.config import settings as default_settings
from classic_rag.llm.base import (
    COMPACT_SYSTEM_PROMPT,
    REWRITE_SYSTEM_PROMPT,
    ChatModelOption,
    ProviderAuthError,
    ProviderBadRequestError,
    RewriteResult,
    StreamEvent,
    TokenUsage,
    estimate_tokens_heuristic,
    format_compact_prompt,
    format_rewrite_prompt,
    get_shared_async_http_client,
    infer_context_window_for_model,
    parse_rewrite_json,
    sanitize_error_message,
    unwrap_provider_error,
    validate_custom_base_url,
)

logger = logging.getLogger(__name__)

_FALLBACK_CLAUDE_MODELS: tuple[tuple[str, str], ...] = (
    ("claude-sonnet-4-20250514", "Claude Sonnet 4"),
    ("claude-opus-4-20250514", "Claude Opus 4"),
    ("claude-3-7-sonnet-20250219", "Claude 3.7 Sonnet"),
    ("claude-3-5-sonnet-20241022", "Claude 3.5 Sonnet"),
    ("claude-3-5-haiku-20241022", "Claude 3.5 Haiku"),
)

_CLAUDE_EFFORTS = ["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"]

_THINKING_BUDGETS = {
    "LOW": 1024,
    "MEDIUM": 4096,
    "HIGH": 8192,
    "XHIGH": 12288,
}


def _supports_extended_thinking(model_id: str) -> bool:
    lower = (model_id or "").lower()
    return any(tag in lower for tag in ("claude-sonnet-4", "claude-opus-4", "claude-3-7", "claude-4"))


def _build_anthropic_messages(
    history: list[dict[str, str]],
    current_user_prompt: str,
) -> list[dict[str, str]]:
    """Build strictly alternating user/assistant messages required by Anthropic Messages API."""
    msgs: list[dict[str, str]] = []
    for item in history:
        role = "assistant" if item.get("role") == "assistant" else "user"
        text = (item.get("content") or "").strip()
        if not text:
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + text
        else:
            msgs.append({"role": role, "content": text})

    if msgs and msgs[-1]["role"] == "user":
        msgs[-1]["content"] += "\n\n" + current_user_prompt
    else:
        msgs.append({"role": "user", "content": current_user_prompt})

    # Anthropic requires the conversation to begin with a user turn
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


class AnthropicClient:
    """Implements ChatProvider via official anthropic.AsyncAnthropic SDK."""

    provider_id: str = "anthropic"

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "",
        default_chat_model: str = "claude-sonnet-4-20250514",
        cfg: Settings | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self._api_key = (api_key or "").strip()
        self._base_url = (base_url or "https://api.anthropic.com").strip().rstrip("/")
        self._default_chat_model = (default_chat_model or "claude-sonnet-4-20250514").strip()
        self._injected_http_client = http_client
        self._client: AsyncAnthropic | None = None

    def validate_credentials(self) -> None:
        if not self._api_key:
            raise ProviderAuthError("未配置 Anthropic Claude API Key。请在右上角 API Key 设置中填写。")
        self._base_url = validate_custom_base_url(
            self._base_url,
            provider_id=self.provider_id,
            allow_local_ollama=self.cfg.allow_local_ollama,
            allow_private_base_url=self.cfg.allow_private_base_url,
        )

    def _get_client(self) -> AsyncAnthropic:
        self.validate_credentials()
        if self._client is None:
            if self._injected_http_client is not None:
                self._client = AsyncAnthropic(
                    api_key=self._api_key,
                    base_url=self._base_url,
                    http_client=self._injected_http_client,
                    max_retries=1,
                )
            else:
                proxy = (self.cfg.https_proxy or self.cfg.http_proxy or "").strip() or None
                http_client = get_shared_async_http_client(
                    proxy=proxy,
                    allow_local_ollama=self.cfg.allow_local_ollama,
                    allow_private_base_url=self.cfg.allow_private_base_url,
                )
                self._client = AsyncAnthropic(
                    api_key=self._api_key,
                    base_url=self._base_url,
                    http_client=http_client,
                    max_retries=1,
                )
        return self._client

    def _resolve_chat_model(self, model_override: str | None) -> str:
        return (model_override or self._default_chat_model).strip() or "claude-sonnet-4-20250514"

    async def get_context_window_limit(self, model_override: str | None = None) -> int:
        if self.cfg.context_window_limit and self.cfg.context_window_limit > 0:
            return self.cfg.context_window_limit
        model = self._resolve_chat_model(model_override)
        return infer_context_window_for_model(model, provider_id=self.provider_id)

    async def list_chat_models(self) -> list[ChatModelOption]:
        client = self._get_client()
        options: list[ChatModelOption] = []
        try:
            page = await client.models.list(limit=50)
            for m in getattr(page, "data", []) or []:
                mid = str(getattr(m, "id", "") or "").strip()
                if not mid:
                    continue
                dname = str(getattr(m, "display_name", "") or mid).strip()
                options.append(
                    ChatModelOption(
                        id=mid,
                        display_name=dname,
                        input_token_limit=infer_context_window_for_model(
                            mid, provider_id=self.provider_id
                        ),
                        supported_efforts=list(_CLAUDE_EFFORTS)
                        if _supports_extended_thinking(mid)
                        else [],
                    )
                )
        except (ProviderBadRequestError, ProviderAuthError):
            raise
        except Exception as exc:
            unwrapped = unwrap_provider_error(exc)
            if isinstance(unwrapped, (ProviderBadRequestError, ProviderAuthError)):
                raise unwrapped from exc
            # Only fall back to built-in list when a third-party proxy lacks /v1/models (404/405)
            status = getattr(exc, "status_code", None)
            if status not in (404, 405):
                raise
            logger.warning("Anthropic models.list fallback triggered: %s", sanitize_error_message(exc))

        if not options:
            for mid, dname in _FALLBACK_CLAUDE_MODELS:
                options.append(
                    ChatModelOption(
                        id=mid,
                        display_name=dname,
                        input_token_limit=infer_context_window_for_model(
                            mid, provider_id=self.provider_id
                        ),
                        supported_efforts=list(_CLAUDE_EFFORTS)
                        if _supports_extended_thinking(mid)
                        else [],
                    )
                )
        return options

    async def count_chat_tokens(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        model_override: str | None = None,
    ) -> int:
        if not history:
            return estimate_tokens_heuristic(system_prompt, history)
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        msgs = []
        for item in history:
            role = "assistant" if item.get("role") == "assistant" else "user"
            txt = (item.get("content") or "").strip()
            if txt:
                if msgs and msgs[-1]["role"] == role:
                    msgs[-1]["content"] += "\n\n" + txt
                else:
                    msgs.append({"role": role, "content": txt})
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        if not msgs:
            return estimate_tokens_heuristic(system_prompt, history)
        try:
            res = await client.messages.count_tokens(
                model=model,
                system=system_prompt,
                messages=msgs,  # type: ignore[arg-type]
            )
            return int(getattr(res, "input_tokens", 0) or 0)
        except Exception:
            return estimate_tokens_heuristic(system_prompt, history)

    async def rewrite_query(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> RewriteResult:
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        prompt = format_rewrite_prompt(question, history)
        resp = await client.messages.create(
            model=model,
            max_tokens=512,
            system=REWRITE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = "".join(
            getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
        ).strip()
        return parse_rewrite_json(raw_text, fallback_question=question)

    def _thinking_kwargs(self, model: str, thinking_level: str | None) -> dict[str, object]:
        effective = (
            self.cfg.chat_thinking_level if thinking_level is None else thinking_level
        )
        level = (effective or "").strip().upper()
        if (
            not level
            or level in ("NONE", "OFF", "DISABLE", "DISABLED", "MINIMAL")
            or not _supports_extended_thinking(model)
        ):
            return {"max_tokens": 8192}
        budget = _THINKING_BUDGETS.get(level, 4096)
        return {
            "max_tokens": budget + 4096,
            "thinking": {"type": "enabled", "budget_tokens": budget},
        }

    async def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
        thinking_level_override: str | None = None,
    ) -> str:
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        extra = self._thinking_kwargs(model, thinking_level_override)
        try:
            resp = await client.messages.create(
                model=model,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                **extra,  # type: ignore[arg-type]
            )
        except BadRequestError:
            resp = await client.messages.create(
                model=model,
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        return "".join(
            getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
        ).strip()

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
        messages = _build_anthropic_messages(history, current_user_prompt)
        extra = self._thinking_kwargs(model, thinking_level_override)

        async def _consume(req_kwargs: dict[str, object]) -> AsyncGenerator[StreamEvent, None]:
            async with client.messages.stream(
                model=model,
                system=system_prompt,
                messages=messages,  # type: ignore[arg-type]
                **req_kwargs,  # type: ignore[arg-type]
            ) as stream:
                async for text in stream.text_stream:
                    if text:
                        yield StreamEvent(text=text)
                final_msg = await stream.get_final_message()
                u = getattr(final_msg, "usage", None)
                if u is not None:
                    input_toks = int(getattr(u, "input_tokens", 0) or 0)
                    cache_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
                    cache_create = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
                    out_toks = int(getattr(u, "output_tokens", 0) or 0)
                    yield StreamEvent(
                        usage=TokenUsage(
                            prompt_tokens=input_toks + cache_read + cache_create,
                            cached_tokens=cache_read,
                            output_tokens=out_toks,
                        )
                    )

        try:
            async for ev in _consume(extra):
                yield ev
        except BadRequestError:
            if "thinking" in extra:
                async for ev in _consume({"max_tokens": 4096}):
                    yield ev
            else:
                raise

    async def compact_history(
        self,
        existing_summary: str | None,
        messages_to_compact: list[dict[str, str]],
        model_override: str | None = None,
    ) -> str:
        client = self._get_client()
        model = self._resolve_chat_model(model_override)
        prompt = format_compact_prompt(existing_summary, messages_to_compact)
        resp = await client.messages.create(
            model=model,
            max_tokens=1536,
            system=COMPACT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
        ).strip()
