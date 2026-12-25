"""End-to-end RAG orchestrator supporting single-turn, persistent multi-turn chat, and compaction."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from classic_rag.config import Settings
from classic_rag.config import settings as default_settings
from classic_rag.db.models import Conversation, Message
from classic_rag.ingest.pipeline import assert_embedding_space_compatible
from classic_rag.ingest.tokenizer import ChineseTokenizer, get_chinese_tokenizer
from classic_rag.llm.base import (
    DEFAULT_GEMINI_MAX_VECTOR_DISTANCE,
    ChatProvider,
    EmbeddingProvider,
    ProviderUpstreamError,
    RewriteResult,
    TokenUsage,
    estimate_tokens_heuristic,
    get_provider_preset,
)
from classic_rag.llm.factory import (
    ProviderSelection,
    build_embedding_provider,
    provider_selection_from_settings,
    resolve_providers,
)
from classic_rag.rag.prompts import (
    ANSWER_SYSTEM_PROMPT,
    REFUSAL_MESSAGE,
    build_system_prompt,
    build_user_prompt,
)
from classic_rag.rag.retriever import HybridRetriever, RetrievedChunk, SearchFilters
from classic_rag.rag.verifier import (
    CitationCheckResult,
    extract_raw_texts_from_sources,
    verify_citations,
)


@dataclass
class RagAnswer:
    question: str
    answer: str
    refused: bool
    rewrite: RewriteResult
    chunks: list[RetrievedChunk] = field(default_factory=list)
    citation_check: CitationCheckResult = field(default_factory=lambda: CitationCheckResult(passed=True))


def serialize_chunk(c: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": c.chunk_id,
        "citation": c.citation_label,
        "author": c.author,
        "book_name": c.book_name,
        "article_title": c.article_title,
        "written_year": c.written_year,
        "source_tier": c.source_tier,
        "source_url": c.source_url,
        "rrf_score": round(c.rrf_score, 5),
        "vector_distance": round(c.vector_distance, 4) if c.vector_distance is not None else None,
        "raw_content": c.raw_content,
    }


def _detect_refusal(text: str) -> bool:
    markers = ("未检索到相关原文依据", "未检索到能够支撑该问题", "无法证实或作答", "无法脱离文献库")
    return any(m in text for m in markers)


class RagEngine:
    def __init__(
        self,
        gemini: ChatProvider | None = None,
        retriever: HybridRetriever | None = None,
        tokenizer: ChineseTokenizer | None = None,
        cfg: Settings | None = None,
        *,
        llm: ChatProvider | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        explicit_llm = llm or gemini
        if explicit_llm is not None:
            primary_llm = explicit_llm
            default_embedder: EmbeddingProvider | None = None
        else:
            primary_llm, default_embedder = resolve_providers(
                provider_selection_from_settings(self.cfg),
                cfg=self.cfg,
            )

        self.llm: ChatProvider = primary_llm

        if embedder is not None:
            self.embedder: EmbeddingProvider = embedder
        elif default_embedder is not None:
            self.embedder = default_embedder
        else:
            llm_pid = getattr(primary_llm, "provider_id", "") or ""
            preset = get_provider_preset(llm_pid)
            if isinstance(primary_llm, EmbeddingProvider) and (
                preset is None or preset.supports_embedding
            ):
                self.embedder = primary_llm
            else:
                base_sel = provider_selection_from_settings(self.cfg)
                if llm_pid and llm_pid != base_sel.chat_provider:
                    keep_explicit_ep = base_sel.embed_provider not in ("", "same")
                    base_sel = ProviderSelection(
                        chat_provider=llm_pid,
                        embed_provider=base_sel.embed_provider if keep_explicit_ep else "same",
                        embed_api_key=base_sel.embed_api_key if keep_explicit_ep else "",
                        embed_base_url=base_sel.embed_base_url if keep_explicit_ep else "",
                        embed_model=base_sel.embed_model if keep_explicit_ep else "",
                    )
                self.embedder = build_embedding_provider(
                    base_sel,
                    chat_provider=primary_llm,
                    cfg=self.cfg,
                )

        self.retriever = retriever or HybridRetriever(self.cfg)
        self.tokenizer = tokenizer or get_chinese_tokenizer(
            user_dict_path=self.cfg.user_dict_path,
            stopwords_path=self.cfg.stopwords_path,
        )

    @property
    def gemini(self) -> ChatProvider:
        """Backward-compatible alias pointing directly to `self.llm`."""
        return self.llm

    @gemini.setter
    def gemini(self, value: ChatProvider) -> None:
        self.llm = value

    def is_no_hit(self, chunks: list[RetrievedChunk]) -> bool:
        """Gate pre-LLM relevance using cosine distance (primary) and RRF score."""
        if not chunks:
            return True
        fallback_dist = (
            self.cfg.max_vector_distance
            if self.cfg.max_vector_distance is not None
            else DEFAULT_GEMINI_MAX_VECTOR_DISTANCE
        )
        max_dist = getattr(
            self.embedder,
            "recommended_max_vector_distance",
            fallback_dist,
        )
        distances = [c.vector_distance for c in chunks if c.vector_distance is not None]
        if distances and min(distances) > max_dist:
            return True
        return chunks[0].rrf_score < self.cfg.min_rrf_score

    async def retrieve(
        self,
        session: AsyncSession,
        question: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        history: list[dict[str, str]] | None = None,
        chat_model: str | None = None,
    ) -> tuple[RewriteResult, list[RetrievedChunk]]:
        await assert_embedding_space_compatible(session, self.embedder)
        if chat_model is not None:
            rewrite = await self.llm.rewrite_query(
                question,
                history=history,
                model_override=chat_model,
            )
        else:
            rewrite = await self.llm.rewrite_query(question, history=history)
        embed_input = rewrite.rewritten_query or question
        query_vec = await self.embedder.embed_query(embed_input)
        tsquery = self.tokenizer.build_tsquery(rewrite.keywords, fallback_query=embed_input)
        chunks = await self.retriever.search(
            session=session,
            query_embedding=query_vec,
            tsquery=tsquery,
            filters=filters,
            top_k=top_k,
        )
        return rewrite, chunks

    async def ask(
        self,
        session: AsyncSession,
        question: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        chat_model: str | None = None,
        thinking_level: str | None = None,
    ) -> RagAnswer:
        rewrite, chunks = await self.retrieve(
            session, question, filters=filters, top_k=top_k, chat_model=chat_model
        )

        if self.is_no_hit(chunks):
            return RagAnswer(
                question=question,
                answer=REFUSAL_MESSAGE,
                refused=True,
                rewrite=rewrite,
                chunks=[],
                citation_check=CitationCheckResult(passed=True),
            )

        retry_feedback: str | None = None
        answer = ""
        check = CitationCheckResult(passed=True)

        for attempt in range(self.cfg.max_verification_retries + 1):
            user_prompt = build_user_prompt(question, chunks, retry_feedback=retry_feedback)
            answer = await self.llm.generate_answer(
                ANSWER_SYSTEM_PROMPT,
                user_prompt,
                model_override=chat_model,
                thinking_level_override=thinking_level,
            )
            check = verify_citations(answer, chunks)
            if check.passed or attempt >= self.cfg.max_verification_retries:
                break
            bad_list = "\n".join(f"- “{q}”" for q in check.unverified_quotes)
            retry_feedback = f"以下引号内容在召回原文切片中未找到，请删除或替换为真实原文：\n{bad_list}"

        refused = _detect_refusal(answer)
        return RagAnswer(
            question=question,
            answer=answer,
            refused=refused,
            rewrite=rewrite,
            chunks=chunks,
            citation_check=check,
        )

    async def ask_stream(
        self,
        session: AsyncSession,
        question: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        chat_model: str | None = None,
        thinking_level: str | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Legacy stateless SSE endpoint kept for backward compatibility."""
        rewrite, chunks = await self.retrieve(
            session, question, filters=filters, top_k=top_k, chat_model=chat_model
        )
        # Release pooled DB connection immediately before streaming tokens from external LLM
        await session.rollback()
        no_hit = self.is_no_hit(chunks)
        effective_chunks = [] if no_hit else chunks
        serialized_sources = [serialize_chunk(c) for c in effective_chunks]

        yield {
            "event": "context",
            "data": {
                "rewrite": {
                    "keywords": rewrite.keywords,
                    "rewritten_query": rewrite.rewritten_query,
                },
                "sources": serialized_sources,
            },
        }

        if no_hit:
            yield {"event": "delta", "data": {"text": REFUSAL_MESSAGE}}
            yield {
                "event": "done",
                "data": {"refused": True, "citation_verified": True, "unverified_quotes": []},
            }
            return

        user_prompt = build_user_prompt(question, effective_chunks)
        full_parts: list[str] = []
        usage = TokenUsage()
        async for ev in self.llm.stream_chat(
            ANSWER_SYSTEM_PROMPT,
            [],
            user_prompt,
            model_override=chat_model,
            thinking_level_override=thinking_level,
        ):
            if ev.text:
                full_parts.append(ev.text)
                yield {"event": "delta", "data": {"text": ev.text}}
            if ev.usage is not None:
                usage = ev.usage

        full_text = "".join(full_parts)
        check = verify_citations(full_text, effective_chunks)
        context_limit = await self.llm.get_context_window_limit(model_override=chat_model)
        prompt_toks = usage.prompt_tokens
        if prompt_toks <= 0:
            prompt_toks = await self.llm.count_chat_tokens(
                ANSWER_SYSTEM_PROMPT,
                [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": full_text}],
                model_override=chat_model,
            )
        yield {
            "event": "done",
            "data": {
                "refused": _detect_refusal(full_text),
                "citation_verified": check.passed,
                "unverified_quotes": check.unverified_quotes,
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "cached_tokens": usage.cached_tokens,
                    "context_window_limit": context_limit,
                },
            },
        }

    async def chat_stream(
        self,
        session: AsyncSession,
        conversation: Conversation,
        question: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        chat_model: str | None = None,
        thinking_level: str | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Multi-turn persistent SSE chat using short read/write DB transactions (zero idle-in-tx streaming)."""
        conv_id = conversation.id
        conv_title = conversation.title
        conv_summary = conversation.summary
        boundary = conversation.compacted_before_msg_id or 0
        init_prompt_tokens = conversation.last_prompt_tokens
        init_cached_tokens = conversation.last_cached_tokens

        stmt = (
            select(Message)
            .where(Message.conversation_id == conv_id)
            .order_by(Message.id.asc())
        )
        all_messages = list((await session.scalars(stmt)).all())

        active_history = [
            {"role": m.role, "content": m.content}
            for m in all_messages
            if m.id > boundary
        ]

        prior_raw_texts: list[str] = []
        for m in all_messages:
            if m.role == "assistant" and m.sources:
                prior_raw_texts.extend(extract_raw_texts_from_sources(m.sources))

        proposed_title = conv_title
        if not all_messages and conv_title == "新对话":
            clean_title = question.strip().replace("\n", " ")
            proposed_title = clean_title[:28] + ("…" if len(clean_title) > 28 else "")

        rewrite, chunks = await self.retrieve(
            session=session,
            question=question,
            filters=filters,
            top_k=top_k,
            history=active_history,
            chat_model=chat_model,
        )
        # End the read-only retrieval transaction immediately so the pooled PG connection is returned
        # during the potentially slow (30-180s) external LLM stream.
        await session.rollback()

        no_hit = self.is_no_hit(chunks)
        effective_chunks = [] if no_hit else chunks
        serialized_sources = [serialize_chunk(c) for c in effective_chunks]
        context_limit = await self.llm.get_context_window_limit(model_override=chat_model)

        yield {
            "event": "context",
            "data": {
                "conversation_id": conv_id,
                "conversation_title": proposed_title,
                "user_message_id": None,
                "rewrite": {
                    "keywords": rewrite.keywords,
                    "rewritten_query": rewrite.rewritten_query,
                },
                "sources": serialized_sources,
            },
        }

        system_prompt = build_system_prompt(conv_summary)

        if no_hit and not active_history and not (conv_summary or "").strip():
            live_conv = await session.get(Conversation, conv_id)
            if live_conv is None:
                await session.rollback()
                return
            user_msg = Message(
                conversation_id=conv_id,
                role="user",
                content=question,
            )
            assistant_msg = Message(
                conversation_id=conv_id,
                role="assistant",
                content=REFUSAL_MESSAGE,
                rewrite_keywords=rewrite.keywords,
                sources=[],
                citation_verified=True,
                unverified_quotes=[],
                refused=True,
            )
            session.add_all([user_msg, assistant_msg])
            live_conv.title = proposed_title
            if live_conv.last_prompt_tokens <= 0:
                live_conv.last_prompt_tokens = estimate_tokens_heuristic(
                    system_prompt,
                    [{"role": "user", "content": question}, {"role": "assistant", "content": REFUSAL_MESSAGE}],
                )
            live_conv.updated_at = datetime.now(UTC)
            await session.commit()
            await session.refresh(user_msg)
            await session.refresh(assistant_msg)

            yield {"event": "delta", "data": {"text": REFUSAL_MESSAGE}}
            yield {
                "event": "done",
                "data": {
                    "user_message_id": user_msg.id,
                    "message_id": assistant_msg.id,
                    "refused": True,
                    "citation_verified": True,
                    "unverified_quotes": [],
                    "usage": {
                        "prompt_tokens": live_conv.last_prompt_tokens,
                        "cached_tokens": live_conv.last_cached_tokens,
                        "context_window_limit": context_limit,
                    },
                },
            }
            return

        current_user_prompt = build_user_prompt(question, effective_chunks)
        full_parts: list[str] = []
        usage = TokenUsage()

        async for ev in self.llm.stream_chat(
            system_prompt,
            active_history,
            current_user_prompt,
            model_override=chat_model,
            thinking_level_override=thinking_level,
        ):
            if ev.text:
                full_parts.append(ev.text)
                yield {"event": "delta", "data": {"text": ev.text}}
            if ev.usage is not None:
                usage = ev.usage

        full_text = "".join(full_parts).strip()
        if not full_text:
            raise ProviderUpstreamError("模型未返回有效文本内容，本轮对话未保存。")

        check = verify_citations(full_text, effective_chunks, extra_raw_texts=prior_raw_texts)
        refused = _detect_refusal(full_text)

        prompt_toks = usage.prompt_tokens
        cached_toks = usage.cached_tokens
        if prompt_toks <= 0:
            prompt_toks = await self.llm.count_chat_tokens(
                system_prompt,
                [
                    *active_history,
                    {"role": "user", "content": current_user_prompt},
                    {"role": "assistant", "content": full_text},
                ],
                model_override=chat_model,
            )
            cached_toks = 0

        # Short atomic write transaction ONLY after successful LLM generation
        live_conv = await session.get(Conversation, conv_id)
        if live_conv is None:
            # Conversation was deleted while streaming; exit cleanly without inserting orphan rows
            await session.rollback()
            return

        user_msg = Message(
            conversation_id=conv_id,
            role="user",
            content=question,
        )
        assistant_msg = Message(
            conversation_id=conv_id,
            role="assistant",
            content=full_text,
            rewrite_keywords=rewrite.keywords,
            sources=serialized_sources,
            citation_verified=check.passed,
            unverified_quotes=check.unverified_quotes,
            refused=refused,
        )
        session.add_all([user_msg, assistant_msg])
        live_conv.title = proposed_title
        latest_boundary = live_conv.compacted_before_msg_id or 0
        if prompt_toks > 0 and latest_boundary == boundary:
            live_conv.last_prompt_tokens = prompt_toks
            live_conv.last_cached_tokens = cached_toks
        live_conv.updated_at = datetime.now(UTC)
        await session.commit()
        await session.refresh(user_msg)
        await session.refresh(assistant_msg)

        yield {
            "event": "done",
            "data": {
                "user_message_id": user_msg.id,
                "message_id": assistant_msg.id,
                "refused": refused,
                "citation_verified": check.passed,
                "unverified_quotes": check.unverified_quotes,
                "usage": {
                    "prompt_tokens": live_conv.last_prompt_tokens or init_prompt_tokens,
                    "cached_tokens": live_conv.last_cached_tokens if prompt_toks > 0 else init_cached_tokens,
                    "context_window_limit": context_limit,
                },
            },
        }

    async def compact_conversation(
        self,
        session: AsyncSession,
        conversation: Conversation,
        keep_recent_turns: int | None = None,
        chat_model: str | None = None,
    ) -> dict[str, Any]:
        """Compress older active turns into conversation.summary while preserving recent turns."""
        keep_turns = (
            self.cfg.compact_keep_recent_turns
            if keep_recent_turns is None
            else max(0, keep_recent_turns)
        )
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation.id)
            .order_by(Message.id.asc())
        )
        all_messages = list((await session.scalars(stmt)).all())
        boundary = conversation.compacted_before_msg_id or 0
        active_msgs = [m for m in all_messages if m.id > boundary]

        keep_msg_count = keep_turns * 2
        if keep_turns > 0 and len(active_msgs) <= 2:
            context_limit = await self.llm.get_context_window_limit(model_override=chat_model)
            return {
                "compacted": False,
                "message": "当前对话轮次较少，无需压缩。",
                "summary": conversation.summary or "",
                "compacted_before_msg_id": conversation.compacted_before_msg_id,
                "prompt_tokens": conversation.last_prompt_tokens,
                "context_window_limit": context_limit,
            }
        if keep_turns == 0:
            if not active_msgs:
                context_limit = await self.llm.get_context_window_limit(model_override=chat_model)
                return {
                    "compacted": False,
                    "message": "当前对话轮次较少，无需压缩。",
                    "summary": conversation.summary or "",
                    "compacted_before_msg_id": conversation.compacted_before_msg_id,
                    "prompt_tokens": conversation.last_prompt_tokens,
                    "context_window_limit": context_limit,
                }
            to_compact = active_msgs
            remaining = []
        elif len(active_msgs) <= keep_msg_count:
            # Manual compact with e.g. 2 active turns while keep_turns=2: preserve at least the latest turn (2 msgs)
            split_idx = len(active_msgs) - 2
            to_compact = active_msgs[:split_idx]
            remaining = active_msgs[split_idx:]
        else:
            split_idx = len(active_msgs) - keep_msg_count
            to_compact = active_msgs[:split_idx]
            remaining = active_msgs[split_idx:]

        compact_msgs = [{"role": m.role, "content": m.content} for m in to_compact]
        if chat_model is not None:
            raw_summary = await self.llm.compact_history(
                existing_summary=conversation.summary,
                messages_to_compact=compact_msgs,
                model_override=chat_model,
            )
        else:
            raw_summary = await self.llm.compact_history(
                existing_summary=conversation.summary,
                messages_to_compact=compact_msgs,
            )
        new_summary = (raw_summary or "").strip()
        if not new_summary:
            raise ProviderUpstreamError("模型返回的压缩摘要为空，已保留原有对话历史。")
        new_boundary = to_compact[-1].id
        conversation.summary = new_summary
        conversation.compacted_before_msg_id = new_boundary

        new_system_prompt = build_system_prompt(new_summary)
        remaining_history = [{"role": m.role, "content": m.content} for m in remaining]
        new_tokens = await self.llm.count_chat_tokens(
            new_system_prompt,
            remaining_history,
            model_override=chat_model,
        )
        conversation.last_prompt_tokens = new_tokens
        conversation.last_cached_tokens = 0
        conversation.updated_at = datetime.now(UTC)
        await session.commit()

        context_limit = await self.llm.get_context_window_limit(model_override=chat_model)
        return {
            "compacted": True,
            "compacted_message_count": len(to_compact),
            "summary": new_summary,
            "compacted_before_msg_id": new_boundary,
            "prompt_tokens": new_tokens,
            "context_window_limit": context_limit,
        }
