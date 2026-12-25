"""Unit & DB integration tests for multi-turn conversations, atomic rollback, and compaction."""

from __future__ import annotations

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from classic_rag.config import Settings, settings
from classic_rag.db.models import Conversation, Message
from classic_rag.llm.gemini_client import GeminiClient, RewriteResult, build_chat_contents
from classic_rag.rag.pipeline import RagEngine
from classic_rag.rag.prompts import build_system_prompt
from classic_rag.rag.retriever import RetrievedChunk
from classic_rag.rag.verifier import verify_citations


class _FakeGeminiForCompact:
    async def get_context_window_limit(self, model_override: str | None = None) -> int:
        return 1_048_576

    async def compact_history(self, existing_summary, messages_to_compact) -> str:
        return f"已压缩 {len(messages_to_compact)} 条早期消息。"

    async def count_chat_tokens(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        model_override: str | None = None,
    ) -> int:
        return 320


class _FailingStreamGemini:
    provider_id = "gemini"
    embedding_signature = "gemini:gemini-embedding-001"
    recommended_max_vector_distance = 0.45

    def validate_credentials(self) -> None:
        return None

    async def rewrite_query(self, question: str, history=None, model_override=None) -> RewriteResult:
        return RewriteResult(keywords=["主要矛盾"], rewritten_query=question)

    async def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", progress_cb=None) -> list[list[float]]:
        return [[0.01] * 1024 for _ in texts]

    async def embed_query(self, query: str) -> list[float]:
        return [0.01] * 1024

    async def get_context_window_limit(self, model_override: str | None = None) -> int:
        return 1_048_576

    async def stream_chat(self, *args, **kwargs):
        if False:
            yield None
        raise RuntimeError("Simulated invalid API key / rate limit failure")


class _StubRetriever:
    async def search(self, *args, **kwargs) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=1,
                work_id=1,
                chunk_index=0,
                author="毛泽东",
                book_name="《毛泽东选集》",
                article_title="《矛盾论》",
                written_year=1937,
                category="哲学",
                source_tier="official",
                source_url=None,
                content="测试原文",
                raw_content="测试原文",
                vector_rank=1,
                lexical_rank=1,
                vector_distance=0.20,
                rrf_score=0.032,
            )
        ]


def test_chat_contents_preserves_prefix_cache_order():
    history = [
        {"role": "user", "content": "马克思怎么看35岁危机？"},
        {"role": "assistant", "content": "这可以结合产业后备军理论分析。"},
    ]
    contents = build_chat_contents(history, "以下是本轮参考原文...\n用户问题：毛泽东呢？")
    assert len(contents) == 3
    assert contents[0].role == "user"
    assert contents[1].role == "model"
    assert contents[2].role == "user"
    assert "本轮参考原文" in contents[2].parts[0].text


def test_system_prompt_static_without_summary_and_appends_when_compacted():
    base = build_system_prompt(None)
    with_sum = build_system_prompt("用户此前重点关注外卖算法与剩余价值。")
    assert with_sum.startswith(base)
    assert "外卖算法与剩余价值" in with_sum


def test_multiturn_citation_verifier_accepts_prior_session_quotes():
    current_chunk = RetrievedChunk(
        chunk_id=2,
        work_id=2,
        chunk_index=0,
        author="列宁",
        book_name="《列宁选集》",
        article_title="《帝国主义是资本主义的最高阶段》",
        written_year=1916,
        category="政治经济学",
        source_tier="official",
        source_url=None,
        content="集中发展到一定阶段，可以说自然而然地走到垄断。",
        raw_content="集中发展到一定阶段，可以说自然而然地走到垄断。",
        vector_rank=1,
        lexical_rank=1,
        vector_distance=0.1,
        rrf_score=0.03,
    )
    prior_raw = ["事物的矛盾法则，即对立统一的法则，是唯物辩证法的最根本的法则。"]
    answer = "正如前文提到的“事物的矛盾法则，即对立统一的法则，是唯物辩证法的最根本的法则。”而列宁则强调“集中发展到一定阶段，可以说自然而然地走到垄断。”"
    res = verify_citations(answer, [current_chunk], extra_raw_texts=prior_raw)
    assert res.passed is True


@pytest.mark.asyncio
async def test_context_window_override_precedence():
    cfg = Settings(context_window_limit=64_000, gemini_api_key="dummy")
    client = GeminiClient(cfg)
    assert await client.get_context_window_limit() == 64_000


@pytest.mark.asyncio
async def test_failed_chat_stream_leaves_no_orphan_user_message():
    engine = create_async_engine(settings.database_url, echo=False)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    rag = RagEngine(
        gemini=_FailingStreamGemini(),  # type: ignore[arg-type]
        retriever=_StubRetriever(),     # type: ignore[arg-type]
    )
    conv_id: int | None = None

    try:
        async with session_factory() as session:
            conv = Conversation(title="新对话", client_id="test_atomic_rollback")
            session.add(conv)
            await session.commit()
            await session.refresh(conv)
            conv_id = conv.id

            with pytest.raises(RuntimeError, match="Simulated invalid API key"):
                async for _ in rag.chat_stream(session, conv, "这条失败提问绝不能残留在数据库里"):
                    pass
            await session.rollback()

        async with session_factory() as verify_session:
            msgs = list(
                (
                    await verify_session.scalars(
                        select(Message).where(Message.conversation_id == conv_id)
                    )
                ).all()
            )
            refreshed_conv = await verify_session.get(Conversation, conv_id)
            assert msgs == []
            assert refreshed_conv is not None and refreshed_conv.title == "新对话"
    finally:
        if conv_id is not None:
            async with session_factory() as session:
                await session.execute(delete(Conversation).where(Conversation.id == conv_id))
                await session.commit()
        await engine.dispose()


@pytest.mark.asyncio
async def test_conversation_compaction_persists_summary_and_boundary():
    engine = create_async_engine(settings.database_url, echo=False)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    rag = RagEngine(gemini=_FakeGeminiForCompact())  # type: ignore[arg-type]
    conv_id: int | None = None

    try:
        async with session_factory() as session:
            conv = Conversation(title="测试压缩会话", last_prompt_tokens=9500)
            session.add(conv)
            await session.flush()
            conv_id = conv.id

            msgs = [
                Message(conversation_id=conv.id, role="user", content="问1"),
                Message(conversation_id=conv.id, role="assistant", content="答1"),
                Message(conversation_id=conv.id, role="user", content="问2"),
                Message(conversation_id=conv.id, role="assistant", content="答2"),
                Message(conversation_id=conv.id, role="user", content="问3"),
                Message(conversation_id=conv.id, role="assistant", content="答3"),
            ]
            session.add_all(msgs)
            await session.commit()

            res = await rag.compact_conversation(session, conv, keep_recent_turns=2)
            assert res["compacted"] is True
            assert res["compacted_message_count"] == 2
            assert res["prompt_tokens"] == 320
            assert res["compacted_before_msg_id"] == msgs[1].id
            assert "已压缩 2 条早期消息" in res["summary"]
    finally:
        if conv_id is not None:
            async with session_factory() as session:
                await session.execute(delete(Conversation).where(Conversation.id == conv_id))
                await session.commit()
        await engine.dispose()


def test_adaptive_thinking_config_across_model_families():
    from classic_rag.llm.gemini_client import build_thinking_config, is_supported_chat_model

    c4 = build_thinking_config(thinking_level="MEDIUM", model_name="gemini-helium")
    assert c4 is not None and c4.thinking_level == "MEDIUM"

    c25 = build_thinking_config(thinking_level="HIGH", model_name="gemini-2.5-pro")
    assert c25 is not None and c25.thinking_budget == 8192 and c25.thinking_level is None

    cgemma = build_thinking_config(thinking_level="MEDIUM", model_name="gemma-4-31b-it")
    assert cgemma is None

    assert is_supported_chat_model("gemini-4-neon", ["generateContent"]) is True
    assert is_supported_chat_model("gemini-embedding-001", ["embedContent"]) is False
    assert is_supported_chat_model("lyria-4", ["generateContent"]) is False
    assert is_supported_chat_model("gemini-nano-banana-3", ["generateContent"]) is False
