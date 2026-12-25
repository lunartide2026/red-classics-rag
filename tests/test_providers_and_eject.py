"""Protocol-level SDK replay tests (OpenAI-Compat & Anthropic), vector-space guard, and batch eject tests."""

from __future__ import annotations

import json
import uuid

import anthropic
import httpx
import httpx2
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from classic_rag.api.app import app
from classic_rag.config import Settings
from classic_rag.db.models import Chunk, Work
from classic_rag.db.session import AsyncSessionLocal
from classic_rag.ingest.chunker import compute_content_hash
from classic_rag.llm.anthropic_client import AnthropicClient
from classic_rag.llm.factory import MissingEmbeddingProvider, ProviderSelection, resolve_providers
from classic_rag.llm.openai_compat import OpenAICompatClient


@pytest.mark.asyncio
async def test_openai_compat_sdk_protocol_replay_models_stream_fallback_and_embeddings():
    """Exercise the real openai.AsyncOpenAI SDK end-to-end against realistic HTTP/SSE responses."""
    seen_paths: list[str] = []
    rewrite_attempts = {"n": 0}
    embed_attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        seen_paths.append(path)

        if path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "gpt-4o", "object": "model"},
                        {"id": "o3-mini", "object": "model"},
                        {"id": "text-embedding-3-small", "object": "model"},
                        {"id": "whisper-1", "object": "model"},
                    ],
                },
            )

        if path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'data: {"id":"cmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"剩余价值"},"finish_reason":null}]}\n\n'
                    'data: {"id":"cmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"来自剩余劳动。"},"finish_reason":"stop"}]}\n\n'
                    'data: {"id":"cmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[],"usage":{"prompt_tokens":320,"completion_tokens":45,"total_tokens":365,"prompt_tokens_details":{"cached_tokens":120}}}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

            # Non-streaming rewrite call: simulate 400 on first call when response_format is present
            rewrite_attempts["n"] += 1
            if "response_format" in body:
                return httpx.Response(
                    400,
                    json={"error": {"message": "response_format not supported", "type": "invalid_request_error"}},
                )
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-2",
                    "object": "chat.completion",
                    "created": 1,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"keywords":["剩余价值","计件工资"],"rewritten_query":"计件工资与剩余价值剥削","inferred_authors":["马克思"]}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        if path.endswith("/embeddings"):
            body = json.loads(request.content.decode("utf-8"))
            embed_attempts["n"] += 1
            # First call with explicit dimensions -> simulate BGE-M3 gateway rejecting `dimensions`
            if "dimensions" in body and body["model"] == "BAAI/bge-m3":
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unknown parameter: dimensions", "type": "invalid_request_error"}},
                )
            dim = 1536 if body["model"] == "wrong-dim-model" else 1024
            data = [
                {"object": "embedding", "index": idx, "embedding": [0.01] * dim}
                for idx, _ in enumerate(body["input"])
            ]
            return httpx.Response(200, json={"object": "list", "data": data, "model": body["model"]})

        return httpx.Response(404, json={"error": {"message": "not found"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = OpenAICompatClient(
            provider_id="siliconflow",
            api_key="sk-fake-sf",
            base_url="https://api.siliconflow.cn/v1",
            default_chat_model="gpt-4o",
            default_embed_model="BAAI/bge-m3",
            http_client=http_client,
        )

        # 1. Model list filters out non-chat models
        models = await client.list_chat_models()
        ids = [m.id for m in models]
        assert "gpt-4o" in ids and "o3-mini" in ids
        assert "text-embedding-3-small" not in ids
        assert "whisper-1" not in ids

        # 2. Rewrite automatically recovers from 400 response_format rejection
        rw = await client.rewrite_query("外卖骑手单价降低怎么看？")
        assert rewrite_attempts["n"] == 2
        assert "剩余价值" in rw.keywords
        assert "马克思" in rw.inferred_authors

        # 3. Streaming chat yields deltas and final usage + cached tokens
        texts: list[str] = []
        usage = None
        async for ev in client.stream_chat("sys", [], "user question", model_override="gpt-4o"):
            if ev.text:
                texts.append(ev.text)
            if ev.usage:
                usage = ev.usage
        assert "".join(texts) == "剩余价值来自剩余劳动。"
        assert usage is not None
        assert usage.prompt_tokens == 320
        assert usage.cached_tokens == 120

        # 4. Embedding auto-degrades when endpoint rejects `dimensions`, validates 1024-dim, reports progress
        progress_steps: list[tuple[int, int]] = []
        vecs = await client.embed_texts(["测试文本一", "测试文本二"], progress_cb=lambda d, t: progress_steps.append((d, t)))
        assert len(vecs) == 2
        assert len(vecs[0]) == 1024
        assert progress_steps[-1] == (2, 2)

        # 5. Wrong-dimension embedding model is rejected loudly before touching PostgreSQL
        bad_client = OpenAICompatClient(
            provider_id="openai_compatible",
            api_key="sk-fake",
            base_url="https://mock.local/v1",
            default_embed_model="wrong-dim-model",
            http_client=http_client,
        )
        with pytest.raises(ValueError, match="1536 维"):
            await bad_client.embed_query("test")


@pytest.mark.asyncio
async def test_anthropic_sdk_protocol_replay_stream_thinking_and_fallback():
    """Exercise the real anthropic.AsyncAnthropic SDK against realistic Anthropic SSE & JSON payloads."""
    seen_payloads: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if path.endswith("/v1/models"):
            # Simulate a proxy without /v1/models -> client should gracefully return built-in Claude list
            return httpx2.Response(
                404,
                json={"type": "error", "error": {"type": "not_found_error", "message": "not found"}},
            )

        if path.endswith("/v1/messages"):
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if body.get("stream"):
                sse = (
                    'event: message_start\n'
                    'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-20250514","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":200,"cache_creation_input_tokens":50,"cache_read_input_tokens":150,"output_tokens":1}}}\n\n'
                    'event: content_block_start\n'
                    'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"内部推理草稿不应泄漏"}}\n\n'
                    'event: content_block_stop\n'
                    'data: {"type":"content_block_stop","index":0}\n\n'
                    'event: content_block_start\n'
                    'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"实践是检验真理"}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"的标准。"}}\n\n'
                    'event: content_block_stop\n'
                    'data: {"type":"content_block_stop","index":1}\n\n'
                    'event: message_delta\n'
                    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":25}}\n\n'
                    'event: message_stop\n'
                    'data: {"type":"message_stop"}\n\n'
                )
                return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})

            return httpx2.Response(
                200,
                json={
                    "id": "msg_2",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [
                        {
                            "type": "text",
                            "text": '{"keywords":["实践论","感性认识"],"rewritten_query":"实践与认识的辩证关系","inferred_authors":["毛泽东"]}',
                        }
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 80, "output_tokens": 30},
                },
            )
        return httpx2.Response(404)

    transport = httpx2.MockTransport(handler)
    async with anthropic.DefaultAsyncHttpxClient(transport=transport) as http_client:
        client = AnthropicClient(
            api_key="sk-ant-fake",
            base_url="https://api.anthropic.com",
            default_chat_model="claude-sonnet-4-20250514",
            http_client=http_client,
        )

        # 1. Fallback model list works when proxy lacks /v1/models
        models = await client.list_chat_models()
        assert any(m.id == "claude-sonnet-4-20250514" for m in models)

        # 2. Rewrite parses JSON response
        rw = await client.rewrite_query("如何理解实践论？")
        assert "实践论" in rw.keywords

        # 3. Streaming chat passes thinking budget without temperature, skips thinking_delta, reports cached usage
        chunks: list[str] = []
        usage = None
        async for ev in client.stream_chat(
            "system prompt",
            [],
            "请简述实践论",
            model_override="claude-sonnet-4-20250514",
            thinking_level_override="MEDIUM",
        ):
            if ev.text:
                chunks.append(ev.text)
            if ev.usage:
                usage = ev.usage

        joined = "".join(chunks)
        assert joined == "实践是检验真理的标准。"
        assert "内部推理草稿" not in joined
        assert usage is not None
        assert usage.prompt_tokens == 400  # 200 + 50 + 150
        assert usage.cached_tokens == 150

        stream_req = seen_payloads[-1]
        assert stream_req["thinking"] == {"type": "enabled", "budget_tokens": 4096}
        assert "temperature" not in stream_req


def test_provider_factory_decoupled_chat_and_embedding():
    # Config without server GEMINI_API_KEY
    empty_cfg = Settings(gemini_api_key="")

    # DeepSeek alone -> MissingEmbeddingProvider guides user to configure separate Embedding
    chat, emb = resolve_providers(
        ProviderSelection(chat_provider="deepseek", chat_api_key="sk-ds"),
        cfg=empty_cfg,
    )
    assert isinstance(chat, OpenAICompatClient)
    assert isinstance(emb, MissingEmbeddingProvider)
    with pytest.raises(RuntimeError, match="不提供向量化"):
        emb.validate_credentials()

    # DeepSeek chat + SiliconFlow BGE-M3 embedding -> clean decoupled pair
    chat2, emb2 = resolve_providers(
        ProviderSelection(
            chat_provider="deepseek",
            chat_api_key="sk-ds",
            embed_provider="siliconflow",
            embed_api_key="sk-sf",
            embed_model="BAAI/bge-m3",
        ),
        cfg=empty_cfg,
    )
    assert chat2.provider_id == "deepseek"
    assert emb2.provider_id == "siliconflow"
    assert emb2.embedding_signature == "siliconflow:BAAI/bge-m3"


@pytest.mark.asyncio
async def test_providers_endpoint_vector_space_409_and_batch_eject():
    """Verify /providers, 409 Conflict on mismatched embedding fingerprint, and /works/batch-delete."""
    transport = ASGITransport(app=app)
    created_ids: list[int] = []
    tag = uuid.uuid4().hex[:10]

    try:
        # Insert 2 synthetic works tagged with gemini:gemini-embedding-001
        async with AsyncSessionLocal() as sess:
            for idx in (1, 2):
                body = f"批量出库测试正文_{tag}_{idx}"
                w = Work(
                    author="测试作者",
                    book_name="测试文集",
                    article_title=f"《批量出库测试_{tag}_{idx}》",
                    written_year=1937,
                    category="测试",
                    language="zh",
                    source_tier="custom",
                    source_url=f"upload://batch_{tag}_{idx}.md",
                    embedding_model="gemini:gemini-embedding-001",
                    content_hash=compute_content_hash("测试作者", "测试文集", f"《批量出库测试_{tag}_{idx}》", body),
                )
                sess.add(w)
                await sess.flush()
                vec = [0.0] * 1024
                vec[idx] = 1.0
                c = Chunk(
                    work_id=w.id,
                    chunk_index=0,
                    content=body,
                    raw_content=body,
                    embedding=vec,
                    tsv="test",
                    token_count=len(body),
                )
                sess.add(c)
                created_ids.append(w.id)
            await sess.commit()

        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            # 1. GET /providers lists all 9 presets
            pr = await ac.get("/providers")
            assert pr.status_code == 200
            pids = {p["id"] for p in pr.json()}
            assert {"gemini", "openai", "deepseek", "dashscope", "siliconflow", "anthropic", "ollama"}.issubset(pids)

            # 2. Attempting to ingest with a conflicting Embedding provider returns 409 Conflict
            conflict_headers = {
                "X-API-Provider": "openai",
                "X-API-Key": "sk-fake-openai",
                "X-Embed-Model": "text-embedding-3-small",
            }
            c_resp = await ac.post(
                "/ingest/catalog",
                json={"preset": "core_10"},
                headers=conflict_headers,
            )
            assert c_resp.status_code == 409
            assert "向量空间不兼容" in c_resp.json()["detail"]

            # 3. Query with conflicting Embedding provider also returns 409 Conflict
            q_resp = await ac.post(
                "/query",
                json={"question": "测试冲突拦截"},
                headers=conflict_headers,
            )
            assert q_resp.status_code == 409
            assert "向量空间不兼容" in q_resp.json()["detail"]

            # 4. Batch eject removes both test works & cascades chunks cleanly
            ej = await ac.post("/works/batch-delete", json={"work_ids": created_ids})
            assert ej.status_code == 200
            assert ej.json()["deleted"] is True
            assert ej.json()["deleted_works"] == 2

            async with AsyncSessionLocal() as sess:
                rem_w = (await sess.scalars(select(Work.id).where(Work.id.in_(created_ids)))).all()
                rem_c = (await sess.scalars(select(Chunk.id).where(Chunk.work_id.in_(created_ids)))).all()
                assert not rem_w
                assert not rem_c
            created_ids.clear()
    finally:
        if created_ids:
            async with AsyncSessionLocal() as sess:
                for wid in created_ids:
                    w = await sess.get(Work, wid)
                    if w is not None:
                        await sess.delete(w)
                await sess.commit()


@pytest.mark.asyncio
async def test_zhipu_models_404_fallback_and_kimi_decoupled_embedding():
    """Zhipu BigModel falls back to curated GLM models on /models 404 (still fails on 401), and Kimi pairs cleanly with Zhipu embedding-3."""
    import openai

    # 1. Zhipu 404 on /models -> curated fallback list; embedding-3 requests dimensions=1024
    seen_embed_dims: list[int | None] = []

    def zhipu_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(404, json={"error": {"message": "not found"}})
        if request.url.path.endswith("/embeddings"):
            body = json.loads(request.content.decode("utf-8"))
            seen_embed_dims.append(body.get("dimensions"))
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.02] * 1024}]},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(zhipu_handler)) as hc:
        zhipu_client = OpenAICompatClient(
            provider_id="zhipu",
            api_key="zhipu-test-key",
            http_client=hc,
        )
        models = await zhipu_client.list_chat_models()
        assert any(m.id == "glm-5.3-flash" for m in models)
        assert zhipu_client.embedding_signature == "zhipu:embedding-3"
        vec = await zhipu_client.embed_query("唯物史观")
        assert len(vec) == 1024
        assert seen_embed_dims == [1024]

    # 2. Zhipu 401 auth error must NOT be swallowed by 404 fallback
    def unauth_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(unauth_handler)) as hc_unauth:
        bad_zhipu = OpenAICompatClient(
            provider_id="zhipu",
            api_key="bad-key",
            http_client=hc_unauth,
        )
        with pytest.raises(openai.AuthenticationError):
            await bad_zhipu.list_chat_models()

    # 3. Kimi without server key & embed=same returns MissingEmbeddingProvider; decoupled with Zhipu succeeds
    cfg_no_key = Settings(gemini_api_key="")
    chat_k, emb_k = resolve_providers(
        ProviderSelection(chat_provider="kimi", chat_api_key="sk-kimi", embed_provider="same"),
        cfg=cfg_no_key,
    )
    assert chat_k.provider_id == "kimi"
    assert isinstance(emb_k, MissingEmbeddingProvider)

    chat_k2, emb_k2 = resolve_providers(
        ProviderSelection(
            chat_provider="kimi",
            chat_api_key="sk-kimi",
            embed_provider="zhipu",
            embed_api_key="sk-zhipu",
        ),
        cfg=cfg_no_key,
    )
    assert chat_k2.provider_id == "kimi"
    assert emb_k2.embedding_signature == "zhipu:embedding-3"


@pytest.mark.asyncio
async def test_gemini_rewrite_and_compact_follow_model_override():
    """Gemini native rewrite_query and compact_history must honor the top-bar chat model_override."""
    from types import SimpleNamespace

    from classic_rag.llm.gemini_client import GeminiClient

    called_models: list[str] = []

    async def fake_generate_content(*, model: str, contents: str, config: object):
        called_models.append(model)
        if "JSON" in str(getattr(config, "system_instruction", "")) or getattr(
            config, "response_mime_type", None
        ) == "application/json":
            return SimpleNamespace(
                text='{"keywords":["矛盾论"],"rewritten_query":"主要矛盾","inferred_authors":["毛泽东"]}'
            )
        return SimpleNamespace(text="精简对话摘要")

    gc = GeminiClient(Settings(gemini_api_key="dummy-key", rewrite_model="gemini-helium"))
    gc._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content)))  # type: ignore[assignment]

    rw = await gc.rewrite_query("如何看待主要矛盾？", model_override="gemini-2.5-pro")
    assert "矛盾论" in rw.keywords
    summary = await gc.compact_history(
        None,
        [{"role": "user", "content": "问题1"}, {"role": "assistant", "content": "回答1"}],
        model_override="gemini-2.5-pro",
    )
    assert summary == "精简对话摘要"
    assert called_models == ["gemini-2.5-pro", "gemini-2.5-pro"]
