"""FastAPI route tests for 3-column web UI, IME/abort/Markdown upgrades, BYOK guard, and X-Client-Id isolation."""

import uuid

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from classic_rag.api.app import app


def test_web_ui_served_with_pure_bubbles_ime_guard_abort_and_markdown():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "马列毛经典溯源分析" in resp.text
    assert "压缩上下文" in resp.text
    assert "Thinking effort" in resp.text
    assert "配置 API Key" in resp.text
    assert "msg-footer" not in resp.text
    assert "unverified-note" not in resp.text
    assert "right-unverified-box" in resp.text
    # Verify P1/P2 frontend fixes exist in served bundle
    assert "e.isComposing || e.keyCode === 229" in resp.text
    assert "AbortController" in resp.text
    assert "X-Client-Id" in resp.text
    assert "composerErrorBar" in resp.text
    assert "renderInlineMarkdown" in resp.text
    # Verify v0.5.0 multi-provider, custom model input, eject & friendly terminology
    assert "每次参考原文段数" in resp.text
    assert "召回切片数" not in resp.text
    assert "customModelInput" in resp.text
    assert "embedProviderSelect" in resp.text
    assert "批量出库" in resp.text
    assert "移出库" in resp.text
    # Verify modal simplification, 6 quick presets, (推荐) labels, and UX polish
    assert "密钥与端点仅保存在当前浏览器的" not in resp.text
    assert "智谱 GLM" in resp.text
    assert "Kimi" in resp.text
    assert "quickPresetsBox" in resp.text
    assert "embedModelSuggestMenu" in resp.text
    assert "（推荐）" in resp.text
    assert "autoResizeQuestionInput" in resp.text
    assert "msg-copy-btn" in resp.text
    assert "bsRecOnlyBtn" in resp.text
    assert "仅看推荐" in resp.text


def test_unsupported_api_provider_returns_400():
    client = TestClient(app)
    resp = client.get(
        "/models", headers={"X-API-Provider": "unknown_vendor", "X-API-Key": "sk-test"}
    )
    assert resp.status_code == 400
    assert "不支持的模型服务商" in resp.json()["detail"]


def test_invalid_client_id_header_returns_400():
    client = TestClient(app)
    resp = client.get("/conversations", headers={"X-Client-Id": "bad id with spaces!"})
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_multi_visitor_client_id_conversation_isolation():
    visitor_a = f"cid_testA_{uuid.uuid4().hex[:12]}"
    visitor_b = f"cid_testB_{uuid.uuid4().hex[:12]}"
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        create_resp = await ac.post(
            "/conversations",
            json={"title": "访客A的私密会话"},
            headers={"X-Client-Id": visitor_a},
        )
        assert create_resp.status_code == 200
        conv_id = create_resp.json()["id"]

        try:
            # Visitor A sees their conversation
            list_a = await ac.get("/conversations", headers={"X-Client-Id": visitor_a})
            assert any(c["id"] == conv_id for c in list_a.json())

            # Visitor B cannot list, inspect, or delete Visitor A's conversation
            list_b = await ac.get("/conversations", headers={"X-Client-Id": visitor_b})
            assert all(c["id"] != conv_id for c in list_b.json())

            get_b = await ac.get(f"/conversations/{conv_id}", headers={"X-Client-Id": visitor_b})
            assert get_b.status_code == 404

            del_b = await ac.delete(f"/conversations/{conv_id}", headers={"X-Client-Id": visitor_b})
            assert del_b.status_code == 404

            # Anonymous caller without X-Client-Id also cannot access Visitor A's conversation
            del_anon = await ac.delete(f"/conversations/{conv_id}")
            assert del_anon.status_code == 404
        finally:
            del_a = await ac.delete(f"/conversations/{conv_id}", headers={"X-Client-Id": visitor_a})
            assert del_a.status_code == 200
