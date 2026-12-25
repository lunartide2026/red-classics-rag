"""Unit and integration tests for bookshelf catalog, Markdown adapters, async ingest jobs, and work management."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from classic_rag.api.app import app, get_gemini_client, get_job_manager
from classic_rag.config import settings
from classic_rag.db.models import Chunk, Work
from classic_rag.db.session import AsyncSessionLocal
from classic_rag.ingest.adapters import (
    collapse_cjk_heading_spaces,
    parse_chinese_or_arabic_year,
    parse_mao_anthology_md,
    parse_prismscopes_volume_md,
    parse_uploaded_text,
)
from classic_rag.ingest.catalog import _build_pinned_raw_url, load_catalog_snapshot
from classic_rag.ingest.jobs import IngestJobManager


class FakeEmbedGemini:
    """Fast deterministic GeminiClient stub for testing ingestion pipelines without network calls."""

    provider_id: str = "gemini"
    embedding_signature: str = "gemini:gemini-embedding-001"
    recommended_max_vector_distance: float = 0.45

    def __init__(self, delay_per_call: float = 0.0) -> None:
        self.delay_per_call = delay_per_call

    def validate_credentials(self) -> None:
        return None

    def _resolve_api_key(self) -> str:
        return "fake-test-key"

    async def embed_texts(self, texts, task_type="RETRIEVAL_DOCUMENT", progress_cb=None):
        total = len(texts)
        if progress_cb:
            progress_cb(0, total)
        out = []
        for idx, _ in enumerate(texts, start=1):
            if self.delay_per_call > 0:
                await asyncio.sleep(self.delay_per_call)
            vec = [0.0] * 1024
            vec[idx % 1024] = 1.0
            out.append(vec)
            if progress_cb:
                progress_cb(idx, total)
        return out


def test_parse_chinese_and_arabic_years():
    assert parse_chinese_or_arabic_year("（一九二五年十二月一日）") == 1925
    assert parse_chinese_or_arabic_year("（一九五○年六月）") == 1950
    assert parse_chinese_or_arabic_year("1893—1894年") == 1893
    assert parse_chinese_or_arabic_year("无年份文本") is None


def test_parse_mao_anthology_md_extracts_year_keeps_intro_and_strips_footnotes():
    sample = """# 中国社会各阶级的分析
（一九二五年十二月一日）

> 这是关于当时党内两种倾向的题解说明。

　　谁是我们的敌人？谁是我们的朋友？其政治代表是国家主义派⑴和国民党右派〔2〕。

　　工业无产阶级是我们革命的领导力量。

------------------
　　注　　释
　　〔1〕国家主义派指中国青年党。
　　〔2〕国民党右派指反共分子。
"""
    doc = parse_mao_anthology_md(
        sample,
        book_name="《毛泽东选集》第一卷",
        source_url="https://github.com/weiyinfu/MaoZeDongAnthology/blob/ref/src/000.md",
    )
    assert doc.author == "毛泽东"
    assert doc.article_title == "《中国社会各阶级的分析》"
    assert doc.written_year == 1925
    assert "题解说明" in doc.body
    assert "谁是我们的敌人" in doc.body
    assert "⑴" not in doc.body
    assert "〔2〕" not in doc.body
    assert "国家主义派指中国青年党" not in doc.body


def test_parse_prismscopes_volume_md_cleans_toc_noise_and_heading_spaces():
    assert collapse_cjk_heading_spaces("# 国 家 与 革 命") == "# 国家与革命"
    assert collapse_cjk_heading_spaces("## 第 一 篇 商 品 和 货 币") == "## 第一篇商品和货币"

    sample = """# 列 宁 全 集
1
全 世 界 无 产 者，联 合 起 来
LIENING QUANJI
1917年
本电子书制作者 诸夏怀斯社
联系邮箱 test@example.com
## 凡 例
1．编排说明短行
## 目 录
第一章 阶级社会和国家……12
第二章 国家与革命……45
# 国 家 与 革 命
## 第 一 章 阶级社会和国家

国家是阶级矛盾不可调和的产物和表现。在阶级矛盾客观上不能调和的地方、时候和条件下，便产生国家。
"""
    doc = parse_prismscopes_volume_md(
        sample,
        author="列宁",
        book_name="《列宁全集》",
        article_title="《列宁全集第31卷》",
        written_year=None,
        category="政治经济学",
        source_url="https://github.com/PrismScopes/marxist-classics-markdown/blob/ref/31.md",
    )
    assert doc.written_year == 1917
    assert "# 国家与革命" in doc.body
    assert "国家是阶级矛盾不可调和的产物和表现" in doc.body
    assert "诸夏怀斯社" not in doc.body
    assert "第一章 阶级社会和国家……12" not in doc.body


def test_parse_uploaded_text_supports_gb18030_and_frontmatter_override():
    gb_bytes = "# 论调研工作\n（一九六一年）\n\n没有调查就没有发言权，必须深入群众实际生活开展调查研究。".encode(
        "gb18030"
    )
    doc = parse_uploaded_text("survey.txt", gb_bytes, author="毛泽东")
    assert doc.author == "毛泽东"
    assert doc.article_title == "《论调研工作》"
    assert doc.written_year == 1961
    assert doc.source_tier == "custom"
    assert doc.source_url == "upload://survey.txt"

    fm_bytes = """---
author: "马克思"
book_name: "手稿选"
article_title: "《测试手稿》"
written_year: 1844
---

劳动异化是私有财产条件下劳动者与劳动产品相分离的产物。
""".encode("utf-8-sig")
    doc2 = parse_uploaded_text("manuscript.md", fm_bytes)
    assert doc2.author == "马克思"
    assert doc2.article_title == "《测试手稿》"
    assert doc2.written_year == 1844


def test_catalog_snapshot_and_pinned_url_security():
    sources, items, generated_at = load_catalog_snapshot(settings)
    assert generated_at
    counts = {s.id: s.item_count for s in sources}
    assert counts["core_10"] == 10
    assert counts["mao_anthology"] == 229
    assert counts["marxist_classics"] == 134
    assert len(items) == 373

    url = _build_pinned_raw_url(
        {"repo": "weiyinfu/MaoZeDongAnthology", "ref": "abc123"},
        "src/000-测试.md",
    )
    assert url.startswith("https://raw.githubusercontent.com/weiyinfu/MaoZeDongAnthology/abc123/src/")

    with pytest.raises(ValueError, match="Unsafe repo path"):
        _build_pinned_raw_url(
            {"repo": "weiyinfu/MaoZeDongAnthology", "ref": "abc123"},
            "../secrets.txt",
        )


@pytest.mark.asyncio
async def test_ingest_job_manager_progress_idempotency_and_cancellation():
    mgr = IngestJobManager(cfg=settings, session_factory=AsyncSessionLocal)
    unique_tag = uuid.uuid4().hex[:10]
    draft = parse_uploaded_text(
        f"test_{unique_tag}.md",
        f"# 异步入库测试篇_{unique_tag}\n\n这是用于验证异步入库管线幂等性与进度统计的测试段落。".encode(),
        author="测试作者",
        written_year=1937,
    )
    fake_gemini = FakeEmbedGemini()

    created_work_ids: list[int] = []
    try:
        # 1. First submission inserts work & chunks
        job1 = mgr.submit_drafts_job([draft], gemini=fake_gemini)  # type: ignore[arg-type]
        for _ in range(50):
            if job1.status in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)
        assert job1.status == "completed"
        assert job1.inserted_works == 1
        assert job1.skipped_works == 0
        assert job1.inserted_chunks >= 1
        assert job1.completed_items == 1

        async with AsyncSessionLocal() as sess:
            wid = await sess.scalar(select(Work.id).where(Work.content_hash == draft.content_hash))
            assert wid is not None
            created_work_ids.append(wid)

        # 2. Second identical submission skips idempotently
        job2 = mgr.submit_drafts_job([draft], gemini=fake_gemini)  # type: ignore[arg-type]
        for _ in range(50):
            if job2.status in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)
        assert job2.status == "completed"
        assert job2.inserted_works == 0
        assert job2.skipped_works == 1

        # 3. Mid-flight cancellation leaves no partial DB row
        cancel_tag = uuid.uuid4().hex[:10]
        long_body = "\n\n".join(
            [f"第{i}段测试语料，用于制造多个切片以验证运行中取消任务不会提交半截数据。" * 8 for i in range(6)]
        )
        draft_cancel = parse_uploaded_text(
            f"cancel_{cancel_tag}.md",
            f"# 取消测试_{cancel_tag}\n\n{long_body}".encode(),
            author="测试作者",
        )
        slow_gemini = FakeEmbedGemini(delay_per_call=0.15)
        job3 = mgr.submit_drafts_job([draft_cancel], gemini=slow_gemini)  # type: ignore[arg-type]
        await asyncio.sleep(0.08)
        mgr.cancel_job(job3.job_id)
        for _ in range(50):
            if job3.status in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.05)
        assert job3.status == "cancelled"

        async with AsyncSessionLocal() as sess:
            wid_cancel = await sess.scalar(
                select(Work.id).where(Work.content_hash == draft_cancel.content_hash)
            )
            assert wid_cancel is None
    finally:
        await mgr.shutdown()
        async with AsyncSessionLocal() as sess:
            for wid in created_work_ids:
                w = await sess.get(Work, wid)
                if w is not None:
                    await sess.delete(w)
            await sess.commit()


@pytest.mark.asyncio
async def test_api_catalog_upload_job_and_work_delete_roundtrip():
    local_mgr = IngestJobManager(cfg=settings, session_factory=AsyncSessionLocal)
    fake_gemini = FakeEmbedGemini()
    app.dependency_overrides[get_gemini_client] = lambda: fake_gemini
    app.dependency_overrides[get_job_manager] = lambda: local_mgr

    unique_tag = uuid.uuid4().hex[:10]
    created_work_id: int | None = None

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            # 1. UI contains bookshelf modal & job banner
            ui_resp = await ac.get("/")
            assert ui_resp.status_code == 200
            assert "bookshelfModal" in ui_resp.text
            assert "ingestJobBanner" in ui_resp.text

            # 2. Catalog endpoint returns pinned snapshot with 3 sources
            cat_resp = await ac.get("/catalog", params={"source_id": "core_10"})
            assert cat_resp.status_code == 200
            cat_data = cat_resp.json()
            assert len(cat_data["sources"]) == 3
            assert len(cat_data["items"]) == 10

            # 3. DELETE /works without confirm=true is rejected
            bad_clear = await ac.delete("/works")
            assert bad_clear.status_code == 400

            # 4. Upload a local markdown file -> async job completes -> work appears -> delete cleans up
            up_resp = await ac.post(
                "/ingest/upload",
                files={
                    "files": (
                        f"upload_{unique_tag}.md",
                        f"# 本地上传测试_{unique_tag}\n\n测试正文内容，用于端到端验证本地文件上传入库与删除。".encode(),
                        "text/markdown",
                    )
                },
                data={"author": "测试上传者", "written_year": "1949"},
            )
            assert up_resp.status_code == 202
            job_id = up_resp.json()["job_id"]

            final_job = None
            for _ in range(50):
                jr = await ac.get(f"/ingest/jobs/{job_id}")
                assert jr.status_code == 200
                final_job = jr.json()
                if final_job["status"] in ("completed", "failed", "cancelled"):
                    break
                await asyncio.sleep(0.05)

            assert final_job is not None
            assert final_job["status"] == "completed"
            assert final_job["inserted_works"] == 1

            works_resp = await ac.get("/works")
            assert works_resp.status_code == 200
            matched = [
                w for w in works_resp.json() if w["article_title"] == f"《本地上传测试_{unique_tag}》"
            ]
            assert len(matched) == 1
            created_work_id = matched[0]["id"]
            assert matched[0]["source_tier"] == "custom"

            # 5. Delete uploaded work cascades chunks cleanly
            del_resp = await ac.delete(f"/works/{created_work_id}")
            assert del_resp.status_code == 200
            assert del_resp.json()["deleted"] is True

            async with AsyncSessionLocal() as sess:
                rem = await sess.scalar(select(Chunk.id).where(Chunk.work_id == created_work_id))
                assert rem is None
            created_work_id = None
    finally:
        app.dependency_overrides.clear()
        await local_mgr.shutdown()
        if created_work_id is not None:
            async with AsyncSessionLocal() as sess:
                w = await sess.get(Work, created_work_id)
                if w is not None:
                    await sess.delete(w)
                await sess.commit()


def test_catalog_snapshot_overlays_recommended_and_theme_tags():
    """Catalog snapshot must overlay recommended flag and theme tags from data/catalog_tags.yaml."""
    from classic_rag.ingest.catalog import load_catalog_snapshot

    _, items, _ = load_catalog_snapshot()
    mao_recs = [it for it in items if it.source_id == "mao_anthology" and it.recommended]
    mc_recs = [it for it in items if it.source_id == "marxist_classics" and it.recommended]
    assert len(mao_recs) >= 30
    assert len(mc_recs) >= 15
    assert all(len(it.tags) >= 1 for it in mao_recs)
    assert all(len(it.tags) >= 1 for it in mc_recs)
