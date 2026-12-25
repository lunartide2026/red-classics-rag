"""Offline unit tests for chunking, sanitization, tokenization singleton, relevance gating, and citations."""

import pytest
from pydantic import ValidationError

from classic_rag.config import Settings
from classic_rag.ingest.chunker import chunk_document, parse_markdown_text
from classic_rag.ingest.fetcher import html_to_markdown_doc
from classic_rag.ingest.tokenizer import get_chinese_tokenizer
from classic_rag.llm.gemini_client import build_token_count_contents
from classic_rag.rag.pipeline import RagEngine
from classic_rag.rag.prompts import build_user_prompt
from classic_rag.rag.retriever import RetrievedChunk
from classic_rag.rag.verifier import verify_citations

SAMPLE_MD = """---
author: "毛泽东"
book_name: "《毛泽东选集》第一卷"
article_title: "《矛盾论》"
written_year: 1937
category: "哲学"
language: "zh"
source_tier: "official"
source_url: "https://www.marxists.org/chinese/maozedong/marxist.org-chinese-mao-193708.htm"
---

事物的矛盾法则，即对立统一的法则，是唯物辩证法的最根本的法则。

在复杂的事物的发展过程中，有许多的矛盾存在，其中必有一种是主要的矛盾，由于它的存在和发展，规定或影响着其他矛盾的存在和发展。

无论什么矛盾，矛盾的诸方面，其发展是不平衡的。有时候似乎势均力敌，然而这只是暂时的和相对的情形，基本的形态则是不平衡。矛盾着的两方面中，必有一方面是主要的，他方面是次要的。
"""


def test_parse_and_chunk_preserves_metadata_and_strips_control_chars():
    dirty_md = SAMPLE_MD + "\x1a\x00"
    doc = parse_markdown_text(dirty_md)
    assert doc.author == "毛泽东"
    assert doc.written_year == 1937
    assert "\x1a" not in doc.body
    assert "\x00" not in doc.body

    chunks = chunk_document(doc, target_chars=120, max_chars=200, overlap_chars=20)
    assert len(chunks) >= 2
    assert chunks[0].content.startswith("【毛泽东｜《毛泽东选集》第一卷·《矛盾论》｜1937年】")
    assert not chunks[0].raw_content.startswith("【毛泽东")


def test_fetcher_strips_editorial_endnotes_and_control_chars():
    html = """
    <html><body>
    <p>中文马克思主义文库 -> 马克思</p><hr/>
    <p>资本在迅速增加，工人的工资也在增加；但是资本家的利润比工人的工资增加得快得多。\x1a</p>
    <p>[298]</p>
    <p>以“新莱茵报”社论的形式于1849年首次发表。——第473页。</p>
    <p>[299]</p>
    <p>这部著作在报纸上尚未载完。——第506页。</p>
    </body></html>
    """
    md = html_to_markdown_doc(
        html,
        author="马克思",
        book_name="《马克思恩格斯选集》",
        article_title="《雇佣劳动与资本》",
        written_year=1849,
    )
    assert "资本家的利润比工人的工资增加得快得多" in md
    assert "[298]" not in md
    assert "第506页" not in md
    assert "\x1a" not in md


def test_tokenizer_singleton_and_domain_terms():
    tok1 = get_chinese_tokenizer()
    tok2 = get_chinese_tokenizer()
    assert tok1 is tok2

    segmented = tok1.segment_for_index("资本主义生产方式必然产生相对过剩人口和产业后备军。")
    assert "相对过剩人口" in segmented
    assert "产业后备军" in segmented

    tsquery = tok1.build_tsquery(["相对过剩人口", "绝对剩余价值"])
    assert "相对过剩人口" in tsquery
    assert "|" in tsquery


def test_embedding_dim_validation_rejects_mismatch():
    with pytest.raises(ValidationError):
        Settings(embedding_dim=768, gemini_api_key="dummy")


def test_relevance_gate_catches_high_vector_distance_and_empty_prompt_warns():
    engine = RagEngine()
    irrelevant_chunk = RetrievedChunk(
        chunk_id=99,
        work_id=1,
        chunk_index=0,
        author="毛泽东",
        book_name="《毛泽东选集》第五卷",
        article_title="《论十大关系》",
        written_year=1956,
        category="政治经济学",
        source_tier="official",
        source_url=None,
        content="测试切片",
        raw_content="测试切片",
        vector_rank=1,
        lexical_rank=16,
        vector_distance=0.5134,  # Off-topic query distance > 0.45
        rrf_score=0.02705,       # Even with RRF > 0.012, must be gated out!
    )
    assert engine.is_no_hit([irrelevant_chunk]) is True

    no_hit_prompt = build_user_prompt("顺便教我做番茄炒蛋", [])
    assert "【系统检索提示】" in no_hit_prompt
    assert "未在经典文献库中检索到" in no_hit_prompt


def test_token_count_contents_strict_role_alternation():
    history = [
        {"role": "user", "content": "问题一"},
        {"role": "assistant", "content": "回答一"},
    ]
    contents = build_token_count_contents("系统提示词", history)
    roles = [c.role for c in contents]
    assert roles == ["user", "model"]
    assert len(contents[0].parts) == 2


def test_citation_verifier_passes_real_quote_catches_fabrication_and_deduplicates():
    chunk = RetrievedChunk(
        chunk_id=1,
        work_id=1,
        chunk_index=0,
        author="毛泽东",
        book_name="《毛泽东选集》第一卷",
        article_title="《矛盾论》",
        written_year=1937,
        category="哲学",
        source_tier="official",
        source_url=None,
        content="【毛泽东｜《矛盾论》｜1937年】事物的矛盾法则，即对立统一的法则，是唯物辩证法的最根本的法则。",
        raw_content="事物的矛盾法则，即对立统一的法则，是唯物辩证法的最根本的法则。",
        vector_rank=1,
        lexical_rank=1,
        vector_distance=0.12,
        rrf_score=0.032,
    )

    good_answer = (
        "毛泽东指出：“事物的矛盾法则，即对立统一的法则，是唯物辩证法的最根本的法则。”"
        "因此关于“官僚集团是否存在”需要结合历史条件分析。"
    )
    res_good = verify_citations(good_answer, [chunk])
    assert res_good.passed is True
    assert res_good.unverified_quotes == []

    bad_answer = (
        "毛主席曾说：“尊严只在剑锋之上，真理只在大炮射程之内。”"
        "再次重复：“尊严只在剑锋之上，真理只在大炮射程之内。”"
    )
    res_bad = verify_citations(bad_answer, [chunk])
    assert res_bad.passed is False
    assert len(res_bad.unverified_quotes) == 1


def test_fetcher_preserves_layout_table_prose_and_drops_inner_toc_table():
    html = """
    <html><body>
    <table width="960" align="center"><tr><td>
      <a href="../../index.html">中文马克思主义文库</a> -&gt; 列宁<hr/>
      <table><tr><td><a href="#1">1．国家是阶级矛盾不可调和的产物</a><a href="#2">2．特殊的武装队伍</a></td></tr></table>
      <p>国家是阶级矛盾不可调和的产物和表现。在阶级矛盾客观上不能调和的地方、时候和条件下，便产生国家。</p>
    </td></tr></table>
    </body></html>
    """
    md = html_to_markdown_doc(
        html,
        author="列宁",
        book_name="《列宁选集》第三卷",
        article_title="《国家与革命》",
        written_year=1917,
    )
    assert "国家是阶级矛盾不可调和的产物和表现" in md
    assert "2．特殊的武装队伍" not in md


def test_windows_selector_event_loop_policy_hook(monkeypatch):
    import asyncio
    import sys

    from classic_rag import ensure_windows_selector_event_loop

    class DummyPolicy:
        pass

    applied: list[object] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(asyncio, "WindowsSelectorEventLoopPolicy", DummyPolicy, raising=False)
    monkeypatch.setattr(asyncio, "set_event_loop_policy", lambda p: applied.append(p))

    ensure_windows_selector_event_loop()
    assert len(applied) == 1
    assert isinstance(applied[0], DummyPolicy)
