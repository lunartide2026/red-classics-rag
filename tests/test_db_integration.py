"""Integration test against real PostgreSQL (pgvector:pg16) verifying RRF hybrid search, filters & index plans."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import delete, func, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from classic_rag.config import settings
from classic_rag.db.models import Chunk, Work
from classic_rag.ingest.tokenizer import get_chinese_tokenizer
from classic_rag.rag.retriever import (
    HybridRetriever,
    SearchFilters,
    build_filter_predicates,
    build_hybrid_rrf_sql,
    format_halfvec_literal,
)


def _unit_vec(active_idx: int, dim: int = 1024) -> list[float]:
    vec = [0.001] * dim
    vec[active_idx] = 1.0
    return vec


@pytest.mark.asyncio
async def test_hybrid_rrf_search_and_metadata_filters():
    engine = create_async_engine(settings.database_url, echo=False)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    tok = get_chinese_tokenizer()
    retriever = HybridRetriever(settings)

    tag = uuid.uuid4().hex[:8]
    work_ids: list[int] = []

    try:
        async with session_factory() as session:
            w_marx = Work(
                author="马克思",
                book_name="《资本论》第一卷",
                article_title=f"《资本主义积累的一般规律-{tag}》",
                written_year=1867,
                category=f"test-{tag}",
                language="zh",
                source_tier="official",
                content_hash=f"test-marx-{tag}",
            )
            w_mao = Work(
                author="毛泽东",
                book_name="《毛泽东选集》第一卷",
                article_title=f"《矛盾论-{tag}》",
                written_year=1937,
                category=f"test-{tag}",
                language="zh",
                source_tier="official",
                content_hash=f"test-mao-{tag}",
            )
            session.add_all([w_marx, w_mao])
            await session.flush()
            work_ids = [w_marx.id, w_mao.id]

            c1_raw = "相对过剩人口是劳动供求规律借以运动的背景，资本积累不断生产出产业后备军。"
            c2_raw = "在复杂事物的发展过程中，必有一种是主要的矛盾，规定或影响着其他矛盾的存在和发展。"

            session.add_all(
                [
                    Chunk(
                        work_id=w_marx.id,
                        chunk_index=0,
                        content=f"【马克思｜《资本论》第一卷｜1867年】{c1_raw}",
                        raw_content=c1_raw,
                        embedding=_unit_vec(0),
                        tsv=func.to_tsvector("simple", tok.segment_for_index(c1_raw)),
                        token_count=len(c1_raw),
                    ),
                    Chunk(
                        work_id=w_mao.id,
                        chunk_index=0,
                        content=f"【毛泽东｜《矛盾论》｜1937年】{c2_raw}",
                        raw_content=c2_raw,
                        embedding=_unit_vec(1),
                        tsv=func.to_tsvector("simple", tok.segment_for_index(c2_raw)),
                        token_count=len(c2_raw),
                    ),
                ]
            )
            await session.commit()

            # 1. Hybrid search targeting Marx chunk (both vector & lexical match)
            tsq = tok.build_tsquery(["相对过剩人口", "产业后备军"])
            res_all = await retriever.search(
                session=session,
                query_embedding=_unit_vec(0),
                tsquery=tsq,
                filters=SearchFilters(category=f"test-{tag}"),
                top_k=5,
            )
            assert len(res_all) >= 1
            assert res_all[0].author == "马克思"
            assert res_all[0].vector_rank == 1
            assert res_all[0].lexical_rank == 1
            assert res_all[0].vector_distance is not None

            # 2. Metadata filter: restrict to author=毛泽东 & year 1930..1940
            res_mao = await retriever.search(
                session=session,
                query_embedding=_unit_vec(1),
                tsquery=tok.build_tsquery(["主要矛盾"]),
                filters=SearchFilters(author="毛泽东", year_from=1930, year_to=1940, category=f"test-{tag}"),
                top_k=5,
            )
            assert len(res_mao) >= 1
            assert all(r.author == "毛泽东" and 1930 <= (r.written_year or 0) <= 1940 for r in res_mao)
            assert any(r.work_id == w_mao.id for r in res_mao)
    finally:
        if work_ids:
            async with session_factory() as session:
                await session.execute(delete(Work).where(Work.id.in_(work_ids)))
                await session.commit()
        await engine.dispose()


@pytest.mark.asyncio
async def test_hybrid_rrf_sql_hits_hnsw_and_gin_indexes():
    """Verify PostgreSQL query planner hits HNSW & GIN indexes and avoids full-table CTE materialization."""
    engine = create_async_engine(settings.database_url, echo=False)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    try:
        async with session_factory() as session:
            await session.execute(text("SET LOCAL enable_seqscan = off"))
            await session.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))

            # 1. Unfiltered query MUST hit both ix_chunks_embedding_hnsw and ix_chunks_tsv_gin
            sql_unfiltered = build_hybrid_rrf_sql(filter_clauses=[], has_tsquery=True)
            unfiltered_rows = (
                await session.execute(
                    text(f"EXPLAIN {sql_unfiltered}"),
                    {
                        "query_embedding": format_halfvec_literal(_unit_vec(0)),
                        "tsquery": "矛盾 | 实践",
                        "top_k_vector": 20,
                        "top_k_lexical": 20,
                        "rrf_k": 60,
                        "top_k_final": 5,
                    },
                )
            ).scalars().all()
            unfiltered_plan = "\n".join(unfiltered_rows)
            assert "ix_chunks_embedding_hnsw" in unfiltered_plan, unfiltered_plan
            assert "ix_chunks_tsv_gin" in unfiltered_plan, unfiltered_plan
            assert "CTE Scan on filtered_chunks" not in unfiltered_plan

            # 2. Filtered query MUST use index scans (ix_works_author + ix_chunks_work_id or HNSW/GIN) without Seq Scan
            clauses, fparams = build_filter_predicates(SearchFilters(author="毛泽东"))
            sql_filtered = build_hybrid_rrf_sql(filter_clauses=clauses, has_tsquery=True)
            filtered_rows = (
                await session.execute(
                    text(f"EXPLAIN {sql_filtered}"),
                    {
                        **fparams,
                        "query_embedding": format_halfvec_literal(_unit_vec(0)),
                        "tsquery": "矛盾 | 实践",
                        "top_k_vector": 20,
                        "top_k_lexical": 20,
                        "rrf_k": 60,
                        "top_k_final": 5,
                    },
                )
            ).scalars().all()
            filtered_plan = "\n".join(filtered_rows)
            assert "ix_works_author" in filtered_plan, filtered_plan
            assert "Seq Scan" not in filtered_plan, filtered_plan
            assert "CTE Scan on filtered_chunks" not in filtered_plan
    finally:
        await engine.dispose()
