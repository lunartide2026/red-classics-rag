"""PostgreSQL Hybrid Search (pgvector halfvec HNSW + tsvector GIN) fused via RRF.

Avoids full-table CTE materialization barriers while locking top-K inner subqueries (`AS MATERIALIZED`
after `LIMIT :top_k_*`) so PostgreSQL hits:
- ix_chunks_embedding_hnsw (pure `<=>` ORDER BY matching HNSW index expression, + iterative_scan when filtered)
- ix_chunks_tsv_gin (Bitmap Index Scan for lexical tsquery)
- ix_works_* + ix_chunks_work_id (for selective metadata filters on small subsets)
- chunks_pkey (deferred heap fetch of content/raw_content only for top_k_final winners)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from classic_rag.config import Settings
from classic_rag.config import settings as default_settings


@dataclass
class SearchFilters:
    author: str | None = None
    authors: list[str] | None = None
    year_from: int | None = None
    year_to: int | None = None
    category: str | None = None
    language: str | None = None
    source_tier: str | None = None


@dataclass
class RetrievedChunk:
    chunk_id: int
    work_id: int
    chunk_index: int
    author: str
    book_name: str
    article_title: str
    written_year: int | None
    category: str
    source_tier: str
    source_url: str | None
    content: str
    raw_content: str
    vector_rank: int | None
    lexical_rank: int | None
    vector_distance: float | None
    rrf_score: float

    @property
    def citation_label(self) -> str:
        year = f"{self.written_year}年" if self.written_year else "年份未详"
        return f"[{self.author}｜{self.article_title}｜{year}]"


def format_halfvec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def build_filter_predicates(flt: SearchFilters) -> tuple[list[str], dict[str, Any]]:
    """Build parameterized SQL predicates over `works w` without OR-NULL planner traps."""
    clauses: list[str] = []
    params: dict[str, Any] = {}

    if flt.author:
        clauses.append("w.author = :author")
        params["author"] = flt.author
    if flt.authors:
        clauses.append("w.author = ANY(:authors)")
        params["authors"] = flt.authors
    if flt.year_from is not None:
        clauses.append("w.written_year >= :year_from")
        params["year_from"] = flt.year_from
    if flt.year_to is not None:
        clauses.append("w.written_year <= :year_to")
        params["year_to"] = flt.year_to
    if flt.category:
        clauses.append("w.category = :category")
        params["category"] = flt.category
    if flt.language:
        clauses.append("w.language = :language")
        params["language"] = flt.language
    if flt.source_tier:
        clauses.append("w.source_tier = :source_tier")
        params["source_tier"] = flt.source_tier

    return clauses, params


def build_hybrid_rrf_sql(*, filter_clauses: list[str], has_tsquery: bool) -> str:
    """Construct index-friendly Hybrid RRF SQL tailored to active filters and lexical query presence."""
    has_filters = bool(filter_clauses)

    if has_filters:
        works_cte = f"""matching_works AS MATERIALIZED (
    SELECT COALESCE(array_agg(w.id), ARRAY[]::bigint[]) AS ids
    FROM works w
    WHERE {' AND '.join(filter_clauses)}
),
"""
        from_target = "chunks c, matching_works mw"
        vector_where = "WHERE c.work_id = ANY(mw.ids)"
        lexical_filter_and = "AND c.work_id = ANY(mw.ids)"
    else:
        works_cte = ""
        from_target = "chunks c"
        vector_where = ""
        lexical_filter_and = ""

    if has_tsquery:
        lexical_cte = f"""
lexical_raw AS MATERIALIZED (
    SELECT
        c.id AS chunk_id,
        ts_rank_cd(c.tsv, to_tsquery('simple', :tsquery)) AS lexical_score
    FROM {from_target}
    WHERE c.tsv @@ to_tsquery('simple', :tsquery)
      {lexical_filter_and}
    ORDER BY lexical_score DESC
    LIMIT :top_k_lexical
),
lexical_search AS (
    SELECT
        chunk_id,
        ROW_NUMBER() OVER (ORDER BY lexical_score DESC, chunk_id ASC) AS lexical_rank
    FROM lexical_raw
),"""
    else:
        lexical_cte = """
lexical_search AS (
    SELECT
        CAST(NULL AS bigint) AS chunk_id,
        CAST(NULL AS bigint) AS lexical_rank
    WHERE FALSE
),"""

    return f"""
WITH {works_cte}vector_raw AS MATERIALIZED (
    SELECT
        c.id AS chunk_id,
        (c.embedding <=> CAST(:query_embedding AS halfvec(1024))) AS vector_distance
    FROM {from_target}
    {vector_where}
    ORDER BY c.embedding <=> CAST(:query_embedding AS halfvec(1024))
    LIMIT :top_k_vector
),
vector_search AS (
    SELECT
        chunk_id,
        vector_distance,
        ROW_NUMBER() OVER (ORDER BY vector_distance ASC, chunk_id ASC) AS vector_rank
    FROM vector_raw
),
{lexical_cte}
rrf_top AS (
    SELECT
        COALESCE(v.chunk_id, l.chunk_id) AS chunk_id,
        v.vector_rank,
        l.lexical_rank,
        v.vector_distance,
        (
            COALESCE(1.0 / (:rrf_k + v.vector_rank), 0.0)
            + COALESCE(1.0 / (:rrf_k + l.lexical_rank), 0.0)
        ) AS rrf_score
    FROM vector_search v
    FULL OUTER JOIN lexical_search l ON v.chunk_id = l.chunk_id
    ORDER BY rrf_score DESC, COALESCE(v.vector_distance, 999.0) ASC
    LIMIT :top_k_final
)
SELECT
    c.id AS chunk_id,
    c.work_id,
    c.chunk_index,
    w.author,
    w.book_name,
    w.article_title,
    w.written_year,
    w.category,
    w.source_tier,
    w.source_url,
    c.content,
    c.raw_content,
    r.vector_rank,
    r.lexical_rank,
    COALESCE(
        r.vector_distance,
        (c.embedding <=> CAST(:query_embedding AS halfvec(1024)))
    ) AS vector_distance,
    r.rrf_score
FROM rrf_top r
JOIN chunks c ON c.id = r.chunk_id
JOIN works w ON w.id = c.work_id
ORDER BY r.rrf_score DESC, vector_distance ASC, c.id ASC
"""


class HybridRetriever:
    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or default_settings

    async def search(
        self,
        session: AsyncSession,
        query_embedding: list[float],
        tsquery: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        flt = filters or SearchFilters()
        filter_clauses, filter_params = build_filter_predicates(flt)
        clean_tsquery = (tsquery or "").strip()
        has_tsquery = bool(clean_tsquery)

        if filter_clauses:
            # Enable pgvector 0.8+/1.0 iterative HNSW scan so large filtered vector queries keep HNSW index scan
            await session.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))

        sql_str = build_hybrid_rrf_sql(
            filter_clauses=filter_clauses,
            has_tsquery=has_tsquery,
        )
        params: dict[str, Any] = {
            **filter_params,
            "query_embedding": format_halfvec_literal(query_embedding),
            "top_k_vector": self.cfg.top_k_vector,
            "rrf_k": self.cfg.rrf_k,
            "top_k_final": top_k or self.cfg.top_k_final,
        }
        if has_tsquery:
            params["tsquery"] = clean_tsquery
            params["top_k_lexical"] = self.cfg.top_k_lexical

        result = await session.execute(text(sql_str), params)
        rows = result.mappings().all()
        return [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                work_id=row["work_id"],
                chunk_index=row["chunk_index"],
                author=row["author"],
                book_name=row["book_name"],
                article_title=row["article_title"],
                written_year=row["written_year"],
                category=row["category"],
                source_tier=row["source_tier"],
                source_url=row["source_url"],
                content=row["content"],
                raw_content=row["raw_content"],
                vector_rank=row["vector_rank"],
                lexical_rank=row["lexical_rank"],
                vector_distance=(
                    float(row["vector_distance"]) if row["vector_distance"] is not None else None
                ),
                rrf_score=float(row["rrf_score"]),
            )
            for row in rows
        ]
