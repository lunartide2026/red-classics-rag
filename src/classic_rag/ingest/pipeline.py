"""Idempotent ingestion pipeline with transactional vector-space fingerprint enforcement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from classic_rag.db.models import Chunk, Work
from classic_rag.ingest.chunker import (
    DocumentDraft,
    chunk_document,
    parse_markdown_file,
    validate_document_draft,
)
from classic_rag.ingest.tokenizer import ChineseTokenizer, get_chinese_tokenizer
from classic_rag.llm.base import EmbeddingProvider, ProviderBadRequestError

# PostgreSQL transaction-scoped advisory lock serializing vector-space commits & KB clears
KB_VECTOR_SPACE_ADVISORY_LOCK_ID = 88481024
LEGACY_GEMINI_EMBEDDING_SIGNATURE = "gemini:gemini-embedding-001"


class EmbeddingSpaceMismatchError(ValueError):
    """Raised when active Embedding model conflicts with existing corpus vector space."""

    def __init__(self, existing_signature: str, current_signature: str) -> None:
        self.existing_signature = existing_signature
        self.current_signature = current_signature
        super().__init__(
            f"向量空间不兼容：当前知识库由「{existing_signature}」构建，但你当前选用的向量化模型是「{current_signature}」。"
            f"不同向量模型的空间不能混用——请先前往「文献书架 → 已入库管理」清空知识库再重新导入，或在「API Key 设置」中将 Embedding 切回「{existing_signature}」。"
        )


@dataclass
class IngestStats:
    processed_files: int = 0
    inserted_works: int = 0
    skipped_works: int = 0
    inserted_chunks: int = 0


async def get_kb_embedding_signature(session: AsyncSession) -> str | None:
    """Return the active Embedding signature bound to current DB works, or None if DB is empty."""
    stmt = (
        select(
            func.coalesce(Work.embedding_model, LEGACY_GEMINI_EMBEDDING_SIGNATURE).label("sig")
        )
        .distinct()
        .order_by(text("1"))
    )
    sigs = [str(s).strip() for s in (await session.scalars(stmt)).all() if str(s).strip()]
    if not sigs:
        return None
    if len(sigs) > 1:
        raise EmbeddingSpaceMismatchError(
            sigs[0],
            f"检测到库内混杂多种向量指纹 ({', '.join(sigs)})",
        )
    return sigs[0]


async def assert_embedding_space_compatible(
    session: AsyncSession,
    embedder: EmbeddingProvider,
) -> None:
    """Validate credentials & ensure embedder signature matches existing DB vector space."""
    if hasattr(embedder, "validate_credentials"):
        embedder.validate_credentials()
    elif hasattr(embedder, "_resolve_api_key"):
        embedder._resolve_api_key()
    existing_sig = await get_kb_embedding_signature(session)
    current_sig = (getattr(embedder, "embedding_signature", "") or "").strip()
    if len(current_sig) > 128:
        raise ProviderBadRequestError(
            f"向量模型标识长度（{len(current_sig)} 字符）超过 128 字符上限。"
        )
    if existing_sig and current_sig and existing_sig != current_sig:
        raise EmbeddingSpaceMismatchError(existing_sig, current_sig)


async def ingest_document(
    session: AsyncSession,
    doc: DocumentDraft,
    gemini: EmbeddingProvider,
    tokenizer: ChineseTokenizer,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[bool, int]:
    """Ingest a single document idempotently using content_hash. Returns (inserted, chunk_count)."""
    validate_document_draft(doc)
    await assert_embedding_space_compatible(session, gemini)

    existing = await session.scalar(select(Work.id).where(Work.content_hash == doc.content_hash))
    if existing is not None:
        return False, 0

    drafts = chunk_document(doc)
    if not drafts:
        return False, 0

    if progress_cb is not None:
        progress_cb(0, len(drafts))

    embeddings = await gemini.embed_texts(
        [d.content for d in drafts],
        task_type="RETRIEVAL_DOCUMENT",
        progress_cb=progress_cb,
    )

    embed_sig = (getattr(gemini, "embedding_signature", "") or LEGACY_GEMINI_EMBEDDING_SIGNATURE).strip()

    try:
        # Serialize commit-time vector-space binding to prevent concurrent empty-DB or mid-clear races
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:lock_id)"),
            {"lock_id": KB_VECTOR_SPACE_ADVISORY_LOCK_ID},
        )
        await assert_embedding_space_compatible(session, gemini)

        existing_after_embed = await session.scalar(
            select(Work.id).where(Work.content_hash == doc.content_hash)
        )
        if existing_after_embed is not None:
            await session.rollback()
            return False, 0

        work = Work(
            author=doc.author,
            book_name=doc.book_name,
            article_title=doc.article_title,
            written_year=doc.written_year,
            category=doc.category,
            language=doc.language,
            source_tier=doc.source_tier,
            source_url=doc.source_url,
            embedding_model=embed_sig,
            content_hash=doc.content_hash,
        )
        session.add(work)
        await session.flush()

        for draft, vec in zip(drafts, embeddings, strict=True):
            segmented = tokenizer.segment_for_index(draft.content)
            chunk = Chunk(
                work_id=work.id,
                chunk_index=draft.chunk_index,
                content=draft.content,
                raw_content=draft.raw_content,
                embedding=vec,
                tsv=func.to_tsvector("simple", segmented),
                token_count=draft.token_count,
            )
            session.add(chunk)

        await session.commit()
    except BaseException:
        await session.rollback()
        raise

    return True, len(drafts)


async def ingest_directory(
    session: AsyncSession,
    directory: Path,
    gemini: EmbeddingProvider,
    tokenizer: ChineseTokenizer | None = None,
) -> IngestStats:
    tok = tokenizer or get_chinese_tokenizer()
    stats = IngestStats()

    md_files = sorted(directory.rglob("*.md"))
    for path in md_files:
        stats.processed_files += 1
        doc = parse_markdown_file(path)
        inserted, chunk_count = await ingest_document(session, doc, gemini, tok)
        if inserted:
            stats.inserted_works += 1
            stats.inserted_chunks += chunk_count
        else:
            stats.skipped_works += 1

    return stats
