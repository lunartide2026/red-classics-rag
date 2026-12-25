"""FastAPI application for Classic Social Theory RAG Engine (multi-provider BYOK)."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import anthropic
import httpx
import openai
import psycopg
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from classic_rag import __version__
from classic_rag.api.schemas import (
    AppMetaResponse,
    BatchDeleteWorksRequest,
    CatalogItemResponse,
    CatalogResponse,
    CatalogSourceResponse,
    ChatModelOptionResponse,
    CompactRequest,
    CompactResponse,
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    DeleteWorkResponse,
    IngestCatalogRequest,
    IngestJobResponse,
    MessageItemResponse,
    ModelsListResponse,
    ProviderPresetResponse,
    QueryRequest,
    QueryResponse,
    SourceChunkResponse,
    WorkSummaryResponse,
)
from classic_rag.config import settings
from classic_rag.db.models import Chunk, Conversation, Message, Work
from classic_rag.db.session import get_session
from classic_rag.ingest.adapters import parse_uploaded_text
from classic_rag.ingest.catalog import (
    build_fresh_catalog_snapshot,
    get_catalog_with_status,
    load_catalog_snapshot,
    save_catalog_snapshot,
)
from classic_rag.ingest.chunker import parse_written_year_value
from classic_rag.ingest.jobs import (
    IngestJobManager,
    IngestQueueFullError,
    ingest_job_manager,
)
from classic_rag.ingest.pipeline import (
    KB_VECTOR_SPACE_ADVISORY_LOCK_ID,
    EmbeddingSpaceMismatchError,
    assert_embedding_space_compatible,
    get_kb_embedding_signature,
)
from classic_rag.ingest.tokenizer import get_chinese_tokenizer
from classic_rag.llm.base import (
    PROVIDER_PRESETS,
    ChatProvider,
    EmbeddingProvider,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderUpstreamError,
    close_shared_http_clients,
    get_provider_preset,
    sanitize_error_message,
    unwrap_provider_error,
)
from classic_rag.llm.factory import (
    ProviderSelection,
    has_server_chat_credential,
    has_server_embed_credential,
    provider_selection_from_settings,
    resolve_default_chat_model_for_provider,
    resolve_providers,
)
from classic_rag.rag.pipeline import RagEngine
from classic_rag.rag.retriever import SearchFilters

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{8,64}$")
_ALLOWED_UPLOAD_EXTS = {".md", ".markdown", ".txt"}
_MAX_UPLOAD_FILES = 20
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file
_MAX_TOTAL_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB per request
_UPLOAD_READ_CHUNK = 64 * 1024

_catalog_refresh_lock = asyncio.Lock()
_active_conversation_ops: set[int] = set()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    if sys.platform == "win32":
        proactor_cls = getattr(asyncio, "ProactorEventLoop", None)
        if proactor_cls is not None and isinstance(asyncio.get_running_loop(), proactor_cls):
            raise RuntimeError(
                "检测到 Windows ProactorEventLoop（与 psycopg3 异步驱动不兼容）。"
                "请改用 `uv run classic-rag serve` 启动服务。"
            )
    # Pre-warm jieba dictionary in a background thread so HTTP requests have 0ms tokenizer startup cost
    await asyncio.to_thread(get_chinese_tokenizer)
    try:
        yield
    finally:
        await ingest_job_manager.shutdown()
        await close_shared_http_clients()


app = FastAPI(
    title="Classic Social Theory RAG Engine",
    description="基于 PostgreSQL (pgvector + tsvector RRF) 的经典社会理论溯源与分析引擎",
    version=__version__,
    lifespan=lifespan,
)


def map_provider_exception_to_http(
    exc: Exception,
    *,
    default_upstream_status: int = 502,
    prefix: str = "",
) -> HTTPException:
    """Translate multi-vendor SDK & domain exceptions into accurate, sanitized HTTPExceptions."""
    unwrapped = unwrap_provider_error(exc)
    if isinstance(unwrapped, Exception):
        exc = unwrapped
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, EmbeddingSpaceMismatchError):
        return HTTPException(status_code=409, detail=sanitize_error_message(exc))
    if isinstance(exc, IngestQueueFullError):
        return HTTPException(status_code=429, detail=sanitize_error_message(exc))

    if isinstance(exc, (SQLAlchemyError, psycopg.Error)):
        logger.error("Database error handled by API boundary: %s", sanitize_error_message(exc))
        return HTTPException(
            status_code=503,
            detail="数据库服务暂时不可用或执行异常，请检查 PostgreSQL 状态后重试。",
        )

    safe_msg = sanitize_error_message(exc)
    detail = f"{prefix}{safe_msg}" if prefix else safe_msg

    if isinstance(
        exc,
        (
            ProviderAuthError,
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
        ),
    ):
        return HTTPException(status_code=401, detail=detail)

    if isinstance(
        exc,
        (
            ProviderRateLimitError,
            openai.RateLimitError,
            anthropic.RateLimitError,
        ),
    ):
        return HTTPException(status_code=429, detail=detail)

    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            openai.APITimeoutError,
            anthropic.APITimeoutError,
        ),
    ):
        return HTTPException(status_code=504, detail=detail)

    if isinstance(
        exc,
        (
            json.JSONDecodeError,
            httpx.TransportError,
            openai.APIConnectionError,
            anthropic.APIConnectionError,
            openai.InternalServerError,
            anthropic.InternalServerError,
        ),
    ):
        return HTTPException(status_code=502, detail=detail)

    if isinstance(
        exc,
        (
            ProviderBadRequestError,
            openai.BadRequestError,
            openai.NotFoundError,
            openai.UnprocessableEntityError,
            anthropic.BadRequestError,
            anthropic.NotFoundError,
            anthropic.UnprocessableEntityError,
            ValueError,
        ),
    ):
        return HTTPException(status_code=400, detail=detail)

    # Inspect google-genai APIError status codes dynamically without importing private internals
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    low = safe_msg.lower()
    if status_code in (401, 403) or "api_key_invalid" in low or "api key not valid" in low:
        return HTTPException(status_code=401, detail=detail)
    if status_code == 429 or "resource_exhausted" in low:
        return HTTPException(status_code=429, detail=detail)
    if status_code in (400, 404, 422):
        return HTTPException(status_code=400, detail=detail)
    if isinstance(status_code, int) and status_code >= 500:
        return HTTPException(status_code=502, detail=detail)

    if isinstance(exc, ProviderUpstreamError):
        return HTTPException(status_code=502, detail=detail)

    # Legacy RuntimeError fallback (e.g., custom test stubs raising RuntimeError for missing credentials)
    if isinstance(exc, RuntimeError) and ("key" in low or "密钥" in low or "不提供向量化" in low):
        return HTTPException(status_code=401, detail=detail)

    return HTTPException(status_code=default_upstream_status, detail=detail)


def get_job_manager() -> IngestJobManager:
    return ingest_job_manager


def get_client_id(
    x_client_id: str | None = Header(default=None, alias="X-Client-Id"),
) -> str | None:
    if x_client_id is None:
        return None
    cleaned = x_client_id.strip()
    if not cleaned:
        return None
    if not _CLIENT_ID_RE.fullmatch(cleaned):
        raise HTTPException(status_code=400, detail="Invalid X-Client-Id format")
    return cleaned


def _has_valid_admin_token(
    x_admin_token: str | None = None,
    authorization: str | None = None,
) -> bool:
    expected = (settings.admin_token or "").strip()
    if not expected:
        return False
    candidate = (x_admin_token or "").strip()
    if not candidate and authorization:
        auth = authorization.strip()
        if auth.lower().startswith("bearer "):
            candidate = auth[7:].strip()
    return bool(
        candidate and hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))
    )


def require_kb_write_access(
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce optional ADMIN_TOKEN on global knowledge-base write/delete endpoints when configured."""
    expected = (settings.admin_token or "").strip()
    if not expected:
        return
    if not _has_valid_admin_token(x_admin_token, authorization):
        raise HTTPException(
            status_code=403,
            detail="当前服务端已启用知识库写入保护，请提供有效的 X-Admin-Token。",
        )


def get_provider_selection(
    x_api_provider: str | None = Header(default=None, alias="X-API-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_api_base_url: str | None = Header(default=None, alias="X-API-Base-Url"),
    x_embed_provider: str | None = Header(default=None, alias="X-Embed-Provider"),
    x_embed_key: str | None = Header(default=None, alias="X-Embed-Key"),
    x_embed_base_url: str | None = Header(default=None, alias="X-Embed-Base-Url"),
    x_embed_model: str | None = Header(default=None, alias="X-Embed-Model"),
) -> ProviderSelection:
    srv = provider_selection_from_settings(settings)
    hdr_chat_pid = (x_api_provider or "").strip().lower()
    chat_pid = hdr_chat_pid or srv.chat_provider
    same_as_server_chat = chat_pid == srv.chat_provider

    chat_key = (x_api_key or "").strip() or (srv.chat_api_key if same_as_server_chat else "")
    chat_base = (x_api_base_url or "").strip() or (
        srv.chat_base_url if same_as_server_chat else ""
    )

    hdr_ep = (x_embed_provider or "").strip().lower()
    if hdr_ep:
        embed_pid = hdr_ep
    elif not hdr_chat_pid or same_as_server_chat:
        embed_pid = srv.embed_provider
    else:
        embed_pid = "same"

    same_as_server_embed = embed_pid == srv.embed_provider and (
        embed_pid not in ("", "same") or same_as_server_chat
    )
    embed_key = (x_embed_key or "").strip() or (
        srv.embed_api_key if same_as_server_embed else ""
    )
    embed_base = (x_embed_base_url or "").strip() or (
        srv.embed_base_url if same_as_server_embed else ""
    )
    embed_model = (x_embed_model or "").strip() or (
        srv.embed_model if same_as_server_embed else ""
    )

    return ProviderSelection(
        chat_provider=chat_pid,
        chat_api_key=chat_key,
        chat_base_url=chat_base,
        embed_provider=embed_pid,
        embed_api_key=embed_key,
        embed_base_url=embed_base,
        embed_model=embed_model,
    )


def get_providers(
    sel: ProviderSelection = Depends(get_provider_selection),
) -> tuple[ChatProvider, EmbeddingProvider]:
    try:
        return resolve_providers(sel, settings)
    except Exception as exc:
        raise map_provider_exception_to_http(exc, default_upstream_status=400) from exc


def get_gemini_client(
    providers: tuple[ChatProvider, EmbeddingProvider] = Depends(get_providers),
) -> EmbeddingProvider:
    """Return active EmbeddingProvider (named get_gemini_client for backward test compatibility)."""
    return providers[1]


def get_rag_engine(
    providers: tuple[ChatProvider, EmbeddingProvider] = Depends(get_providers),
) -> RagEngine:
    chat_client, embed_client = providers
    return RagEngine(llm=chat_client, embedder=embed_client, cfg=settings)


async def _get_owned_conversation(
    session: AsyncSession,
    conversation_id: int,
    client_id: str | None,
) -> Conversation:
    conv = await session.get(Conversation, conversation_id)
    if conv is None or conv.client_id != client_id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


def _to_filters(req: QueryRequest) -> SearchFilters | None:
    if req.filters is None:
        return None
    yf = req.filters.year_from
    yt = req.filters.year_to
    if yf is not None and yt is not None and yf > yt:
        yf, yt = yt, yf
    return SearchFilters(
        author=req.filters.author,
        authors=req.filters.authors,
        year_from=yf,
        year_to=yt,
        category=req.filters.category,
        language=req.filters.language,
        source_tier=req.filters.source_tier,
    )


async def _read_upload_bounded(
    up: UploadFile,
    *,
    filename: str,
    max_file_bytes: int,
    remaining_total_bytes: int,
) -> bytes:
    """Read an UploadFile incrementally so oversized payloads are rejected without buffering GBs in RAM."""
    chunks: list[bytes] = []
    size = 0
    while True:
        piece = await up.read(_UPLOAD_READ_CHUNK)
        if not piece:
            break
        size += len(piece)
        if size > max_file_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"文件 {filename} 超过单文件 20 MB 上限。",
            )
        if size > remaining_total_bytes:
            raise HTTPException(
                status_code=413,
                detail="单次批量上传总体积超过 50 MB 上限，请分批上传。",
            )
        chunks.append(piece)
    return b"".join(chunks)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health(session: AsyncSession = Depends(get_session)) -> dict[str, str]:
    await session.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.get("/providers", response_model=list[ProviderPresetResponse])
async def list_providers() -> list[ProviderPresetResponse]:
    return [ProviderPresetResponse(**p.to_dict()) for p in PROVIDER_PRESETS]


@app.get("/meta", response_model=AppMetaResponse)
async def app_meta(
    chat_model: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
    engine: RagEngine = Depends(get_rag_engine),
) -> AppMetaResponse:
    default_chat = resolve_default_chat_model_for_provider(engine.llm.provider_id, settings)
    target_model = (chat_model or default_chat).strip()
    limit = await engine.llm.get_context_window_limit(model_override=target_model)
    works_count = int((await session.scalar(select(func.count(Work.id)))) or 0)
    chunks_count = int((await session.scalar(select(func.count(Chunk.id)))) or 0)
    try:
        kb_embed = await get_kb_embedding_signature(session)
    except EmbeddingSpaceMismatchError as exc:
        kb_embed = exc.existing_signature
    active_embed = (getattr(engine.embedder, "embedding_signature", "") or "").strip()
    srv_default_pid = (settings.chat_provider or "gemini").strip().lower()

    return AppMetaResponse(
        default_provider=srv_default_pid,
        chat_model=target_model,
        chat_thinking_level=settings.chat_thinking_level,
        rewrite_model=settings.rewrite_model if engine.llm.provider_id == "gemini" else target_model,
        embedding_model=active_embed,
        context_window_limit=limit,
        has_server_key=has_server_chat_credential(settings),
        has_server_embed_key=has_server_embed_credential(settings),
        admin_token_required=bool((settings.admin_token or "").strip()),
        works_count=works_count,
        chunks_count=chunks_count,
        kb_embedding_model=kb_embed,
        active_embedding_model=active_embed,
    )


@app.get("/models", response_model=ModelsListResponse)
async def list_chat_models(
    session: AsyncSession = Depends(get_session),
    engine: RagEngine = Depends(get_rag_engine),
) -> ModelsListResponse:
    try:
        options = await engine.llm.list_chat_models()
    except Exception as exc:
        raise map_provider_exception_to_http(
            exc,
            default_upstream_status=400,
            prefix="API Key 验证或拉取模型列表失败：",
        ) from exc

    kb_embed: str | None = None
    active_embed = (getattr(engine.embedder, "embedding_signature", "") or "").strip()
    embed_ready = True
    embed_warning = ""
    try:
        kb_embed = await get_kb_embedding_signature(session)
        await assert_embedding_space_compatible(session, engine.embedder)
    except EmbeddingSpaceMismatchError as exc:
        kb_embed = kb_embed or exc.existing_signature
        embed_ready = False
        embed_warning = sanitize_error_message(exc)
    except Exception as exc:
        embed_ready = False
        embed_warning = sanitize_error_message(exc)

    preset = get_provider_preset(engine.llm.provider_id)
    preferred = resolve_default_chat_model_for_provider(engine.llm.provider_id, settings)
    option_ids = {o.id for o in options}
    if preferred and preferred in option_ids:
        default_model = preferred
    elif preset and preset.default_chat_model and preset.default_chat_model in option_ids:
        default_model = preset.default_chat_model
    elif options:
        default_model = options[0].id
    else:
        default_model = preferred

    return ModelsListResponse(
        provider=engine.llm.provider_id,
        default_model=default_model,
        default_thinking_level=settings.chat_thinking_level,
        has_server_key=has_server_chat_credential(settings),
        embed_signature=active_embed,
        embed_ready=embed_ready,
        embed_warning=embed_warning,
        kb_embedding_model=kb_embed,
        models=[
            ChatModelOptionResponse(
                id=o.id,
                display_name=o.display_name,
                input_token_limit=o.input_token_limit,
                supported_efforts=o.supported_efforts,
            )
            for o in options
        ],
    )


@app.get("/works", response_model=list[WorkSummaryResponse])
async def list_works(session: AsyncSession = Depends(get_session)) -> list[WorkSummaryResponse]:
    stmt = (
        select(
            Work.id,
            Work.author,
            Work.book_name,
            Work.article_title,
            Work.written_year,
            Work.category,
            Work.language,
            Work.source_tier,
            Work.source_url,
            Work.embedding_model,
            func.count(Chunk.id).label("chunk_count"),
        )
        .outerjoin(Chunk, Chunk.work_id == Work.id)
        .group_by(Work.id)
        .order_by(Work.author, Work.written_year.asc().nulls_last(), Work.id)
    )
    rows = (await session.execute(stmt)).all()
    return [
        WorkSummaryResponse(
            id=r.id,
            author=r.author,
            book_name=r.book_name,
            article_title=r.article_title,
            written_year=r.written_year,
            category=r.category,
            language=r.language,
            source_tier=r.source_tier,
            source_url=r.source_url,
            embedding_model=r.embedding_model,
            chunk_count=r.chunk_count,
        )
        for r in rows
    ]


@app.post(
    "/works/batch-delete",
    response_model=DeleteWorkResponse,
    dependencies=[Depends(require_kb_write_access)],
)
async def batch_delete_works(
    req: BatchDeleteWorksRequest,
    session: AsyncSession = Depends(get_session),
) -> DeleteWorkResponse:
    await session.execute(
        text("SELECT pg_advisory_xact_lock(:lock_id)"),
        {"lock_id": KB_VECTOR_SPACE_ADVISORY_LOCK_ID},
    )
    unique_ids = sorted(set(req.work_ids))
    existing_ids = list(
        (await session.scalars(select(Work.id).where(Work.id.in_(unique_ids)))).all()
    )
    if not existing_ids:
        await session.rollback()
        return DeleteWorkResponse(deleted=True, deleted_works=0)
    await session.execute(delete(Work).where(Work.id.in_(existing_ids)))
    await session.commit()
    return DeleteWorkResponse(deleted=True, deleted_works=len(existing_ids))


@app.delete(
    "/works/{work_id}",
    response_model=DeleteWorkResponse,
    dependencies=[Depends(require_kb_write_access)],
)
async def delete_work(
    work_id: int,
    session: AsyncSession = Depends(get_session),
) -> DeleteWorkResponse:
    await session.execute(
        text("SELECT pg_advisory_xact_lock(:lock_id)"),
        {"lock_id": KB_VECTOR_SPACE_ADVISORY_LOCK_ID},
    )
    work = await session.get(Work, work_id)
    if work is None:
        await session.rollback()
        raise HTTPException(status_code=404, detail="Work not found")
    await session.delete(work)
    await session.commit()
    return DeleteWorkResponse(deleted=True, deleted_works=1)


@app.delete(
    "/works",
    response_model=DeleteWorkResponse,
    dependencies=[Depends(require_kb_write_access)],
)
async def clear_all_works(
    confirm: bool = Query(default=False, description="必须显式传入 confirm=true 才执行清空"),
    session: AsyncSession = Depends(get_session),
    job_manager: IngestJobManager = Depends(get_job_manager),
) -> DeleteWorkResponse:
    if not confirm:
        raise HTTPException(status_code=400, detail="清空知识库需要显式确认参数 ?confirm=true")
    if job_manager.has_active_jobs():
        raise HTTPException(
            status_code=409,
            detail="当前有正在运行的后台入库任务，请先取消入库任务后再清空知识库。",
        )
    await session.execute(
        text("SELECT pg_advisory_xact_lock(:lock_id)"),
        {"lock_id": KB_VECTOR_SPACE_ADVISORY_LOCK_ID},
    )
    count = int((await session.scalar(select(func.count(Work.id)))) or 0)
    await session.execute(delete(Work))
    await session.commit()
    return DeleteWorkResponse(deleted=True, deleted_works=count)


# --- Bookshelf Catalog & Async Ingestion Endpoints ---


@app.get("/catalog", response_model=CatalogResponse)
async def get_catalog(
    source_id: str | None = Query(default=None),
    author: str | None = Query(default=None),
    q: str | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
) -> CatalogResponse:
    sources, items, generated_at = await get_catalog_with_status(session, settings)

    if source_id:
        items = [it for it in items if it.source_id == source_id]
    if author:
        items = [it for it in items if it.author == author]
    if q and q.strip():
        kw = q.strip().lower()
        items = [
            it
            for it in items
            if kw in it.article_title.lower()
            or kw in it.book_name.lower()
            or kw in it.group.lower()
            or kw in it.author.lower()
        ]

    return CatalogResponse(
        generated_at=generated_at,
        sources=[CatalogSourceResponse(**asdict(s)) for s in sources],
        items=[CatalogItemResponse(**asdict(it)) for it in items],
    )


@app.post(
    "/catalog/refresh",
    response_model=CatalogResponse,
    dependencies=[Depends(require_kb_write_access)],
)
async def refresh_catalog(
    session: AsyncSession = Depends(get_session),
) -> CatalogResponse:
    try:
        async with _catalog_refresh_lock:
            snapshot = await build_fresh_catalog_snapshot(settings)
            save_catalog_snapshot(snapshot, settings)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"刷新线上书架目录失败：{sanitize_error_message(exc)}",
        ) from exc

    sources, items, generated_at = await get_catalog_with_status(session, settings)
    return CatalogResponse(
        generated_at=generated_at,
        sources=[CatalogSourceResponse(**asdict(s)) for s in sources],
        items=[CatalogItemResponse(**asdict(it)) for it in items],
    )


@app.post(
    "/ingest/catalog",
    status_code=202,
    response_model=IngestJobResponse,
    dependencies=[Depends(require_kb_write_access)],
)
async def ingest_from_catalog(
    req: IngestCatalogRequest,
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
    embedder: EmbeddingProvider = Depends(get_gemini_client),
    job_manager: IngestJobManager = Depends(get_job_manager),
) -> IngestJobResponse:
    try:
        await assert_embedding_space_compatible(session, embedder)
    except Exception as exc:
        raise map_provider_exception_to_http(exc) from exc

    _, all_items, _ = load_catalog_snapshot(settings)
    by_id = {it.item_id: it for it in all_items}

    selected = []
    seen_ids: set[str] = set()

    if req.preset == "core_10":
        for it in all_items:
            if it.source_id == "core_10" and it.item_id not in seen_ids:
                seen_ids.add(it.item_id)
                selected.append(it)

    for iid in req.item_ids:
        if iid in seen_ids:
            continue
        item = by_id.get(iid)
        if item is not None:
            seen_ids.add(iid)
            selected.append(item)

    if not selected:
        raise HTTPException(status_code=400, detail="未匹配到任何有效的书架文献条目，请重新勾选。")

    try:
        job = job_manager.submit_catalog_job(
            selected,
            gemini=embedder,
            owner_client_id=client_id,
        )
    except Exception as exc:
        raise map_provider_exception_to_http(exc) from exc
    return IngestJobResponse(**job.to_dict())


@app.post(
    "/ingest/upload",
    status_code=202,
    response_model=IngestJobResponse,
    dependencies=[Depends(require_kb_write_access)],
)
async def ingest_upload_files(
    files: list[UploadFile] = File(...),
    author: str | None = Form(default=None),
    book_name: str | None = Form(default=None),
    article_title: str | None = Form(default=None),
    written_year: str | None = Form(default=None),
    category: str | None = Form(default=None),
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
    embedder: EmbeddingProvider = Depends(get_gemini_client),
    job_manager: IngestJobManager = Depends(get_job_manager),
) -> IngestJobResponse:
    try:
        await assert_embedding_space_compatible(session, embedder)
    except Exception as exc:
        raise map_provider_exception_to_http(exc) from exc

    if not files:
        raise HTTPException(status_code=400, detail="请至少选择一个 .md 或 .txt 文件。")
    if len(files) > _MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"单次最多上传 {_MAX_UPLOAD_FILES} 个文件，请分批提交。",
        )

    parsed_year: int | None = None
    if written_year and written_year.strip():
        try:
            parsed_year = parse_written_year_value(written_year.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    drafts = []
    single_file = len(files) == 1
    total_bytes = 0
    for up in files:
        fname = Path((up.filename or "upload.txt").strip()).name or "upload.txt"
        ext = Path(fname).suffix.lower()
        if ext not in _ALLOWED_UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型 {fname}，仅支持 .md / .markdown / .txt 文件。",
            )
        raw_bytes = await _read_upload_bounded(
            up,
            filename=fname,
            max_file_bytes=_MAX_UPLOAD_BYTES,
            remaining_total_bytes=_MAX_TOTAL_UPLOAD_BYTES - total_bytes,
        )
        if not raw_bytes:
            raise HTTPException(status_code=400, detail=f"文件 {fname} 为空。")
        total_bytes += len(raw_bytes)
        try:
            draft = await asyncio.to_thread(
                parse_uploaded_text,
                fname,
                raw_bytes,
                author=author,
                book_name=book_name,
                article_title=article_title if single_file else None,
                written_year=parsed_year,
                category=category,
                source_tier="custom",
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"解析文件 {fname} 失败：{sanitize_error_message(exc)}",
            ) from exc
        drafts.append(draft)

    try:
        job = job_manager.submit_drafts_job(
            drafts,
            gemini=embedder,
            owner_client_id=client_id,
        )
    except Exception as exc:
        raise map_provider_exception_to_http(exc) from exc
    return IngestJobResponse(**job.to_dict())


@app.get("/ingest/jobs", response_model=list[IngestJobResponse])
async def list_ingest_jobs(
    client_id: str | None = Depends(get_client_id),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    job_manager: IngestJobManager = Depends(get_job_manager),
) -> list[IngestJobResponse]:
    is_admin = _has_valid_admin_token(x_admin_token, authorization)
    return [
        IngestJobResponse(**j.to_dict())
        for j in job_manager.list_jobs(client_id=client_id, enforce_owner=not is_admin)
    ]


@app.get("/ingest/jobs/{job_id}", response_model=IngestJobResponse)
async def get_ingest_job(
    job_id: str,
    client_id: str | None = Depends(get_client_id),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    job_manager: IngestJobManager = Depends(get_job_manager),
) -> IngestJobResponse:
    is_admin = _has_valid_admin_token(x_admin_token, authorization)
    job = job_manager.get_job(job_id, client_id=client_id, enforce_owner=not is_admin)
    if job is None:
        raise HTTPException(status_code=404, detail="Ingest job not found")
    return IngestJobResponse(**job.to_dict())


@app.post("/ingest/jobs/{job_id}/cancel", response_model=IngestJobResponse)
async def cancel_ingest_job(
    job_id: str,
    client_id: str | None = Depends(get_client_id),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    job_manager: IngestJobManager = Depends(get_job_manager),
) -> IngestJobResponse:
    is_admin = _has_valid_admin_token(x_admin_token, authorization)
    job = await job_manager.cancel_job_and_wait(
        job_id,
        client_id=client_id,
        enforce_owner=not is_admin,
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Ingest job not found")
    return IngestJobResponse(**job.to_dict())


# --- Conversations & RAG Query ---


@app.get("/conversations", response_model=list[ConversationSummaryResponse])
async def list_conversations(
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
) -> list[ConversationSummaryResponse]:
    cond = Conversation.client_id == client_id if client_id is not None else Conversation.client_id.is_(None)
    stmt = (
        select(Conversation)
        .where(cond)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
    )
    rows = (await session.scalars(stmt)).all()
    return [
        ConversationSummaryResponse(
            id=c.id,
            title=c.title,
            last_prompt_tokens=c.last_prompt_tokens,
            last_cached_tokens=c.last_cached_tokens,
            has_summary=bool(c.summary),
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in rows
    ]


@app.post("/conversations", response_model=ConversationSummaryResponse)
async def create_conversation(
    req: ConversationCreateRequest | None = None,
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
) -> ConversationSummaryResponse:
    title = (req.title.strip() if req and req.title else "") or "新对话"
    conv = Conversation(title=title, client_id=client_id)
    session.add(conv)
    await session.commit()
    await session.refresh(conv)
    return ConversationSummaryResponse(
        id=conv.id,
        title=conv.title,
        last_prompt_tokens=conv.last_prompt_tokens,
        last_cached_tokens=conv.last_cached_tokens,
        has_summary=False,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@app.get("/conversations/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: int,
    chat_model: str | None = Query(default=None),
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
    engine: RagEngine = Depends(get_rag_engine),
) -> ConversationDetailResponse:
    conv = await _get_owned_conversation(session, conversation_id, client_id)

    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.asc())
    )
    msgs = list((await session.scalars(stmt)).all())
    context_limit = await engine.llm.get_context_window_limit(model_override=chat_model)

    return ConversationDetailResponse(
        id=conv.id,
        title=conv.title,
        summary=conv.summary,
        compacted_before_msg_id=conv.compacted_before_msg_id,
        last_prompt_tokens=conv.last_prompt_tokens,
        last_cached_tokens=conv.last_cached_tokens,
        context_window_limit=context_limit,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[
            MessageItemResponse(
                id=m.id,
                role=m.role,
                content=m.content,
                rewrite_keywords=m.rewrite_keywords or [],
                sources=m.sources or [],
                citation_verified=m.citation_verified,
                unverified_quotes=m.unverified_quotes or [],
                refused=m.refused,
                created_at=m.created_at,
            )
            for m in msgs
        ],
    )


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: int,
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
) -> dict[str, bool]:
    conv = await _get_owned_conversation(session, conversation_id, client_id)
    await session.delete(conv)
    await session.commit()
    return {"deleted": True}


@app.post("/conversations/{conversation_id}/messages/stream")
async def chat_stream_endpoint(
    conversation_id: int,
    req: QueryRequest,
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
    engine: RagEngine = Depends(get_rag_engine),
) -> StreamingResponse:
    conv = await _get_owned_conversation(session, conversation_id, client_id)
    if conversation_id in _active_conversation_ops:
        raise HTTPException(
            status_code=409,
            detail="当前会话正在生成回复或压缩上下文，请等待完成后再试。",
        )
    _active_conversation_ops.add(conversation_id)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for evt in engine.chat_stream(
                session=session,
                conversation=conv,
                question=req.question,
                filters=_to_filters(req),
                top_k=req.top_k,
                chat_model=req.chat_model,
                thinking_level=req.thinking_level,
            ):
                payload = json.dumps(evt["data"], ensure_ascii=False)
                yield f"event: {evt['event']}\ndata: {payload}\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            await session.rollback()
            raise
        except Exception as exc:
            await session.rollback()
            http_exc = map_provider_exception_to_http(exc)
            err_payload = json.dumps(
                {"message": str(http_exc.detail), "status": http_exc.status_code},
                ensure_ascii=False,
            )
            yield f"event: error\ndata: {err_payload}\n\n"
        finally:
            _active_conversation_ops.discard(conversation_id)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/conversations/{conversation_id}/compact", response_model=CompactResponse)
async def compact_conversation_endpoint(
    conversation_id: int,
    req: CompactRequest | None = None,
    client_id: str | None = Depends(get_client_id),
    session: AsyncSession = Depends(get_session),
    engine: RagEngine = Depends(get_rag_engine),
) -> CompactResponse:
    conv = await _get_owned_conversation(session, conversation_id, client_id)
    if conversation_id in _active_conversation_ops:
        raise HTTPException(
            status_code=409,
            detail="当前会话正在生成回复或压缩上下文，请等待完成后再试。",
        )
    _active_conversation_ops.add(conversation_id)
    try:
        result = await engine.compact_conversation(
            session,
            conv,
            chat_model=req.chat_model if req else None,
        )
        return CompactResponse(**result)
    except Exception as exc:
        await session.rollback()
        raise map_provider_exception_to_http(exc) from exc
    finally:
        _active_conversation_ops.discard(conversation_id)


@app.post("/query", response_model=QueryResponse)
async def query_rag(
    req: QueryRequest,
    session: AsyncSession = Depends(get_session),
    engine: RagEngine = Depends(get_rag_engine),
) -> QueryResponse:
    try:
        result = await engine.ask(
            session=session,
            question=req.question,
            filters=_to_filters(req),
            top_k=req.top_k,
            chat_model=req.chat_model,
            thinking_level=req.thinking_level,
        )
    except Exception as exc:
        raise map_provider_exception_to_http(exc) from exc

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        refused=result.refused,
        citation_verified=result.citation_check.passed,
        unverified_quotes=result.citation_check.unverified_quotes,
        rewrite_keywords=result.rewrite.keywords,
        rewritten_query=result.rewrite.rewritten_query,
        sources=[
            SourceChunkResponse(
                chunk_id=c.chunk_id,
                citation=c.citation_label,
                author=c.author,
                book_name=c.book_name,
                article_title=c.article_title,
                written_year=c.written_year,
                source_tier=c.source_tier,
                source_url=c.source_url,
                rrf_score=round(c.rrf_score, 5),
                excerpt=c.raw_content[:200],
            )
            for c in result.chunks
        ],
    )


@app.post("/query/stream")
async def query_rag_stream(
    req: QueryRequest,
    session: AsyncSession = Depends(get_session),
    engine: RagEngine = Depends(get_rag_engine),
) -> StreamingResponse:
    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for evt in engine.ask_stream(
                session=session,
                question=req.question,
                filters=_to_filters(req),
                top_k=req.top_k,
                chat_model=req.chat_model,
                thinking_level=req.thinking_level,
            ):
                payload = json.dumps(evt["data"], ensure_ascii=False)
                yield f"event: {evt['event']}\ndata: {payload}\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            await session.rollback()
            raise
        except Exception as exc:
            await session.rollback()
            http_exc = map_provider_exception_to_http(exc)
            err_payload = json.dumps(
                {"message": str(http_exc.detail), "status": http_exc.status_code},
                ensure_ascii=False,
            )
            yield f"event: error\ndata: {err_payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
