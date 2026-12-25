"""Pytest bootstrap: Windows SelectorEventLoop policy + isolated PostgreSQL test database."""

from __future__ import annotations

import urllib.parse
from collections.abc import Callable

import psycopg
import pytest
from psycopg import sql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from classic_rag import ensure_windows_selector_event_loop

ensure_windows_selector_event_loop()

PG_TEST_DB_AVAILABLE = False
_OFFLINE_DUMMY_SA_URL = "postgresql+psycopg://offline_test:offline@127.0.0.1:1/classic_rag_offline_test"


def _derive_test_urls(sqlalchemy_url: str) -> tuple[str, str, str, str]:
    """Return (test_sqlalchemy_url, admin_psycopg_dsn, test_psycopg_dsn, test_db_name)."""
    parsed = urllib.parse.urlsplit(sqlalchemy_url)
    orig_db = parsed.path.lstrip("/") or "classic_rag"
    test_db = orig_db if orig_db.endswith("_test") else f"{orig_db}_test"

    pg_scheme = "postgresql"
    admin_dsn = urllib.parse.urlunsplit(
        (pg_scheme, parsed.netloc, "/postgres", parsed.query, "")
    )
    test_dsn = urllib.parse.urlunsplit(
        (pg_scheme, parsed.netloc, f"/{test_db}", parsed.query, "")
    )
    test_sa_url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, f"/{test_db}", parsed.query, parsed.fragment)
    )
    return test_sa_url, admin_dsn, test_dsn, test_db


def _is_server_unreachable_error(exc: BaseException) -> bool:
    """Distinguish TCP/socket PostgreSQL offline errors from SQL privilege/auth errors on a live server."""
    if not isinstance(exc, psycopg.OperationalError):
        return False
    if getattr(exc, "sqlstate", None):
        # Any SQLSTATE response means a PostgreSQL server answered over the wire
        return False
    msg = str(exc).lower()
    unreachable_markers = (
        "connection refused",
        "could not connect",
        "timeout expired",
        "network is unreachable",
        "name or service not known",
        "no route to host",
        "connection attempt failed",
    )
    return any(m in msg for m in unreachable_markers)


def ensure_isolated_test_db_ready(
    *,
    admin_dsn: str,
    test_dsn: str,
    test_db: str,
    connect_fn: Callable[..., psycopg.Connection] = psycopg.connect,
) -> bool:
    """Ensure `*_test` database exists and is writable; return False ONLY if PG server is offline.

    Raises RuntimeError immediately if a live PostgreSQL server rejects `*_test` creation/access
    (preventing destructive fallback against the user's live `classic_rag` database).
    """
    try:
        with connect_fn(test_dsn, autocommit=True, connect_timeout=3):
            return True
    except Exception as test_conn_exc:
        if _is_server_unreachable_error(test_conn_exc):
            return False

    try:
        with connect_fn(admin_dsn, autocommit=True, connect_timeout=3) as conn:
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (test_db,),
            ).fetchone()
            if not exists:
                conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(test_db)))
        return True
    except Exception as admin_exc:
        if _is_server_unreachable_error(admin_exc):
            return False
        raise RuntimeError(
            f"检测到 PostgreSQL 在线，但无法创建或访问隔离测试库 `{test_db}`（{type(admin_exc).__name__}: {admin_exc}）。"
            "为保护正式知识库数据，已中止测试运行！请授予测试账号 CREATEDB 权限或预先手动创建该 `*_test` 数据库。"
        ) from admin_exc


def _normalize_settings_for_tests(settings_obj: object) -> None:
    """Isolate test suite from developer-local `.env` security or provider overrides."""
    defaults = {
        "admin_token": "",
        "allow_local_ollama": True,
        "allow_private_base_url": False,
        "max_vector_distance": None,
        "chat_provider": "gemini",
        "chat_api_key": "",
        "chat_base_url": "",
        "embed_provider": "same",
        "embed_api_key": "",
        "embed_base_url": "",
        "gemini_api_key": "",
        "chat_model": "gemini-2.5-flash",
        "rewrite_model": "gemini-2.5-flash",
        "embedding_model": "gemini-embedding-001",
    }
    for attr, val in defaults.items():
        if hasattr(settings_obj, attr):
            setattr(settings_obj, attr, val)


def _bootstrap_isolated_test_database() -> None:
    """Create and clean an isolated `*_test` database so pytest never mutates live user corpus data."""
    global PG_TEST_DB_AVAILABLE
    import classic_rag.db.session as session_mod
    from classic_rag.config import settings

    _normalize_settings_for_tests(settings)
    test_sa_url, admin_dsn, test_dsn, test_db = _derive_test_urls(settings.database_url)

    is_online = ensure_isolated_test_db_ready(
        admin_dsn=admin_dsn,
        test_dsn=test_dsn,
        test_db=test_db,
    )
    if not is_online:
        PG_TEST_DB_AVAILABLE = False
        # Rebind to an unreachable dummy `_test` URL so offline runs can NEVER touch a live DB
        settings.database_url = _OFFLINE_DUMMY_SA_URL
        session_mod.engine = create_async_engine(
            _OFFLINE_DUMMY_SA_URL,
            echo=False,
            poolclass=NullPool,
        )
        session_mod.AsyncSessionLocal = async_sessionmaker(
            bind=session_mod.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        return

    with psycopg.connect(test_dsn, autocommit=True, connect_timeout=3) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS works (
                id BIGSERIAL PRIMARY KEY,
                author VARCHAR(64) NOT NULL,
                book_name VARCHAR(256) NOT NULL,
                article_title VARCHAR(256) NOT NULL,
                written_year INTEGER NULL,
                category VARCHAR(64) NOT NULL DEFAULT '综合',
                language VARCHAR(16) NOT NULL DEFAULT 'zh',
                source_tier VARCHAR(32) NOT NULL DEFAULT 'official',
                source_url TEXT NULL,
                embedding_model VARCHAR(128) NULL,
                content_hash VARCHAR(64) NOT NULL CONSTRAINT uq_works_content_hash UNIQUE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS ix_works_author ON works (author);
            CREATE INDEX IF NOT EXISTS ix_works_written_year ON works (written_year);
            CREATE INDEX IF NOT EXISTS ix_works_source_tier ON works (source_tier);
            CREATE INDEX IF NOT EXISTS ix_works_language ON works (language);
            CREATE INDEX IF NOT EXISTS ix_works_embedding_model ON works (embedding_model);

            CREATE TABLE IF NOT EXISTS chunks (
                id BIGSERIAL PRIMARY KEY,
                work_id BIGINT NOT NULL REFERENCES works(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                raw_content TEXT NOT NULL,
                embedding halfvec(1024) NOT NULL,
                tsv TSVECTOR NOT NULL,
                token_count INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT uq_chunks_work_chunk_index UNIQUE (work_id, chunk_index)
            );
            CREATE INDEX IF NOT EXISTS ix_chunks_work_id ON chunks (work_id);
            CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw
                ON chunks USING hnsw (embedding halfvec_cosine_ops)
                WITH (m = 16, ef_construction = 64);
            CREATE INDEX IF NOT EXISTS ix_chunks_tsv_gin ON chunks USING gin (tsv);

            CREATE TABLE IF NOT EXISTS conversations (
                id BIGSERIAL PRIMARY KEY,
                client_id VARCHAR(64) NULL,
                title VARCHAR(200) NOT NULL DEFAULT '新对话',
                summary TEXT NULL,
                compacted_before_msg_id BIGINT NULL,
                last_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                last_cached_tokens INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS ix_conversations_updated_at ON conversations (updated_at);
            CREATE INDEX IF NOT EXISTS ix_conversations_client_id ON conversations (client_id);

            CREATE TABLE IF NOT EXISTS messages (
                id BIGSERIAL PRIMARY KEY,
                conversation_id BIGINT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role VARCHAR(16) NOT NULL,
                content TEXT NOT NULL,
                rewrite_keywords JSONB NULL,
                sources JSONB NULL,
                citation_verified BOOLEAN NOT NULL DEFAULT true,
                unverified_quotes JSONB NULL,
                refused BOOLEAN NOT NULL DEFAULT false,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS ix_messages_conversation_id ON messages (conversation_id);

            TRUNCATE TABLE chunks, works, messages, conversations RESTART IDENTITY CASCADE;
            """
        )

    PG_TEST_DB_AVAILABLE = True
    settings.database_url = test_sa_url
    session_mod.engine = create_async_engine(
        test_sa_url,
        echo=False,
        poolclass=NullPool,
    )
    session_mod.AsyncSessionLocal = async_sessionmaker(
        bind=session_mod.engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


_bootstrap_isolated_test_database()


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip PostgreSQL-backed integration tests cleanly when local PostgreSQL container is offline."""
    if PG_TEST_DB_AVAILABLE:
        return
    db_test_modules = {
        "test_db_integration.py",
    }
    db_test_names = {
        "test_multi_visitor_client_id_conversation_isolation",
        "test_failed_chat_stream_leaves_no_orphan_user_message",
        "test_conversation_compaction_persists_summary_and_boundary",
        "test_ingest_job_manager_progress_idempotency_and_cancellation",
        "test_api_catalog_upload_job_and_work_delete_roundtrip",
        "test_providers_endpoint_vector_space_409_and_batch_eject",
        "test_tc04_concurrent_empty_db_vector_space_race_and_active_job_clear_guard",
        "test_tc05_sdk_error_status_codes_default_model_and_secret_redaction",
        "test_tc06_and_tc07_compact_boundary_stream_mutex_and_mid_stream_disconnect",
        "test_tc09_ingest_job_partial_failure_visitor_isolation_and_admin_token",
        "test_tc13_admin_token_cross_visitor_job_listing_and_cancel_unblocks_clear",
        "test_tc15_non_gemini_server_env_defaults_and_cold_start_meta_zero_network",
        "test_tc17_stream_releases_db_tx_fallback_usage_empty_summary_guard_and_delete_mid_stream",
        "test_tc18_upload_locks_custom_tier_validates_bounds_before_embed_and_frontend_contracts",
    }
    if item.fspath.basename in db_test_modules or item.name in db_test_names:
        pytest.skip("PostgreSQL container is offline; skipping DB-backed integration test")
