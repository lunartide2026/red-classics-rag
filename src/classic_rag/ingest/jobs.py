"""Background async ingestion job manager with live progress tracking, isolation, and cancellation."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from classic_rag.config import Settings
from classic_rag.config import settings as default_settings
from classic_rag.db.session import AsyncSessionLocal
from classic_rag.ingest.catalog import CatalogItem, fetch_catalog_item_draft
from classic_rag.ingest.chunker import DocumentDraft
from classic_rag.ingest.pipeline import (
    EmbeddingSpaceMismatchError,
    assert_embedding_space_compatible,
    ingest_document,
)
from classic_rag.ingest.tokenizer import get_chinese_tokenizer
from classic_rag.llm.base import EmbeddingProvider, ProviderAuthError, sanitize_error_message

logger = logging.getLogger(__name__)

MAX_RETAINED_JOBS = 30
MAX_ACTIVE_JOBS = 10


class IngestQueueFullError(RuntimeError):
    """Raised when too many pending/running ingestion jobs are queued."""


@dataclass
class IngestJob:
    job_id: str
    kind: str  # "catalog" | "upload"
    owner_client_id: str | None = None
    status: str = "pending"  # pending | running | completed | failed | cancelled
    total_items: int = 0
    completed_items: int = 0
    current_item_title: str = ""
    current_item_stage: str = ""
    current_item_chunks_done: int = 0
    current_item_chunks_total: int = 0
    inserted_works: int = 0
    skipped_works: int = 0
    inserted_chunks: int = 0
    errors: list[str] = field(default_factory=list)
    item_titles: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "current_item_title": self.current_item_title,
            "current_item_stage": self.current_item_stage,
            "current_item_chunks_done": self.current_item_chunks_done,
            "current_item_chunks_total": self.current_item_chunks_total,
            "inserted_works": self.inserted_works,
            "skipped_works": self.skipped_works,
            "inserted_chunks": self.inserted_chunks,
            "errors": list(self.errors),
            "item_titles": list(self.item_titles),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


SessionFactory = Callable[[], Any]
DraftFetcher = Callable[[CatalogItem, Settings], Awaitable[DocumentDraft]]


class IngestJobManager:
    """In-memory serialized async job runner for on-demand catalog & upload ingestion."""

    def __init__(
        self,
        *,
        cfg: Settings | None = None,
        session_factory: SessionFactory | None = None,
        draft_fetcher: DraftFetcher | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self._session_factory = session_factory or AsyncSessionLocal
        self._draft_fetcher = draft_fetcher or fetch_catalog_item_draft
        self._jobs: dict[str, IngestJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_requested: set[str] = set()
        self._run_lock = asyncio.Lock()

    def has_active_jobs(self) -> bool:
        return any(j.status in ("pending", "running") for j in self._jobs.values())

    def _ensure_queue_capacity(self) -> None:
        active_count = sum(1 for j in self._jobs.values() if j.status in ("pending", "running"))
        if active_count >= MAX_ACTIVE_JOBS:
            raise IngestQueueFullError(
                f"当前后台入库排队任务已达上限（{MAX_ACTIVE_JOBS} 个），请等待现有任务完成或取消后再提交。"
            )

    def _prune_old_jobs(self) -> None:
        if len(self._jobs) <= MAX_RETAINED_JOBS:
            return
        finished = [
            jid
            for jid, job in sorted(self._jobs.items(), key=lambda kv: kv[1].created_at)
            if job.status in ("completed", "failed", "cancelled")
        ]
        while len(self._jobs) > MAX_RETAINED_JOBS and finished:
            old_id = finished.pop(0)
            self._jobs.pop(old_id, None)
            self._tasks.pop(old_id, None)
            self._cancel_requested.discard(old_id)

    @staticmethod
    def _matches_owner(job: IngestJob, client_id: str | None, enforce_owner: bool) -> bool:
        if not enforce_owner:
            return True
        return job.owner_client_id == client_id

    def get_job(
        self,
        job_id: str,
        *,
        client_id: str | None = None,
        enforce_owner: bool = False,
    ) -> IngestJob | None:
        job = self._jobs.get(job_id)
        if job is None or not self._matches_owner(job, client_id, enforce_owner):
            return None
        return job

    def list_jobs(
        self,
        *,
        client_id: str | None = None,
        enforce_owner: bool = False,
    ) -> list[IngestJob]:
        visible = [
            j for j in self._jobs.values() if self._matches_owner(j, client_id, enforce_owner)
        ]
        return sorted(visible, key=lambda j: j.created_at, reverse=True)

    def submit_catalog_job(
        self,
        items: list[CatalogItem],
        gemini: EmbeddingProvider,
        *,
        owner_client_id: str | None = None,
    ) -> IngestJob:
        self._ensure_queue_capacity()
        job_id = uuid.uuid4().hex[:12]
        job = IngestJob(
            job_id=job_id,
            kind="catalog",
            owner_client_id=owner_client_id,
            total_items=len(items),
            item_titles=[it.article_title for it in items[:20]],
        )
        self._jobs[job_id] = job
        self._prune_old_jobs()

        async def _producer(idx: int) -> DocumentDraft:
            it = items[idx]
            job.current_item_title = it.article_title
            job.current_item_stage = "正在下载并清洗原文..."
            job.current_item_chunks_done = 0
            job.current_item_chunks_total = 0
            return await self._draft_fetcher(it, self.cfg)

        task = asyncio.create_task(
            self._run_job(job, len(items), _producer, gemini),
            name=f"ingest-catalog-{job_id}",
        )
        self._tasks[job_id] = task
        return job

    def submit_drafts_job(
        self,
        drafts: list[DocumentDraft],
        gemini: EmbeddingProvider,
        *,
        owner_client_id: str | None = None,
    ) -> IngestJob:
        self._ensure_queue_capacity()
        job_id = uuid.uuid4().hex[:12]
        job = IngestJob(
            job_id=job_id,
            kind="upload",
            owner_client_id=owner_client_id,
            total_items=len(drafts),
            item_titles=[d.article_title for d in drafts[:20]],
        )
        self._jobs[job_id] = job
        self._prune_old_jobs()

        async def _producer(idx: int) -> DocumentDraft:
            doc = drafts[idx]
            job.current_item_title = doc.article_title
            job.current_item_stage = "正在切块与向量化..."
            job.current_item_chunks_done = 0
            job.current_item_chunks_total = 0
            return doc

        task = asyncio.create_task(
            self._run_job(job, len(drafts), _producer, gemini),
            name=f"ingest-upload-{job_id}",
        )
        self._tasks[job_id] = task
        return job

    def cancel_job(
        self,
        job_id: str,
        *,
        client_id: str | None = None,
        enforce_owner: bool = False,
    ) -> IngestJob | None:
        job = self._jobs.get(job_id)
        if job is None or not self._matches_owner(job, client_id, enforce_owner):
            return None
        if job.status in ("completed", "failed", "cancelled"):
            return job

        self._cancel_requested.add(job_id)
        if job.status == "pending":
            job.status = "cancelled"
            job.current_item_stage = "已取消"
            job.finished_at = datetime.now(UTC)

        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        return job

    async def cancel_job_and_wait(
        self,
        job_id: str,
        *,
        client_id: str | None = None,
        enforce_owner: bool = False,
        wait_timeout: float = 2.0,
    ) -> IngestJob | None:
        """Cancel a job and await task cleanup briefly so status transitions before HTTP returns."""
        task = self._tasks.get(job_id)
        job = self.cancel_job(job_id, client_id=client_id, enforce_owner=enforce_owner)
        if job is None:
            return None
        if task is not None and not task.done():
            await asyncio.wait([task], timeout=wait_timeout)
        return job

    async def shutdown(self) -> None:
        """Cancel any active tasks cleanly on application shutdown."""
        pending = [t for t in self._tasks.values() if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _run_job(
        self,
        job: IngestJob,
        count: int,
        producer: Callable[[int], Awaitable[DocumentDraft]],
        gemini: EmbeddingProvider,
    ) -> None:
        tokenizer = get_chinese_tokenizer()
        try:
            async with self._run_lock:
                if job.job_id in self._cancel_requested:
                    job.status = "cancelled"
                    job.current_item_stage = "已取消"
                    job.finished_at = datetime.now(UTC)
                    return

                job.status = "running"
                job.started_at = datetime.now(UTC)

                # Fail fast before downloading remote corpus items if vector space already conflicts
                try:
                    async with self._session_factory() as pre_session:
                        assert isinstance(pre_session, AsyncSession)
                        await assert_embedding_space_compatible(pre_session, gemini)
                except (EmbeddingSpaceMismatchError, ProviderAuthError) as exc:
                    safe_err = sanitize_error_message(exc)
                    logger.warning("Ingest job %s aborted pre-flight: %s", job.job_id, safe_err)
                    job.errors.append(safe_err)
                    job.status = "failed"
                    job.current_item_stage = "入库失败"
                    job.finished_at = datetime.now(UTC)
                    return

                for idx in range(count):
                    if job.job_id in self._cancel_requested:
                        job.status = "cancelled"
                        job.current_item_stage = "已取消"
                        job.finished_at = datetime.now(UTC)
                        return

                    try:
                        doc = await producer(idx)
                        job.current_item_title = doc.article_title
                        job.current_item_stage = "正在向量化并写入 PostgreSQL..."

                        def _on_progress(done: int, total: int) -> None:
                            job.current_item_chunks_done = done
                            job.current_item_chunks_total = total

                        async with self._session_factory() as session:
                            assert isinstance(session, AsyncSession)
                            inserted, chunk_count = await ingest_document(
                                session=session,
                                doc=doc,
                                gemini=gemini,
                                tokenizer=tokenizer,
                                progress_cb=_on_progress,
                            )
                            if inserted:
                                job.inserted_works += 1
                                job.inserted_chunks += chunk_count
                            else:
                                job.skipped_works += 1
                    except asyncio.CancelledError:
                        raise
                    except (EmbeddingSpaceMismatchError, ProviderAuthError) as exc:
                        safe_err = sanitize_error_message(exc)
                        title_hint = job.current_item_title or f"第 {idx + 1} 篇"
                        logger.warning("Ingest job %s aborted on fatal error (%s): %s", job.job_id, title_hint, safe_err)
                        job.errors.append(f"{title_hint}：{safe_err}")
                        job.completed_items = idx + 1
                        break
                    except Exception as exc:
                        safe_err = sanitize_error_message(exc)
                        title_hint = job.current_item_title or f"第 {idx + 1} 篇"
                        logger.warning("Ingest item failed (%s): %s", title_hint, safe_err)
                        job.errors.append(f"{title_hint}：{safe_err}")

                    job.completed_items = idx + 1

                if job.errors and job.inserted_works == 0:
                    job.status = "failed"
                    job.current_item_stage = "入库失败"
                elif job.errors:
                    job.status = "completed"
                    job.current_item_stage = f"部分完成（失败 {len(job.errors)} 篇）"
                else:
                    job.status = "completed"
                    job.current_item_stage = "全部完成"
                job.finished_at = datetime.now(UTC)

        except asyncio.CancelledError:
            job.status = "cancelled"
            job.current_item_stage = "已取消（已完成的文献已保留）"
            job.finished_at = datetime.now(UTC)
        except Exception as exc:
            safe_err = sanitize_error_message(exc)
            logger.error(
                "Unexpected error in ingest job %s (%s): %s",
                job.job_id,
                type(exc).__name__,
                safe_err,
            )
            job.errors.append(safe_err)
            job.status = "failed"
            job.current_item_stage = "任务异常中止"
            job.finished_at = datetime.now(UTC)
        finally:
            self._tasks.pop(job.job_id, None)
            self._cancel_requested.discard(job.job_id)


ingest_job_manager = IngestJobManager()
