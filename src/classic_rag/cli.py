"""CLI entrypoint for fetching corpus, ingestion, querying, and evaluation."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer
import uvicorn

from classic_rag import ensure_windows_selector_event_loop
from classic_rag.config import PROJECT_ROOT, settings
from classic_rag.db.session import AsyncSessionLocal
from classic_rag.ingest.fetcher import fetch_from_manifest
from classic_rag.ingest.pipeline import ingest_directory
from classic_rag.llm.factory import (
    build_chat_provider,
    build_embedding_provider,
    provider_selection_from_settings,
)
from classic_rag.rag.pipeline import RagEngine
from classic_rag.rag.retriever import SearchFilters

app = typer.Typer(help="Classic Social Theory RAG Engine CLI")


def _configure_console_utf8() -> None:
    """Avoid GBK UnicodeEncodeError on legacy Windows PowerShell consoles."""
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            reconfig = getattr(stream, "reconfigure", None)
            if callable(reconfig):
                reconfig(encoding="utf-8", errors="replace")


_configure_console_utf8()


@app.command("serve")
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Enable auto-reload (Linux/macOS/WSL2 only)"),
) -> None:
    """Start the FastAPI web server (cross-platform: handles Windows psycopg3 event loop)."""
    ensure_windows_selector_event_loop()
    effective_reload = reload
    if sys.platform == "win32" and reload:
        typer.echo(
            "[Note] Windows 原生环境下 psycopg3 异步驱动与 uvicorn --reload 子进程不兼容，已自动关闭热重载。"
        )
        effective_reload = False

    if sys.platform == "win32":
        config = uvicorn.Config(
            "classic_rag.api.app:app",
            host=host,
            port=port,
            reload=False,
            loop="asyncio",
        )
        server = uvicorn.Server(config)
        asyncio.run(server.serve())
    else:
        uvicorn.run(
            "classic_rag.api.app:app",
            host=host,
            port=port,
            reload=effective_reload,
        )


@app.command("list-models")
def list_models() -> None:
    """List chat models accessible with your current provider configuration (.env)."""

    async def _run() -> None:
        chat = build_chat_provider(provider_selection_from_settings(settings), cfg=settings)
        options = await chat.list_chat_models()
        for opt in options:
            typer.echo(f"{opt.id}\t(context={opt.input_token_limit})")

    asyncio.run(_run())


@app.command()
def fetch(
    manifest: Path = typer.Option(
        PROJECT_ROOT / "data" / "corpus_manifest.yaml",
        help="YAML manifest listing marxists.org articles to fetch",
    ),
    output_dir: Path = typer.Option(settings.raw_data_dir, help="Output directory for Markdown works"),
) -> None:
    """Fetch verified classic works from marxists.org/chinese/ into data/raw/."""

    async def _run() -> None:
        proxy = settings.https_proxy or settings.http_proxy or None
        saved = await fetch_from_manifest(manifest, output_dir, proxy=proxy)
        typer.echo(f"Fetched {len(saved)} works into {output_dir}")

    asyncio.run(_run())


@app.command()
def ingest(
    data_dir: Path = typer.Option(settings.raw_data_dir, help="Directory containing Markdown works"),
) -> None:
    """Ingest all Markdown files from data_dir into PostgreSQL idempotently."""

    async def _run() -> None:
        sel = provider_selection_from_settings(settings)
        embedder = build_embedding_provider(sel, cfg=settings)
        async with AsyncSessionLocal() as session:
            stats = await ingest_directory(session, data_dir, embedder)
        typer.echo(
            f"Done! files={stats.processed_files} inserted_works={stats.inserted_works} "
            f"skipped_works={stats.skipped_works} inserted_chunks={stats.inserted_chunks}"
        )

    asyncio.run(_run())


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask"),
    author: str | None = typer.Option(None, help="Filter by author"),
    year_from: int | None = typer.Option(None, help="Filter written_year >= year_from"),
    year_to: int | None = typer.Option(None, help="Filter written_year <= year_to"),
    top_k: int = typer.Option(5, help="Number of chunks to retrieve"),
) -> None:
    """Run an interactive RAG query from the command line."""

    async def _run() -> None:
        engine = RagEngine()
        flt = SearchFilters(author=author, year_from=year_from, year_to=year_to)
        async with AsyncSessionLocal() as session:
            res = await engine.ask(session, question, filters=flt, top_k=top_k)
        typer.echo(f"\n[Query Rewrite] keywords={res.rewrite.keywords}")
        typer.echo(f"[Citation Verified] {res.citation_check.passed} | Refused: {res.refused}\n")
        typer.echo(res.answer)

    asyncio.run(_run())


if __name__ == "__main__":
    app()
