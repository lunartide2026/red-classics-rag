"""Online corpus catalog registry, commit-pinned snapshot loader/refresher, and document fetcher."""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from classic_rag import __version__
from classic_rag.config import PROJECT_ROOT, Settings
from classic_rag.config import settings as default_settings
from classic_rag.db.models import Work
from classic_rag.ingest.adapters import (
    parse_mao_anthology_md,
    parse_prismscopes_volume_md,
    wrap_book_title,
)
from classic_rag.ingest.chunker import DocumentDraft, compute_content_hash, parse_markdown_file
from classic_rag.ingest.fetcher import (
    MAX_REMOTE_DOC_BYTES,
    decode_marxists_html,
    extract_clean_body_from_html,
    fetch_url_bytes_bounded,
    resolve_safe_child_path,
)

# Conservative estimate: ~1,450 UTF-8 bytes (~480 CJK chars) per chunk
BYTES_PER_CHUNK_ESTIMATE = 1450
LARGE_VOLUME_WARN_BYTES = 2 * 1024 * 1024  # 2 MB

_README_LINK_RE = re.compile(r"^\*\s+\[([^\]]+)\]\(\./src/([^)]+\.md)\)")
_NUM_PREFIX_RE = re.compile(r"^\d{3}-")


@dataclass
class CatalogSourceMeta:
    id: str
    label: str
    description: str
    type: str
    repo: str | None = None
    ref: str | None = None
    item_count: int = 0


@dataclass
class CatalogItem:
    item_id: str
    source_id: str
    group: str
    author: str
    book_name: str
    article_title: str
    written_year: int | None
    category: str
    source_tier: str
    repo_path: str
    source_url: str
    size_bytes: int
    estimated_chunks: int
    large_warning: bool = False
    # Curated recommendation & theme tags overlaid from catalog_tags.yaml
    recommended: bool = False
    tags: list[str] = field(default_factory=list)
    # Runtime overlay populated from DB
    ingested: bool = False
    work_id: int | None = None


def estimate_chunks(size_bytes: int) -> int:
    if size_bytes <= 0:
        return 1
    return max(1, round(size_bytes / BYTES_PER_CHUNK_ESTIMATE))


def _resolve_proxy(cfg: Settings) -> str | None:
    proxy = (cfg.https_proxy or cfg.http_proxy or "").strip()
    return proxy or None


def _github_headers(cfg: Settings) -> dict[str, str]:
    headers = {
        "User-Agent": f"classic-rag-catalog/{__version__}",
        "Accept": "application/vnd.github+json",
    }
    token = (cfg.github_token or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def load_catalog_sources_config(cfg: Settings | None = None) -> dict[str, dict[str, Any]]:
    c = cfg or default_settings
    if not c.catalog_sources_path.exists():
        return {}
    data = yaml.safe_load(c.catalog_sources_path.read_text(encoding="utf-8")) or {}
    return dict(data.get("sources", {}))


def load_catalog_tags_config(cfg: Settings | None = None) -> dict[str, dict[str, Any]]:
    c = cfg or default_settings
    if not c.catalog_tags_path.exists():
        return {}
    data = yaml.safe_load(c.catalog_tags_path.read_text(encoding="utf-8")) or {}
    raw_items = data.get("items") or {}
    return dict(raw_items) if isinstance(raw_items, dict) else {}


def _apply_catalog_tags(items: list[CatalogItem], cfg: Settings | None = None) -> None:
    tags_map = load_catalog_tags_config(cfg)
    for it in items:
        meta = tags_map.get(it.item_id)
        if not meta:
            if it.source_id == "core_10":
                it.recommended = True
            continue
        it.recommended = bool(meta.get("recommended", False))
        raw_tags = meta.get("tags") or []
        it.tags = [str(t).strip() for t in raw_tags if str(t).strip()]


def _classify_prismscopes_file(filename: str) -> tuple[str, str, str, str, str]:
    """Return (group, author, book_name, article_title, category) for a PrismScopes filename."""
    stem = Path(filename).stem
    if stem.startswith("马克思恩格斯全集"):
        vol = stem.removeprefix("马克思恩格斯全集")
        return (
            "马克思恩格斯全集",
            "马克思",
            "《马克思恩格斯全集》",
            f"《马克思恩格斯全集》第{vol}卷",
            "政治经济学",
        )
    if stem.startswith("列宁全集"):
        return (
            "列宁全集",
            "列宁",
            "《列宁全集》",
            wrap_book_title(stem),
            "政治经济学",
        )
    if stem.startswith("建国以来毛泽东文稿"):
        vol = stem.removeprefix("建国以来毛泽东文稿")
        return (
            "建国以来毛泽东文稿",
            "毛泽东",
            "《建国以来毛泽东文稿》",
            f"《建国以来毛泽东文稿》第{vol}册",
            "历史分析",
        )
    if stem.startswith(("毛泽东军事文集", "毛泽东选集")) or "毛泽东" in stem:
        return (
            "毛泽东选集与军事文集",
            "毛泽东",
            wrap_book_title(stem),
            wrap_book_title(stem),
            "历史分析",
        )
    if stem.startswith("斯大林全集"):
        return (
            "斯大林全集",
            "斯大林",
            "《斯大林全集》",
            wrap_book_title(stem),
            "政治经济学",
        )
    return (
        "其他经典",
        "其他",
        wrap_book_title(stem),
        wrap_book_title(stem),
        "哲学",
    )


def _build_core_10_items(cfg: Settings, source_cfg: dict[str, Any]) -> list[CatalogItem]:
    manifest_rel = source_cfg.get("manifest_path", "data/corpus_manifest.yaml")
    manifest_path = PROJECT_ROOT / manifest_rel
    if not manifest_path.exists():
        manifest_path = cfg.corpus_manifest_path
    entries = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or []

    items: list[CatalogItem] = []
    for entry in entries:
        filename = entry["filename"]
        raw_local = resolve_safe_child_path(cfg.raw_data_dir, filename)
        size_bytes = raw_local.stat().st_size if raw_local.exists() else 45_000
        canonical_url = str(entry.get("source_url") or entry.get("url") or "").strip()
        items.append(
            CatalogItem(
                item_id=f"core_10:{filename}",
                source_id="core_10",
                group="核心推荐 10 篇",
                author=str(entry["author"]).strip(),
                book_name=str(entry["book_name"]).strip(),
                article_title=str(entry["article_title"]).strip(),
                written_year=int(entry["written_year"]) if entry.get("written_year") else None,
                category=str(entry.get("category", "综合")).strip(),
                source_tier=str(entry.get("source_tier", "official")).strip(),
                repo_path=filename,
                source_url=canonical_url,
                size_bytes=size_bytes,
                estimated_chunks=estimate_chunks(size_bytes),
                large_warning=False,
            )
        )
    return items


def _parse_mao_readme_volumes(readme_text: str) -> dict[str, str]:
    """Map src filename (e.g. '000-中国社会各阶级的分析.md') -> volume heading from README.md."""
    current_vol = "《毛泽东选集》"
    mapping: dict[str, str] = {}
    for line in readme_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            current_vol = stripped[2:].strip()
            continue
        m = _README_LINK_RE.match(stripped)
        if m:
            fname = m.group(2).strip()
            mapping[fname] = current_vol
    return mapping


async def build_fresh_catalog_snapshot(cfg: Settings | None = None) -> dict[str, Any]:
    """Fetch pinned GitHub trees + local core manifest and build a catalog snapshot dict."""
    c = cfg or default_settings
    sources_cfg = load_catalog_sources_config(c)
    proxy = _resolve_proxy(c)
    gh_headers = _github_headers(c)

    sources_out: list[dict[str, Any]] = []
    items_out: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, proxy=proxy) as client:
        for sid, scfg in sources_cfg.items():
            stype = scfg.get("type", "")
            src_items: list[CatalogItem] = []

            if stype == "marxists_manifest":
                src_items = _build_core_10_items(c, scfg)

            elif stype == "github_mao_anthology":
                repo = scfg["repo"]
                ref = scfg["ref"]
                prefix = scfg.get("path_prefix", "src/")
                readme_path = scfg.get("readme_path", "README.md")

                readme_url = f"https://raw.githubusercontent.com/{repo}/{ref}/{readme_path}"
                readme_resp = await client.get(
                    readme_url,
                    headers={"User-Agent": f"classic-rag-catalog/{__version__}"},
                )
                readme_resp.raise_for_status()
                vol_map = _parse_mao_readme_volumes(readme_resp.text)

                tree_url = f"https://api.github.com/repos/{repo}/git/trees/{ref}?recursive=1"
                tree_resp = await client.get(tree_url, headers=gh_headers)
                tree_resp.raise_for_status()
                blobs = [
                    x for x in tree_resp.json().get("tree", [])
                    if x.get("type") == "blob" and x.get("path", "").startswith(prefix) and x.get("path", "").endswith(".md")
                ]

                for b in sorted(blobs, key=lambda x: x["path"]):
                    rpath = b["path"]
                    fname = Path(rpath).name
                    if fname.lower() in ("summary.md", "readme.md"):
                        continue
                    if not _NUM_PREFIX_RE.match(fname):
                        continue
                    raw_title = _NUM_PREFIX_RE.sub("", Path(fname).stem).strip()
                    vol_label = vol_map.get(fname, "《毛泽东选集》")
                    short_vol = vol_label.split(" ", 1)[0] if " " in vol_label else vol_label
                    book_name = f"《毛泽东选集》{short_vol}"
                    size_bytes = int(b.get("size", 0) or 0)
                    encoded_path = urllib.parse.quote(rpath)
                    web_url = f"https://github.com/{repo}/blob/{ref}/{encoded_path}"

                    src_items.append(
                        CatalogItem(
                            item_id=f"{sid}:{rpath}",
                            source_id=sid,
                            group=vol_label,
                            author=scfg.get("author", "毛泽东"),
                            book_name=book_name,
                            article_title=wrap_book_title(raw_title),
                            written_year=None,
                            category="综合",
                            source_tier=scfg.get("source_tier", "official"),
                            repo_path=rpath,
                            source_url=web_url,
                            size_bytes=size_bytes,
                            estimated_chunks=estimate_chunks(size_bytes),
                            large_warning=size_bytes >= LARGE_VOLUME_WARN_BYTES,
                        )
                    )

            elif stype == "github_prismscopes":
                repo = scfg["repo"]
                ref = scfg["ref"]
                tree_url = f"https://api.github.com/repos/{repo}/git/trees/{ref}?recursive=1"
                tree_resp = await client.get(tree_url, headers=gh_headers)
                tree_resp.raise_for_status()
                blobs = [
                    x for x in tree_resp.json().get("tree", [])
                    if x.get("type") == "blob" and x.get("path", "").endswith(".md")
                ]

                for b in sorted(blobs, key=lambda x: x["path"]):
                    rpath = b["path"]
                    fname = Path(rpath).name
                    if fname.lower() == "readme.md":
                        continue
                    group, author, book_name, article_title, category = _classify_prismscopes_file(fname)
                    size_bytes = int(b.get("size", 0) or 0)
                    encoded_path = urllib.parse.quote(rpath)
                    web_url = f"https://github.com/{repo}/blob/{ref}/{encoded_path}"
                    tier = "archival" if ("附卷" in fname or "十卷合订本" in fname) else "official"

                    src_items.append(
                        CatalogItem(
                            item_id=f"{sid}:{rpath}",
                            source_id=sid,
                            group=group,
                            author=author,
                            book_name=book_name,
                            article_title=article_title,
                            written_year=None,
                            category=category,
                            source_tier=tier,
                            repo_path=rpath,
                            source_url=web_url,
                            size_bytes=size_bytes,
                            estimated_chunks=estimate_chunks(size_bytes),
                            large_warning=size_bytes >= LARGE_VOLUME_WARN_BYTES,
                        )
                    )

            sources_out.append(
                asdict(
                    CatalogSourceMeta(
                        id=sid,
                        label=scfg.get("label", sid),
                        description=scfg.get("description", ""),
                        type=stype,
                        repo=scfg.get("repo"),
                        ref=scfg.get("ref"),
                        item_count=len(src_items),
                    )
                )
            )
            items_out.extend(asdict(it) for it in src_items)

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "sources": sources_out,
        "items": items_out,
    }


def save_catalog_snapshot(snapshot: dict[str, Any], cfg: Settings | None = None) -> Path:
    c = cfg or default_settings
    target = c.catalog_snapshot_path
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise PermissionError(
            f"无权创建或写入目录 {target.parent}（若使用 Docker 挂载 ./data，请确保宿主机 data 目录对 UID 1000 可写）。"
        ) from exc
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    payload = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, target)
    except PermissionError as exc:
        tmp_path.unlink(missing_ok=True)
        raise PermissionError(
            f"无权写入目录快照 {target}（若在 Linux Docker 中挂载 ./data，请在宿主机执行 chmod a+w data 或 chown -R 1000:1000 data）。"
        ) from exc
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_catalog_snapshot(cfg: Settings | None = None) -> tuple[list[CatalogSourceMeta], list[CatalogItem], str]:
    """Load catalog from local snapshot JSON (falling back to core_10 manifest if snapshot missing)."""
    c = cfg or default_settings
    if c.catalog_snapshot_path.exists():
        raw = json.loads(c.catalog_snapshot_path.read_text(encoding="utf-8"))
        sources = [CatalogSourceMeta(**s) for s in raw.get("sources", [])]
        items = [
            CatalogItem(
                **{k: v for k, v in it.items() if k not in ("ingested", "work_id", "recommended", "tags")}
            )
            for it in raw.get("items", [])
        ]
        _apply_catalog_tags(items, c)
        return sources, items, str(raw.get("generated_at", ""))

    # Graceful offline fallback if snapshot file is absent
    sources_cfg = load_catalog_sources_config(c)
    if "core_10" in sources_cfg:
        core_items = _build_core_10_items(c, sources_cfg["core_10"])
        src = CatalogSourceMeta(
            id="core_10",
            label=sources_cfg["core_10"].get("label", "核心推荐（10 篇）"),
            description=sources_cfg["core_10"].get("description", ""),
            type="marxists_manifest",
            item_count=len(core_items),
        )
        _apply_catalog_tags(core_items, c)
        return [src], core_items, ""
    return [], [], ""


async def get_catalog_with_status(
    session: AsyncSession,
    cfg: Settings | None = None,
) -> tuple[list[CatalogSourceMeta], list[CatalogItem], str]:
    """Return catalog sources & items overlaid with DB ingestion status (matched by source_url or author+title)."""
    sources, items, generated_at = load_catalog_snapshot(cfg)
    rows = (await session.execute(select(Work.id, Work.source_url, Work.author, Work.article_title))).all()

    by_url: dict[str, int] = {}
    by_author_title: dict[tuple[str, str], int] = {}
    for r in rows:
        if r.source_url:
            by_url[r.source_url.strip()] = r.id
        by_author_title[(r.author.strip(), r.article_title.strip())] = r.id

    for it in items:
        wid = by_url.get(it.source_url.strip())
        if wid is None and it.source_id in ("core_10", "mao_anthology"):
            wid = by_author_title.get((it.author.strip(), it.article_title.strip()))
        if wid is not None:
            it.ingested = True
            it.work_id = wid

    return sources, items, generated_at


def _build_pinned_raw_url(source_cfg: dict[str, Any], repo_path: str) -> str:
    """Construct a strict allowlisted raw.githubusercontent.com URL from pinned config."""
    repo = str(source_cfg.get("repo", "")).strip()
    ref = str(source_cfg.get("ref", "")).strip()
    if not repo or not ref:
        raise ValueError("Source config missing repo or ref")
    # Prevent path traversal (normalize slashes so Windows & Linux behave identically)
    clean_rel = repo_path.replace("\\", "/").lstrip("/")
    if ".." in PurePosixPath(clean_rel).parts:
        raise ValueError(f"Unsafe repo path: {repo_path}")
    encoded = urllib.parse.quote(clean_rel)
    return f"https://raw.githubusercontent.com/{repo}/{ref}/{encoded}"


async def fetch_catalog_item_draft(
    item: CatalogItem,
    cfg: Settings | None = None,
) -> DocumentDraft:
    """Download and parse a single CatalogItem into a clean DocumentDraft."""
    c = cfg or default_settings
    sources_cfg = load_catalog_sources_config(c)
    scfg = sources_cfg.get(item.source_id)
    if scfg is None:
        raise ValueError(f"未知的书架数据源: {item.source_id}")

    stype = scfg.get("type", "")
    proxy = _resolve_proxy(c)

    if stype == "marxists_manifest":
        # Prefer cached clean markdown in data/raw/ if present; otherwise fetch live from marxists.org
        local_path = resolve_safe_child_path(c.raw_data_dir, item.repo_path)
        if local_path.exists() and local_path.stat().st_size > 100:
            return parse_markdown_file(local_path)

        manifest_rel = scfg.get("manifest_path", "data/corpus_manifest.yaml")
        manifest_path = PROJECT_ROOT / manifest_rel
        entries = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or []
        entry = next((e for e in entries if e.get("filename") == item.repo_path), None)
        if entry is None:
            raise ValueError(f"核心书单中未找到条目: {item.repo_path}")

        target_urls = entry.get("urls") or [entry["url"]]
        if isinstance(target_urls, str):
            target_urls = [target_urls]

        chapter_bodies: list[str] = []
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            proxy=proxy,
            headers={"User-Agent": f"classic-rag-fetcher/{__version__} (academic research)"},
        ) as client:
            for page_url in target_urls:
                raw_bytes = await fetch_url_bytes_bounded(
                    client,
                    page_url,
                    max_bytes=MAX_REMOTE_DOC_BYTES,
                )
                html = decode_marxists_html(raw_bytes)
                chapter_text = extract_clean_body_from_html(html)
                if chapter_text:
                    chapter_bodies.append(chapter_text)

        combined_body = "\n\n".join(chapter_bodies).strip()
        if not combined_body:
            raise ValueError(f"抓取 {item.article_title} 正文为空")

        canonical_url = str(entry.get("source_url") or target_urls[0]).strip()
        return DocumentDraft(
            author=item.author,
            book_name=item.book_name,
            article_title=item.article_title,
            written_year=item.written_year,
            category=item.category,
            language="zh",
            source_tier=item.source_tier,
            source_url=canonical_url,
            body=combined_body,
            content_hash=compute_content_hash(
                item.author, item.book_name, item.article_title, combined_body
            ),
        )

    if stype in ("github_mao_anthology", "github_prismscopes"):
        raw_url = _build_pinned_raw_url(scfg, item.repo_path)
        async with httpx.AsyncClient(
            timeout=60.0,
            follow_redirects=True,
            proxy=proxy,
            headers={"User-Agent": f"classic-rag-catalog/{__version__}"},
        ) as client:
            raw_bytes = await fetch_url_bytes_bounded(
                client,
                raw_url,
                max_bytes=MAX_REMOTE_DOC_BYTES,
            )
            raw_text = raw_bytes.decode("utf-8", errors="replace")

        if stype == "github_mao_anthology":
            return parse_mao_anthology_md(
                raw_text,
                book_name=item.book_name,
                source_url=item.source_url,
                fallback_title=item.article_title.strip("《》"),
                category=item.category,
                source_tier=item.source_tier,
            )

        return parse_prismscopes_volume_md(
            raw_text,
            author=item.author,
            book_name=item.book_name,
            article_title=item.article_title,
            written_year=item.written_year,
            category=item.category,
            source_url=item.source_url,
            source_tier=item.source_tier,
        )

    raise ValueError(f"不支持的数据源类型: {stype}")
