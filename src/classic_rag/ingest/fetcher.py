"""Utility to fetch classic articles (single-page or multi-chapter) from marxists.org/chinese/.

Handles marxists.org legacy HTML quirks:
- GB2312/GB18030 encodings without HTTP charset header
- Bare <body> text separated by <br> and full-width indentation (\u3000\u3000)
- Top breadcrumb navigation before first <hr> and TOC <table> blocks
- ASCII control chars (\x1a, \x00) and trailing editorial footnote/endnote blocks ([注 释], _ftn, [298]...——第xxx页)
"""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

import httpx
import yaml
from bs4 import BeautifulSoup, Tag

from classic_rag import __version__
from classic_rag.ingest.chunker import sanitize_text

MAX_REMOTE_DOC_BYTES = 35 * 1024 * 1024  # 35 MB safety cap for single remote volume download


def resolve_safe_child_path(base_dir: Path, rel_name: str) -> Path:
    """Resolve child path under base_dir and block any '../' directory traversal."""
    root = base_dir.resolve()
    candidate = (root / rel_name).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(f"不安全的文献相对路径：{rel_name}")
    return candidate


async def fetch_url_bytes_bounded(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int = MAX_REMOTE_DOC_BYTES,
) -> bytes:
    """Stream remote HTTP document with a strict byte ceiling to avoid unbounded RAM buffering."""
    chunks: list[bytes] = []
    total = 0
    async with client.stream("GET", url) as resp:
        resp.raise_for_status()
        async for piece in resp.aiter_bytes(65_536):
            total += len(piece)
            if total > max_bytes:
                raise ValueError(f"远端文献响应体超过安全上限（{max_bytes // (1024 * 1024)} MB）：{url}")
            chunks.append(piece)
    return b"".join(chunks)

_SKIP_LINES = (
    "中文马克思主义文库",
    "返回目录",
    "上一篇",
    "下一篇",
    "上一章",
    "下一章",
    "返回总目录",
    "回到顶部",
)

_STANDALONE_NOTE_NUM_RE = re.compile(r"^\[\d+\]$")
_PAGE_REF_TAIL_RE = re.compile(r"——第\s*\d+(?:[—\-]\d+)?\s*页")


def decode_marxists_html(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace")


def extract_clean_body_from_html(html: str) -> str:
    """Extract clean article body paragraphs from a marxists.org HTML page."""
    soup = BeautifulSoup(sanitize_text(html), "html.parser")
    body_tag = soup.body or soup

    for tag in body_tag.find_all(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    # Strip inline superscript footnote callout numbers like <sup>[299]</sup> so sentences stay contiguous
    for sup in list(body_tag.find_all("sup")):
        if re.fullmatch(r"\[?\d+\]?|〔\d+〕", sup.get_text(strip=True)):
            sup.decompose()

    # Remove Word/HTML exported footnote containers (e.g. div#ftn1, div.footnotes)
    for div in list(body_tag.find_all("div")):
        div_id = (div.get("id") or "").lower()
        div_cls = " ".join(div.get("class") or []).lower()
        if "ftn" in div_id or "footnote" in div_id or "footnote" in div_cls:
            div.decompose()

    # If a trailing <hr> precedes an explicit _ftn anchor block, prune from that <hr> onward
    for hr in list(body_tag.find_all("hr"))[1:]:
        nxt_anchor = hr.find_next("a")
        if nxt_anchor is not None:
            aname = (nxt_anchor.get("name") or nxt_anchor.get("id") or "").lower()
            ahref = (nxt_anchor.get("href") or "").lower()
            if aname.startswith("_ftn") or ahref.startswith("#_ftnref"):
                for sib in list(hr.next_siblings):
                    if isinstance(sib, Tag):
                        sib.decompose()
                    else:
                        sib.extract()
                hr.decompose()
                break

    # Distinguish inner TOC/nav tables (high link density -> decompose) from outer 960px page-layout tables (-> unwrap)
    for table in reversed(list(body_tag.find_all("table"))):
        if table.find("table") is not None:
            table.unwrap()
            continue
        table_text = table.get_text("", strip=True)
        link_text = "".join(a.get_text("", strip=True) for a in table.find_all("a"))
        total_len = len(table_text)
        if total_len == 0 or (len(link_text) / total_len >= 0.45) or (total_len < 400 and len(table.find_all("a")) >= 2):
            table.decompose()
        else:
            table.unwrap()

    # Remove top breadcrumb before the first <hr> if it contains site navigation
    first_hr = body_tag.find("hr")
    if first_hr is not None:
        prefix_nodes = list(first_hr.previous_siblings)
        prefix_text = " ".join(
            n.get_text(" ", strip=True) if isinstance(n, Tag) else str(n).strip()
            for n in prefix_nodes
        )
        if "马克思主义文库" in prefix_text or "->" in prefix_text or len(prefix_text) < 200:
            for node in prefix_nodes:
                if isinstance(node, Tag):
                    node.decompose()
                else:
                    node.extract()
            first_hr.decompose()

    # Convert <br> to explicit newlines so bare-body Mao/Marx articles preserve paragraphs
    for br in body_tag.find_all("br"):
        br.replace_with("\n")

    raw_text = sanitize_text(html_lib.unescape(body_tag.get_text("\n")))
    raw_lines = raw_text.splitlines()
    paragraphs: list[str] = []

    for idx, line in enumerate(raw_lines):
        cleaned = line.replace("\u3000", " ").strip()
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        if not cleaned:
            continue
        if any(skip in cleaned for skip in _SKIP_LINES):
            continue
        # Stop before explicit footnote heading
        if re.match(r"^\[?注\s*释\]?$", cleaned):
            break
        # Stop before marxists.org editorial endnote blocks: standalone [298] followed by "——第xxx页"
        if _STANDALONE_NOTE_NUM_RE.match(cleaned):
            tail_window = "\n".join(raw_lines[idx : idx + 30])
            if _PAGE_REF_TAIL_RE.search(tail_window):
                break
        if len(cleaned) < 2:
            continue
        paragraphs.append(cleaned)

    return "\n\n".join(paragraphs)


def format_frontmatter_doc(
    body: str,
    *,
    author: str,
    book_name: str,
    article_title: str,
    written_year: int | None,
    category: str = "综合",
    language: str = "zh",
    source_tier: str = "official",
    source_url: str = "",
) -> str:
    clean_body = sanitize_text(body).strip()
    year_line = f"written_year: {written_year}\n" if written_year else ""
    frontmatter = (
        "---\n"
        f'author: "{author}"\n'
        f'book_name: "{book_name}"\n'
        f'article_title: "{article_title}"\n'
        f"{year_line}"
        f'category: "{category}"\n'
        f'language: "{language}"\n'
        f'source_tier: "{source_tier}"\n'
        f'source_url: "{source_url}"\n'
        "---\n\n"
    )
    return frontmatter + clean_body + "\n"


def html_to_markdown_doc(
    html: str,
    *,
    author: str,
    book_name: str,
    article_title: str,
    written_year: int | None,
    category: str = "综合",
    language: str = "zh",
    source_tier: str = "official",
    source_url: str = "",
) -> str:
    body = extract_clean_body_from_html(html)
    return format_frontmatter_doc(
        body,
        author=author,
        book_name=book_name,
        article_title=article_title,
        written_year=written_year,
        category=category,
        language=language,
        source_tier=source_tier,
        source_url=source_url,
    )


async def fetch_marxists_article(
    url: str | list[str],
    output_path: Path,
    *,
    author: str,
    book_name: str,
    article_title: str,
    written_year: int | None,
    category: str = "综合",
    source_tier: str = "official",
    source_url_override: str | None = None,
    proxy: str | None = None,
) -> Path:
    urls = [url] if isinstance(url, str) else list(url)
    if not urls:
        raise ValueError(f"No URL provided for {article_title}")

    chapter_bodies: list[str] = []
    async with httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        proxy=proxy or None,
        headers={"User-Agent": f"classic-rag-fetcher/{__version__} (academic research)"},
    ) as client:
        for page_url in urls:
            raw_bytes = await fetch_url_bytes_bounded(client, page_url)
            html = decode_marxists_html(raw_bytes)
            chapter_text = extract_clean_body_from_html(html)
            if chapter_text:
                chapter_bodies.append(chapter_text)

    combined_body = "\n\n".join(chapter_bodies)
    canonical_url = source_url_override or urls[0]
    md_content = format_frontmatter_doc(
        combined_body,
        author=author,
        book_name=book_name,
        article_title=article_title,
        written_year=written_year,
        category=category,
        source_tier=source_tier,
        source_url=canonical_url,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md_content, encoding="utf-8", newline="\n")
    return output_path


async def fetch_from_manifest(
    manifest_path: Path,
    output_dir: Path,
    proxy: str | None = None,
) -> list[Path]:
    items = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or []
    saved: list[Path] = []
    for item in items:
        filename = item["filename"]
        target_out = resolve_safe_child_path(output_dir, filename)
        target_urls = item.get("urls") or item["url"]
        out = await fetch_marxists_article(
            url=target_urls,
            output_path=target_out,
            author=item["author"],
            book_name=item["book_name"],
            article_title=item["article_title"],
            written_year=item.get("written_year"),
            category=item.get("category", "综合"),
            source_tier=item.get("source_tier", "official"),
            source_url_override=item.get("source_url"),
            proxy=proxy,
        )
        saved.append(out)
    return saved
