"""Markdown + YAML frontmatter parser and paragraph-aware semantic chunker."""

from __future__ import annotations

import hashlib
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_MAX_FRONTMATTER_CHARS = 16_384
_MIN_WRITTEN_YEAR = -3000
_MAX_WRITTEN_YEAR = 2100
_ALLOWED_SOURCE_TIERS = frozenset({"official", "archival", "custom"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；!?])")
# Strip ASCII control chars (including NUL \x00 and legacy DOS EOF \x1a) while keeping \n and \t
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class _NoAliasSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader blocking anchor/alias recursive expansion attacks."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.events.AliasEvent):
            raise yaml.composer.ComposerError(
                None,
                None,
                "YAML Frontmatter 不允许使用锚点别名引用（Alias）",
                None,
            )
        return super().compose_node(parent, index)


def sanitize_source_url(raw_url: str | None, fallback: str | None = None) -> str | None:
    """Allow only safe http(s):// or internal upload:// source URLs (defeats stored javascript: XSS)."""
    cleaned = sanitize_text(str(raw_url or "")).strip()
    if not cleaned:
        return fallback
    if any(ch in cleaned for ch in ("\r", "\n", "\t", " ")):
        return fallback
    if cleaned.startswith("upload://"):
        tail = cleaned.removeprefix("upload://").strip()
        return cleaned if tail else fallback
    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except Exception:
        return fallback
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return cleaned
    return fallback


def extract_safe_frontmatter(
    text: str,
    max_frontmatter_chars: int = _MAX_FRONTMATTER_CHARS,
) -> tuple[dict[str, Any], str] | None:
    """Extract YAML frontmatter bounded to max_frontmatter_chars without full-file regex backtracking."""
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---"):
        return None
    first_nl = normalized.find("\n")
    if first_nl == -1 or normalized[:first_nl].strip() != "---":
        return None

    search_end = min(len(normalized), first_nl + 1 + max_frontmatter_chars + 16)
    window = normalized[first_nl + 1 : search_end]
    close_match = re.search(r"(?:^|\n)---[ \t]*(?:\n|$)", window)
    if close_match is None:
        # Distinguish huge unclosed/oversized frontmatter block from plain prose starting with ---
        if "\n---" in normalized[first_nl + 1 :]:
            raise ValueError(f"YAML Frontmatter 超过 {max_frontmatter_chars} 字符安全上限")
        return None

    fm_raw = window[: close_match.start()]
    if len(fm_raw) > max_frontmatter_chars:
        raise ValueError(f"YAML Frontmatter 超过 {max_frontmatter_chars} 字符安全上限")

    body_start = first_nl + 1 + close_match.end()
    body = normalized[body_start:]
    try:
        loaded = yaml.load(fm_raw, Loader=_NoAliasSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML Frontmatter 格式无效：{exc}") from exc

    meta = loaded if isinstance(loaded, dict) else {}
    return meta, body


@dataclass
class DocumentDraft:
    author: str
    book_name: str
    article_title: str
    written_year: int | None
    category: str
    language: str
    source_tier: str
    source_url: str | None
    body: str
    content_hash: str


@dataclass
class ChunkDraft:
    chunk_index: int
    raw_content: str
    content: str
    token_count: int


def sanitize_text(text: str) -> str:
    """Remove non-printable ASCII control characters (e.g. \x00, \x1a) unsafe for PG or embeddings."""
    return _CONTROL_CHARS_RE.sub("", text)


def compute_content_hash(author: str, book_name: str, article_title: str, body: str) -> str:
    payload = f"{author}|{book_name}|{article_title}|{body.strip()}".encode()
    return hashlib.sha256(payload).hexdigest()


def parse_written_year_value(raw: object) -> int | None:
    """Parse and validate written_year against PostgreSQL integer & historical bounds (rejecting booleans)."""
    if raw is None:
        return None
    if raw is True or raw is False:
        raise ValueError("写作年份不能为布尔值，请填写有效整数年份（例如 1937）。")
    if isinstance(raw, int):
        yr = raw
    else:
        text_val = str(raw).strip()
        if not text_val:
            return None
        if text_val.endswith("年") and text_val[:-1].strip().lstrip("-").isdigit():
            text_val = text_val[:-1].strip()
        try:
            yr = int(text_val)
        except ValueError as exc:
            raise ValueError(f"写作年份格式无效（{raw}），请填写有效整数（例如 1937）。") from exc
    if not (_MIN_WRITTEN_YEAR <= yr <= _MAX_WRITTEN_YEAR):
        raise ValueError(
            f"写作年份 {yr} 超出允许范围（{_MIN_WRITTEN_YEAR} 至 {_MAX_WRITTEN_YEAR}）。"
        )
    return yr


def validate_document_draft(doc: DocumentDraft) -> DocumentDraft:
    """Validate metadata lengths and types upfront before calling paid Embedding APIs."""
    checks = (
        ("作者 (author)", doc.author, 64),
        ("书籍/文集名 (book_name)", doc.book_name, 256),
        ("篇名 (article_title)", doc.article_title, 256),
        ("分类 (category)", doc.category, 64),
        ("语种 (language)", doc.language, 16),
        ("版本等级 (source_tier)", doc.source_tier, 32),
    )
    for label, val, max_len in checks:
        if len(val or "") > max_len:
            raise ValueError(f"{label} 长度（{len(val)} 字符）超过上限 {max_len} 字符。")
    if doc.written_year is not None:
        parse_written_year_value(doc.written_year)
    if doc.source_tier not in _ALLOWED_SOURCE_TIERS:
        raise ValueError(f"不支持的文献版本等级：{doc.source_tier}")
    return doc


def parse_markdown_file(path: Path) -> DocumentDraft:
    raw = path.read_text(encoding="utf-8")
    return parse_markdown_text(raw)


def parse_markdown_text(raw: str) -> DocumentDraft:
    cleaned_raw = sanitize_text(raw.lstrip("\ufeff"))
    extracted = extract_safe_frontmatter(cleaned_raw)
    if extracted is None:
        raise ValueError("Markdown document must start with YAML frontmatter enclosed by ---")

    meta, raw_body = extracted
    body = sanitize_text(raw_body).strip()
    if not body:
        raise ValueError("Document body is empty")

    author = str(meta.get("author", "")).strip()
    book_name = str(meta.get("book_name", "")).strip()
    article_title = str(meta.get("article_title", "")).strip()
    if not author or not article_title:
        raise ValueError("Frontmatter must include at least 'author' and 'article_title'")

    written_year = parse_written_year_value(meta.get("written_year"))
    category = str(meta.get("category", "综合")).strip() or "综合"
    language = str(meta.get("language", "zh")).strip() or "zh"
    raw_tier = str(meta.get("source_tier", "official")).strip() or "official"
    source_tier = raw_tier if raw_tier in _ALLOWED_SOURCE_TIERS else "official"
    raw_source_url = str(meta.get("source_url")).strip() if meta.get("source_url") else None
    source_url = sanitize_source_url(raw_source_url, fallback=None)

    return validate_document_draft(
        DocumentDraft(
            author=author,
            book_name=book_name or article_title,
            article_title=article_title,
            written_year=written_year,
            category=category,
            language=language,
            source_tier=source_tier,
            source_url=source_url,
            body=body,
            content_hash=compute_content_hash(author, book_name or article_title, article_title, body),
        )
    )


def format_metadata_prefix(doc: DocumentDraft) -> str:
    year_part = f"｜{doc.written_year}年" if doc.written_year else ""
    if doc.book_name and doc.book_name != doc.article_title:
        title_part = f"{doc.book_name}·{doc.article_title}"
    else:
        title_part = doc.article_title
    return f"【{doc.author}｜{title_part}{year_part}】"


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    parts: list[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if buf:
                parts.append(buf)
                buf = ""
            for i in range(0, len(sent), max_chars):
                parts.append(sent[i : i + max_chars])
            continue
        if len(buf) + len(sent) <= max_chars:
            buf += sent
        else:
            if buf:
                parts.append(buf)
            buf = sent
    if buf:
        parts.append(buf)
    return parts


def chunk_document(
    doc: DocumentDraft,
    target_chars: int = 500,
    max_chars: int = 650,
    overlap_chars: int = 60,
) -> list[ChunkDraft]:
    """Paragraph-aware chunking with metadata prefix and tail overlap."""
    raw_paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n", doc.body)
        if p.strip()
    ]

    units: list[str] = []
    for para in raw_paragraphs:
        units.extend(_split_long_paragraph(para, max_chars=max_chars))

    raw_chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif (
            len(current) + 1 + len(unit) <= target_chars
            or len(current) < target_chars // 2
            and len(current) + 1 + len(unit) <= max_chars
        ):
            current = f"{current}\n{unit}"
        else:
            raw_chunks.append(current)
            tail = (
                current[-overlap_chars:].strip()
                if overlap_chars > 0 and len(current) > overlap_chars
                else ""
            )
            current = f"{tail}\n{unit}" if tail else unit

    if current:
        raw_chunks.append(current)

    prefix = format_metadata_prefix(doc)
    return [
        ChunkDraft(
            chunk_index=idx,
            raw_content=raw_text,
            content=f"{prefix}{raw_text}",
            token_count=len(raw_text),
        )
        for idx, raw_text in enumerate(raw_chunks)
    ]
