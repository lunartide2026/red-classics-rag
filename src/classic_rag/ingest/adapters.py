"""Source-specific Markdown/text parsers & cleaners converting raw texts into DocumentDraft."""

from __future__ import annotations

import re
from pathlib import Path

from classic_rag.ingest.chunker import (
    DocumentDraft,
    compute_content_hash,
    extract_safe_frontmatter,
    parse_written_year_value,
    sanitize_source_url,
    sanitize_text,
    validate_document_draft,
)

_CN_DIGIT_MAP = str.maketrans(
    {
        "〇": "0",
        "○": "0",
        "零": "0",
        "一": "1",
        "二": "2",
        "三": "3",
        "四": "4",
        "五": "5",
        "六": "6",
        "七": "7",
        "八": "8",
        "九": "9",
    }
)

_YEAR_ARABIC_RE = re.compile(r"(18\d{2}|19\d{2}|20\d{2})")
_YEAR_CN_RE = re.compile(r"([一二][八九零〇○][零〇○一二三四五六七八九]{2})\s*年")

# Inline footnote symbols in MaoZeDongAnthology: ⑴..⒇, 〔1〕, [12]
_MAO_INLINE_NOTE_RE = re.compile(r"[\u2474-\u2487]|〔\d+〕")
_MAO_NOTE_SECTION_RE = re.compile(r"^-{5,}\s*$")
_MAO_NOTE_HEADING_RE = re.compile(r"^注\s*释$")

# PrismScopes headings often contain extra spaces between CJK characters: "# 国 家 与 革 命"
_CJK_CHAR = r"[\u4e00-\u9fff《》〈〉「」『』（）—\-]"
_CJK_INTERSPACE_RE = re.compile(rf"(?<={_CJK_CHAR})[ \u3000]+(?={_CJK_CHAR})")
_EBOOK_NOISE_LINES = (
    "本电子书制作者",
    "联系邮箱",
    "Z-Library",
    "诸夏怀斯社",
    "LIENING QUANJI",
    "全 世 界 无 产 者",
)
_DOT_LEADER_RE = re.compile(r"[…\.·]{4,}")
_PURE_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")


def wrap_book_title(title: str) -> str:
    cleaned = title.strip()
    if not cleaned:
        return "《未命名文献》"
    if cleaned.startswith("《") and cleaned.endswith("》"):
        return cleaned
    return f"《{cleaned}》"


def parse_chinese_or_arabic_year(text: str) -> int | None:
    """Extract a 4-digit year (1800-2099) from Arabic or Chinese numerals like 一九二五年."""
    if not text:
        return None
    m_cn = _YEAR_CN_RE.search(text)
    if m_cn:
        digits = m_cn.group(1).translate(_CN_DIGIT_MAP)
        if digits.isdigit():
            val = int(digits)
            if 1800 <= val <= 2099:
                return val
    m_ar = _YEAR_ARABIC_RE.search(text)
    if m_ar:
        val = int(m_ar.group(1))
        if 1800 <= val <= 2099:
            return val
    return None


def collapse_cjk_heading_spaces(line: str) -> str:
    """Collapse artificial spaces between CJK characters inside Markdown headings."""
    m = re.match(r"^(\s*#{1,6}\s+)(.*)$", line)
    if not m:
        return line
    prefix, content = m.group(1), m.group(2).strip()
    collapsed = _CJK_INTERSPACE_RE.sub("", content)
    collapsed = re.sub(r"\s{2,}", " ", collapsed)
    return f"{prefix}{collapsed}"


def parse_mao_anthology_md(
    raw_text: str,
    *,
    book_name: str,
    source_url: str,
    fallback_title: str = "",
    category: str = "综合",
    source_tier: str = "official",
) -> DocumentDraft:
    """Parse a single-article Markdown file from weiyinfu/MaoZeDongAnthology."""
    cleaned = sanitize_text(raw_text.lstrip("\ufeff")).replace("\r\n", "\n")
    lines = cleaned.splitlines()

    extracted_title = ""
    extracted_year: int | None = None
    body_lines: list[str] = []

    idx = 0
    # 1. Extract leading # Title
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx < len(lines) and lines[idx].lstrip().startswith("#"):
        extracted_title = re.sub(r"^#+\s*", "", lines[idx].strip()).strip()
        idx += 1

    # 2. Check next few lines for Chinese/Arabic written date line like （一九二五年十二月一日）
    probe_end = min(len(lines), idx + 4)
    while idx < probe_end:
        cand = lines[idx].strip()
        if not cand:
            idx += 1
            continue
        if (cand.startswith(("（", "(")) and cand.endswith(("）", ")"))) and len(cand) <= 40:
            yr = parse_chinese_or_arabic_year(cand)
            if yr is not None:
                extracted_year = yr
                idx += 1
                break
        break

    # 3. Collect prose and editorial intro (> ...), stopping before trailing footnote block
    i = idx
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.replace("\u3000", " ").strip()
        if _MAO_NOTE_SECTION_RE.match(stripped):
            # Look ahead to confirm this separator starts the 注释 section
            lookahead = "\n".join(
                lines[j].replace("\u3000", " ").strip()
                for j in range(i + 1, min(len(lines), i + 5))
            )
            if any(_MAO_NOTE_HEADING_RE.match(ln) for ln in lookahead.splitlines() if ln):
                break
        if _MAO_NOTE_HEADING_RE.match(stripped) and i > len(lines) * 0.4:
            break

        if not stripped:
            body_lines.append("")
            i += 1
            continue

        if stripped.startswith(">"):
            stripped = stripped.lstrip(">").strip()
        stripped = _MAO_INLINE_NOTE_RE.sub("", stripped)
        stripped = re.sub(r"[ \t]+", " ", stripped).strip()
        if stripped:
            body_lines.append(stripped)
        i += 1

    body = re.sub(r"\n{3,}", "\n\n", "\n".join(body_lines)).strip()
    if not body:
        raise ValueError("解析后的文献正文为空")

    title = wrap_book_title(extracted_title or fallback_title)
    author = "毛泽东"
    final_book = book_name.strip() or "《毛泽东选集》"

    return DocumentDraft(
        author=author,
        book_name=final_book,
        article_title=title,
        written_year=extracted_year,
        category=category,
        language="zh",
        source_tier=source_tier,
        source_url=source_url,
        body=body,
        content_hash=compute_content_hash(author, final_book, title, body),
    )


def _is_toc_like_line(line: str) -> bool:
    """Heuristic check for table-of-contents entries inside converted volume Markdown."""
    if not line:
        return True
    if _DOT_LEADER_RE.search(line):
        return True
    if _PURE_PAGE_NUM_RE.match(line):
        return True
    return bool(len(line) <= 55 and not re.search(r"[。！？；!?]", line))


def parse_prismscopes_volume_md(
    raw_text: str,
    *,
    author: str,
    book_name: str,
    article_title: str,
    written_year: int | None,
    category: str,
    source_url: str,
    source_tier: str = "official",
) -> DocumentDraft:
    """Clean a full-volume Markdown file from PrismScopes/marxist-classics-markdown."""
    cleaned = sanitize_text(raw_text.lstrip("\ufeff")).replace("\r\n", "\n")
    raw_lines = cleaned.splitlines()

    inferred_year = written_year
    if inferred_year is None:
        head_sample = "\n".join(raw_lines[:40])
        inferred_year = parse_chinese_or_arabic_year(head_sample)

    out_lines: list[str] = []
    in_front_toc = False
    toc_limit_line = max(80, int(len(raw_lines) * 0.28))

    for idx, raw_line in enumerate(raw_lines):
        norm = raw_line.replace("\u3000", " ").strip()
        if not norm:
            out_lines.append("")
            continue

        if any(noise in norm for noise in _EBOOK_NOISE_LINES):
            continue
        if _PURE_PAGE_NUM_RE.match(norm):
            continue

        if norm.startswith("#"):
            norm = collapse_cjk_heading_spaces(norm)
            heading_body = re.sub(r"^#+\s*", "", norm).strip()
            # Detect front-matter TOC / 凡例 / 附卷说明 sections only in opening portion
            if idx < toc_limit_line and re.search(r"(^目录$|总目录|目录$|^凡例$)", heading_body):
                in_front_toc = True
                continue
            if in_front_toc:
                # Stay in TOC while consecutive short headings look like TOC sub-sections
                if idx < toc_limit_line and len(heading_body) <= 30 and (
                    "目录" in heading_body
                    or heading_body.startswith(("第", "（"))
                    or heading_body in ("插图", "合集说明", "本合集包含", "一至五卷", "六至七卷")
                ):
                    continue
                in_front_toc = False
            out_lines.append(norm)
            continue

        if in_front_toc:
            # Exit front TOC once we encounter real multi-sentence prose or pass the TOC window
            if idx >= toc_limit_line or (len(norm) >= 85 and re.search(r"[。！？]", norm)):
                in_front_toc = False
            elif _is_toc_like_line(norm):
                continue
            else:
                in_front_toc = False

        # Drop obvious dot-leader TOC residue lines anywhere near top
        if idx < toc_limit_line and _DOT_LEADER_RE.search(norm):
            continue

        norm = re.sub(r"[ \t]+", " ", norm).strip()
        if len(norm) < 2:
            continue
        out_lines.append(norm)

    body = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    if not body:
        # Fallback: preserve raw sanitized text if aggressive TOC filter emptied a tiny doc
        body = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not body:
        raise ValueError("清洗后的全集卷正文为空")

    final_author = author.strip() or "未知"
    final_book = book_name.strip() or article_title.strip()
    final_title = article_title.strip() or final_book

    return DocumentDraft(
        author=final_author,
        book_name=final_book,
        article_title=final_title,
        written_year=inferred_year,
        category=category or "综合",
        language="zh",
        source_tier=source_tier or "official",
        source_url=source_url,
        body=body,
        content_hash=compute_content_hash(final_author, final_book, final_title, body),
    )


def decode_uploaded_bytes(raw_bytes: bytes) -> str:
    """Decode uploaded .md/.txt bytes supporting UTF-8 (with/without BOM) and GB18030."""
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("gb18030", errors="replace")


def parse_uploaded_text(
    filename: str,
    raw_bytes: bytes,
    *,
    author: str | None = None,
    book_name: str | None = None,
    article_title: str | None = None,
    written_year: int | None = None,
    category: str | None = None,
    source_tier: str = "custom",
) -> DocumentDraft:
    """Parse a user-uploaded .md or .txt file into a DocumentDraft."""
    text = sanitize_text(decode_uploaded_bytes(raw_bytes)).replace("\r\n", "\n").strip()
    if not text:
        raise ValueError(f"上传文件 {filename} 内容为空")

    safe_name = Path(filename).name
    stem = (Path(safe_name).stem or "未命名文献")[:240]
    upload_url = f"upload://{safe_name}"
    locked_tier = (source_tier or "custom").strip() or "custom"
    checked_form_year = parse_written_year_value(written_year)

    # 1. If bounded YAML frontmatter is present, parse metadata safely and let form fields override
    # Note: User uploads ALWAYS retain `locked_tier` ("custom") so frontmatter cannot spoof "official" corpus works.
    extracted_fm = extract_safe_frontmatter(text)
    if extracted_fm is not None:
        meta, raw_body = extracted_fm
        body = sanitize_text(raw_body).strip()
        if not body:
            raise ValueError(f"上传文件 {filename} 正文为空")

        fm_author = str(meta.get("author", "")).strip()
        fm_book = str(meta.get("book_name", "")).strip()
        fm_title = str(meta.get("article_title", "")).strip()
        fm_year = parse_written_year_value(meta.get("written_year"))
        fm_cat = str(meta.get("category", "")).strip()
        fm_lang = (str(meta.get("language", "zh")).strip() or "zh")[:16]
        fm_url = sanitize_source_url(str(meta.get("source_url", "")).strip(), fallback=upload_url)

        final_author = (author or "").strip() or fm_author or "未注明"
        final_title = (article_title or "").strip() or fm_title or wrap_book_title(stem)
        final_book = (book_name or "").strip() or fm_book or final_title
        final_year = checked_form_year if checked_form_year is not None else fm_year
        final_cat = (category or "").strip() or fm_cat or "综合"
        final_url = fm_url or upload_url

        return validate_document_draft(
            DocumentDraft(
                author=final_author,
                book_name=final_book,
                article_title=final_title,
                written_year=final_year,
                category=final_cat,
                language=fm_lang,
                source_tier=locked_tier,
                source_url=final_url,
                body=body,
                content_hash=compute_content_hash(final_author, final_book, final_title, body),
            )
        )

    # 2. Plain Markdown or TXT without frontmatter
    lines = text.splitlines()
    first_heading = ""
    for ln in lines[:8]:
        s = ln.strip()
        if s.startswith("#"):
            first_heading = re.sub(r"^#+\s*", "", s).strip()[:240]
            break

    inferred_year = checked_form_year
    if inferred_year is None:
        inferred_year = parse_chinese_or_arabic_year("\n".join(lines[:8]))

    final_author = (author or "").strip() or "未注明"
    final_title = (article_title or "").strip() or (
        wrap_book_title(first_heading) if first_heading else wrap_book_title(stem)
    )
    final_book = (book_name or "").strip() or final_title
    final_cat = (category or "").strip() or "综合"

    return validate_document_draft(
        DocumentDraft(
            author=final_author,
            book_name=final_book,
            article_title=final_title,
            written_year=inferred_year,
            category=final_cat,
            language="zh",
            source_tier=locked_tier,
            source_url=upload_url,
            body=text,
            content_hash=compute_content_hash(final_author, final_book, final_title, text),
        )
    )
