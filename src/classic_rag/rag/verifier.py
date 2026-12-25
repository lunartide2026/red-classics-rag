"""Post-generation deterministic citation verification to eliminate fabricated quotes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from classic_rag.llm.base import strip_thinking_blocks
from classic_rag.rag.retriever import RetrievedChunk

# Match Chinese quotes “...” and 「...」 with at least 12 characters (avoid flagging short concept mentions)
_QUOTE_RE = re.compile(r"[“「]([^”」\n]{12,})[”」]")
_NORMALIZE_RE = re.compile(r"[\s\u3000，。、；：！？,.!?;:·—\-（）()《》<>\[\]]+")


@dataclass
class CitationCheckResult:
    passed: bool
    extracted_quotes: list[str] = field(default_factory=list)
    unverified_quotes: list[str] = field(default_factory=list)


def _normalize(text: str) -> str:
    return _NORMALIZE_RE.sub("", text).lower()


def _is_quote_grounded(quote: str, normalized_sources: list[str], threshold: float = 0.85) -> bool:
    norm_q = _normalize(quote)
    if len(norm_q) < 10:
        return True

    for src in normalized_sources:
        if norm_q in src:
            return True
        if len(src) >= len(norm_q):
            matcher = SequenceMatcher(None, norm_q, src)
            match = matcher.find_longest_match(0, len(norm_q), 0, len(src))
            if match.size / len(norm_q) >= threshold:
                return True
    return False


def verify_citations(
    answer: str,
    chunks: list[RetrievedChunk],
    extra_raw_texts: list[str] | None = None,
) -> CitationCheckResult:
    """Verify every direct quote in the LLM answer against retrieved raw_content chunks (+ prior session chunks)."""
    clean_answer = strip_thinking_blocks(answer)
    quotes = list(dict.fromkeys(m.group(1).strip() for m in _QUOTE_RE.finditer(clean_answer)))
    if not quotes:
        return CitationCheckResult(passed=True, extracted_quotes=[], unverified_quotes=[])

    normalized_sources = [_normalize(ch.raw_content) for ch in chunks]
    if extra_raw_texts:
        normalized_sources.extend(_normalize(t) for t in extra_raw_texts if t)

    unverified = list(
        dict.fromkeys(q for q in quotes if not _is_quote_grounded(q, normalized_sources))
    )
    return CitationCheckResult(
        passed=len(unverified) == 0,
        extracted_quotes=quotes,
        unverified_quotes=unverified,
    )


def extract_raw_texts_from_sources(sources: list[dict[str, Any]] | None) -> list[str]:
    if not sources:
        return []
    return [str(s.get("raw_content", "")) for s in sources if s.get("raw_content")]
