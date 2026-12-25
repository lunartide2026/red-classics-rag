"""Chinese lexical tokenizer using jieba (search mode) + custom Marxist/Maoist dictionary."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import jieba

from classic_rag.config import settings

_TOKEN_VALID_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


class ChineseTokenizer:
    """Segments Chinese/multilingual text into space-separated tokens for PG tsvector('simple')."""

    def __init__(
        self,
        user_dict_path: Path | None = None,
        stopwords_path: Path | None = None,
    ) -> None:
        self._tokenizer = jieba.Tokenizer()
        dict_path = user_dict_path or settings.user_dict_path
        if dict_path and dict_path.exists():
            self._tokenizer.load_userdict(str(dict_path))
        else:
            self._tokenizer.initialize()

        stop_path = stopwords_path or settings.stopwords_path
        self._stopwords: set[str] = set()
        if stop_path and stop_path.exists():
            self._stopwords = {
                line.strip()
                for line in stop_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }

    def segment_for_index(self, text: str) -> str:
        """Segment document text with cut_for_search for high lexical recall."""
        tokens = self._tokenizer.cut_for_search(text)
        filtered = [
            tok.strip().lower()
            for tok in tokens
            if tok.strip()
            and tok.strip().lower() not in self._stopwords
            and _TOKEN_VALID_RE.search(tok)
        ]
        return " ".join(filtered)

    def build_tsquery(self, keywords: list[str], fallback_query: str = "") -> str:
        """Build an OR-joined PG simple tsquery string from rewrite keywords & query."""
        terms: list[str] = []
        seen: set[str] = set()

        for kw in keywords:
            for tok in self._tokenizer.cut_for_search(kw):
                cleaned = tok.strip().lower()
                if (
                    cleaned
                    and cleaned not in self._stopwords
                    and _TOKEN_VALID_RE.fullmatch(cleaned)
                    and cleaned not in seen
                ):
                    seen.add(cleaned)
                    terms.append(cleaned)

        if not terms and fallback_query:
            for tok in self._tokenizer.cut_for_search(fallback_query):
                cleaned = tok.strip().lower()
                if (
                    cleaned
                    and cleaned not in self._stopwords
                    and _TOKEN_VALID_RE.fullmatch(cleaned)
                    and cleaned not in seen
                ):
                    seen.add(cleaned)
                    terms.append(cleaned)

        return " | ".join(terms)


@lru_cache(maxsize=8)
def _cached_tokenizer(dict_key: str, stop_key: str) -> ChineseTokenizer:
    return ChineseTokenizer(
        user_dict_path=Path(dict_key) if dict_key else None,
        stopwords_path=Path(stop_key) if stop_key else None,
    )


def get_chinese_tokenizer(
    user_dict_path: Path | None = None,
    stopwords_path: Path | None = None,
) -> ChineseTokenizer:
    """Return process-wide cached ChineseTokenizer so HTTP requests never re-load jieba."""
    dict_p = user_dict_path or settings.user_dict_path
    stop_p = stopwords_path or settings.stopwords_path
    dict_key = str(dict_p.resolve()) if dict_p else ""
    stop_key = str(stop_p.resolve()) if stop_p else ""
    return _cached_tokenizer(dict_key, stop_key)
