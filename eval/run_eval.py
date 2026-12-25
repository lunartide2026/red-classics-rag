"""Regression evaluation runner measuring Recall@5, Citation Verification Rate, and Refusal Accuracy."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from classic_rag import ensure_windows_selector_event_loop
from classic_rag.db.session import AsyncSessionLocal
from classic_rag.rag.pipeline import RagEngine
from classic_rag.rag.retriever import SearchFilters

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


def _hit_expected_article(retrieved_titles: list[str], expected_articles: list[str]) -> bool:
    if not expected_articles:
        return True
    for exp in expected_articles:
        if any(exp in title for title in retrieved_titles):
            return True
    return False


async def run_evaluation(limit: int | None = None) -> dict:
    rows = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]

    engine = RagEngine()
    records = []
    recall_hits = 0
    recall_total = 0
    citation_pass = 0
    citation_total = 0
    refusal_correct = 0
    refusal_total = 0

    async with AsyncSessionLocal() as session:
        for item in rows:
            flt_dict = item.get("filters") or {}
            flt = SearchFilters(
                author=flt_dict.get("author"),
                authors=flt_dict.get("authors"),
                year_from=flt_dict.get("year_from"),
                year_to=flt_dict.get("year_to"),
                category=flt_dict.get("category"),
                source_tier=flt_dict.get("source_tier"),
            )
            ans = await engine.ask(session, item["question"], filters=flt, top_k=5)
            retrieved_titles = [c.article_title for c in ans.chunks]

            if item["should_refuse"]:
                refusal_total += 1
                is_correct = ans.refused
                if is_correct:
                    refusal_correct += 1
            else:
                recall_total += 1
                if _hit_expected_article(retrieved_titles, item["expected_articles"]):
                    recall_hits += 1
                citation_total += 1
                if ans.citation_check.passed:
                    citation_pass += 1

            records.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "should_refuse": item["should_refuse"],
                    "refused": ans.refused,
                    "citation_verified": ans.citation_check.passed,
                    "unverified_quotes": ans.citation_check.unverified_quotes,
                    "rewrite_keywords": ans.rewrite.keywords,
                    "retrieved_articles": retrieved_titles,
                }
            )

    summary = {
        "total": len(records),
        "recall_at_5": round(recall_hits / recall_total, 4) if recall_total else 0.0,
        "citation_verification_rate": round(citation_pass / citation_total, 4) if citation_total else 0.0,
        "refusal_accuracy": round(refusal_correct / refusal_total, 4) if refusal_total else 0.0,
        "records": records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "latest_eval.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ensure_windows_selector_event_loop()
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    report = asyncio.run(run_evaluation())
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "records"},
            ensure_ascii=False,
            indent=2,
        )
    )
