"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class QueryFiltersRequest(BaseModel):
    author: str | None = Field(default=None, description="精确匹配单一作者，如 毛泽东/马克思/列宁")
    authors: list[str] | None = Field(default=None, description="匹配多个作者列表")
    year_from: int | None = Field(default=None, description="起始写作年份（含）")
    year_to: int | None = Field(default=None, description="结束写作年份（含）")
    category: str | None = Field(default=None, description="文献分类")
    language: str | None = Field(default=None, description="语种，默认不限，如 zh")
    source_tier: str | None = Field(default=None, description="版本等级：official / archival / custom")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="用户提问")
    filters: QueryFiltersRequest | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    chat_model: str | None = Field(default=None, description="可选覆盖主生成模型 ID")
    thinking_level: str | None = Field(default=None, description="可选覆盖思考强度")


class CompactRequest(BaseModel):
    chat_model: str | None = Field(default=None, description="当前选中模型（用于重新计算 Token）")


class SourceChunkResponse(BaseModel):
    chunk_id: int
    citation: str
    author: str
    book_name: str
    article_title: str
    written_year: int | None
    source_tier: str
    source_url: str | None
    rrf_score: float
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    citation_verified: bool
    unverified_quotes: list[str]
    rewrite_keywords: list[str]
    rewritten_query: str
    sources: list[SourceChunkResponse]


class WorkSummaryResponse(BaseModel):
    id: int
    author: str
    book_name: str
    article_title: str
    written_year: int | None
    category: str
    language: str
    source_tier: str
    source_url: str | None = None
    embedding_model: str | None = None
    chunk_count: int


class AppMetaResponse(BaseModel):
    default_provider: str = "gemini"
    chat_model: str
    chat_thinking_level: str
    rewrite_model: str
    embedding_model: str
    context_window_limit: int
    has_server_key: bool
    has_server_embed_key: bool = False
    admin_token_required: bool = False
    works_count: int = 0
    chunks_count: int = 0
    kb_embedding_model: str | None = None
    active_embedding_model: str = ""


class ProviderPresetResponse(BaseModel):
    id: str
    label: str
    protocol: str
    default_base_url: str
    supports_chat: bool
    supports_embedding: bool
    requires_api_key: bool
    default_chat_model: str
    default_embed_model: str
    chat_model_suggestions: list[str] = Field(default_factory=list)
    embed_model_suggestions: list[str] = Field(default_factory=list)
    notes: str = ""


class ChatModelOptionResponse(BaseModel):
    id: str
    display_name: str
    input_token_limit: int
    supported_efforts: list[str] = Field(default_factory=list)


class ModelsListResponse(BaseModel):
    provider: str = "gemini"
    default_model: str
    default_thinking_level: str
    has_server_key: bool
    embed_signature: str = ""
    embed_ready: bool = True
    embed_warning: str = ""
    kb_embedding_model: str | None = None
    models: list[ChatModelOptionResponse] = Field(default_factory=list)


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ConversationSummaryResponse(BaseModel):
    id: int
    title: str
    last_prompt_tokens: int
    last_cached_tokens: int
    has_summary: bool
    created_at: datetime
    updated_at: datetime


class MessageItemResponse(BaseModel):
    id: int
    role: str
    content: str
    rewrite_keywords: list[str] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    citation_verified: bool = True
    unverified_quotes: list[str] = Field(default_factory=list)
    refused: bool = False
    created_at: datetime


class ConversationDetailResponse(BaseModel):
    id: int
    title: str
    summary: str | None = None
    compacted_before_msg_id: int | None = None
    last_prompt_tokens: int
    last_cached_tokens: int
    context_window_limit: int
    created_at: datetime
    updated_at: datetime
    messages: list[MessageItemResponse] = Field(default_factory=list)


class CompactResponse(BaseModel):
    compacted: bool
    compacted_message_count: int = 0
    message: str = ""
    summary: str = ""
    compacted_before_msg_id: int | None = None
    prompt_tokens: int = 0
    context_window_limit: int


# --- Bookshelf Catalog, Async Ingestion & Batch Eject ---


class CatalogSourceResponse(BaseModel):
    id: str
    label: str
    description: str
    type: str
    repo: str | None = None
    ref: str | None = None
    item_count: int = 0


class CatalogItemResponse(BaseModel):
    item_id: str
    source_id: str
    group: str
    author: str
    book_name: str
    article_title: str
    written_year: int | None = None
    category: str
    source_tier: str
    repo_path: str
    source_url: str
    size_bytes: int
    estimated_chunks: int
    large_warning: bool = False
    recommended: bool = False
    tags: list[str] = Field(default_factory=list)
    ingested: bool = False
    work_id: int | None = None


class CatalogResponse(BaseModel):
    generated_at: str = ""
    sources: list[CatalogSourceResponse] = Field(default_factory=list)
    items: list[CatalogItemResponse] = Field(default_factory=list)


class IngestCatalogRequest(BaseModel):
    item_ids: list[str] = Field(default_factory=list, description="勾选的书架 item_id 列表")
    preset: str | None = Field(default=None, description="预设包名称，如 core_10")


class IngestJobResponse(BaseModel):
    job_id: str
    kind: str
    status: str
    total_items: int
    completed_items: int
    current_item_title: str = ""
    current_item_stage: str = ""
    current_item_chunks_done: int = 0
    current_item_chunks_total: int = 0
    inserted_works: int = 0
    skipped_works: int = 0
    inserted_chunks: int = 0
    errors: list[str] = Field(default_factory=list)
    item_titles: list[str] = Field(default_factory=list)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class BatchDeleteWorksRequest(BaseModel):
    work_ids: list[int] = Field(..., min_length=1, description="要批量出库的文献 work_id 列表")


class DeleteWorkResponse(BaseModel):
    deleted: bool
    deleted_works: int = 0
