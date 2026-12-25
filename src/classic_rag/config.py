"""Application configuration powered by pydantic-settings."""

import urllib.parse
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_EMBEDDING_DIM = 1024
DEFAULT_DEV_DATABASE_URL = (
    "postgresql+psycopg://classic_rag:classic_rag_dev_pwd@localhost:5432/classic_rag"
)


def _rewrite_loopback_proxy_for_docker(proxy_url: str) -> str:
    """When running inside a container, rewrite host-loopback proxy URLs to host.docker.internal."""
    cleaned = (proxy_url or "").strip()
    if not cleaned or not Path("/.dockerenv").exists():
        return cleaned
    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except Exception:
        return cleaned
    host = (parsed.hostname or "").strip().lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return cleaned
    userinfo = ""
    if parsed.username:
        userinfo = urllib.parse.quote(parsed.username, safe="")
        if parsed.password is not None:
            userinfo += ":" + urllib.parse.quote(parsed.password, safe="")
        userinfo += "@"
    port_part = f":{parsed.port}" if parsed.port else ""
    netloc = f"{userinfo}host.docker.internal{port_part}"
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database (supports either full DATABASE_URL or discrete POSTGRES_* components in Docker)
    database_url: str = Field(default=DEFAULT_DEV_DATABASE_URL)
    postgres_host: str = Field(default="")
    postgres_port_internal: int = Field(default=5432)
    postgres_user: str = Field(default="classic_rag")
    postgres_password: str = Field(default="classic_rag_dev_pwd")
    postgres_db: str = Field(default="classic_rag")

    # Multi-provider server-side defaults (used by CLI / eval / fallback when no BYOK header is sent)
    chat_provider: str = Field(default="gemini")
    chat_api_key: str = Field(default="")
    chat_base_url: str = Field(default="")
    embed_provider: str = Field(default="same")
    embed_api_key: str = Field(default="")
    embed_base_url: str = Field(default="")

    # Gemini API (google-genai) & model parameters
    gemini_api_key: str = Field(default="")
    embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dim: int = Field(default=REQUIRED_EMBEDDING_DIM)
    rewrite_model: str = Field(default="gemini-2.5-flash")
    rewrite_thinking_level: str = Field(default="LOW")
    rewrite_thinking_budget: int | None = Field(default=None)
    chat_model: str = Field(default="gemini-2.5-flash")
    chat_thinking_level: str = Field(default="MEDIUM")
    chat_thinking_budget: int | None = Field(default=None)

    # Optional security guards for shared / public deployments
    admin_token: str = Field(default="")
    allow_local_ollama: bool = Field(default=True)
    allow_private_base_url: bool = Field(default=False)

    # Optional context window override (empty => auto-query model input_token_limit via API => fallback 128000)
    context_window_limit: int | None = Field(default=None)
    compact_keep_recent_turns: int = Field(default=2)

    # Optional proxy & GitHub token (only needed if refreshing catalog snapshot frequently)
    http_proxy: str = Field(default="")
    https_proxy: str = Field(default="")
    github_token: str = Field(default="")

    # Ingestion rate limiting
    embed_batch_size: int = Field(default=16)
    embed_request_interval_sec: float = Field(default=0.8)
    embed_max_retries: int = Field(default=5)

    # RAG retrieval, relevance gating & verification
    rrf_k: int = Field(default=60)
    top_k_vector: int = Field(default=20)
    top_k_lexical: int = Field(default=20)
    top_k_final: int = Field(default=5)
    # None => auto-select calibrated threshold per embedding model family; float => explicit global override
    max_vector_distance: float | None = Field(default=None)
    min_rrf_score: float = Field(default=0.012)
    max_verification_retries: int = Field(default=1)

    # Data paths
    user_dict_path: Path = Field(default=PROJECT_ROOT / "data" / "user_dict.txt")
    stopwords_path: Path = Field(default=PROJECT_ROOT / "data" / "stopwords.txt")
    raw_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw")
    corpus_manifest_path: Path = Field(default=PROJECT_ROOT / "data" / "corpus_manifest.yaml")
    catalog_sources_path: Path = Field(default=PROJECT_ROOT / "data" / "catalog_sources.yaml")
    catalog_snapshot_path: Path = Field(default=PROJECT_ROOT / "data" / "catalog_snapshot.json")
    catalog_tags_path: Path = Field(default=PROJECT_ROOT / "data" / "catalog_tags.yaml")

    @field_validator(
        "context_window_limit",
        "rewrite_thinking_budget",
        "chat_thinking_budget",
        "max_vector_distance",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("embedding_dim")
    @classmethod
    def _validate_embedding_dim(cls, v: int) -> int:
        if v != REQUIRED_EMBEDDING_DIM:
            raise ValueError(
                f"EMBEDDING_DIM 必须为 {REQUIRED_EMBEDDING_DIM}（与数据库 chunks.embedding halfvec(1024) 及 HNSW 索引保持一致）。"
            )
        return v

    @model_validator(mode="after")
    def _build_docker_database_url_if_needed(self) -> "Settings":
        host = (self.postgres_host or "").strip()
        if host and not (self.database_url or "").strip():
            user_enc = urllib.parse.quote_plus(self.postgres_user or "classic_rag")
            pwd_enc = urllib.parse.quote_plus(self.postgres_password or "")
            db_enc = urllib.parse.quote(self.postgres_db or "classic_rag", safe="")
            self.database_url = (
                f"postgresql+psycopg://{user_enc}:{pwd_enc}@{host}:{self.postgres_port_internal}/{db_enc}"
            )
        elif not (self.database_url or "").strip():
            self.database_url = DEFAULT_DEV_DATABASE_URL
        self.http_proxy = _rewrite_loopback_proxy_for_docker(self.http_proxy)
        self.https_proxy = _rewrite_loopback_proxy_for_docker(self.https_proxy)
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
