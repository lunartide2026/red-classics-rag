"""Initial schema: works and chunks with pgvector halfvec(1024) HNSW & tsvector GIN

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-23
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import HALFVEC
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "works",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("author", sa.String(length=64), nullable=False),
        sa.Column("book_name", sa.String(length=256), nullable=False),
        sa.Column("article_title", sa.String(length=256), nullable=False),
        sa.Column("written_year", sa.Integer(), nullable=True),
        sa.Column("category", sa.String(length=64), nullable=False, server_default="综合"),
        sa.Column("language", sa.String(length=16), nullable=False, server_default="zh"),
        sa.Column("source_tier", sa.String(length=32), nullable=False, server_default="official"),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("content_hash", name="uq_works_content_hash"),
    )
    op.create_index("ix_works_author", "works", ["author"])
    op.create_index("ix_works_written_year", "works", ["written_year"])
    op.create_index("ix_works_source_tier", "works", ["source_tier"])
    op.create_index("ix_works_language", "works", ["language"])

    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("work_id", sa.BigInteger(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("raw_content", sa.Text(), nullable=False),
        sa.Column("embedding", HALFVEC(1024), nullable=False),
        sa.Column("tsv", postgresql.TSVECTOR(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["work_id"], ["works.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("work_id", "chunk_index", name="uq_chunks_work_chunk_index"),
    )
    op.create_index("ix_chunks_work_id", "chunks", ["work_id"])
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks "
        "USING hnsw (embedding halfvec_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )
    op.execute("CREATE INDEX ix_chunks_tsv_gin ON chunks USING gin (tsv)")


def downgrade() -> None:
    op.drop_table("chunks")
    op.drop_table("works")
