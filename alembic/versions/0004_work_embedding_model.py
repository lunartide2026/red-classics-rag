"""Add embedding_model fingerprint to works for vector space isolation

Revision ID: 0004_work_embedding_model
Revises: 0003_conversation_client_id
Create Date: 2026-12-24
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_work_embedding_model"
down_revision: Union[str, None] = "0003_conversation_client_id"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "works",
        sa.Column("embedding_model", sa.String(length=128), nullable=True),
    )
    op.create_index("ix_works_embedding_model", "works", ["embedding_model"])
    # Backfill existing corpus works created prior to multi-provider support
    op.execute(
        "UPDATE works SET embedding_model = 'gemini:gemini-embedding-001' "
        "WHERE embedding_model IS NULL"
    )


def downgrade() -> None:
    op.drop_index("ix_works_embedding_model", table_name="works")
    op.drop_column("works", "embedding_model")
