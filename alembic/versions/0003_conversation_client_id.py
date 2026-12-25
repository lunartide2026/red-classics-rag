"""Add client_id to conversations for multi-visitor isolation

Revision ID: 0003_conversation_client_id
Revises: 0002_conversations_and_messages
Create Date: 2026-12-24
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003_conversation_client_id"
down_revision: Union[str, None] = "0002_conversations_and_messages"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column("client_id", sa.String(length=64), nullable=True),
    )
    op.create_index("ix_conversations_client_id", "conversations", ["client_id"])


def downgrade() -> None:
    op.drop_index("ix_conversations_client_id", table_name="conversations")
    op.drop_column("conversations", "client_id")
