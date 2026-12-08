"""Владельцы обращений, права на документы и версия источника."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "support_cases",
        sa.Column("owner_id", sa.String(64), nullable=False, server_default="local-operator"),
    )
    op.add_column(
        "support_cases",
        sa.Column("access_role", sa.String(16), nullable=False, server_default="support"),
    )
    op.create_index("ix_support_cases_owner_id", "support_cases", ["owner_id"])
    op.add_column(
        "knowledge_chunks",
        sa.Column("access_role", sa.String(16), nullable=False, server_default="support"),
    )
    op.add_column("knowledge_chunks", sa.Column("document_hash", sa.String(64)))


def downgrade():
    op.drop_column("knowledge_chunks", "document_hash")
    op.drop_column("knowledge_chunks", "access_role")
    op.drop_index("ix_support_cases_owner_id", table_name="support_cases")
    op.drop_column("support_cases", "access_role")
    op.drop_column("support_cases", "owner_id")
