"""Срок, сотрудник и политика подтверждения."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "draft_approvals",
        sa.Column(
            "draft_id", sa.String(36), sa.ForeignKey("notification_drafts.id"), primary_key=True
        ),
        sa.Column("actor_id", sa.String(64), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("policy_version", sa.String(64), nullable=False),
        sa.Column("approved_at", sa.Float(), nullable=False),
        sa.Column("expires_at", sa.Float(), nullable=False),
    )
    op.add_column("notification_drafts", sa.Column("attempt_started_at", sa.Float()))


def downgrade():
    op.drop_column("notification_drafts", "attempt_started_at")
    op.drop_table("draft_approvals")
