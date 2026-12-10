"""Журнал безопасности и общее окно ограничения запусков."""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "security_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor_id", sa.String(64), nullable=False),
        sa.Column("object_ref", sa.String(100), nullable=False),
        sa.Column("action", sa.String(48), nullable=False),
        sa.Column("decision", sa.String(8), nullable=False),
        sa.Column("reason", sa.String(48), nullable=False),
        sa.Column("policy_version", sa.String(64), nullable=False),
        sa.Column("correlation_id", sa.String(36), nullable=False),
    )
    op.create_table(
        "security_rate_windows",
        sa.Column("actor_id", sa.String(64), primary_key=True),
        sa.Column("bucket", sa.Integer(), nullable=False),
        sa.Column("starts", sa.Integer(), nullable=False),
    )


def downgrade():
    op.drop_table("security_rate_windows")
    op.drop_table("security_events")
