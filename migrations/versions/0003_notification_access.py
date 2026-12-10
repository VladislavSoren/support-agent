"""Доверенные связи уведомлений с группами клиентов."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "notification_bindings",
        sa.Column("notification_id", sa.String(128), primary_key=True),
        sa.Column("area", sa.String(64), nullable=False),
    )
    op.add_column("notification_drafts", sa.Column("recipient_area", sa.String(64)))


def downgrade():
    op.drop_column("notification_drafts", "recipient_area")
    op.drop_table("notification_bindings")
