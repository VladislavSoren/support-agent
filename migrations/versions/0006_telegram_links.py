"""Привязка Telegram к сотруднику и одноразовые коды."""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "telegram_links",
        sa.Column("employee_id", sa.String(64), primary_key=True),
        sa.Column("telegram_user_id", sa.BigInteger(), unique=True, nullable=True),
        sa.Column("code_digest", sa.String(64), unique=True, nullable=True),
        sa.Column("code_expires_at", sa.Float(), nullable=True),
    )


def downgrade():
    op.drop_table("telegram_links")
