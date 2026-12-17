"""Карточки, шаги диалога и результаты Telegram-операций."""

from uuid import uuid4

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Сохранить текущие привязки и назначить каждой свой идентификатор поколения."""
    op.add_column("telegram_links", sa.Column("generation", sa.String(36), nullable=True))
    links = sa.table(
        "telegram_links",
        sa.column("employee_id", sa.String(64)),
        sa.column("generation", sa.String(36)),
    )
    connection = op.get_bind()
    for employee_id in connection.scalars(sa.select(links.c.employee_id)).all():
        connection.execute(
            links.update().where(links.c.employee_id == employee_id).values(generation=str(uuid4()))
        )
    with op.batch_alter_table("telegram_links") as batch:
        batch.alter_column("generation", existing_type=sa.String(36), nullable=False)

    op.create_table(
        "telegram_draft_controls",
        sa.Column("digest", sa.String(64), primary_key=True),
        sa.Column("generation", sa.String(36), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("case_id", sa.String(36), sa.ForeignKey("support_cases.id"), nullable=True),
        sa.Column(
            "draft_id", sa.String(36), sa.ForeignKey("notification_drafts.id"), nullable=True
        ),
        sa.Column("version", sa.Integer(), nullable=True),
        sa.Column("fingerprint", sa.String(64), nullable=True),
        sa.Column("policy_version", sa.String(64), nullable=True),
        sa.Column("message_id", sa.BigInteger(), nullable=True),
        sa.Column("expires_at", sa.Float(), nullable=False),
        sa.Column("used_update_id", sa.BigInteger(), nullable=True),
        sa.UniqueConstraint("generation", "message_id", name="uq_telegram_draft_control_message"),
    )
    op.create_index(
        "ix_telegram_draft_controls_expires_at", "telegram_draft_controls", ["expires_at"]
    )
    op.create_table(
        "telegram_draft_updates",
        sa.Column("generation", sa.String(36), primary_key=True),
        sa.Column("update_id", sa.BigInteger(), primary_key=True),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("message_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "draft_id", sa.String(36), sa.ForeignKey("notification_drafts.id"), nullable=False
        ),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("expires_at", sa.Float(), nullable=False),
    )
    op.create_index(
        "ix_telegram_draft_updates_expires_at", "telegram_draft_updates", ["expires_at"]
    )


def downgrade() -> None:
    """Удалить состояние Telegram-диалогов, сохранив привязки и черновики."""
    op.drop_table("telegram_draft_updates")
    op.drop_table("telegram_draft_controls")
    with op.batch_alter_table("telegram_links") as batch:
        batch.drop_column("generation")
