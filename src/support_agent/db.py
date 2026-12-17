import uuid
from datetime import UTC, datetime
from pathlib import Path

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def identifier() -> str:
    return str(uuid.uuid4())


def now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Case(Base):
    __tablename__ = "support_cases"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=identifier)
    owner_id: Mapped[str] = mapped_column(String(64), index=True, server_default="local-operator")
    access_role: Mapped[str] = mapped_column(String(16), server_default="support")
    question: Mapped[str] = mapped_column(Text)
    intent: Mapped[str] = mapped_column(String(32))
    notification_id: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(32), default="open")
    answer: Mapped[dict] = mapped_column(JSON, default=dict)
    sources: Mapped[list] = mapped_column(JSON, default=list)
    notification: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Draft(Base):
    __tablename__ = "notification_drafts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=identifier)
    case_id: Mapped[str] = mapped_column(ForeignKey("support_cases.id"), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    payload: Mapped[dict] = mapped_column(JSON)
    fingerprint: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default="pending")
    attempt_started_at: Mapped[float | None] = mapped_column(Float)
    recipient_area: Mapped[str | None] = mapped_column(String(64))
    request_key: Mapped[str] = mapped_column(String(80), unique=True)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class DraftApproval(Base):
    __tablename__ = "draft_approvals"
    draft_id: Mapped[str] = mapped_column(ForeignKey("notification_drafts.id"), primary_key=True)
    actor_id: Mapped[str] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer)
    fingerprint: Mapped[str] = mapped_column(String(64))
    policy_version: Mapped[str] = mapped_column(String(64))
    approved_at: Mapped[float] = mapped_column(Float)
    expires_at: Mapped[float] = mapped_column(Float)


class NotificationBinding(Base):
    __tablename__ = "notification_bindings"
    notification_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    area: Mapped[str] = mapped_column(String(64))


class Event(Base):
    __tablename__ = "support_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("support_cases.id"), index=True)
    kind: Mapped[str] = mapped_column(String(64))
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class SecurityEvent(Base):
    __tablename__ = "security_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    actor_id: Mapped[str] = mapped_column(String(64))
    object_ref: Mapped[str] = mapped_column(String(100))
    action: Mapped[str] = mapped_column(String(48))
    decision: Mapped[str] = mapped_column(String(8))
    reason: Mapped[str] = mapped_column(String(48))
    policy_version: Mapped[str] = mapped_column(String(64))
    correlation_id: Mapped[str] = mapped_column(String(36))


class RateWindow(Base):
    __tablename__ = "security_rate_windows"
    actor_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    bucket: Mapped[int] = mapped_column(Integer)
    starts: Mapped[int] = mapped_column(Integer)


class TelegramLink(Base):
    """Одна привязка или один ожидающий код на существующего сотрудника."""

    __tablename__ = "telegram_links"
    employee_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    telegram_user_id: Mapped[int | None] = mapped_column(BigInteger, unique=True)
    generation: Mapped[str] = mapped_column(String(36), default=identifier)
    code_digest: Mapped[str | None] = mapped_column(String(64), unique=True)
    code_expires_at: Mapped[float | None] = mapped_column(Float)


class TelegramDraftControl(Base):
    """Привязка шага или карточки черновика к сообщению в личном чате."""

    __tablename__ = "telegram_draft_controls"
    __table_args__ = (
        UniqueConstraint("generation", "message_id", name="uq_telegram_draft_control_message"),
    )
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    generation: Mapped[str] = mapped_column(String(36))
    kind: Mapped[str] = mapped_column(String(16))
    case_id: Mapped[str | None] = mapped_column(ForeignKey("support_cases.id"))
    draft_id: Mapped[str | None] = mapped_column(ForeignKey("notification_drafts.id"))
    version: Mapped[int | None] = mapped_column(Integer)
    fingerprint: Mapped[str | None] = mapped_column(String(64))
    policy_version: Mapped[str | None] = mapped_column(String(64))
    message_id: Mapped[int | None] = mapped_column(BigInteger)
    expires_at: Mapped[float] = mapped_column(Float, index=True)
    used_update_id: Mapped[int | None] = mapped_column(BigInteger)


class TelegramDraftUpdate(Base):
    """Результат изменяющего обновления без копии текста и получателя."""

    __tablename__ = "telegram_draft_updates"
    generation: Mapped[str] = mapped_column(String(36), primary_key=True)
    update_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))
    message_id: Mapped[int] = mapped_column(BigInteger)
    draft_id: Mapped[str] = mapped_column(ForeignKey("notification_drafts.id"))
    version: Mapped[int] = mapped_column(Integer)
    expires_at: Mapped[float] = mapped_column(Float, index=True)


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_id: Mapped[str] = mapped_column(String(512), index=True)
    title: Mapped[str] = mapped_column(String(512))
    locator: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(Vector().with_variant(JSON, "sqlite"))
    signature: Mapped[str] = mapped_column(String(2048), index=True)
    checksum: Mapped[str] = mapped_column(String(64))
    access_role: Mapped[str] = mapped_column(String(16), server_default="support")
    document_hash: Mapped[str | None] = mapped_column(String(64))


class IndexState(Base):
    __tablename__ = "knowledge_index_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    signature: Mapped[str] = mapped_column(String(2048))
    dimension: Mapped[int] = mapped_column(Integer)
    generation: Mapped[str] = mapped_column(String(36))


def make_database(url: str):
    if url.startswith("sqlite:///") and ":memory:" not in url:
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
        **({"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}),
    )
    return engine, sessionmaker(engine, expire_on_commit=False)
