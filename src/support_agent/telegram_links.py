"""Управление одноразовыми привязками Telegram к сотрудникам Support Agent."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from secrets import token_urlsafe
from time import time

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from support_agent.access import Actor
from support_agent.config import Settings
from support_agent.db import TelegramLink
from support_agent.domain import Conflict, DependencyUnavailable, NotFound
from support_agent.locks import OperationLocks
from support_agent.notification_access import NotificationAccess, NotificationPolicy

LINK_TTL_SECONDS = 300
LINK_CODE_PATTERN = r"tg_[A-Za-z0-9_-]{32}"
LINK_LOCK = "telegram-links"


@dataclass(frozen=True)
class TelegramIdentity:
    """Сотрудник и конкретная привязка, по которой поступило обновление."""

    actor: Actor
    telegram_user_id: int
    generation: str


class TelegramLinks:
    """Хранилище привязок с общей блокировкой изменений для всех инстансов."""

    def __init__(
        self,
        settings: Settings,
        sessions: sessionmaker[Session],
        locks: OperationLocks,
        access: NotificationAccess,
        *,
        clock: Callable[[], float] = time,
    ) -> None:
        self.settings = settings
        self.sessions = sessions
        self.locks = locks
        self.access = access
        self.clock = clock

    def issue(self, actor: Actor) -> str:
        """Выпустить код и заменить предыдущий ожидающий код сотрудника."""
        with self.locks.acquire(LINK_LOCK):
            policy = self.access.require_active(actor)
            with self.sessions.begin() as db:
                row = db.get(TelegramLink, actor.id)
                if row is None:
                    row = TelegramLink(employee_id=actor.id)
                    db.add(row)
                if row.telegram_user_id is not None:
                    raise Conflict("Сначала отключите текущую привязку Telegram")
                code = "tg_" + token_urlsafe(24)
                row.code_digest = sha256(code.encode()).hexdigest()
                row.code_expires_at = self.clock() + LINK_TTL_SECONDS
                self.access.record(
                    actor, "telegram", None, "telegram_code", "allow", "issued", policy, db=db
                )
                return code

    def redeem(self, telegram_user_id: int, code: str) -> None:
        """Одним действием погасить код и сохранить привязку."""
        digest = sha256(code.encode()).hexdigest()
        with self.locks.acquire(LINK_LOCK), self.sessions.begin() as db:
            row = db.scalar(select(TelegramLink).where(TelegramLink.code_digest == digest))
            if row is None or row.code_expires_at is None or row.code_expires_at <= self.clock():
                raise NotFound("Код привязки недействителен или истёк")
            actor = self._employee(row.employee_id)
            policy = self.access.require_active(actor)
            if self._by_telegram_id(db, telegram_user_id) is not None:
                raise Conflict("Этот аккаунт Telegram уже привязан")
            # Привязка и удаление хеша кода фиксируются в одной транзакции.
            row.telegram_user_id = telegram_user_id
            row.code_digest = None
            row.code_expires_at = None
            self.access.record(
                actor, "telegram", None, "telegram_link", "allow", "linked", policy, db=db
            )

    def revoke(self, actor: Actor) -> None:
        """Удалить привязку вместе с ожидающим кодом."""
        with self.locks.acquire(LINK_LOCK), self.sessions.begin() as db:
            row = db.get(TelegramLink, actor.id)
            if row is not None:
                try:
                    policy = self.access.policy()
                except DependencyUnavailable:
                    # Отзыв привязки должен работать при недоступности политики.
                    policy = NotificationPolicy(version="unavailable")
                db.delete(row)
                self.access.record(
                    actor, "telegram", None, "telegram_link", "allow", "revoked", policy, db=db
                )

    def identity(self, telegram_user_id: int) -> TelegramIdentity:
        """Получить сотрудника, его текущую роль и поколение привязки."""
        with self.sessions() as db:
            row = self._by_telegram_id(db, telegram_user_id)
            if row is None:
                raise NotFound("Привяжите Telegram в веб-интерфейсе Support Agent")
            actor = self._employee(row.employee_id)
        self.access.require_active(actor)
        return TelegramIdentity(actor, telegram_user_id, row.generation)

    def actor(self, telegram_user_id: int) -> Actor:
        """Получить текущего сотрудника для чтения из Telegram."""
        return self.identity(telegram_user_id).actor

    def require_identity(self, db: Session, identity: TelegramIdentity) -> None:
        """Проверить привязку в транзакции записи и согласовать её с отзывом."""
        row = db.get(TelegramLink, identity.actor.id, with_for_update=True)
        if (
            row is None
            or row.telegram_user_id != identity.telegram_user_id
            or row.generation != identity.generation
            or self._employee(row.employee_id) != identity.actor
        ):
            raise NotFound("Привязка изменилась. Повторите запрос")

    def require_same_actor(self, telegram_user_id: int, actor: Actor) -> None:
        """Проверить привязку и роль перед возвратом результата."""
        if self.actor(telegram_user_id) != actor:
            raise NotFound("Привязка изменилась. Повторите запрос")

    def _employee(self, employee_id: str) -> Actor:
        """Определить сотрудника по актуальной конфигурации HTTP-доступа."""
        for actor, _ in self.settings.http_identities():
            if actor.id == employee_id:
                return actor
        raise NotFound("Привязка Telegram недоступна")

    @staticmethod
    def _by_telegram_id(db: Session, telegram_user_id: int) -> TelegramLink | None:
        """Найти одну привязку по числовому идентификатору Telegram."""
        return db.scalar(
            select(TelegramLink).where(TelegramLink.telegram_user_id == telegram_user_id)
        )
