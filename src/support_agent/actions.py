"""Подтверждение проверяется здесь независимо от HTTP, MCP и состояния LLM."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from time import time

from sqlalchemy import select
from sqlalchemy.orm import Session

from support_agent.access import LOCAL_ACTOR, Actor
from support_agent.db import Case, Draft, DraftApproval, Event, identifier
from support_agent.domain import Conflict, DependencyUnavailable, DraftInput, NotFound
from support_agent.locks import OperationLocks


def fingerprint(payload: dict) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def draft_view(row: Draft, data_policy=None) -> dict:
    payload = dict(row.payload)
    if data_policy and "text" in payload:
        payload["text"] = data_policy.credentials(payload["text"])
    result = data_policy.result(row.result) if data_policy else row.result
    return {
        "id": row.id,
        "case_id": row.case_id,
        "version": row.version,
        "payload": payload,
        "status": row.status,
        "result": result,
        "fingerprint": row.fingerprint,
    }


DraftWrite = Callable[[Session, Draft], None]
CaseOpen = Callable[[Session, str], Case]


@dataclass(frozen=True)
class DraftReview:
    """Отпечаток и политика с карточки, показанной сотруднику."""

    fingerprint: str
    policy_version: str


class ActionService:
    def __init__(self, sessions, notifications, access, *, clock=time):
        self.sessions = sessions
        self.notifications = notifications
        self.access = access
        self.clock = clock
        self.locks = OperationLocks(sessions.kw["bind"])
        self.on_prepare = None

    def prepare(
        self,
        case_id: str,
        phone: str,
        text: str,
        strategy: str = "sms",
        *,
        actor: Actor = LOCAL_ACTOR,
        open_case: CaseOpen | None = None,
        on_write: DraftWrite | None = None,
    ) -> dict:
        """Сохранить черновик и связанные данные в одной транзакции."""
        payload = DraftInput(phone=phone, text=text, strategy=strategy).model_dump()
        payload["route"] = "priority"
        self._check_message(payload)
        with self.locks.acquire("case:" + case_id):
            with self.sessions.begin() as db:
                case = open_case(db, case_id) if open_case else db.get(Case, case_id)
                self.access.require_case(db, case, actor)
                area = self.require_case_recipient(db, case, payload["phone"], actor)
                payload_fingerprint = fingerprint(payload)
                outstanding = db.scalar(
                    select(Draft.id)
                    .where(
                        Draft.case_id == case_id,
                        Draft.fingerprint == payload_fingerprint,
                        Draft.status.in_(("approved", "unknown")),
                    )
                    .limit(1)
                )
                if outstanding:
                    raise Conflict(
                        "У этого сообщения уже есть подтверждение или неизвестный результат. "
                        "Продолжите работу с исходным черновиком"
                    )
                # New drafts supersede pending proposals, never submitted operations.
                for old in db.scalars(
                    select(Draft)
                    .where(
                        Draft.case_id == case_id,
                        Draft.status == "pending",
                    )
                    .with_for_update()
                ):
                    old.status = "superseded"
                draft_id = identifier()
                row = Draft(
                    id=draft_id,
                    case_id=case_id,
                    payload=payload,
                    fingerprint=payload_fingerprint,
                    request_key=f"support-{draft_id}",
                    recipient_area=area,
                )
                db.add(row)
                db.flush()
                if on_write:
                    on_write(db, row)
                view = self._view(row)
                db.add(
                    Event(
                        case_id=case_id,
                        kind="draft_prepared",
                        details={"draft_id": draft_id, "version": 1},
                    )
                )
        if self.on_prepare:
            self.on_prepare(view["id"])
        return view

    def _check_message(self, payload):
        policy = self.access.data_policy
        if policy and policy.credentials(payload["text"]) != payload["text"]:
            raise Conflict("Текст черновика содержит защищаемые данные")

    def _view(self, row):
        return draft_view(row, self.access.data_policy)

    def require_case_recipient(self, db: Session, case: Case, phone: str, actor: Actor) -> str:
        """Проверить, что получатель доступен в группе клиентов обращения."""
        area = self.access.require_recipient(phone, actor)
        if (
            case.notification_id
            and self.access.require_notification(db, case.notification_id, actor) != area
        ):
            raise NotFound("Получатель не найден в доступной группе")
        return area

    def _require_draft(self, db, row, actor):
        if row is None:
            raise NotFound("Черновик не найден")
        if actor is not None:
            case = self.access.require_case(
                db, db.get(Case, row.case_id), actor, message="Черновик не найден"
            )
            area = self.require_case_recipient(db, case, row.payload["phone"], actor)
            if row.recipient_area and row.recipient_area != area:
                raise NotFound("Черновик не найден")
            if notification_id := row.result.get("notification_id"):
                self.access.require_notification(db, notification_id, actor)
        return row

    def get(self, draft_id: str, *, actor: Actor | None = LOCAL_ACTOR) -> dict:
        with self.sessions() as db:
            row = db.get(Draft, draft_id)
            return self._view(self._require_draft(db, row, actor))

    def delivery(self, draft_id: str, *, actor: Actor = LOCAL_ACTOR) -> dict:
        draft = self.get(draft_id, actor=actor)
        notification_id = draft["result"].get("notification_id")
        if not notification_id:
            raise Conflict("Уведомление ещё не принято сервисом доставки")
        return self.access.read(notification_id, actor=actor)

    def edit(
        self,
        draft_id: str,
        expected_version: int,
        payload: DraftInput,
        *,
        actor: Actor = LOCAL_ACTOR,
        on_write: DraftWrite | None = None,
    ) -> dict:
        """Изменить ожидающую версию под общей блокировкой черновика."""
        with self.locks.acquire("draft:" + draft_id):
            with self.sessions.begin() as db:
                row = db.get(Draft, draft_id, with_for_update=True)
                self._require_draft(db, row, actor)
                if row.version != expected_version or row.status != "pending":
                    raise Conflict("Черновик уже изменён или решение принято")
                row.recipient_area = self.require_case_recipient(
                    db, db.get(Case, row.case_id), payload.phone, actor
                )
                row.payload = {**payload.model_dump(), "route": "priority"}
                self._check_message(row.payload)
                row.fingerprint = fingerprint(row.payload)
                row.version += 1
                db.flush()
                if on_write:
                    on_write(db, row)
                view = self._view(row)
                db.add(
                    Event(
                        case_id=row.case_id,
                        kind="draft_edited",
                        details={"draft_id": draft_id, "version": row.version},
                    )
                )
        return view

    def decide(
        self,
        draft_id: str,
        version: int,
        approved: bool,
        *,
        actor: Actor = LOCAL_ACTOR,
        review: DraftReview | None = None,
        on_write: DraftWrite | None = None,
    ) -> dict:
        """Зафиксировать решение по версии и, если передана, карточке просмотра."""
        with self.locks.acquire("draft:" + draft_id):
            with self.sessions.begin() as db:
                row = db.get(Draft, draft_id, with_for_update=True)
                self._require_draft(db, row, actor)
                if row.version != version:
                    raise Conflict("Версия черновика изменилась, проверьте новый текст")
                policy = self.access.require_active(actor)
                if review and (
                    row.fingerprint != review.fingerprint or policy.version != review.policy_version
                ):
                    raise Conflict("Карточка устарела, проверьте актуальный черновик")
                if (row.status == "submitted" and approved) or (
                    row.status == "rejected" and not approved
                ):
                    if on_write:
                        on_write(db, row)
                    return self._view(row)
                if row.status not in {"pending", "approved", "unknown"} or (
                    not approved and (row.attempt_started_at is not None or row.status == "unknown")
                ):
                    raise Conflict("Решение по этому черновику уже принято")
                current = db.get(DraftApproval, draft_id)
                instant = self.clock()
                if approved and self._matches(current, row, actor, policy, instant):
                    if on_write:
                        on_write(db, row)
                    return self._view(row)
                if approved and row.fingerprint != fingerprint(row.payload):
                    raise Conflict("Содержимое черновика изменено")
                if approved:
                    db.merge(
                        DraftApproval(
                            draft_id=row.id,
                            actor_id=actor.id,
                            version=row.version,
                            fingerprint=row.fingerprint,
                            policy_version=policy.version,
                            approved_at=instant,
                            expires_at=instant + self.access.settings.approval_ttl_seconds,
                        )
                    )
                elif current:
                    db.delete(current)
                self.access.record(
                    actor,
                    "draft",
                    draft_id,
                    "approval",
                    "allow",
                    "approved" if approved else "rejected",
                    policy,
                    db=db,
                )
                if row.status != "unknown":
                    row.status = "approved" if approved else "rejected"
                db.add(
                    Event(
                        case_id=row.case_id,
                        kind="action_decision",
                        details={
                            "draft_id": row.id,
                            "version": version,
                            "approved": approved,
                            "fingerprint": row.fingerprint,
                            "actor_id": actor.id,
                            "policy_version": policy.version,
                        },
                    )
                )
                db.flush()
                if on_write:
                    on_write(db, row)
                return self._view(row)

    @staticmethod
    def _matches(approval, row, actor, policy, instant):
        return (
            approval is not None
            and approval.actor_id == actor.id
            and approval.version == row.version
            and approval.fingerprint == row.fingerprint
            and approval.policy_version == policy.version
            and approval.expires_at > instant
        )

    def execute(self, draft_id: str) -> dict:
        with self.locks.acquire("draft:" + draft_id):
            with self.sessions.begin() as db:
                row = db.get(Draft, draft_id, with_for_update=True)
                if row is None:
                    raise NotFound("Черновик не найден")
                if row.status == "submitted":
                    return self._view(row)
                if row.status not in {"approved", "unknown"}:
                    raise Conflict("Для отправки требуется подтверждение сотрудника")
                if row.fingerprint != fingerprint(row.payload):
                    raise Conflict("Содержимое подтверждённого черновика изменено")
                self._check_message(row.payload)
                approval = db.get(DraftApproval, draft_id)
                actor = self.access.settings.actor_by_id(approval.actor_id) if approval else None
                instant = self.clock()
                if actor is None:
                    raise Conflict("Подтверждение отсутствует или истекло")
                policy = self.access.require_active(actor)
                if not self._matches(approval, row, actor, policy, instant):
                    self.access.record(
                        actor,
                        "draft",
                        draft_id,
                        "execute",
                        "deny",
                        "stale_approval",
                        policy,
                    )
                    raise Conflict("Подтверждение отсутствует или истекло")
                self._require_draft(db, row, actor)
                case = db.get(Case, row.case_id)
                area = self.require_case_recipient(db, case, row.payload["phone"], actor)
                if row.result.get("notification_id"):
                    return self._view(row)
                row.recipient_area = area
                if row.attempt_started_at is None:
                    row.attempt_started_at = instant
                self.access.record(
                    actor, "draft", draft_id, "execute", "allow", "approval_current", policy, db=db
                )
                payload, key, case_id = dict(row.payload), row.request_key, row.case_id
            # No DB transaction spans the external call. Crash recovery reuses the same key.
            try:
                result = self.notifications.send(payload, key)
                if self.access.data_policy:
                    result = self.access.data_policy.result(result)
                status = "submitted"
            except DependencyUnavailable:
                result = {
                    "status": "unknown",
                    "reason": "Результат запроса не подтверждён, повтор использует тот же ключ",
                }
                status = "unknown"
            with self.sessions.begin() as db:
                row = db.get(Draft, draft_id)
                if status == "submitted" and area is not None:
                    self.access.bind_confirmed(db, result["notification_id"], area)
                row.result = result
                row.status = status
                db.add(
                    Event(
                        case_id=case_id,
                        kind="action_result",
                        details={"draft_id": draft_id, "status": status},
                    )
                )
                db.flush()
                return self._view(row)
