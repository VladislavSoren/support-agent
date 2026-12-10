"""Подтверждение проверяется здесь независимо от HTTP, MCP и состояния LLM."""

import hashlib
import json

from sqlalchemy import select

from support_agent.access import LOCAL_ACTOR, Actor
from support_agent.db import Case, Draft, Event, identifier
from support_agent.domain import Conflict, DependencyUnavailable, DraftInput, NotFound
from support_agent.locks import OperationLocks


def fingerprint(payload: dict) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def draft_view(row: Draft) -> dict:
    return {
        "id": row.id,
        "case_id": row.case_id,
        "version": row.version,
        "payload": row.payload,
        "status": row.status,
        "result": row.result,
        "fingerprint": row.fingerprint,
    }


class ActionService:
    def __init__(self, sessions, notifications, access):
        self.sessions = sessions
        self.notifications = notifications
        self.access = access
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
    ) -> dict:
        payload = DraftInput(phone=phone, text=text, strategy=strategy).model_dump()
        payload["route"] = "priority"
        with self.locks.acquire("case:" + case_id):
            with self.sessions.begin() as db:
                case = self.access.require_case(db, db.get(Case, case_id), actor)
                area = self._recipient_area(db, case, payload["phone"], actor)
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
                    fingerprint=fingerprint(payload),
                    request_key=f"support-{draft_id}",
                    recipient_area=area,
                )
                db.add(row)
                db.flush()
                view = draft_view(row)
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

    def _recipient_area(self, db, case, phone, actor):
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
            area = self._recipient_area(db, case, row.payload["phone"], actor)
            if row.recipient_area and row.recipient_area != area:
                raise NotFound("Черновик не найден")
            if notification_id := row.result.get("notification_id"):
                self.access.require_notification(db, notification_id, actor)
        return row

    def get(self, draft_id: str, *, actor: Actor | None = LOCAL_ACTOR) -> dict:
        with self.sessions() as db:
            row = db.get(Draft, draft_id)
            return draft_view(self._require_draft(db, row, actor))

    def delivery(self, draft_id: str, *, actor: Actor = LOCAL_ACTOR) -> dict:
        draft = self.get(draft_id, actor=actor)
        notification_id = draft["result"].get("notification_id")
        if draft["status"] != "submitted" or not notification_id:
            raise Conflict("Уведомление ещё не принято сервисом доставки")
        return self.access.read(notification_id, actor=actor)

    def edit(
        self,
        draft_id: str,
        expected_version: int,
        payload: DraftInput,
        *,
        actor: Actor = LOCAL_ACTOR,
    ) -> dict:
        with self.locks.acquire("draft:" + draft_id):
            with self.sessions.begin() as db:
                row = db.get(Draft, draft_id, with_for_update=True)
                self._require_draft(db, row, actor)
                if row.version != expected_version or row.status != "pending":
                    raise Conflict("Черновик уже изменён или решение принято")
                row.recipient_area = self._recipient_area(
                    db, db.get(Case, row.case_id), payload.phone, actor
                )
                row.payload = {**payload.model_dump(), "route": "priority"}
                row.fingerprint = fingerprint(row.payload)
                row.version += 1
                db.flush()
                view = draft_view(row)
                db.add(
                    Event(
                        case_id=row.case_id,
                        kind="draft_edited",
                        details={"draft_id": draft_id, "version": row.version},
                    )
                )
        return view

    def decide(
        self, draft_id: str, version: int, approved: bool, *, actor: Actor = LOCAL_ACTOR
    ) -> dict:
        with self.locks.acquire("draft:" + draft_id):
            with self.sessions.begin() as db:
                row = db.get(Draft, draft_id, with_for_update=True)
                self._require_draft(db, row, actor)
                if row.version != version:
                    raise Conflict("Версия черновика изменилась, проверьте новый текст")
                if row.status in {"submitted", "approved", "unknown"} and approved:
                    return draft_view(row)
                if row.status == "rejected" and not approved:
                    return draft_view(row)
                if row.status != "pending":
                    raise Conflict("Решение по этому черновику уже принято")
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
                        },
                    )
                )
                db.flush()
                return draft_view(row)

    def execute(self, draft_id: str) -> dict:
        with self.locks.acquire("draft:" + draft_id):
            with self.sessions() as db:
                row = db.get(Draft, draft_id)
                if row is None:
                    raise NotFound("Черновик не найден")
                if row.status == "submitted":
                    return draft_view(row)
                if row.status not in {"approved", "unknown"}:
                    raise Conflict("Для отправки требуется подтверждение сотрудника")
                if row.fingerprint != fingerprint(row.payload):
                    raise Conflict("Содержимое подтверждённого черновика изменено")
                # Search for this draft's exact approval, other drafts do not revoke it.
                decisions = db.scalars(
                    select(Event).where(
                        Event.case_id == row.case_id,
                        Event.kind == "action_decision",
                    )
                ).all()
                approved = any(
                    event.details.get("draft_id") == row.id
                    and event.details.get("version") == row.version
                    and event.details.get("fingerprint") == row.fingerprint
                    and event.details.get("approved") is True
                    for event in decisions
                )
                if not approved:
                    raise Conflict("Подтверждение этой версии не найдено")
                payload, key, case_id = dict(row.payload), row.request_key, row.case_id
                area = row.recipient_area
            # No DB transaction spans the external call. Crash recovery reuses the same key.
            try:
                result = self.notifications.send(payload, key)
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
                return draft_view(row)
