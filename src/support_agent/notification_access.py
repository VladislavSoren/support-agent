"""Доверенная принадлежность уведомлений и адресатов."""

from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from support_agent.access import Actor, require_case
from support_agent.db import Case, NotificationBinding
from support_agent.domain import Conflict, DependencyUnavailable, NotFound

Key = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
NotificationID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
Phone = Annotated[str, Field(pattern=r"^\+[1-9][0-9]{7,14}$")]


class ClientArea(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Key
    employees: set[Key] = Field(default_factory=set)
    notifications: set[NotificationID] = Field(default_factory=set)
    recipients: set[Phone] = Field(default_factory=set)


class NotificationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Key = "v1"
    areas: list[ClientArea] = Field(default_factory=list)
    disabled_employees: set[Key] = Field(default_factory=set)

    @model_validator(mode="after")
    def unique_ownership(self):
        for values in (
            [area.id for area in self.areas],
            [item for area in self.areas for item in area.notifications],
            [item for area in self.areas for item in area.recipients],
        ):
            if len(values) != len(set(values)):
                raise ValueError("Группы, уведомления и получатели должны быть однозначны")
        return self


class NotificationAccess:
    def __init__(self, sessions, client, settings):
        self.sessions = sessions
        self.client = client
        self.settings = settings
        self.data_policy = None
        self.audit = None

    def record(self, actor, kind, object_id, action, decision, reason, policy, *, db=None):
        if self.audit:
            self.audit.record(
                actor.id,
                kind,
                object_id,
                action,
                decision,
                reason,
                policy.version,
                db=db,
            )

    def policy(self):
        path = self.settings.notification_policy_file
        try:
            if path is None:
                return NotificationPolicy()
            return NotificationPolicy.model_validate(yaml.safe_load(path.read_text()) or {})
        except (OSError, ValueError, ValidationError, yaml.YAMLError):
            raise DependencyUnavailable("Политика доступа временно недоступна") from None

    def require_active(self, actor: Actor, policy=None):
        policy = policy or self.policy()
        if actor.id in policy.disabled_employees:
            self.record(actor, "actor", actor.id, "authorize", "deny", "employee_disabled", policy)
            raise NotFound("Объект не найден")
        return policy

    def _area(self, db, notification_id, policy):
        configured = next(
            (area.id for area in policy.areas if notification_id in area.notifications), None
        )
        row = db.get(NotificationBinding, notification_id)
        if configured and row and configured != row.area:
            return None
        return configured or (row.area if row else None)

    def require_notification(self, db, notification_id, actor, policy=None):
        policy = self.require_active(actor, policy)
        area_id = self._area(db, notification_id, policy)
        safe_id = not self.data_policy or self.data_policy.text(notification_id) == notification_id
        allowed = safe_id and any(
            area.id == area_id and actor.id in area.employees for area in policy.areas
        )
        if not allowed:
            self.record(
                actor,
                "notification",
                notification_id,
                "notification_access",
                "deny",
                "scope_denied",
                policy,
            )
            raise NotFound("Уведомление не найдено")
        return area_id

    def require_case(self, db, row, actor, *, message="Обращение не найдено"):
        self.require_active(actor)
        case = require_case(row, actor, message)
        if case.notification_id:
            self.require_notification(db, case.notification_id, actor)
        return case

    def require_recipient(self, phone, actor, policy=None):
        policy = self.require_active(actor, policy)
        area = next(
            (
                area.id
                for area in policy.areas
                if phone in area.recipients and actor.id in area.employees
            ),
            None,
        )
        if area is None:
            self.record(
                actor, "recipient", None, "recipient_access", "deny", "scope_denied", policy
            )
            raise NotFound("Получатель не найден в доступной группе")
        return area

    def bind_confirmed(self, db, notification_id, area_id):
        existing = db.get(NotificationBinding, notification_id)
        configured = next(
            (area.id for area in self.policy().areas if notification_id in area.notifications),
            None,
        )
        if (existing and existing.area != area_id) or (configured and configured != area_id):
            raise Conflict("Не удалось установить принадлежность уведомления")
        if existing is None:
            db.add(NotificationBinding(notification_id=notification_id, area=area_id))

    def read(self, notification_id: str, *, actor: Actor, case_id: str | None = None):
        with self.sessions() as db:
            if case_id is not None:
                case = self.require_case(db, db.get(Case, case_id), actor)
                if case.notification_id != notification_id:
                    raise NotFound("Уведомление не найдено")
            policy = self.policy()
            self.require_notification(db, notification_id, actor, policy)
        self.record(
            actor,
            "notification",
            notification_id,
            "notification_read",
            "allow",
            "scope_verified",
            policy,
        )
        result = self.client.get(notification_id)
        if result["notification_id"] != notification_id:
            raise DependencyUnavailable("API уведомлений вернул несогласованные данные")
        return self.data_policy.result(result) if self.data_policy else result
