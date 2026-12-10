"""Журнал решений без содержимого запросов."""

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar

from sqlalchemy import select

from support_agent.db import SecurityEvent, identifier

_correlation = ContextVar("correlation_id", default=None)


@contextmanager
def correlate():
    ref = identifier()
    token = _correlation.set(ref)
    try:
        yield ref
    finally:
        _correlation.reset(token)


class SecurityAudit:
    def __init__(self, sessions):
        self.sessions = sessions

    def record(self, actor_id, kind, object_id, action, decision, reason, version, *, db=None):
        hashed = hashlib.sha256(object_id.encode()).hexdigest() if object_id else "-"
        event = SecurityEvent(
            actor_id=actor_id,
            object_ref=f"{kind}:{hashed}",
            action=action,
            decision=decision,
            reason=reason,
            policy_version=version,
            correlation_id=_correlation.get() or identifier(),
        )
        if db is not None:
            db.add(event)
        else:
            with self.sessions.begin() as session:
                session.add(event)

    def recent(self, limit=100):
        with self.sessions() as db:
            return [
                {
                    "time": row.created_at.isoformat(),
                    "actor_id": row.actor_id,
                    "object": row.object_ref,
                    "action": row.action,
                    "decision": row.decision,
                    "reason": row.reason,
                    "policy_version": row.policy_version,
                    "correlation_id": row.correlation_id,
                }
                for row in db.scalars(
                    select(SecurityEvent).order_by(SecurityEvent.id.desc()).limit(limit)
                )
            ]
