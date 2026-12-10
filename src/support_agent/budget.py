"""Квоты запуска для процессов, использующих одну прикладную БД."""

from contextlib import ExitStack, contextmanager
from time import time

from support_agent.db import RateWindow
from support_agent.domain import ResourceLimit


class RunBudget:
    def __init__(self, settings, sessions, locks, access, *, clock=time):
        self.settings = settings
        self.sessions = sessions
        self.locks = locks
        self.access = access
        self.clock = clock

    def _denied(self, actor, reason, policy):
        self.access.record(actor, "actor", actor.id, "operation_start", "deny", reason, policy)
        raise ResourceLimit("Лимит запросов сотрудника исчерпан")

    @contextmanager
    def admit(self, actor):
        policy = self.access.require_active(actor)
        with ExitStack() as stack:
            for slot in range(self.settings.actor_parallelism):
                if stack.enter_context(
                    self.locks.acquire(f"actor-slot:{actor.id}:{slot}", wait=False)
                ):
                    break
            else:
                self._denied(actor, "concurrency_limit", policy)
            with self.locks.acquire("actor-rate:" + actor.id):
                limited = False
                bucket = int(self.clock() // 60)
                with self.sessions.begin() as db:
                    row = db.get(RateWindow, actor.id)
                    if row is None:
                        db.add(RateWindow(actor_id=actor.id, bucket=bucket, starts=1))
                    elif row.bucket != bucket:
                        row.bucket, row.starts = bucket, 1
                    elif row.starts >= self.settings.actor_starts_per_minute:
                        limited = True
                    else:
                        row.starts += 1
                if limited:
                    self._denied(actor, "rate_limit", policy)
            yield
