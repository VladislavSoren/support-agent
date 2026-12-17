from datetime import UTC
from time import perf_counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from support_agent.access import LOCAL_ACTOR, Actor
from support_agent.db import Case, Draft, Event, identifier
from support_agent.domain import CaseInput, MessageInput, NotFound
from support_agent.metrics import outcome_reason


class CaseService:
    def __init__(
        self, sessions, workflow, locks, max_graph_steps, access, data_policy, budget, metrics=None
    ):
        self.sessions = sessions
        self.workflow = workflow
        self.locks = locks
        self.max_graph_steps = max_graph_steps
        self.access = access
        self.data_policy = data_policy
        self.budget = budget
        self.metrics = metrics

    def create(self, payload: CaseInput, *, actor: Actor = LOCAL_ACTOR):
        with self.budget.admit(actor):
            return self._create(payload, actor)

    def open(self, db: Session, payload: CaseInput, actor: Actor, case_id: str) -> Case:
        """Создать запись обращения в транзакции вызывающей операции."""
        policy = self.access.require_active(actor)
        if payload.notification_id:
            self.access.require_notification(db, payload.notification_id, actor)
        row = Case(
            id=case_id,
            owner_id=actor.id,
            access_role=actor.role,
            question=self.data_policy.text(payload.question),
            intent=payload.intent,
            notification_id=payload.notification_id,
        )
        db.add(row)
        db.flush()
        self.access.record(
            actor, "case", case_id, "case_create", "allow", "scope_verified", policy, db=db
        )
        db.add(Event(case_id=case_id, kind="case_created", details={}))
        return row

    def _create(self, payload, actor):
        case_id = identifier()
        with self.sessions.begin() as db:
            self.open(db, payload, actor, case_id)
        return self._run(case_id, actor)

    def message(self, case_id: str, payload: MessageInput, *, actor: Actor = LOCAL_ACTOR):
        with self.budget.admit(actor):
            return self._message(case_id, payload, actor)

    def _message(self, case_id, payload, actor):
        with self.locks.acquire("case:" + case_id):
            with self.sessions.begin() as db:
                row = self.access.require_case(db, db.get(Case, case_id), actor)
                if payload.notification_id and row.notification_id != payload.notification_id:
                    self.access.require_notification(db, payload.notification_id, actor)
                    row.notification_id = payload.notification_id
                    row.answer, row.sources, row.notification = {}, [], {}
                    row.status = "open"
                row.question = (
                    row.question + "\nУточнение: " + self.data_policy.text(payload.text)
                )[-8000:]
        return self._run(case_id, actor)

    def run(self, case_id, *, actor: Actor = LOCAL_ACTOR):
        with self.budget.admit(actor):
            return self._run(case_id, actor)

    def _run(self, case_id, actor):
        with self.locks.acquire("case:" + case_id):
            with self.sessions() as db:
                row = self.access.require_case(db, db.get(Case, case_id), actor)
                state = {
                    "case_id": case_id,
                    "actor_id": actor.id,
                    "actor_role": row.access_role,
                    "diagnostics": {},
                    "actions": [],
                    "question": self.data_policy.text(row.question),
                    "intent": row.intent,
                    "notification_id": row.notification_id,
                    "notification": {},
                    "sources": [],
                    "error": "",
                    "answer": {},
                    "tool_calls": 0,
                    "model_calls": 0,
                }
            started = perf_counter()
            result = self.workflow.graph.invoke(
                state,
                {
                    "configurable": {"thread_id": "case:" + case_id},
                    "recursion_limit": self.max_graph_steps,
                },
            )
            details = {
                "mode": self.workflow.settings.investigation_mode,
                **result.get("diagnostics", {}),
                "total_ms": round((perf_counter() - started) * 1000, 1),
                "actions": result.get("actions", []),
                "status": result["status"],
                "tool_calls": result["tool_calls"],
                "model_calls": result["model_calls"],
            }
            details["reason"] = outcome_reason(details)
            with self.sessions.begin() as db:
                row = self.access.require_case(db, db.get(Case, case_id), actor)
                row.answer = result["answer"]
                row.status = result["status"]
                row.notification = result.get("notification", {})
                row.sources = result.get("sources", [])
                db.add(Event(case_id=case_id, kind="investigation_completed", details=details))
            if self.metrics is not None:
                self.metrics.record(details)
        return self.get(case_id, actor=actor)

    def get(self, case_id, *, actor: Actor = LOCAL_ACTOR):
        with self.sessions() as db:
            row = self.access.require_case(db, db.get(Case, case_id), actor)
            drafts = db.scalars(
                select(Draft).where(Draft.case_id == case_id).order_by(Draft.created_at)
            ).all()
            events = db.scalars(
                select(Event).where(Event.case_id == case_id).order_by(Event.id)
            ).all()
            return {
                "id": row.id,
                "question": self.data_policy.text(row.question),
                "intent": row.intent,
                "notification_id": row.notification_id,
                "status": row.status,
                "answer": {
                    **row.answer,
                    **(
                        {
                            "source_ids": [
                                value
                                for value in row.answer["source_ids"]
                                if self.data_policy.text(value) == value
                            ]
                        }
                        if "source_ids" in row.answer
                        else {}
                    ),
                    **(
                        {"text": self.data_policy.text(row.answer["text"])}
                        if "text" in row.answer
                        else {}
                    ),
                },
                "sources": [
                    source for item in row.sources if (source := self.data_policy.source(item))
                ],
                "notification": self.data_policy.result(row.notification),
                "draft_ids": [draft.id for draft in drafts],
                "events": [
                    {
                        "kind": event.kind,
                        "details": event.details,
                        "created_at": event.created_at.isoformat(),
                    }
                    for event in events
                ],
            }

    def list(
        self, *, actor: Actor = LOCAL_ACTOR, mode=None, completed_from=None, completed_to=None
    ):
        with self.sessions() as db:
            rows = []
            self.access.require_active(actor)
            query = select(Case).where(
                Case.owner_id == actor.id, Case.access_role.in_(("support", actor.role))
            )
            if mode or completed_from or completed_to:
                event = select(Event.id).where(
                    Event.case_id == Case.id, Event.kind == "investigation_completed"
                )
                if mode:
                    event = event.where(Event.details["mode"].as_string() == mode)
                if completed_from:
                    event = event.where(Event.created_at >= completed_from.astimezone(UTC))
                if completed_to:
                    event = event.where(Event.created_at <= completed_to.astimezone(UTC))
                query = query.where(event.exists())
            for row in db.scalars(query.order_by(Case.created_at.desc()).limit(100)):
                try:
                    self.access.require_case(db, row, actor)
                except NotFound:
                    continue
                rows.append(
                    {
                        "id": row.id,
                        "question": self.data_policy.text(row.question)[:120],
                        "status": row.status,
                    }
                )
            return rows
