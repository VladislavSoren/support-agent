from time import perf_counter

from sqlalchemy import select

from support_agent.access import LOCAL_ACTOR, Actor, require_case
from support_agent.db import Case, Draft, Event, identifier
from support_agent.domain import CaseInput, MessageInput


class CaseService:
    def __init__(self, sessions, workflow, locks, max_graph_steps):
        self.sessions = sessions
        self.workflow = workflow
        self.locks = locks
        self.max_graph_steps = max_graph_steps

    def create(self, payload: CaseInput, *, actor: Actor = LOCAL_ACTOR):
        with self.sessions.begin() as db:
            row = Case(
                id=identifier(),
                owner_id=actor.id,
                access_role=actor.role,
                question=payload.question,
                intent=payload.intent,
                notification_id=payload.notification_id,
            )
            db.add(row)
            db.flush()
            case_id = row.id
            db.add(Event(case_id=case_id, kind="case_created", details={}))
        return self.run(case_id, actor=actor)

    def message(self, case_id: str, payload: MessageInput, *, actor: Actor = LOCAL_ACTOR):
        with self.locks.acquire("case:" + case_id):
            with self.sessions.begin() as db:
                row = require_case(db.get(Case, case_id), actor)
                row.question = (row.question + "\nУточнение: " + payload.text)[-8000:]
                if payload.notification_id:
                    row.notification_id = payload.notification_id
        return self.run(case_id, actor=actor)

    def run(self, case_id, *, actor: Actor = LOCAL_ACTOR):
        with self.locks.acquire("case:" + case_id):
            with self.sessions() as db:
                row = require_case(db.get(Case, case_id), actor)
                state = {
                    "case_id": case_id,
                    "actor_id": actor.id,
                    "actor_role": row.access_role,
                    "diagnostics": {},
                    "actions": [],
                    "question": row.question,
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
            with self.sessions.begin() as db:
                row = db.get(Case, case_id)
                row.answer = result["answer"]
                row.status = result["status"]
                row.notification = result.get("notification", {})
                row.sources = result.get("sources", [])
                db.add(
                    Event(
                        case_id=case_id,
                        kind="investigation_completed",
                        details={
                            "mode": self.workflow.settings.investigation_mode,
                            "total_ms": round((perf_counter() - started) * 1000, 1),
                            **result.get("diagnostics", {}),
                            "actions": result.get("actions", []),
                            "status": row.status,
                            "tool_calls": result["tool_calls"],
                            "model_calls": result["model_calls"],
                        },
                    )
                )
        return self.get(case_id, actor=actor)

    def get(self, case_id, *, actor: Actor = LOCAL_ACTOR):
        with self.sessions() as db:
            row = require_case(db.get(Case, case_id), actor)
            drafts = db.scalars(
                select(Draft).where(Draft.case_id == case_id).order_by(Draft.created_at)
            ).all()
            events = db.scalars(
                select(Event).where(Event.case_id == case_id).order_by(Event.id)
            ).all()
            return {
                "id": row.id,
                "question": row.question,
                "intent": row.intent,
                "notification_id": row.notification_id,
                "status": row.status,
                "answer": row.answer,
                "sources": row.sources,
                "notification": row.notification,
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

    def list(self, *, actor: Actor = LOCAL_ACTOR):
        with self.sessions() as db:
            return [
                {"id": row.id, "question": row.question[:120], "status": row.status}
                for row in db.scalars(
                    select(Case)
                    .where(Case.owner_id == actor.id, Case.access_role.in_(("support", actor.role)))
                    .order_by(Case.created_at.desc())
                    .limit(100)
                )
            ]
