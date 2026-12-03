from types import SimpleNamespace

import pytest

from support_agent.actions import ActionService
from support_agent.db import Base, Case, make_database
from support_agent.domain import Conflict


@pytest.fixture
def action_fixture(tmp_path):
    engine, sessions = make_database(f"sqlite:///{tmp_path}/actions.sqlite")
    Base.metadata.create_all(engine)
    sent = []

    def send(payload, key):
        sent.append((payload, key))
        return {"notification_id": "created", "status": "queued"}

    service = ActionService(sessions, SimpleNamespace(send=send))
    with sessions.begin() as db:
        db.add(Case(id="case-1", question="Проверить SMS", intent="investigation"))
    draft = service.prepare("case-1", "+79991234567", "Ответ готов")
    yield service, draft, sent
    engine.dispose()


def test_domain_executor_requires_approval(action_fixture):
    service, draft, sent = action_fixture
    with pytest.raises(Conflict, match="подтверждение"):
        service.execute(draft["id"])
    assert not sent


def test_domain_executor_is_repeatable(action_fixture):
    service, draft, sent = action_fixture
    service.decide(draft["id"], 1, True)
    assert service.execute(draft["id"])["status"] == "submitted"
    assert service.execute(draft["id"])["status"] == "submitted"
    assert len(sent) == 1


def test_domain_rejection_blocks_execution(action_fixture):
    service, draft, sent = action_fixture
    service.decide(draft["id"], 1, False)
    with pytest.raises(Conflict):
        service.execute(draft["id"])
    assert not sent
