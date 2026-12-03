import json
from types import SimpleNamespace

import httpx
import pytest

from support_agent.domain import CaseInput, MessageInput


@pytest.mark.parametrize("status", ["sent", "delivered", "failed", "unknown"])
def test_investigation_uses_actual_api_status_and_sources(runtime_factory, status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "notification_id": "test-42",
                "status": status,
                "reason": None,
                "attempts": [],
            },
        )

    runtime = runtime_factory(transport=httpx.MockTransport(handler))
    runtime.knowledge.ingest()
    result = runtime.cases.create(
        CaseInput(
            question="Почему клиент не получил SMS? Проверь статус доставки",
            notification_id="test-42",
        )
    )
    assert result["notification"]["status"] == status
    assert result["sources"]
    assert result["answer"]["source_ids"][0] == result["sources"][0]["source_id"]
    assert len(calls) == 1
    assert calls[0].url.path == "/v1/notifications/test-42"
    assert calls[0].headers["Authorization"] == "Bearer test-token"


def test_missing_identifier_and_restart_continue(runtime_factory):
    first = runtime_factory()
    first.knowledge.ingest()
    case = first.cases.create(CaseInput(question="Не пришла SMS"))
    assert case["status"] == "needs_input"
    snapshot = first.workflow.graph.get_state(
        {
            "configurable": {"thread_id": "case:" + case["id"]},
        }
    )
    assert snapshot.values["case_id"] == case["id"]
    second = runtime_factory(settings=first.settings)
    result = second.cases.message(
        case["id"],
        MessageInput(
            text="Вот идентификатор",
            notification_id="notification-1",
        ),
    )
    assert result["notification"]["status"] == "unknown"
    assert "Нельзя установить" in result["answer"]["text"]


@pytest.mark.parametrize("code, expected", [(404, "не найдено"), (503, "недоступен")])
def test_unavailable_notification_is_not_invented(runtime_factory, code, expected):
    runtime = runtime_factory(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(code, json={"error": "test"}),
        )
    )
    case = runtime.cases.create(CaseInput(question="Не пришла SMS", notification_id="missing"))
    assert case["status"] == "escalated"
    assert expected in case["answer"]["text"]
    assert case["notification"] == {}


def test_missing_knowledge_does_not_call_model(runtime_factory):
    class NeverCall:
        def invoke(self, messages):
            raise AssertionError("Модель не должна вызываться без контекста")

    runtime = runtime_factory(chat=NeverCall())
    case = runtime.cases.create(
        CaseInput(
            question="Когда будет интеграция провайдера X?",
            intent="general",
        )
    )
    assert case["status"] == "escalated"
    assert case["answer"]["source_ids"] == []


@pytest.mark.parametrize(
    "output",
    [
        "not json",
        json.dumps({"text": "Ответ", "source_ids": ["invented"], "needs_human": False}),
        json.dumps({"text": "Ответ без ссылки", "source_ids": [], "needs_human": False}),
    ],
)
def test_bad_model_output_is_rejected(runtime_factory, output):
    class BadModel:
        def invoke(self, messages):
            return SimpleNamespace(content=output)

    runtime = runtime_factory(chat=BadModel())
    runtime.knowledge.ingest()
    case = runtime.cases.create(
        CaseInput(
            question="Проверка доставки SMS unknown",
            intent="documentation",
        )
    )
    assert case["status"] == "escalated"
    assert "проверяемый ответ" in case["answer"]["text"]


def test_document_question_is_answered_without_status_request(runtime_factory):
    def handler(request):
        raise AssertionError("Для вопроса документации API статуса не нужен")

    runtime = runtime_factory(transport=httpx.MockTransport(handler))
    runtime.knowledge.ingest()
    result = runtime.cases.create(
        CaseInput(
            question="Как понять статус unknown при отправке SMS?",
            intent="documentation",
        )
    )
    assert result["status"] == "answered"
    assert result["answer"]["source_ids"]
