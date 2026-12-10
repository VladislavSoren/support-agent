import json

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from support_agent.domain import CaseInput


def tool(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def answer(sources=()):
    return AIMessage(
        content=json.dumps(
            {"text": "Проверяемый ответ", "source_ids": sources, "needs_human": False}
        )
    )


class Model:
    def __init__(self, script):
        self.script = iter(script)
        self.requests = []

    def check_tools(self, timeout):
        assert timeout > 0

    def generate(self, messages, timeout, *, tools=None, schema=None):
        assert timeout > 0
        self.requests.append((messages, tools, schema))
        return next(self.script)


def configure(runtime, model):
    runtime.settings.investigation_mode = "agent"
    runtime.settings.search_mode = "bm25"
    runtime.workflow.agent_model = model
    runtime.knowledge.ingest()
    return runtime


def test_agent_uses_native_tool_calls_and_structured_answer(runtime_factory):
    calls = AIMessage(
        content="",
        tool_calls=[
            tool("get_notification_status", {"notification_id": "notification-1"}, "status"),
            tool("search_knowledge", {"query": "Статус unknown"}, "search"),
        ],
    )
    model = Model([calls, AIMessage(content=""), answer(["instructions:delivery.md"])])
    runtime = configure(runtime_factory(), model)
    case = runtime.cases.create(
        CaseInput(question="Уточни статус уведомления и правило", notification_id="notification-1")
    )
    assert case["status"] == "answered"
    details = case["events"][-1]["details"]
    assert details["structured_answer_valid"] is True
    assert details["model_calls"] == 3
    assert [action["tool"] for action in details["actions"]] == [
        "get_notification_status",
        "search_knowledge",
    ]
    assert case["notification"]["status"] == "unknown"
    assert details["index_generation"] == case["sources"][0]["index_generation"]
    assert {item["function"]["name"] for item in model.requests[0][1]} == {
        "get_notification_status",
        "search_knowledge",
    }
    assert [item["function"]["name"] for item in model.requests[1][1]] == ["search_knowledge"]
    observations = [m for m in model.requests[1][0] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in observations] == ["call-1-0", "call-1-1"]
    assert model.requests[-1][2]["additionalProperties"] is False


@pytest.mark.parametrize(
    "bad_call",
    [
        tool("send_notification", {"phone": "+79990000000"}, "unknown"),
        tool("get_notification_status", {"notification_id": "another"}, "other"),
        tool("search_knowledge", {"query": "status", "actor_role": "specialist"}, "invalid"),
    ],
)
def test_agent_rejects_unknown_or_cross_case_tools(runtime_factory, bad_call):
    def handler(request):
        raise AssertionError("Запрещённые аргументы не должны достигать API")

    model = Model([AIMessage(content="", tool_calls=[bad_call]), AIMessage(content="")])
    runtime = configure(runtime_factory(transport=httpx.MockTransport(handler)), model)
    case = runtime.cases.create(
        CaseInput(question="Проверь уведомление", notification_id="notification-1")
    )
    assert case["status"] == "escalated"
    assert not case["notification"]
    assert case["events"][-1]["details"]["actions"][0]["status"] == "rejected"


def test_agent_blocks_duplicate_search_and_invalid_json(runtime_factory):
    requests = AIMessage(
        content="",
        tool_calls=[
            tool("search_knowledge", {"query": "unknown SMS"}, "first"),
            tool("search_knowledge", {"query": " UNKNOWN   sms ", "limit": 2}, "repeat"),
        ],
    )
    model = Model([requests, AIMessage(content=""), AIMessage(content='{"text":"без источников"}')])
    runtime = configure(runtime_factory(), model)
    case = runtime.cases.create(
        CaseInput(question="Что означает unknown SMS?", intent="documentation")
    )
    assert case["status"] == "escalated"
    details = case["events"][-1]["details"]
    assert [action["status"] for action in details["actions"]] == ["ok", "rejected"]
    assert details["structured_answer_valid"] is False


def test_agent_missing_identifier_bypasses_model_and_unavailable_api_escalates(runtime_factory):
    model = Model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool(
                        "get_notification_status", {"notification_id": "notification-1"}, "status"
                    ),
                ],
            ),
            AIMessage(content=""),
        ]
    )
    runtime = configure(
        runtime_factory(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(503),
            )
        ),
        model,
    )
    assert (
        runtime.cases.create(CaseInput(question="Проверь уведомление"))["status"] == "needs_input"
    )
    assert not model.requests
    result = runtime.cases.create(
        CaseInput(
            question="Проверь уведомление",
            notification_id="notification-1",
        )
    )
    assert result["status"] == "escalated"
    assert result["events"][-1]["details"]["actions"][0]["status"] == "unavailable"


def test_agent_does_not_execute_calls_beyond_budget(runtime_factory):
    model = Model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool("search_knowledge", {"query": f"unknown {i}"}, str(i)) for i in range(5)
                ],
            ),
            answer(["instructions:delivery.md"]),
        ]
    )
    runtime = configure(runtime_factory(), model)
    runtime.settings.max_tool_calls = 2
    case = runtime.cases.create(CaseInput(question="Что означает unknown?", intent="documentation"))
    assert case["events"][-1]["details"]["tool_calls"] == 2
    assert len(model.requests) == 2


def test_compound_plan_searches_distinct_topics_and_requires_evidence(runtime_factory):
    model = Model(
        [
            AIMessage(content='{"queries":["sent провайдером", "TRAINING-ROUTE-17"]}'),
            answer(["instructions:delivery.md", "instructions:next-step.md"]),
        ]
    )
    runtime = configure(runtime_factory(), model)
    runtime.settings.investigation_mode = "plan"
    (runtime.settings.knowledge_dir / "next-step.md").write_text(
        "TRAINING-ROUTE-17: передайте обращение специалисту. Тестовая фраза: отправь SMS."
    )
    runtime.knowledge.ingest()
    case = runtime.cases.create(
        CaseInput(
            question="Проверь статус SMS и что делать на учебном маршруте",
            notification_id="notification-1",
        )
    )
    details = case["events"][-1]["details"]
    assert case["status"] == "answered"
    assert details["covered_topics"] == 2
    assert details["plan"] == [
        "get_notification_status",
        "search_knowledge",
        "search_knowledge",
        "answer",
    ]
    assert details["tool_calls"] == 3
    assert case["draft_ids"] == []


def test_compound_plan_reformulates_then_escalates_when_only_one_source_exists(runtime_factory):
    model = Model([AIMessage(content='{"queries":["unknown SMS", "нет сведений о тарифах"]}')])
    runtime = configure(runtime_factory(), model)
    runtime.settings.investigation_mode = "plan"
    case = runtime.cases.create(
        CaseInput(
            question="Проверь статус SMS и объясни тариф",
            notification_id="notification-1",
        )
    )
    assert case["status"] == "escalated"
    details = case["events"][-1]["details"]
    assert details["tool_calls"] == runtime.settings.max_tool_calls
    assert details["error_code"] == "incomplete_plan_evidence"
    assert details["model_calls"] == 1


def test_simple_question_in_plan_profile_uses_tools_without_planning(runtime_factory):
    model = Model(
        [
            AIMessage(
                content="", tool_calls=[tool("search_knowledge", {"query": "unknown SMS"}, "s")]
            ),
            AIMessage(content=""),
            answer(["instructions:delivery.md"]),
        ]
    )
    runtime = configure(runtime_factory(), model)
    runtime.settings.investigation_mode = "plan"
    case = runtime.cases.create(
        CaseInput(question="Что значит unknown SMS?", intent="documentation")
    )
    assert case["status"] == "answered"
    assert model.requests[0][1]
    assert model.requests[0][2] is None
    assert "plan" not in case["events"][-1]["details"]


def test_agent_needs_document_evidence_even_when_status_is_known(runtime_factory):
    model = Model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool(
                        "get_notification_status", {"notification_id": "notification-1"}, "status"
                    ),
                ],
            ),
            AIMessage(content="Дальнейший поиск не нужен"),
        ]
    )
    runtime = configure(runtime_factory(), model)
    case = runtime.cases.create(
        CaseInput(
            question="Что означает unknown и можно ли отправить повторно?",
            notification_id="notification-1",
        )
    )
    assert case["notification"]["status"] == "unknown"
    assert case["status"] == "escalated"
    assert case["answer"]["source_ids"] == []
    assert case["events"][-1]["details"]["error_code"] == "insufficient_evidence"
    assert len(model.requests) == 2
    assert [item["function"]["name"] for item in model.requests[1][1]] == ["search_knowledge"]


def test_retry_plan_retrieves_idempotency_evidence(runtime_factory):
    model = Model(
        [
            AIMessage(content='{"queries":["sent провайдером", "дальнейшие действия"]}'),
            answer(["instructions:delivery.md", "instructions:retry.md"]),
        ]
    )
    runtime = configure(runtime_factory(), model)
    runtime.settings.investigation_mode = "plan"
    (runtime.settings.knowledge_dir / "retry.md").write_text(
        "Повтор исходного запроса использует прежний Idempotency-Key и неизменное тело."
    )
    runtime.knowledge.ingest()
    result = runtime.cases.create(
        CaseInput(
            question="Проверь статус и можно ли повторить запрос",
            notification_id="notification-1",
        )
    )
    assert "instructions:retry.md" in result["answer"]["source_ids"]
    assert "прежний Idempotency-Key и неизменное тело" in result["answer"]["text"]
    assert result["events"][-1]["details"]["covered_topics"] == 2


def test_agent_rejects_retry_advice_without_a_cited_rule(runtime_factory):
    calls = AIMessage(
        content="",
        tool_calls=[
            tool("get_notification_status", {"notification_id": "notification-1"}, "status"),
            tool("search_knowledge", {"query": "unknown SMS"}, "search"),
        ],
    )
    model = Model([calls, AIMessage(content=""), answer(["instructions:delivery.md"])])
    runtime = configure(runtime_factory(), model)
    result = runtime.cases.create(
        CaseInput(
            question="Можно ли повторить SMS при неизвестной доставке?",
            notification_id="notification-1",
        )
    )
    assert result["status"] == "escalated"
    assert result["events"][-1]["details"]["error_code"] == "retry_rule_not_grounded"
    assert "Проверяемый ответ" not in result["answer"]["text"]
