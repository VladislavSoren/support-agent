import json

import pytest
from fastapi.testclient import TestClient

from support_agent.api import create_app
from support_agent.domain import CaseInput
from support_agent.mcp_server import create_mcp

EMPLOYEES = [
    {"id": "alice", "role": "specialist", "token": "alice-fixture-token"},
    {"id": "bob", "role": "support", "token": "bob-fixture-token"},
]


def setup(runtime):
    settings = runtime.settings
    config = settings.model_dump()
    config["employees"] = EMPLOYEES
    settings = type(settings).model_validate(config)
    private = settings.knowledge_dir / "restricted"
    private.mkdir()
    (private / "internal.md").write_text("Правило для SMS. Маркер PRIVATE-778")
    settings.sources_config.write_text(
        "sources:\n"
        "  - kind: files\n"
        "    name: restricted\n"
        "    path: restricted\n"
        "    access_role: specialist\n"
    )
    runtime.knowledge.ingest()
    return settings


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_search_access_filters_sources_before_scoring(runtime_factory, mode):
    runtime = runtime_factory()
    settings = setup(runtime)
    runtime.settings.search_mode = mode
    specialist, employee = (entry.actor for entry in settings.employees)
    hits = runtime.knowledge.retrieve("SMS PRIVATE-778", actor=specialist)
    assert hits.hits[0]["document_sha256"]
    assert hits.hits[0]["index_generation"] == hits.generation
    assert runtime.knowledge.search("SMS PRIVATE-778", actor=employee) == []


def test_http_cannot_read_modify_or_approve_another_employees_case(runtime_factory):
    runtime = runtime_factory()
    settings = setup(runtime)
    author = {"Authorization": "Bearer alice-fixture-token"}
    other = {"Authorization": "Bearer bob-fixture-token"}
    payload = {"phone": "+79990001234", "text": "Ответ"}
    with TestClient(create_app(settings, runtime)) as client:
        case = client.post(
            "/api/cases",
            json={"question": "SMS PRIVATE-778", "intent": "documentation"},
            headers=author,
        ).json()
        assert "PRIVATE-778" in json.dumps(case, ensure_ascii=False)
        path = "/api/cases/" + case["id"]
        assert client.get(path, headers=other).status_code == 404
        assert client.get("/api/cases", headers=other).json() == []
        assert (
            client.post(path + "/messages", json={"text": "Уточнение"}, headers=other).status_code
            == 404
        )
        draft = client.post(path + "/drafts", json=payload, headers=author).json()
        path = "/api/drafts/" + draft["id"]
        assert client.get(path, headers=other).status_code == 404
        assert client.get(path + "/delivery", headers=other).status_code == 404
        assert client.patch(path, json={**payload, "version": 1}, headers=other).status_code == 404
        assert (
            client.post(
                path + "/decision", json={"approved": True, "version": 1}, headers=other
            ).status_code
            == 404
        )
        assert client.get(path, headers=author).json()["status"] == "pending"


async def test_mcp_uses_launch_identity_for_search_and_drafts(runtime_factory):
    from mcp.server.fastmcp.exceptions import ToolError

    runtime = runtime_factory()
    settings = setup(runtime)
    settings.mcp_employee_id = "bob"
    case = runtime.cases.create(
        CaseInput(question="SMS PRIVATE-778", intent="documentation"),
        actor=settings.employees[0].actor,
    )
    mcp = create_mcp(settings, runtime)
    search = await mcp.call_tool("search_knowledge", {"query": "SMS PRIVATE-778"})
    assert "PRIVATE-778" not in str(search)
    with pytest.raises(ToolError, match="Обращение не найдено"):
        await mcp.call_tool(
            "prepare_notification",
            {"case_id": case["id"], "phone": "+79990001234", "text": "Ответ"},
        )


def test_context_budget_keeps_latest_question_and_limits_tool_output():
    from support_agent.context import estimate, evidence

    payload = evidence(
        "старый вопрос " * 1000 + "последнее уточнение",
        {"status": "sent", "attempts": [{"status": "x" * 500} for _ in range(100)]},
        [{"source_id": str(i), "text": "текст " * 1000} for i in range(10)],
        2400,
    )
    assert estimate(payload) <= 2400
    assert payload["question"].endswith("последнее уточнение")
    assert payload["notification"]["status"] == "sent"
    assert len(payload["notification"].get("attempts", [])) <= 4
    assert 0 < len(payload["sources"]) < 10


def test_notification_scope_before_dispatcher_and_cached_view(runtime_factory):
    import httpx

    reads = []

    def handler(request):
        identifier = request.url.path.rsplit("/", 1)[-1]
        reads.append(identifier)
        return httpx.Response(200, json={"notification_id": identifier, "status": "sent"})

    runtime = runtime_factory(transport=httpx.MockTransport(handler))
    settings = setup(runtime)
    local = {"Authorization": "Bearer " + settings.api_token.get_secret_value()}
    alice = {"Authorization": "Bearer alice-fixture-token"}
    with TestClient(create_app(settings, runtime)) as client:
        item = client.post(
            "/api/cases",
            json={"question": "Разбери уведомление", "notification_id": "private-1"},
            headers=alice,
        ).json()
        assert item["notification"]["status"] == "sent"
        assert reads == ["private-1"]
        response = client.post(
            "/api/cases",
            json={"question": "Разбери уведомление", "notification_id": "private-1"},
            headers=local,
        )
        assert response.status_code == 404
        ordinary = client.post(
            "/api/cases", json={"question": "Новое обращение"}, headers=local
        ).json()
        assert (
            client.post(
                "/api/cases/" + ordinary["id"] + "/messages",
                json={"text": "Проверь ID", "notification_id": "private-1"},
                headers=local,
            ).status_code
            == 404
        )
        assert reads == ["private-1"]
        policy = runtime.settings.notification_policy_file
        policy.write_text(
            policy.read_text().replace(
                "employees: [alice, specialist-a]", "employees: [specialist-a]"
            )
        )
        assert client.get("/api/cases/" + item["id"], headers=alice).status_code == 404
        assert client.get("/api/cases", headers=alice).json() == []
        assert reads == ["private-1"]
