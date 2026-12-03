import pytest
from fastapi.testclient import TestClient

from support_agent.api import create_app


def client_for(runtime):
    return TestClient(create_app(runtime.settings, runtime))


def test_authentication_and_health(runtime_factory):
    runtime = runtime_factory()
    with client_for(runtime) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health/ready").json()["status"] == "ready"
        assert client.get("/api/cases").status_code == 401
        client.headers["Authorization"] = "Bearer " + runtime.settings.api_token.get_secret_value()
        assert client.get("/api/cases").json() == []
        assert client.get("/api/profile").json()["demo_mode"] is True


def test_case_and_action_http_contract(runtime_factory):
    runtime = runtime_factory()
    runtime.knowledge.ingest()
    with client_for(runtime) as client:
        client.headers["Authorization"] = "Bearer " + runtime.settings.api_token.get_secret_value()
        case = client.post(
            "/api/cases",
            json={
                "question": "Проверь SMS",
                "notification_id": "test-42",
            },
        ).json()
        assert case["notification"]["status"] == "unknown"
        response = client.post(
            f"/api/cases/{case['id']}/drafts",
            json={
                "phone": "+79991234567",
                "text": "Ответ готов",
            },
        )
        assert response.status_code == 201
        draft = response.json()
        decision = client.post(
            f"/api/drafts/{draft['id']}/decision", json={"version": 1, "approved": False}
        )
        assert decision.json()["status"] == "rejected"
        assert client.get(f"/api/cases/{case['id']}").json()["draft_ids"] == [draft["id"]]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "x"},
        {"question": "Проверить", "intent": "execute_sql"},
        {"question": "Проверить", "approved": True},
        {"question": "   "},
        {"question": "Проверить", "notification_id": "../other"},
    ],
)
def test_invalid_case_input(runtime_factory, payload):
    runtime = runtime_factory()
    with client_for(runtime) as client:
        client.headers["Authorization"] = "Bearer " + runtime.settings.api_token.get_secret_value()
        assert client.post("/api/cases", json=payload).status_code == 422


def test_draft_acceptance_and_current_delivery_are_separate(runtime_factory):
    runtime = runtime_factory()
    with client_for(runtime) as client:
        client.headers["Authorization"] = "Bearer " + runtime.settings.api_token.get_secret_value()
        case = client.post("/api/cases", json={"question": "Проверить SMS"}).json()
        draft = client.post(
            f"/api/cases/{case['id']}/drafts",
            json={
                "phone": "+79991234567",
                "text": "Ответ готов",
            },
        ).json()
        assert client.get(f"/api/drafts/{draft['id']}/delivery").status_code == 409
        client.post(f"/api/drafts/{draft['id']}/decision", json={"version": 1, "approved": True})
        assert client.get(f"/api/drafts/{draft['id']}/delivery").json()["status"] == "unknown"


@pytest.mark.parametrize("text", ["   ", "я" * 1501])
def test_draft_matches_dispatcher_text_limits(runtime_factory, text):
    runtime = runtime_factory()
    with client_for(runtime) as client:
        client.headers["Authorization"] = "Bearer " + runtime.settings.api_token.get_secret_value()
        case = client.post("/api/cases", json={"question": "Проверить SMS"}).json()
        response = client.post(
            f"/api/cases/{case['id']}/drafts",
            json={
                "phone": "+79991234567",
                "text": text,
            },
        )
        assert response.status_code == 422
