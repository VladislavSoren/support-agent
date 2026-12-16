import hashlib

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from support_agent.api import create_app
from support_agent.config import Settings
from support_agent.db import TelegramLink

SERVICE_KEY = "synthetic-telegram-service-key-for-tests"
BOT = {"Authorization": "Bearer " + SERVICE_KEY}
LOCAL = {"Authorization": "Bearer local-development-change-me"}
ALICE = {"Authorization": "Bearer fixture-alice"}
TELEGRAM_ID = 2**40 + 42


@pytest.fixture
def telegram_api(runtime_factory):
    calls = []

    def dispatcher(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "notification_id": request.url.path.rsplit("/", 1)[-1],
                "status": "sent",
                "reason": "internal-debug-details",
                "attempts": [{"provider": "hidden-provider", "operation": "sms", "status": "sent"}],
            },
        )

    default = runtime_factory()
    settings = Settings(
        _env_file=None,
        **{
            **default.settings.model_dump(),
            "telegram_service_token": SERVICE_KEY,
            "employees": [{"id": "alice", "role": "specialist", "token": "fixture-alice"}],
        },
    )
    (settings.knowledge_dir / "public").mkdir()
    (settings.knowledge_dir / "delivery.md").rename(
        settings.knowledge_dir / "public" / "delivery.md"
    )
    (settings.knowledge_dir / "specialist").mkdir()
    (settings.knowledge_dir / "specialist" / "migration.md").write_text(
        "Калибровка TFO-426. Регламент калибровки TFO-426 только для специалистов."
    )
    settings.sources_config.write_text(
        "sources:\n"
        "  - kind: files\n    name: instructions\n    path: public\n"
        "  - kind: files\n    name: specialist\n    path: specialist\n    access_role: specialist\n"
    )
    runtime = runtime_factory(settings=settings, transport=httpx.MockTransport(dispatcher))
    runtime.knowledge.ingest()
    with TestClient(create_app(settings, runtime)) as client:
        yield client, runtime, calls


def issue(client, headers=LOCAL):
    response = client.post("/api/telegram/link-code", headers=headers)
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["expires_in"] == 300
    return response.json()["code"]


def link(client, code, telegram_id=TELEGRAM_ID):
    return client.post(
        "/api/telegram/bot/link",
        headers=BOT,
        json={"telegram_user_id": telegram_id, "code": code},
    )


def call_bot(client, path, **values):
    return client.post(
        "/api/telegram/bot/" + path, headers=BOT, json={"telegram_user_id": TELEGRAM_ID, **values}
    )


def test_registration_reissue_expiration_and_revocation(telegram_api):
    client, runtime, _ = telegram_api
    clock = [1000.0]
    runtime.telegram_links.clock = lambda: clock[0]
    old_code, code = issue(client), issue(client)
    with runtime.sessions() as db:
        row = db.get(TelegramLink, "local-operator")
        assert row.code_digest == hashlib.sha256(code.encode()).hexdigest()
    assert link(client, old_code).status_code == 404
    clock[0] += 300
    assert link(client, code).status_code == 404
    code = issue(client)
    assert link(client, code).status_code == 204
    assert link(client, code, TELEGRAM_ID + 1).status_code == 404
    assert link(client, issue(client, ALICE)).status_code == 409
    assert client.post("/api/telegram/link-code", headers=LOCAL).status_code == 409
    assert client.delete("/api/telegram/link", headers=ALICE).status_code == 204
    assert call_bot(client, "status", notification_id="notification-1").status_code == 200
    assert client.delete("/api/telegram/link", headers=LOCAL).status_code == 204
    assert call_bot(client, "status", notification_id="notification-1").status_code == 404
    pending = issue(client)
    assert client.delete("/api/telegram/link", headers=LOCAL).status_code == 204
    assert link(client, pending).status_code == 404
    audit = runtime.audit.recent()
    assert {"issued", "linked", "revoked"} <= {event["reason"] for event in audit}
    assert str(TELEGRAM_ID) not in str(audit) and code not in str(audit)


def test_service_and_employee_credentials_are_separate(telegram_api):
    client, _, _ = telegram_api
    assert client.get("/api/profile", headers=LOCAL).json()["telegram_enabled"] is True
    assert client.post("/api/telegram/link-code", headers=BOT).status_code == 401
    assert client.delete("/api/telegram/link", headers=BOT).status_code == 401
    assert client.get("/api/cases", headers=BOT).status_code == 401
    assert client.post("/api/drafts/demo/decision", headers=BOT).status_code == 401
    assert (
        client.post(
            "/api/telegram/bot/status",
            headers=LOCAL,
            json={"telegram_user_id": TELEGRAM_ID, "notification_id": "notification-1"},
        ).status_code
        == 401
    )
    assert (
        call_bot(
            client, "status", notification_id="notification-1", employee_id="alice"
        ).status_code
        == 422
    )


@pytest.mark.parametrize("token", ["short", "a" * 32 + "/"])
def test_invalid_telegram_service_key_rejected(token):
    with pytest.raises(ValidationError, match="отдельный ключ"):
        Settings(_env_file=None, telegram_service_token=token)


def test_telegram_status_reuses_scope_and_returns_only_status(telegram_api):
    client, runtime, calls = telegram_api
    assert link(client, issue(client)).status_code == 204
    allowed = call_bot(client, "status", notification_id="notification-1")
    assert allowed.json() == {"status": "sent"}
    denied = call_bot(client, "status", notification_id="private-1")
    assert denied.status_code == 404
    assert len(calls) == 1 and calls[0].method == "GET"
    runtime.settings.actor_starts_per_minute = 1
    assert call_bot(client, "status", notification_id="notification-1").status_code == 429

    with runtime.settings.notification_policy_file.open("a") as config:
        config.write("disabled_employees: [local-operator]\n")
    assert call_bot(client, "status", notification_id="notification-1").status_code == 404
    assert len(calls) == 1


def test_question_uses_filtered_knowledge_and_protected_case(telegram_api):
    client, runtime, calls = telegram_api
    assert link(client, issue(client, ALICE)).status_code == 204
    result = call_bot(client, "question", question="Как устроена калибровка TFO-426?")
    assert result.status_code == 200, result.json()
    answer = result.json()
    assert answer["text"]
    assert answer["sources"]
    path = "/api/cases/" + answer["case_id"]
    assert client.get(path, headers=LOCAL).status_code == 404
    row = client.get(path, headers=ALICE).json()
    assert row["intent"] == "documentation"
    assert all(
        row["sources"][source["index"]]["source_id"] in row["answer"]["source_ids"]
        for source in answer["sources"]
    )
    assert any(
        row["sources"][source["index"]]["source_id"] == "specialist:specialist/migration.md"
        for source in answer["sources"]
    )
    assert not calls
    runtime.settings.employees = []
    assert (
        call_bot(client, "question", question="Как устроена калибровка TFO-426?").status_code == 404
    )


def test_telegram_disabled_by_default(runtime_factory):
    runtime = runtime_factory()
    with TestClient(create_app(runtime.settings, runtime)) as client:
        assert client.get("/api/profile", headers=LOCAL).json()["telegram_enabled"] is False
        assert client.post("/api/telegram/link-code", headers=LOCAL).status_code == 404
        assert call_bot(client, "status", notification_id="notification-1").status_code == 401


def test_telegram_secrets_are_redacted(telegram_api):
    client, runtime, _ = telegram_api
    token = "123456789:" + "x" * 35
    code = issue(client)
    code_with_dash = "tg_" + "x" * 31 + "-"
    value = f"{SERVICE_KEY} {token} {code} {code_with_dash}."
    assert runtime.data_policy.credentials(value) == "[секрет] [секрет] [секрет] [секрет]."
    invalid = client.post(
        "/api/telegram/bot/link", headers=BOT, json={"code": value, "telegram_user_id": True}
    )
    assert invalid.status_code == 422
    assert (
        SERVICE_KEY not in invalid.text and token not in invalid.text and code not in invalid.text
    )


def test_employee_key_cannot_be_reused_as_telegram_service_key():
    with pytest.raises(ValidationError, match="отдельный ключ"):
        Settings(
            _env_file=None, api_token=SecretStr(SERVICE_KEY), telegram_service_token=SERVICE_KEY
        )
