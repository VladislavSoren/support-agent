import hashlib
import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import SecretStr, ValidationError
from sqlalchemy import select

from support_agent.api import create_app
from support_agent.config import Settings
from support_agent.db import Draft, TelegramDraftControl, TelegramDraftUpdate, TelegramLink
from support_agent.domain import DependencyUnavailable
from support_agent.models import build_chat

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
        if request.method == "POST":
            if (
                json.loads(request.content)["text"] == "Тест неизвестного результата."
                and sum(call.method == "POST" for call in calls) == 1
            ):
                raise httpx.ReadTimeout("synthetic-timeout", request=request)
            return httpx.Response(
                202, json={"notification_id": "telegram-notification", "status": "queued"}
            )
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


def draft_call(client, route, **values):
    """Вызвать операцию черновика с учётными данными тестового бота."""
    return call_bot(client, "drafts/" + route, **values)


def bind_card(client, view, message_id):
    """Имитировать привязку ответа API после отправки сообщения в Telegram."""
    assert (
        draft_call(client, "bind", control=view["control"], message_id=message_id).status_code
        == 204
    )
    return view["control"]


def click(client, control, message_id, update_id, action):
    """Имитировать кнопку из карточки, привязанной к конкретному сообщению."""
    return draft_call(
        client, "button", control=control, message_id=message_id, update_id=update_id, action=action
    )


def create_draft(client, *, text="Уведомление готово.", case_id=None):
    """Создать черновик ручным вводом, не вызывая Dispatcher."""
    menu = draft_call(client, "menu", case_id=case_id).raise_for_status().json()
    menu_token = bind_card(client, menu, 100)
    prompt = click(client, menu_token, 100, 1000, "manual").raise_for_status().json()
    bind_card(client, prompt, 101)
    return (
        draft_call(
            client, "reply", message_id=101, update_id=1001, text=f"+79991234567 sms\n{text}"
        )
        .raise_for_status()
        .json()
    )


@pytest.fixture
def telegram_drafts(telegram_api):
    """Включить тестовый сценарий черновиков и привязать сотрудника."""
    client, runtime, calls = telegram_api
    runtime.settings.telegram_drafts_enabled = True
    runtime.settings.actor_starts_per_minute = 100
    assert link(client, issue(client)).status_code == 204
    return client, runtime, calls


def test_draft_operations_require_separate_opt_in_and_service_key(telegram_api):
    client, runtime, _ = telegram_api
    assert link(client, issue(client)).status_code == 204
    assert draft_call(client, "menu").status_code == 403
    runtime.settings.telegram_drafts_enabled = True
    malformed = client.post(
        "/api/telegram/bot/drafts/menu", headers=LOCAL, json={"telegram_user_id": TELEGRAM_ID}
    )
    assert malformed.status_code == 401
    assert draft_call(client, "menu", employee_id="alice").status_code == 422


def test_telegram_draft_edit_confirm_and_replay(telegram_drafts):
    client, runtime, calls = telegram_drafts
    first = create_draft(client)
    replay = (
        draft_call(
            client,
            "reply",
            message_id=101,
            update_id=1001,
            text="+79991234567 sms\nУведомление готово.",
        )
        .raise_for_status()
        .json()
    )
    assert (first["draft_id"], first["version"]) == (replay["draft_id"], replay["version"])
    with runtime.sessions() as db:
        assert len(db.scalars(select(Draft)).all()) == 1
        assert len(db.scalars(select(TelegramDraftUpdate)).all()) == 1
        assert all(
            row.digest != first["control"] for row in db.scalars(select(TelegramDraftControl))
        )
    assert calls == []
    assert first["phone"] == "+79991234567" and first["text"] == "Уведомление готово."
    old_token = bind_card(client, first, 102)

    prompt = click(client, old_token, 102, 1002, "text").raise_for_status().json()
    bind_card(client, prompt, 103)
    updated = (
        draft_call(
            client, "reply", message_id=103, update_id=1003, text="Исправленное уведомление."
        )
        .raise_for_status()
        .json()
    )
    assert updated["version"] == 2
    assert client.get("/api/drafts/" + first["draft_id"], headers=LOCAL).json()["version"] == 2
    assert click(client, old_token, 102, 1004, "confirm").status_code == 409
    assert calls == []
    token = bind_card(client, updated, 104)
    assert click(client, token, 105, 1005, "confirm").status_code == 404

    result = click(client, token, 104, 1006, "confirm").raise_for_status().json()
    assert result == {
        "kind": "result",
        "status": "submitted",
        "draft_id": first["draft_id"],
        "notification_id": "telegram-notification",
    }
    assert click(client, token, 104, 1006, "confirm").json() == result
    assert click(client, token, 104, 1007, "confirm").json() == result
    assert len(calls) == 1
    assert json.loads(calls[0].content)["text"] == "Исправленное уведомление."
    assert calls[0].headers["Idempotency-Key"] == "support-" + first["draft_id"]
    audit = str(runtime.audit.recent())
    assert "telegram_draft_button" in audit
    for protected in ("79991234567", "Исправленное уведомление", token, str(TELEGRAM_ID)):
        assert protected not in audit


def test_telegram_draft_requires_current_role_policy_and_version(telegram_drafts):
    client, runtime, calls = telegram_drafts
    unrelated = (
        client.post("/api/cases", headers=ALICE, json={"question": "Синтетическое обращение"})
        .raise_for_status()
        .json()
    )
    assert draft_call(client, "menu", case_id=unrelated["id"]).status_code == 404
    first = create_draft(client)
    old = bind_card(client, first, 102)
    path = "/api/drafts/" + first["draft_id"]
    client.patch(
        path,
        headers=LOCAL,
        json={"phone": "+79991234567", "text": "Поправка через веб.", "version": 1},
    ).raise_for_status()
    assert click(client, old, 102, 1010, "confirm").status_code == 409
    second = draft_call(client, "show", draft_id=first["draft_id"]).raise_for_status().json()
    second_token = bind_card(client, second, 103)
    policy = runtime.settings.notification_policy_file
    policy.write_text(policy.read_text().replace("fixture-v1", "fixture-v2"))
    assert click(client, second_token, 103, 1011, "confirm").status_code == 409
    third = draft_call(client, "show", draft_id=first["draft_id"]).raise_for_status().json()
    third_token = bind_card(client, third, 104)
    assert client.delete("/api/telegram/link", headers=LOCAL).status_code == 204
    assert click(client, third_token, 104, 1012, "confirm").status_code == 404
    assert link(client, issue(client)).status_code == 204
    assert click(client, third_token, 104, 1013, "confirm").status_code == 404
    policy.write_text(policy.read_text().replace('"+79991234567", ', ""))
    assert draft_call(client, "show", draft_id=first["draft_id"]).status_code == 404
    assert calls == []


def test_telegram_unknown_requires_fresh_card_and_reuses_dispatcher_key(telegram_drafts):
    client, runtime, calls = telegram_drafts
    instant = [1000.0]
    runtime.telegram_drafts.clock = lambda: instant[0]
    draft = create_draft(client, text="Тест неизвестного результата.")
    token = bind_card(client, draft, 102)
    result = click(client, token, 102, 1010, "confirm").raise_for_status().json()
    assert result["status"] == "unknown"
    assert click(client, token, 102, 1010, "confirm").json() == result
    assert click(client, token, 102, 1011, "confirm").json() == result
    assert len(calls) == 1
    instant[0] += 301
    assert click(client, token, 102, 1012, "confirm").status_code == 409
    fresh = draft_call(client, "show", draft_id=draft["draft_id"]).raise_for_status().json()
    token = bind_card(client, fresh, 103)
    assert click(client, token, 103, 1013, "confirm").json()["status"] == "submitted"
    assert calls[0].headers["Idempotency-Key"] == calls[1].headers["Idempotency-Key"]
    assert calls[0].content == calls[1].content


def test_telegram_manual_rejects_invalid_and_unauthorized_recipients(telegram_drafts):
    client, _, calls = telegram_drafts
    menu = draft_call(client, "menu").raise_for_status().json()
    token = bind_card(client, menu, 102)
    assert click(client, token, 102, 1000, "generate").status_code == 422
    prompt = click(client, token, 102, 1001, "manual").raise_for_status().json()
    bind_card(client, prompt, 103)
    for update_id, text, expected in [
        (1002, "+79990001234 push\nЧерновик для другой группы.", 404),
        (1003, "номер почта\nНеверный формат.", 422),
        (1004, "+79991234567 sms\nSYNTH_SECRET_1234567", 409),
    ]:
        response = draft_call(client, "reply", message_id=103, update_id=update_id, text=text)
        assert response.status_code == expected
        assert "SYNTH_SECRET_1234567" not in response.text
    assert calls == []


@pytest.mark.parametrize("expired", [False, True])
def test_telegram_replays_persisted_approval_after_interruption(
    telegram_drafts, monkeypatch, expired
):
    """После успешной записи согласия повтор возобновляет граф без второго решения."""
    client, runtime, calls = telegram_drafts
    instant = [1000.0]
    runtime.actions.clock = lambda: instant[0]
    card = create_draft(client)
    control = bind_card(client, card, 102)

    def interrupt(*args):
        raise DependencyUnavailable("Имитация сбоя после фиксации решения")

    with monkeypatch.context() as patch:
        patch.setattr(runtime.approvals, "_resume", interrupt)
        assert click(client, control, 102, 1200, "confirm").status_code == 503
    assert calls == []
    if expired:
        instant[0] += runtime.settings.approval_ttl_seconds + 1
    recovered = click(client, control, 102, 1200, "confirm")
    if expired:
        assert recovered.status_code == 409
        assert calls == []
    else:
        assert recovered.raise_for_status().json()["status"] == "submitted"
        assert len(calls) == 1
    events = runtime.cases.get(card["case_id"])["events"]
    assert sum(event["kind"] == "action_decision" for event in events) == 1


def generate_draft(client, description):
    """Запустить генерацию через обычный контракт Telegram-черновиков."""
    menu = draft_call(client, "menu").raise_for_status().json()
    assert menu["can_generate"]
    token = bind_card(client, menu, 100)
    prompt = click(client, token, 100, 1000, "generate").raise_for_status().json()
    bind_card(client, prompt, 101)
    return (
        draft_call(
            client, "reply", message_id=101, update_id=1001, text=f"+79991234567 sms\n{description}"
        )
        .raise_for_status()
        .json()
    )


def test_telegram_model_receives_only_filtered_description(telegram_drafts):
    """Модель видит отфильтрованную задачу и канал, отправка ждёт сотрудника."""
    client, runtime, calls = telegram_drafts
    runtime.settings.chat_provider = "ollama"
    prompts = []

    class Chat:
        def bind(self, **kwargs):
            assert kwargs["options"]["num_predict"] <= 300
            assert kwargs["reasoning"] is False
            assert kwargs["format"] == "" and kwargs["stream"] is False
            return self

        def invoke(self, messages):
            prompts.append(json.loads(messages[-1].content))
            return AIMessage(content="Ваше обращение принято.")

    runtime.chat = Chat()
    result = generate_draft(client, "Сообщи о приёме. Тест +79990000000 SYNTH_SECRET_1234567.")
    assert prompts == [{"task": "Сообщи о приёме. Тест [телефон] [секрет].", "channel": "sms"}]
    assert result["status"] == "pending" and result["text"] == "Ваше обращение принято."
    assert result["phone"] == "+79991234567"
    assert calls == []


@pytest.mark.integration
def test_telegram_draft_with_local_ollama(telegram_drafts):
    """Проверить генерацию через локальную Ollama с синтетическим уведомлением."""
    model = os.getenv("SUPPORT_TEST_TELEGRAM_OLLAMA_MODEL")
    if not model:
        pytest.skip("Укажите SUPPORT_TEST_TELEGRAM_OLLAMA_MODEL для локального прогона")
    client, runtime, calls = telegram_drafts
    settings = Settings(
        _env_file=None,
        **{
            **runtime.settings.model_dump(),
            "chat_provider": "ollama",
            "chat_model": model,
            "chat_base_url": os.getenv(
                "SUPPORT_TEST_TELEGRAM_OLLAMA_URL", "http://127.0.0.1:11434"
            ),
        },
    )
    runtime.settings.chat_provider = "ollama"
    runtime.chat = build_chat(settings)
    result = generate_draft(client, "Сообщи клиенту, что его обращение принято.")
    assert result["status"] == "pending"
    assert "обращени" in result["text"].casefold()
    assert result["phone"] == "+79991234567"
    assert calls == []
