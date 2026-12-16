import json
from collections import deque

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from support_agent.api import create_app
from support_agent.telegram_bot import Bot, TelegramAPIError

USER = 2**40 + 42
CASE_ID = "42bf3be6-4959-4fa8-81ce-71a2694a7143"


def update(update_id, text, *, chat_type="private", chat_id=USER):
    return {
        "update_id": update_id,
        "message": {
            "chat": {"type": chat_type, "id": chat_id},
            "from": {"id": USER, "is_bot": False},
            "text": text,
        },
    }


def test_poll_routes_private_updates_and_acknowledges_offsets():
    polls, sends, support = [], [], []
    code = "tg_" + "x" * 32
    updates = deque(
        [
            [
                update(1, "/link " + code, chat_type="group"),
                update(2, "/status foreign", chat_id=USER + 1),
                update(3, "/link " + code),
                update(4, "/status delivery-1"),
                update(5, "Как проверить доставку?"),
                update(5, "Повтор того же обновления"),
                update(6, "/status инъекция"),
            ],
            [],
            [update(1, "/start")],
        ]
    )

    def telegram_call(request):
        data = json.loads(request.content)
        if request.url.path.endswith("/getUpdates"):
            polls.append(data)
            result = updates.popleft()
        else:
            assert request.url.path.endswith("/sendMessage")
            sends.append(data)
            result = {"message_id": len(sends)}
        return httpx.Response(200, json={"ok": True, "result": result})

    def support_call(request):
        support.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("/link"):
            return httpx.Response(204)
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "sent"})
        return httpx.Response(
            200,
            json={
                "case_id": CASE_ID,
                "text": "Я" * 3900,
                "sources": [{"title": "Инструкция", "index": 2}],
            },
        )

    with (
        httpx.Client(
            base_url="https://telegram.test/bot-token/",
            transport=httpx.MockTransport(telegram_call),
        ) as telegram,
        httpx.Client(
            base_url="http://app.test/api/telegram/bot/",
            transport=httpx.MockTransport(support_call),
        ) as agent,
    ):
        bot = Bot(telegram, agent, "https://support.test")
        for _ in range(3):
            bot.poll_once()
    assert polls[0]["allowed_updates"] == ["message"]
    assert polls[0]["timeout"] > 0 and "offset" not in polls[0]
    assert polls[1]["offset"] == 7
    assert "offset" not in polls[2]
    assert support == [
        ("/api/telegram/bot/link", {"telegram_user_id": USER, "code": code}),
        ("/api/telegram/bot/status", {"telegram_user_id": USER, "notification_id": "delivery-1"}),
        (
            "/api/telegram/bot/question",
            {"telegram_user_id": USER, "question": "Как проверить доставку?"},
        ),
    ]
    assert all(item["chat_id"] == USER and item["protect_content"] for item in sends)
    assert len(sends) == 8
    assert "Принято провайдером" in sends[1]["text"]
    assert "".join(item["text"] for item in sends[2:5]) == "Я" * 3900
    keyboard = sends[5]["reply_markup"]["inline_keyboard"]
    assert keyboard == [
        [{"text": "Инструкция", "url": f"https://support.test/?case={CASE_ID}#case-source-2"}]
    ]


def test_poll_handles_rate_limits_and_redacts_errors(monkeypatch, caplog):
    responses = deque(
        [
            httpx.Response(429, json={"ok": False, "parameters": {"retry_after": 7}}),
            httpx.Response(200, json={"ok": True, "result": [update(20, "/status no-access")]}),
            httpx.Response(429, json={"ok": False, "parameters": {"retry_after": 2}}),
            httpx.Response(200, json={"ok": True, "result": {"message_id": 1}}),
        ]
    )
    calls, delays = [], []

    def telegram_call(request):
        calls.append(json.loads(request.content))
        return responses.popleft()

    def support_call(request):
        return httpx.Response(404, json={"detail": "private-data-from-dispatcher"})

    monkeypatch.setattr("support_agent.telegram_bot.sleep", delays.append)
    with (
        httpx.Client(
            base_url="https://telegram.test/", transport=httpx.MockTransport(telegram_call)
        ) as telegram,
        httpx.Client(
            base_url="http://app.test/", transport=httpx.MockTransport(support_call)
        ) as agent,
    ):
        bot = Bot(telegram, agent, "https://support.test")
        with pytest.raises(TelegramAPIError) as error:
            bot.poll_once()
        assert error.value.retry_after == 7
        bot.poll_once()
        assert bot.offset == 21
    assert delays == [2]
    assert calls[-1] == calls[-2]
    assert "Уведомление недоступно" in calls[-1]["text"]
    assert "private-data-from-dispatcher" not in calls[-1]["text"] + caplog.text


def test_bot_round_trip_through_support_api(runtime_factory):
    service_key = "synthetic-telegram-service-key-end-to-end"
    defaults = runtime_factory().settings
    settings = defaults.model_copy(update={"telegram_service_token": SecretStr(service_key)})
    runtime = runtime_factory(settings=settings)
    runtime.knowledge.ingest()
    staff = {"Authorization": "Bearer local-development-change-me"}
    delivered = []

    with TestClient(create_app(settings, runtime)) as api:
        issued = api.post("/api/telegram/link-code", headers=staff).raise_for_status().json()

        def telegram_call(request):
            data = json.loads(request.content)
            if request.url.path.endswith("/getUpdates"):
                result = [
                    update(1, "/link " + issued["code"]),
                    update(2, "Что означает unknown при доставке SMS?"),
                    update(3, "/status notification-1"),
                    update(4, "/status private-1"),
                ]
            else:
                delivered.append(data)
                result = {"message_id": len(delivered)}
            return httpx.Response(200, json={"ok": True, "result": result})

        def support_call(request):
            response = api.post(
                request.url.path,
                headers={
                    "Authorization": request.headers["Authorization"],
                    "Content-Type": request.headers["Content-Type"],
                },
                content=request.content,
            )
            return httpx.Response(response.status_code, content=response.content)

        with (
            httpx.Client(
                base_url="https://telegram.test/", transport=httpx.MockTransport(telegram_call)
            ) as telegram,
            httpx.Client(
                base_url="http://app.test/api/telegram/bot/",
                headers={"Authorization": "Bearer " + service_key},
                transport=httpx.MockTransport(support_call),
            ) as agent,
        ):
            Bot(telegram, agent, "https://support.test").poll_once()
        button = delivered[2]["reply_markup"]["inline_keyboard"][0][0]
        case_id, source = button["url"].split("?case=")[1].split("#case-source-")
        case_path = f"/api/cases/{case_id}"
        assert api.get(case_path).status_code == 401
        case = api.get(case_path, headers=staff).raise_for_status().json()
        assert case["sources"][int(source)]["source_id"] in case["answer"]["source_ids"]
        assert delivered[0]["text"].startswith("Telegram подключён")
        assert delivered[1]["text"] == case["answer"]["text"]
        assert delivered[3]["text"] == "Результат доставки неизвестен."
        assert delivered[4]["text"].startswith("Уведомление недоступно.")
