"""Проверки маршрутов aiogram и HTTP-контракта на синтетических обновлениях."""

import asyncio
import json
from collections import deque

import httpx
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramRetryAfter
from aiogram.methods import GetMe, GetUpdates, SendMessage
from aiogram.types import BotFullInfo, Message, Update
from fastapi.testclient import TestClient
from pydantic import SecretStr

from support_agent.api import create_app
from support_agent.telegram_bot import BotSupport, create_dispatcher, telegram_request

USER = 2**40 + 42
CASE_ID = "42bf3be6-4959-4fa8-81ce-71a2694a7143"
TOKEN = "123456789:" + "x" * 35


def update(update_id, text, *, chat_type="private", chat_id=USER):
    """Собрать текстовое обновление, которое принимает aiogram."""
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "date": 1720000000,
            "chat": {"type": chat_type, "id": chat_id},
            "from": {"id": USER, "is_bot": False, "first_name": "Тест"},
            "text": text,
        },
    }


class TestTelegramSession(BaseSession):
    """Имитатор транспорта Telegram для реальных методов aiogram."""

    __test__ = False

    def __init__(self, batches=()):
        super().__init__()
        self.batches = deque(batches)
        self.polls = []
        self.sends = []
        self.exhausted = asyncio.Event()
        self.rate_limits = {}

    async def make_request(self, bot, method, timeout=None):
        """Записать вызов и вернуть типизированный результат Telegram API."""
        if isinstance(method, GetMe):
            return BotFullInfo(
                id=bot.id,
                is_bot=True,
                first_name="Bot",
                username="test_bot",
                can_join_groups=False,
                can_read_all_group_messages=False,
                supports_guest_queries=False,
                supports_inline_queries=False,
                needs_inline_query_location=False,
                can_connect_to_business=False,
                has_main_web_app=False,
                has_topics_enabled=False,
                allows_users_to_create_topics=False,
                has_topic_sidebar=False,
                can_manage_bots=False,
                supports_join_request_queries=False,
            )
        if isinstance(method, GetUpdates):
            self.polls.append(method.model_copy())
            if not self.batches:
                self.exhausted.set()
                await asyncio.Future()
            return [
                Update.model_validate(item, context={"bot": bot}) for item in self.batches.popleft()
            ]
        assert isinstance(method, SendMessage)
        self.sends.append(method)
        if delay := self.rate_limits.pop(method.__api_method__, 0):
            raise TelegramRetryAfter(method, "synthetic-private-error", delay)
        return Message.model_validate(
            {
                "message_id": len(self.sends),
                "date": 1720000000,
                "chat": {"id": method.chat_id, "type": "private"},
                "text": method.text,
            },
            context={"bot": bot},
        )

    async def close(self):
        """Завершить тестовую сессию."""

    async def stream_content(self, *args, **kwargs):
        """Вернуть пустой поток для методов загрузки файлов."""
        for chunk in ():
            yield chunk


def telegram_bot(session):
    """Подключить штатное middleware к тестовому транспорту."""
    session.middleware(telegram_request)
    return Bot(TOKEN, session=session)


async def test_poll_routes_private_updates_and_acknowledges_offsets():
    support = []
    code = "tg_" + "x" * 32
    telegram = TestTelegramSession(
        [
            [
                update(1, "/link " + code, chat_type="group"),
                update(2, "/status foreign", chat_id=USER + 1),
                update(3, "/link " + code),
                update(4, "/status@test_bot delivery-1"),
                update(5, "Как проверить доставку?"),
                update(5, "Повтор того же обновления"),
                update(6, "/status инъекция"),
            ],
            [],
            [update(1, "/start")],
        ]
    )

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

    async with httpx.AsyncClient(
        base_url="http://app.test/api/telegram/bot/",
        transport=httpx.MockTransport(support_call),
    ) as agent:
        bot = telegram_bot(telegram)
        dispatcher = create_dispatcher(BotSupport(agent, "https://support.test"))
        polling = asyncio.create_task(
            dispatcher.start_polling(bot, handle_as_tasks=False, handle_signals=False)
        )
        try:
            await asyncio.wait_for(telegram.exhausted.wait(), timeout=3)
        finally:
            await dispatcher.stop_polling()
            await polling
    assert telegram.polls[0].allowed_updates == ["message"]
    assert telegram.polls[0].timeout > 0 and telegram.polls[0].offset is None
    assert telegram.polls[1].offset == 7
    assert telegram.polls[2].offset is None
    assert support == [
        ("/api/telegram/bot/link", {"telegram_user_id": USER, "code": code}),
        ("/api/telegram/bot/status", {"telegram_user_id": USER, "notification_id": "delivery-1"}),
        (
            "/api/telegram/bot/question",
            {"telegram_user_id": USER, "question": "Как проверить доставку?"},
        ),
    ]
    sends = telegram.sends
    assert all(item.chat_id == USER and item.protect_content for item in sends)
    assert len(sends) == 8
    assert "Принято провайдером" in sends[1].text
    assert "".join(item.text for item in sends[2:5]) == "Я" * 3900
    button = sends[5].reply_markup.inline_keyboard[0][0]
    assert button.text == "Инструкция"
    assert button.url == f"https://support.test/?case={CASE_ID}#case-source-2"


async def test_bot_handles_rate_limits_and_redacts_errors(monkeypatch, caplog):
    telegram = TestTelegramSession()
    telegram.rate_limits["sendMessage"] = 2
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    def support_call(request):
        return httpx.Response(404, json={"detail": "private-data-from-dispatcher"})

    monkeypatch.setattr("support_agent.telegram_bot.sleep", sleep)
    async with httpx.AsyncClient(
        base_url="http://app.test/", transport=httpx.MockTransport(support_call)
    ) as agent:
        dispatcher = create_dispatcher(BotSupport(agent, "https://support.test"))
        await dispatcher.feed_raw_update(telegram_bot(telegram), update(20, "/status no-access"))
    assert delays == [2]
    assert telegram.sends[-1] == telegram.sends[-2]
    assert "Уведомление недоступно" in telegram.sends[-1].text
    assert "private-data-from-dispatcher" not in telegram.sends[-1].text + caplog.text
    assert "synthetic-private-error" not in caplog.text


async def test_bot_round_trip_through_support_api(runtime_factory):
    service_key = "synthetic-telegram-service-key-end-to-end"
    defaults = runtime_factory().settings
    settings = defaults.model_copy(update={"telegram_service_token": SecretStr(service_key)})
    runtime = runtime_factory(settings=settings)
    runtime.knowledge.ingest()
    staff = {"Authorization": "Bearer local-development-change-me"}
    telegram = TestTelegramSession()

    with TestClient(create_app(settings, runtime)) as api:
        issued = api.post("/api/telegram/link-code", headers=staff).raise_for_status().json()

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

        async with httpx.AsyncClient(
            base_url="http://app.test/api/telegram/bot/",
            headers={"Authorization": "Bearer " + service_key},
            transport=httpx.MockTransport(support_call),
        ) as agent:
            bot = telegram_bot(telegram)
            dispatcher = create_dispatcher(BotSupport(agent, "https://support.test"))
            for item in [
                update(1, "/link " + issued["code"]),
                update(2, "Что означает unknown при доставке SMS?"),
                update(3, "/status notification-1"),
                update(4, "/status private-1"),
            ]:
                await dispatcher.feed_raw_update(bot, item)
        delivered = telegram.sends
        button = delivered[2].reply_markup.inline_keyboard[0][0]
        case_id, source = button.url.split("?case=")[1].split("#case-source-")
        case_path = f"/api/cases/{case_id}"
        assert api.get(case_path).status_code == 401
        case = api.get(case_path, headers=staff).raise_for_status().json()
        assert case["sources"][int(source)]["source_id"] in case["answer"]["source_ids"]
        assert delivered[0].text.startswith("Telegram подключён")
        assert delivered[1].text == case["answer"]["text"]
        assert delivered[3].text == "Результат доставки неизвестен."
        assert delivered[4].text.startswith("Уведомление недоступно.")
