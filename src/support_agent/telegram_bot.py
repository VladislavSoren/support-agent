"""Отдельный процесс опроса Telegram Bot API и вызова Support Agent."""

import asyncio
import logging
import re
from asyncio import sleep
from typing import TypeVar

import httpx
from aiogram import Bot, Dispatcher, Router
from aiogram.client.session.middlewares.base import NextRequestMiddlewareType
from aiogram.exceptions import AiogramError, TelegramRetryAfter
from aiogram.filters import Command, CommandObject
from aiogram.methods import GetUpdates, TelegramMethod
from aiogram.types import (
    ErrorEvent,
    ForceReply,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Message,
)
from pydantic import AnyHttpUrl, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from support_agent.config import TELEGRAM_SERVICE_TOKEN_PATTERN
from support_agent.telegram_api import (
    TelegramAnswer,
    TelegramDelivery,
    TelegramQuestionInput,
    TelegramStatusInput,
)
from support_agent.telegram_links import LINK_CODE_PATTERN

logger = logging.getLogger(__name__)
POLL_TIMEOUT = 25
MESSAGE_CHUNK = 1900
HELP = (
    "Подключите Telegram в веб-интерфейсе Support Agent, затем отправьте /link <код>. "
    "После подключения отправьте вопрос по базе знаний или /status <ID уведомления>."
)
DELIVERY = {
    "queued": "В очереди.",
    "processing": "Обрабатывается.",
    "sent": "Принято провайдером.",
    "delivered": "Доставка подтверждена.",
    "failed": "Доставка завершилась ошибкой.",
    "unknown": "Результат доставки неизвестен.",
}


class BotSettings(BaseSettings):
    """Настройки отдельного процесса без доступа к БД и моделям."""

    model_config = SettingsConfigDict(
        env_prefix="SUPPORT_TELEGRAM_", extra="ignore", hide_input_in_errors=True
    )
    bot_token: SecretStr
    service_token: SecretStr
    api_url: AnyHttpUrl = AnyHttpUrl("http://app:8000")
    web_url: AnyHttpUrl = AnyHttpUrl("http://localhost:8090")

    @model_validator(mode="after")
    def validate_settings(self) -> "BotSettings":
        """Проверить длину ключей и базовые адреса обоих интерфейсов."""
        if not re.fullmatch(
            r"[0-9]{5,20}:[A-Za-z0-9_-]{30,100}", self.bot_token.get_secret_value()
        ):
            raise ValueError("Проверьте SUPPORT_TELEGRAM_BOT_TOKEN")
        if not re.fullmatch(TELEGRAM_SERVICE_TOKEN_PATTERN, self.service_token.get_secret_value()):
            raise ValueError("Проверьте SUPPORT_TELEGRAM_SERVICE_TOKEN")
        for url in (self.api_url, self.web_url):
            if (
                url.username
                or url.password
                or url.path not in (None, "/")
                or url.query
                or url.fragment
            ):
                raise ValueError("Укажите базовый адрес без пути, параметров и учётных данных")
        return self


class SupportAPIError(Exception):
    """Ошибка внутреннего API без тела запроса и ответа."""

    def __init__(self, status: int) -> None:
        self.status = status


_T = TypeVar("_T")


async def telegram_request(
    request: NextRequestMiddlewareType[_T], bot: Bot, method: TelegramMethod[_T]
) -> _T:
    """Учесть лимит Telegram и подтверждать только обработанные обновления."""
    try:
        try:
            result = await request(bot, method)
        except TelegramRetryAfter as error:
            await sleep(error.retry_after)
            result = await request(bot, method)
    except (AiogramError, ValidationError):
        # Ответ Telegram и исключения транспорта могут содержать данные запроса.
        logger.warning("telegram_request_failed method=%s", method.__api_method__)
        raise RuntimeError("Ошибка запроса к Telegram") from None
    if isinstance(method, GetUpdates) and isinstance(result, list):
        if not result:
            # Пустой ответ подтверждает offset. После простоя Telegram может сменить диапазон ID.
            method.offset = None
        else:
            # В рамках одного ответа каждый ID обрабатывается один раз и по порядку.
            result[:] = sorted(
                {
                    item.update_id: item
                    for item in reversed(result)
                    if method.offset is None or item.update_id >= method.offset
                }.values(),
                key=lambda item: item.update_id,
            )
    return result


async def private_user(message: Message) -> int | None:
    """Вернуть числовой ID владельца личного чата."""
    sender = message.from_user
    if (
        message.chat.type == "private"
        and sender
        and not sender.is_bot
        and 0 < sender.id < 2**52
        and sender.id == message.chat.id
    ):
        return sender.id
    return None


async def send(
    bot: Bot,
    chat_id: int,
    text: str,
    *,
    markup: InlineKeyboardMarkup | ForceReply | None = None,
) -> Message:
    """Отправить защищённое сообщение обычным текстом."""
    return await bot.send_message(
        chat_id,
        text,
        protect_content=True,
        link_preview_options=LinkPreviewOptions(is_disabled=True),
        reply_markup=markup,
    )


class BotSupport:
    """Вызывает ограниченное API Support Agent и формирует ссылки на источники."""

    def __init__(self, client: httpx.AsyncClient, web_url: str) -> None:
        self.client = client
        self.web_url = web_url.rstrip("/")

    async def call(self, action: str, user_id: int, **fields: object) -> httpx.Response:
        """Передать числовой ID отправителя и параметры операции."""
        try:
            response = await self.client.post(action, json={"telegram_user_id": user_id, **fields})
        except httpx.HTTPError:
            raise SupportAPIError(503) from None
        if not response.is_success:
            raise SupportAPIError(response.status_code)
        return response

    async def answer(self, bot: Bot, user_id: int, question: str) -> None:
        """Показать ответ частями и вывести ссылки на процитированные источники."""
        response = await self.call("question", user_id, question=question)
        answer = TelegramAnswer.model_validate_json(response.content)
        # 1900 символов помещаются в лимит Telegram и при подсчёте пар UTF-16.
        for start in range(0, len(answer.text), MESSAGE_CHUNK):
            await send(bot, user_id, answer.text[start : start + MESSAGE_CHUNK])
        if answer.sources:
            url = f"{self.web_url}/?case={answer.case_id}"
            buttons = [
                [
                    InlineKeyboardButton(
                        text=" ".join(source.title.split())[:60] or f"Источник {index + 1}",
                        url=f"{url}#case-source-{source.index}",
                    )
                ]
                for index, source in enumerate(answer.sources)
            ]
            await send(
                bot,
                user_id,
                "Источники ответа",
                markup=InlineKeyboardMarkup(inline_keyboard=buttons),
            )


def error_message(command: str, status: int) -> str:
    """Показать понятную причину ошибки по коду внутреннего API."""
    if status == 429:
        return "Лимит запросов исчерпан. Повторите позже."
    if command == "link" and status == 404:
        return "Код недействителен или истёк. Получите новый в Support Agent."
    if command == "link" and status == 409:
        return "Telegram уже привязан. Проверьте привязку в Support Agent."
    if command == "status" and status == 404:
        return "Уведомление недоступно. Проверьте идентификатор и привязку Telegram."
    if status == 404:
        return "Проверьте привязку Telegram в веб-интерфейсе Support Agent."
    return "Support Agent временно недоступен. Повторите запрос позже."


def create_dispatcher(support: BotSupport) -> Dispatcher:
    """Собрать обработчики без подключения к Telegram или Support Agent."""
    dispatcher = Dispatcher(disable_fsm=True)
    router = Router()
    router.message.filter(private_user)

    @router.message(Command("link"))
    async def link(message: Message, bot: Bot, command: CommandObject) -> None:
        """Привязать владельца чата по коду из веб-интерфейса."""
        code = (command.args or "").strip()
        if not re.fullmatch(LINK_CODE_PATTERN, code):
            await send(bot, message.chat.id, "Укажите код из веб-интерфейса: /link <код>")
            return
        try:
            await support.call("link", message.chat.id, code=code)
        except SupportAPIError as error:
            await send(bot, message.chat.id, error_message("link", error.status))
            return
        await send(bot, message.chat.id, "Telegram подключён. Отправьте вопрос или /status <ID>.")

    @router.message(Command("status"))
    async def status(message: Message, bot: Bot, command: CommandObject) -> None:
        """Вывести разрешённый статус уведомления."""
        try:
            payload = TelegramStatusInput(
                telegram_user_id=message.chat.id, notification_id=(command.args or "").strip()
            )
        except ValidationError:
            await send(bot, message.chat.id, "Укажите идентификатор: /status <ID уведомления>")
            return
        try:
            response = await support.call(
                "status", message.chat.id, notification_id=payload.notification_id
            )
            delivery = TelegramDelivery.model_validate_json(response.content)
            await send(bot, message.chat.id, DELIVERY[delivery.status])
        except SupportAPIError as error:
            await send(bot, message.chat.id, error_message("status", error.status))
        except ValidationError:
            await send(bot, message.chat.id, "Проверьте запрос или повторите его позже.")

    async def is_command(message: Message) -> bool:
        """Отличить команду от текста обращения."""
        return bool(message.text and message.text.lstrip().startswith("/"))

    @router.message(is_command)
    async def help_message(message: Message, bot: Bot) -> None:
        """Показать список доступных команд."""
        await send(bot, message.chat.id, HELP)

    async def has_text(message: Message) -> bool:
        """Принимать вопросы только из текстовых сообщений."""
        return message.text is not None

    @router.message(has_text)
    async def question(message: Message, bot: Bot) -> None:
        """Найти сведения в базе знаний и отправить ответ."""
        try:
            payload = TelegramQuestionInput(telegram_user_id=message.chat.id, question=message.text)
            await support.answer(bot, message.chat.id, payload.question)
        except SupportAPIError as error:
            await send(bot, message.chat.id, error_message("question", error.status))
        except ValidationError:
            await send(bot, message.chat.id, "Проверьте запрос или повторите его позже.")

    @dispatcher.errors()
    async def error(event: ErrorEvent) -> None:
        """Зафиксировать сбой без текста обновления или исключения."""
        logger.warning("telegram_update_failed type=%s", type(event.exception).__name__)

    dispatcher.include_router(router)
    return dispatcher


async def run(settings: BotSettings) -> None:
    """Запустить последовательный long polling и асинхронный HTTP-клиент приложения."""
    bot = Bot(settings.bot_token.get_secret_value())
    bot.session.middleware(telegram_request)
    async with httpx.AsyncClient(
        base_url=str(settings.api_url) + "api/telegram/bot/",
        headers={"Authorization": "Bearer " + settings.service_token.get_secret_value()},
        timeout=330,
        trust_env=False,
    ) as client:
        dispatcher = create_dispatcher(BotSupport(client, str(settings.web_url)))
        await dispatcher.start_polling(bot, handle_as_tasks=False, polling_timeout=POLL_TIMEOUT)


def main() -> None:
    """Прочитать настройки контейнера и запустить бота."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "httpcore", "aiogram.event"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        settings = BotSettings()
    except ValidationError:
        raise SystemExit("Проверьте настройки Telegram в .env.telegram") from None
    asyncio.run(run(settings))


if __name__ == "__main__":
    main()
