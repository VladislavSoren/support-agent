"""Клиенты Telegram Bot API и внутреннего API Support Agent."""

import logging
from asyncio import sleep
from typing import TypeVar

import httpx
from aiogram import Bot
from aiogram.client.session.middlewares.base import NextRequestMiddlewareType
from aiogram.exceptions import AiogramError, TelegramRetryAfter
from aiogram.methods import GetUpdates, TelegramMethod
from aiogram.types import (
    ForceReply,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Message,
)
from pydantic import ValidationError

from support_agent.telegram_api import TelegramAnswer

logger = logging.getLogger(__name__)
MESSAGE_CHUNK = 1900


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

    async def call(self, path: str, user_id: int, **fields: object) -> httpx.Response:
        """Передать числовой ID отправителя и параметры операции."""
        try:
            response = await self.client.post(path, json={"telegram_user_id": user_id, **fields})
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
