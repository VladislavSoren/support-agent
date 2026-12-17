"""Отдельный процесс опроса Telegram Bot API и вызова Support Agent."""

import asyncio
import logging
import re

import httpx
from aiogram import Bot, Dispatcher, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import ErrorEvent, Message
from pydantic import AnyHttpUrl, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from support_agent.config import TELEGRAM_SERVICE_TOKEN_PATTERN
from support_agent.telegram_api import (
    TelegramDelivery,
    TelegramQuestionInput,
    TelegramStatusInput,
)
from support_agent.telegram_draft_bot import draft_router
from support_agent.telegram_links import LINK_CODE_PATTERN
from support_agent.telegram_transport import (
    BotSupport,
    SupportAPIError,
    private_user,
    send,
    telegram_request,
)

logger = logging.getLogger(__name__)
POLL_TIMEOUT = 25
HELP = (
    "Подключите Telegram в веб-интерфейсе Support Agent, затем отправьте /link <код>. "
    "После подключения отправьте вопрос по базе знаний или /status <ID уведомления>. "
    "Черновики уведомлений: /draft."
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

    dispatcher.include_router(draft_router(support))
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
