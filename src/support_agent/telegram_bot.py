"""Отдельный процесс опроса Telegram Bot API и вызова Support Agent."""

import logging
import re
from time import sleep

import httpx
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


class TelegramAPIError(Exception):
    """Ошибка опроса без URL с токеном и тела ответа."""

    def __init__(self, retry_after: int = 0, *, status: int | None = None) -> None:
        self.retry_after = retry_after
        self.status = status


class SupportAPIError(Exception):
    """Код ответа внутреннего API без текста запроса и ошибки."""

    def __init__(self, status: int) -> None:
        self.status = status


class Bot:
    """Преобразует личные сообщения в ограниченные операции Support Agent."""

    def __init__(self, telegram: httpx.Client, support: httpx.Client, web_url: str) -> None:
        self.telegram = telegram
        self.support = support
        self.web_url = web_url.rstrip("/")
        self.offset: int | None = None

    def _telegram(self, method: str, payload: dict, *, timeout: int = 10) -> object:
        """Вызвать Telegram Bot API без передачи токена и ответа в журнал."""
        try:
            response = self.telegram.post(method, json=payload, timeout=timeout)
            data = response.json()
        except (httpx.HTTPError, ValueError):
            raise TelegramAPIError() from None
        if not isinstance(data, dict):
            raise TelegramAPIError()
        if not response.is_success or data.get("ok") is not True or "result" not in data:
            params = data.get("parameters")
            retry = params.get("retry_after") if isinstance(params, dict) else None
            raise TelegramAPIError(
                retry if type(retry) is int and retry > 0 else 0, status=response.status_code
            )
        return data["result"]

    def _support(self, action: str, user_id: int, **fields: str) -> httpx.Response:
        """Передать внутреннему API числовой ID отправителя с параметрами операции."""
        try:
            response = self.support.post(action, json={"telegram_user_id": user_id, **fields})
        except httpx.HTTPError:
            raise SupportAPIError(503) from None
        if not response.is_success:
            raise SupportAPIError(response.status_code)
        return response

    def _send(self, chat_id: int, text: str, *, buttons: list[list[dict]] | None = None) -> None:
        """Отправить текст в личный чат и учесть задержку при ограничении Telegram."""
        payload = {
            "chat_id": chat_id,
            "text": text,
            "link_preview_options": {"is_disabled": True},
            "protect_content": True,
        }
        if buttons:
            payload["reply_markup"] = {"inline_keyboard": buttons}
        try:
            self._telegram("sendMessage", payload)
        except TelegramAPIError as error:
            if not error.retry_after:
                raise
            sleep(error.retry_after)
            self._telegram("sendMessage", payload)

    def _answer(self, chat_id: int, question: str) -> None:
        """Показать ответ частями и добавить ссылки на источники в веб-интерфейсе."""
        response = self._support("question", chat_id, question=question)
        answer = TelegramAnswer.model_validate_json(response.content)
        # 1900 символов помещаются в лимит сообщения, в том числе для пар UTF-16.
        for start in range(0, len(answer.text), MESSAGE_CHUNK):
            self._send(chat_id, answer.text[start : start + MESSAGE_CHUNK])
        if answer.sources:
            url = f"{self.web_url}/?case={answer.case_id}"
            buttons = [
                [
                    {
                        "text": " ".join(source.title.split())[:60] or f"Источник {index + 1}",
                        "url": f"{url}#case-source-{source.index}",
                    }
                ]
                for index, source in enumerate(answer.sources)
            ]
            self._send(chat_id, "Источники ответа", buttons=buttons)

    def _handle(self, update: dict) -> None:
        """Обработать текстовое сообщение от владельца личного чата."""
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat, sender, text = message.get("chat"), message.get("from"), message.get("text")
        if not isinstance(chat, dict) or not isinstance(sender, dict) or not isinstance(text, str):
            return
        # ID берётся из объекта отправителя, полученного от Telegram.
        user_id = sender.get("id")
        if (
            chat.get("type") != "private"
            or sender.get("is_bot") is not False
            or type(user_id) is not int
            or not 0 < user_id < 2**52
            or user_id != chat.get("id")
        ):
            return
        text = text.strip()
        parts = text.split(maxsplit=1)
        command = parts[0].split("@", 1)[0] if parts else ""
        arg = parts[1] if len(parts) == 2 else ""
        try:
            if command == "/link":
                if not re.fullmatch(LINK_CODE_PATTERN, arg):
                    self._send(user_id, "Укажите код из веб-интерфейса: /link <код>")
                    return
                self._support("link", user_id, code=arg)
                self._send(user_id, "Telegram подключён. Отправьте вопрос или /status <ID>.")
            elif command == "/status":
                try:
                    payload = TelegramStatusInput(telegram_user_id=user_id, notification_id=arg)
                except ValidationError:
                    self._send(user_id, "Укажите идентификатор: /status <ID уведомления>")
                    return
                response = self._support("status", user_id, notification_id=payload.notification_id)
                self._send(
                    user_id, DELIVERY[TelegramDelivery.model_validate_json(response.content).status]
                )
            elif command.startswith("/"):
                self._send(user_id, HELP)
            else:
                payload = TelegramQuestionInput(telegram_user_id=user_id, question=text)
                self._answer(user_id, payload.question)
        except SupportAPIError as error:
            self._send(user_id, self._error_message(command, error.status))
        except ValidationError:
            self._send(user_id, "Проверьте запрос или повторите его позже.")

    @staticmethod
    def _error_message(command: str, status: int) -> str:
        """Сопоставить код API с сообщением без внутренних подробностей."""
        if status == 429:
            return "Лимит запросов исчерпан. Повторите позже."
        if command == "/link" and status == 404:
            return "Код недействителен или истёк. Получите новый в Support Agent."
        if command == "/link" and status == 409:
            return "Telegram уже привязан. Проверьте привязку в Support Agent."
        if status == 404 and command == "/status":
            return "Уведомление недоступно. Проверьте идентификатор и привязку Telegram."
        if status == 404:
            return "Проверьте привязку Telegram в веб-интерфейсе Support Agent."
        return "Support Agent временно недоступен. Повторите запрос позже."

    def poll_once(self) -> None:
        """Обработать пачку обновлений и подготовить подтверждение их получения."""
        payload = {"timeout": POLL_TIMEOUT, "limit": 10, "allowed_updates": ["message"]}
        if self.offset is not None:
            payload["offset"] = self.offset
        updates = self._telegram("getUpdates", payload, timeout=POLL_TIMEOUT + 10)
        if not isinstance(updates, list):
            raise TelegramAPIError()
        if not updates:
            # Пустой ответ подтверждает отправленный offset. Новый поток обновлений
            # после длительного простоя может получить другую последовательность ID.
            self.offset = None
        for update in updates:
            if not isinstance(update, dict) or type(update.get("update_id")) is not int:
                continue
            update_id = update["update_id"]
            if update_id < (self.offset or 0):
                continue
            try:
                self._handle(update)
            except TelegramAPIError as error:
                logger.warning("telegram_reply_failed status=%s", error.status)
            self.offset = update_id + 1

    def run(self) -> None:
        """Опрос с задержкой при временном отказе Telegram."""
        interval = 1
        while True:
            try:
                self.poll_once()
                interval = 1
            except TelegramAPIError as error:
                logger.warning("telegram_poll_failed status=%s", error.status)
                sleep(max(interval, error.retry_after))
                interval = min(30, interval * 2)


def main() -> None:
    """Запустить long polling с отдельными HTTP-клиентами для двух сервисов."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # HTTPX включает полный URL в информационные сообщения. URL Telegram содержит токен.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        settings = BotSettings()
    except ValidationError:
        raise SystemExit("Проверьте настройки Telegram в .env.telegram") from None
    telegram_url = f"https://api.telegram.org/bot{settings.bot_token.get_secret_value()}/"
    support_url = str(settings.api_url) + "api/telegram/bot/"
    service_token = settings.service_token.get_secret_value()
    with (
        httpx.Client(base_url=telegram_url, trust_env=False) as telegram,
        httpx.Client(
            base_url=support_url,
            headers={"Authorization": "Bearer " + service_token},
            timeout=330,
            trust_env=False,
        ) as support,
    ):
        Bot(telegram, support, str(settings.web_url)).run()


if __name__ == "__main__":
    main()
