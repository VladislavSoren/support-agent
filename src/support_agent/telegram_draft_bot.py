"""Команды, карточки и ответы на шаги подготовки уведомления в Telegram."""

from uuid import UUID

from aiogram import Bot, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    ForceReply,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    Update,
)
from pydantic import TypeAdapter, ValidationError

from support_agent.telegram_draft_views import (
    ControlToken,
    DraftButton,
    TelegramDraftCard,
    TelegramDraftMenu,
    TelegramDraftPrompt,
    TelegramDraftResult,
)
from support_agent.telegram_transport import BotSupport, SupportAPIError, private_user, send

CONTROL = TypeAdapter(ControlToken)
ACTION = TypeAdapter(DraftButton)
BUTTON_RESULT = TypeAdapter(TelegramDraftPrompt | TelegramDraftResult)
PROMPT_PREFIX = "Черновик · "
CHANNELS = {
    "sms": "SMS",
    "push": "Push",
    "push_first": "Сначала Push, при недоступности — SMS",
}
PROMPTS = {
    "manual": (
        "ввод уведомления\n"
        "Отправьте номер и канал в первой строке, а текст уведомления со второй строки.\n"
        "Каналы: sms, push, push_first.\n\n"
        "+79991234567 sms\n"
        "Уведомление подготовлено."
    ),
    "generate": (
        "задача для локальной модели\n"
        "Отправьте номер и канал в первой строке, а описание задачи со второй строки.\n"
        "Каналы: sms, push, push_first.\n\n"
        "+79991234567 sms\n"
        "Сообщить клиенту, что обращение обработано."
    ),
    "text": "правка текста\nОтветьте полным новым текстом уведомления.",
    "phone": "правка получателя\nОтветьте новым номером в формате +79991234567.",
    "strategy": "правка канала\nОтветьте одним значением: sms, push или push_first.",
}
STATES = {
    "pending": "Ожидает подтверждения.",
    "approved": "Согласие сохранено. Откройте карточку для повторного просмотра.",
    "unknown": (
        "Результат запроса к Dispatcher неизвестен. "
        "Для повтора откройте этот же черновик через /draft_show."
    ),
    "submitted": "Dispatcher принял заявку.",
    "rejected": "Отклонён.",
    "superseded": "Заменён другим черновиком.",
}


class DraftMessages:
    """Показывает формы и результаты серверных операций в личном чате."""

    def __init__(self, support: BotSupport) -> None:
        self.support = support

    async def bind(self, user: int, token: str, message: Message) -> None:
        """Привязать кнопку или запрос ввода к отправленному сообщению."""
        await self.support.call("drafts/bind", user, control=token, message_id=message.message_id)

    async def attach(
        self,
        bot: Bot,
        user: int,
        text: str,
        token: str,
        choices: list[list[tuple[str, DraftButton]]],
    ) -> None:
        """Добавить кнопки только после привязки карточки на сервере."""
        message = await send(bot, user, text)
        await self.bind(user, token, message)
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text=label, callback_data=f"draft:{action}:{token}")
                    for label, action in row
                ]
                for row in choices
            ]
        )
        await bot.edit_message_reply_markup(
            chat_id=user, message_id=message.message_id, reply_markup=keyboard
        )

    async def menu(self, bot: Bot, user: int, menu: TelegramDraftMenu) -> None:
        """Показать доступные способы подготовки текста уведомления."""
        choices: list[list[tuple[str, DraftButton]]] = [[("Ввести текст", "manual")]]
        if menu.can_generate:
            choices.append([("Подготовить по описанию", "generate")])
        await self.attach(
            bot,
            user,
            "Выберите способ подготовки текста. Номер и текст черновика проходят через Telegram.",
            menu.control,
            choices,
        )

    async def prompt(self, bot: Bot, user: int, prompt: TelegramDraftPrompt) -> None:
        """Запросить ввод с привязкой ответа к сообщению."""
        message = await send(
            bot, user, PROMPT_PREFIX + PROMPTS[prompt.field], markup=ForceReply(force_reply=True)
        )
        await self.bind(user, prompt.control, message)

    async def card(self, bot: Bot, user: int, card: TelegramDraftCard) -> None:
        """Показать полную версию и доступные действия."""
        text = (
            f"Черновик {card.draft_id}\nВерсия {card.version}\nПолучатель {card.phone}\n"
            f"Канал {CHANNELS[card.strategy]}\n{STATES[card.status]}\n\n{card.text}"
        )
        if not card.control:
            if card.notification_id:
                text += f"\n\nСтатус доставки: /status {card.notification_id}"
            await send(bot, user, text)
            return
        # Лимит DraftInput в 3000 байт UTF-8 оставляет место для заголовка в одном сообщении.
        label = "Подтвердить повтор" if card.status == "unknown" else "Подтвердить отправку"
        choices: list[list[tuple[str, DraftButton]]] = []
        if card.status == "pending":
            choices.append([("Текст", "text"), ("Получатель", "phone"), ("Канал", "strategy")])
        choices.append([(label, "confirm")])
        await self.attach(bot, user, text, card.control, choices)

    async def show(self, bot: Bot, user: int, draft_id: str) -> None:
        """Загрузить черновик с сервера и показать доступную версию."""
        response = await self.support.call("drafts/show", user, draft_id=draft_id)
        await self.card(bot, user, TelegramDraftCard.model_validate_json(response.content))

    async def result(self, bot: Bot, user: int, result: TelegramDraftResult) -> None:
        """Показать, что произошло с заявкой и как проверить доставку."""
        text = STATES[result.status]
        if result.notification_id:
            text += f"\nСтатус доставки: /status {result.notification_id}"
        elif result.status in {"unknown", "approved"}:
            text += f"\n/draft_show {result.draft_id}"
        await send(bot, user, text)

    async def error(self, bot: Bot, user: int, status: int, *, reply: bool = False) -> None:
        """Преобразовать код ответа сервера в безопасную подсказку."""
        if status == 403:
            await send(
                bot,
                user,
                "Черновики доступны в веб-интерфейсе Support Agent.",
                markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text="Открыть Support Agent", url=self.support.web_url
                            )
                        ]
                    ]
                ),
            )
            return
        text = {
            404: "Действие недоступно. Проверьте привязку и права в Support Agent.",
            409: "Карточка устарела или действие уже обработано. Откройте актуальный черновик.",
            422: "Проверьте формат ответа и повторите ввод в том же сообщении."
            if reply
            else "Выберите ручной ввод текста.",
            429: "Лимит запросов исчерпан. Повторите позже.",
            503: "Подготовить черновик не удалось. Повторите ввод или начните /draft вручную."
            if reply
            else "Support Agent временно недоступен. Повторите запрос позже.",
        }.get(status, "Support Agent временно недоступен. Повторите запрос позже.")
        await send(bot, user, text)


def draft_router(support: BotSupport) -> Router:
    """Обработать команды и кнопки черновиков перед общим поиском."""
    router = Router(name="drafts")
    router.message.filter(private_user)
    messages = DraftMessages(support)

    @router.message(Command("draft"))
    async def start(message: Message, bot: Bot, command: CommandObject) -> None:
        """Открыть меню нового черновика в выбранном обращении."""
        user = message.chat.id
        try:
            case_id = str(UUID(command.args.strip())) if command.args else None
        except ValueError:
            await send(bot, user, "Укажите ID обращения: /draft <ID обращения>.")
            return
        try:
            response = await support.call("drafts/menu", user, case_id=case_id)
            await messages.menu(bot, user, TelegramDraftMenu.model_validate_json(response.content))
        except SupportAPIError as error:
            await messages.error(bot, user, error.status)

    @router.message(Command("draft_show"))
    async def show(message: Message, bot: Bot, command: CommandObject) -> None:
        """Открыть черновик по его ID."""
        user = message.chat.id
        try:
            draft_id = str(UUID((command.args or "").strip()))
        except ValueError:
            await send(bot, user, "Укажите ID черновика: /draft_show <ID черновика>.")
            return
        try:
            await messages.show(bot, user, draft_id)
        except SupportAPIError as error:
            await messages.error(bot, user, error.status)

    async def prompt_reply(message: Message, bot: Bot) -> bool:
        """Отличить ответ на запрос ввода от команды или вопроса по базе знаний."""
        parent = message.reply_to_message
        return bool(
            message.text
            and not message.text.lstrip().startswith("/")
            and parent
            and parent.text
            and parent.text.startswith(PROMPT_PREFIX)
            and parent.from_user
            and parent.from_user.id == bot.id
        )

    @router.message(prompt_reply)
    async def reply(message: Message, bot: Bot, event_update: Update) -> None:
        """Передать ответ на конкретный шаг в Support Agent."""
        user = message.chat.id
        try:
            response = await support.call(
                "drafts/reply",
                user,
                message_id=message.reply_to_message.message_id,
                update_id=event_update.update_id,
                text=message.text,
            )
            await messages.card(bot, user, TelegramDraftCard.model_validate_json(response.content))
        except SupportAPIError as error:
            await messages.error(bot, user, error.status, reply=True)

    @router.callback_query()
    async def button(query: CallbackQuery, bot: Bot, event_update: Update) -> None:
        """Принять кнопку только из сообщения этого бота в личном чате."""
        await query.answer()
        message = query.message
        user = query.from_user.id
        if (
            not isinstance(message, Message)
            or message.chat.type != "private"
            or message.chat.id != user
            or query.from_user.is_bot
            or not 0 < user < 2**52
            or not message.from_user
            or message.from_user.id != bot.id
        ):
            return
        prefix, _, value = (query.data or "").partition(":")
        if prefix != "draft":
            return
        action, _, token = value.partition(":")
        try:
            ACTION.validate_python(action)
            CONTROL.validate_python(token)
        except ValidationError:
            return
        try:
            response = await support.call(
                "drafts/button",
                user,
                control=token,
                message_id=message.message_id,
                action=action,
                update_id=event_update.update_id,
            )
            result = BUTTON_RESULT.validate_json(response.content)
            if isinstance(result, TelegramDraftPrompt):
                await messages.prompt(bot, user, result)
            else:
                await messages.result(bot, user, result)
        except SupportAPIError as error:
            await messages.error(bot, user, error.status)
            if error.status == 409 and message.text and message.text.startswith("Черновик "):
                identifier = message.text.splitlines()[0].removeprefix("Черновик ")
                try:
                    await messages.show(bot, user, str(UUID(identifier)))
                except (ValueError, SupportAPIError):
                    # Подсказка уже показана. Чтение карточки зависит от актуальных прав.
                    return

    return router
