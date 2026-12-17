"""Типизированный контракт карточек и шагов Telegram."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from support_agent.notification_access import NotificationID

DRAFT_CONTROL_PATTERN = r"td_[A-Za-z0-9_-]{24}"
ControlToken = Annotated[str, Field(pattern=f"^{DRAFT_CONTROL_PATTERN}$")]
MessageId = Annotated[int, Field(strict=True, gt=0, lt=2**52)]
UpdateId = Annotated[int, Field(strict=True, ge=0, lt=2**52)]
PromptKind = Literal["manual", "generate", "text", "phone", "strategy"]
DraftButton = Literal["manual", "generate", "text", "phone", "strategy", "confirm"]
DraftState = Literal["pending", "approved", "unknown", "submitted", "rejected", "superseded"]


class TelegramDraftMenu(BaseModel):
    """Выбор способа подготовки черновика."""

    kind: Literal["menu"] = "menu"
    control: ControlToken
    can_generate: bool


class TelegramDraftPrompt(BaseModel):
    """Сообщение бота, на которое сотрудник должен ответить."""

    kind: Literal["prompt"] = "prompt"
    control: ControlToken
    field: PromptKind


class TelegramDraftState(BaseModel):
    """Данные заявки, которые можно показать в чате."""

    draft_id: UUID
    status: DraftState
    notification_id: NotificationID | None = None


class TelegramDraftResult(TelegramDraftState):
    """Итог подтверждения в Telegram."""

    kind: Literal["result"] = "result"


class TelegramDraftCard(TelegramDraftState):
    """Точное содержимое доступного черновика и ключ карточки просмотра."""

    kind: Literal["card"] = "card"
    case_id: UUID
    version: int
    phone: str
    text: str
    strategy: Literal["sms", "push", "push_first"]
    control: ControlToken | None = None
