"""HTTP-операции сотрудника и внутренний контракт Telegram-адаптера."""

import secrets
from collections.abc import Callable
from typing import Annotated, Literal, get_args
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from support_agent.access import Actor
from support_agent.config import Settings
from support_agent.domain import CaseInput
from support_agent.notification_access import NotificationID
from support_agent.telegram_draft_views import (
    ControlToken,
    DraftButton,
    MessageId,
    TelegramDraftCard,
    TelegramDraftMenu,
    TelegramDraftPrompt,
    TelegramDraftResult,
    UpdateId,
)
from support_agent.telegram_drafts import (
    TelegramDraftInputError,
    TelegramDraftModelUnavailable,
    TelegramDrafts,
)
from support_agent.telegram_links import LINK_CODE_PATTERN, LINK_TTL_SECONDS

DeliveryStatus = Literal["queued", "processing", "sent", "delivered", "failed", "unknown"]
DELIVERY_STATUSES = frozenset(get_args(DeliveryStatus))


class TelegramUser(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    telegram_user_id: int = Field(strict=True, gt=0, lt=2**52)


class TelegramLinkInput(TelegramUser):
    code: str = Field(pattern="^" + LINK_CODE_PATTERN + "$")


class TelegramQuestionInput(TelegramUser):
    question: Annotated[
        str, StringConstraints(min_length=3, max_length=4000, strip_whitespace=True)
    ]


class TelegramStatusInput(TelegramUser):
    notification_id: NotificationID


class DraftMenuInput(TelegramUser):
    """Открыть меню для нового или существующего обращения."""

    case_id: UUID | None = None


class DraftShowInput(TelegramUser):
    """Показать актуальную версию черновика."""

    draft_id: UUID


class DraftBindInput(TelegramUser):
    """Связать карточку с ID отправленного сообщения Telegram."""

    control: ControlToken
    message_id: MessageId


class DraftButtonInput(DraftBindInput):
    """Выполнить разрешённое действие из карточки."""

    action: DraftButton
    update_id: UpdateId


class DraftReplyInput(TelegramUser):
    """Ответить на конкретное сообщение бота."""

    message_id: MessageId
    update_id: UpdateId
    text: str = Field(min_length=1, max_length=4000)


class TelegramLinkCode(BaseModel):
    code: str
    expires_in: int


class TelegramSource(BaseModel):
    index: int = Field(ge=0)
    title: str


class TelegramAnswer(BaseModel):
    case_id: UUID
    text: str
    sources: list[TelegramSource]


class TelegramDelivery(BaseModel):
    status: DeliveryStatus


def telegram_router(settings: Settings, authorize_employee: Callable[..., Actor]) -> APIRouter:
    """Разделить вход сотрудника в браузере и вызовы с ключом бота."""
    router = APIRouter(prefix="/api/telegram", tags=["Telegram"])
    bearer = HTTPBearer(scheme_name="TelegramServiceToken", auto_error=False)

    def authorize_bot(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        """Проверить служебный ключ, выделенный для Telegram."""
        token = settings.telegram_service_token.get_secret_value()
        if (
            not token
            or not credentials
            or not secrets.compare_digest(token.encode(), credentials.credentials.encode())
        ):
            raise HTTPException(401, "Требуется служебный ключ Telegram")

    bot = [Depends(authorize_bot)]
    employee = Depends(authorize_employee)

    @router.post("/link-code", response_model=TelegramLinkCode)
    def issue(request: Request, response: Response, actor: Actor = employee) -> TelegramLinkCode:
        """Показать одноразовый код сотруднику после входа и проверки квоты."""
        if not settings.telegram_service_token.get_secret_value():
            raise HTTPException(404, "Интеграция Telegram отключена")
        runtime = request.app.state.runtime
        with runtime.budget.admit(actor):
            code = runtime.telegram_links.issue(actor)
        response.headers["Cache-Control"] = "no-store"
        return TelegramLinkCode(code=code, expires_in=LINK_TTL_SECONDS)

    @router.delete("/link", status_code=204)
    def revoke(request: Request, actor: Actor = employee) -> None:
        """Отключить активную привязку или отменить выданный код."""
        request.app.state.runtime.telegram_links.revoke(actor)

    @router.post("/bot/link", status_code=204, dependencies=bot)
    def link(payload: TelegramLinkInput, request: Request) -> None:
        """Активировать привязку для отправителя сообщения от Telegram."""
        request.app.state.runtime.telegram_links.redeem(payload.telegram_user_id, payload.code)

    @router.post("/bot/question", response_model=TelegramAnswer, dependencies=bot)
    def question(payload: TelegramQuestionInput, request: Request) -> TelegramAnswer:
        """Вернуть ответ и указатели на процитированные источники обращения."""
        runtime = request.app.state.runtime
        actor = runtime.telegram_links.actor(payload.telegram_user_id)
        case = runtime.cases.create(
            CaseInput(question=payload.question, intent="documentation"), actor=actor
        )
        runtime.telegram_links.require_same_actor(payload.telegram_user_id, actor)
        used = set(case["answer"].get("source_ids", ()))
        return TelegramAnswer(
            case_id=case["id"],
            text=case["answer"].get("text") or "Нужна проверка специалистом.",
            sources=[
                TelegramSource(index=index, title=source["title"])
                for index, source in enumerate(case["sources"])
                if source["source_id"] in used
            ],
        )

    @router.post("/bot/status", response_model=TelegramDelivery, dependencies=bot)
    def status(payload: TelegramStatusInput, request: Request) -> TelegramDelivery:
        """Прочитать статус с проверкой доступа и вернуть поле из списка допустимых."""
        runtime = request.app.state.runtime
        actor = runtime.telegram_links.actor(payload.telegram_user_id)
        with runtime.budget.admit(actor):
            result = runtime.notification_access.read(payload.notification_id, actor=actor)
        runtime.telegram_links.require_same_actor(payload.telegram_user_id, actor)
        status = result["status"]
        return TelegramDelivery(status=status if status in DELIVERY_STATUSES else "unknown")

    def drafts(request: Request) -> TelegramDrafts:
        """Открыть операции черновиков при явном включении внешнего канала."""
        if not settings.telegram_drafts_enabled:
            raise HTTPException(403, "Включите черновики Telegram в настройках Support Agent")
        return request.app.state.runtime.telegram_drafts

    draft_service = Depends(drafts)

    @router.post("/bot/drafts/menu", response_model=TelegramDraftMenu, dependencies=bot)
    def draft_menu(
        payload: DraftMenuInput, service: TelegramDrafts = draft_service
    ) -> TelegramDraftMenu:
        """Выпустить карточку выбора способа подготовки текста."""
        return service.menu(
            payload.telegram_user_id, str(payload.case_id) if payload.case_id else None
        )

    @router.post("/bot/drafts/show", response_model=TelegramDraftCard, dependencies=bot)
    def draft_show(
        payload: DraftShowInput, response: Response, service: TelegramDrafts = draft_service
    ) -> TelegramDraftCard:
        """Показать версию своего черновика и кнопку подтверждения."""
        response.headers["Cache-Control"] = "no-store"
        return service.show(payload.telegram_user_id, str(payload.draft_id))

    @router.post("/bot/drafts/bind", status_code=204, dependencies=bot)
    def draft_bind(payload: DraftBindInput, service: TelegramDrafts = draft_service) -> None:
        """Привязать карточку к сообщению после его отправки."""
        service.bind(payload.telegram_user_id, payload.control, payload.message_id)

    @router.post(
        "/bot/drafts/button",
        response_model=TelegramDraftPrompt | TelegramDraftResult,
        dependencies=bot,
    )
    def draft_button(
        payload: DraftButtonInput, response: Response, service: TelegramDrafts = draft_service
    ) -> TelegramDraftPrompt | TelegramDraftResult:
        """Открыть шаг ввода, изменить карточку или подтвердить показанную версию."""
        response.headers["Cache-Control"] = "no-store"
        try:
            return service.button(
                payload.telegram_user_id,
                payload.control,
                payload.message_id,
                payload.update_id,
                payload.action,
            )
        except TelegramDraftModelUnavailable:
            raise HTTPException(422, "Выберите ручной ввод текста") from None

    @router.post("/bot/drafts/reply", response_model=TelegramDraftCard, dependencies=bot)
    def draft_reply(
        payload: DraftReplyInput, response: Response, service: TelegramDrafts = draft_service
    ) -> TelegramDraftCard:
        """Сохранить введённые поля и показать актуальную карточку."""
        response.headers["Cache-Control"] = "no-store"
        try:
            return service.reply(
                payload.telegram_user_id, payload.message_id, payload.update_id, payload.text
            )
        except TelegramDraftInputError:
            raise HTTPException(422, "Проверьте формат ответа") from None
        except TelegramDraftModelUnavailable:
            raise HTTPException(503, "Не удалось подготовить текст моделью") from None

    return router
