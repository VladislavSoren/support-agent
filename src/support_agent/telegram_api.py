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

    return router
