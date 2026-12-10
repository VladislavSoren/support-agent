from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DomainError(Exception):
    """Предсказуемая ошибка операции, допустимая для клиента."""


class NotFound(DomainError):
    pass


class ResourceLimit(DomainError):
    pass


class Conflict(DomainError):
    pass


class DependencyUnavailable(DomainError):
    pass


class IndexMismatch(Conflict):
    pass


class CaseStatus(StrEnum):
    OPEN = "open"
    NEEDS_INPUT = "needs_input"
    ANSWERED = "answered"
    ESCALATED = "escalated"


class SourceHit(BaseModel):
    source_id: str
    title: str
    locator: str
    text: str
    score: float
    index_generation: str | None = None
    document_sha256: str | None = None
    search_mode: str | None = None
    search_degradation: str | None = None
    reranker_score: float | None = None


class Answer(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    source_ids: list[str] = Field(default_factory=list, max_length=10)
    needs_human: bool = False


class CaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=4000)
    notification_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    intent: Literal["documentation", "investigation", "general"] = "investigation"

    @field_validator("question")
    @classmethod
    def meaningful_question(cls, value):
        if len(value.strip()) < 3:
            raise ValueError("Введите вопрос из трёх или более символов")
        return value.strip()


class MessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4000)
    notification_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    @field_validator("text")
    @classmethod
    def meaningful_message(cls, value):
        if not value.strip():
            raise ValueError("Введите уточнение")
        return value.strip()


class DraftInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    phone: str = Field(pattern=r"^\+?[1-9][0-9]{7,14}$")
    text: str = Field(min_length=1, max_length=2000)
    strategy: Literal["sms", "push", "push_first"] = "sms"

    @field_validator("text")
    @classmethod
    def validate_notification_text(cls, value):
        if not value.strip() or len(value.encode("utf-8")) > 3000:
            raise ValueError("Текст должен содержать от 1 до 3000 байт UTF-8")
        return value

    @field_validator("phone")
    @classmethod
    def canonical_phone(cls, value):
        return "+" + value.lstrip("+")


class DecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=1)
    approved: bool
