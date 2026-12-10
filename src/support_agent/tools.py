from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from support_agent.access import LOCAL_ACTOR
from support_agent.domain import DraftInput


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=4, ge=1, le=10)


class NotificationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    notification_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")


class PrepareInput(DraftInput):
    case_id: str = Field(min_length=1, max_length=36)


def build_tools(knowledge, notifications, actions):
    return {
        "search_knowledge": StructuredTool.from_function(
            knowledge.search,
            name="search_knowledge",
            description="Найти инструкции в базе знаний и вернуть фрагменты с источниками",
            args_schema=SearchInput,
        ),
        "get_notification_status": StructuredTool.from_function(
            lambda notification_id: notifications.read(notification_id, actor=LOCAL_ACTOR),
            name="get_notification_status",
            description="Прочитать фактический статус и историю уведомления через API",
            args_schema=NotificationInput,
        ),
        "prepare_notification": StructuredTool.from_function(
            actions.prepare,
            name="prepare_notification",
            description="Создать черновик уведомления. Отправка требует подтверждения сотрудника",
            args_schema=PrepareInput,
        ),
    }
