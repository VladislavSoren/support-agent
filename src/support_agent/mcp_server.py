"""MCP stdio: те же прикладные операции, отправка через MCP недоступна."""

import logging
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from support_agent.config import Settings
from support_agent.domain import DomainError
from support_agent.runtime import Runtime
from support_agent.tools import NotificationInput, PrepareInput, SearchInput


def tool_result(operation):
    """Не раскрывать параметры запросов и внутренние исключения в MCP-ошибках."""
    try:
        return operation()
    except DomainError as error:
        raise ToolError(str(error)) from None
    except ValueError:
        raise ToolError("Некорректные аргументы инструмента") from None
    except Exception:
        logging.getLogger(__name__).warning("mcp_operation_failed")
        raise ToolError("Операция временно недоступна") from None


def create_mcp(settings=None, runtime=None):
    settings = settings or Settings()
    holder = {"runtime": runtime}
    actor = settings.mcp_actor

    @asynccontextmanager
    async def lifespan(server):
        if runtime is not None:
            yield {}
        else:
            with Runtime(settings) as active:
                holder["runtime"] = active
                yield {}
                holder["runtime"] = None

    server = FastMCP(
        "support-agent",
        instructions="Помощник технической поддержки. Инструменты чтения и подготовки черновика. "
        "Для отправки сотрудник подтверждает действие в веб-интерфейсе.",
        lifespan=lifespan,
    )

    @server.tool()
    def search_knowledge(query: str, limit: int = 4) -> list[dict]:
        """Найти фрагменты базы знаний с источниками."""
        return tool_result(
            lambda: holder["runtime"].knowledge.search(
                **SearchInput(query=query, limit=limit).model_dump(),
                actor=actor,
            )
        )

    @server.tool()
    def get_notification_status(notification_id: str, case_id: str | None = None) -> dict:
        """Получить статус и историю уведомления через HTTP API."""
        return tool_result(
            lambda: holder["runtime"].notification_access.read(
                NotificationInput(notification_id=notification_id).notification_id,
                actor=actor,
                case_id=case_id,
            )
        )

    @server.tool()
    def prepare_notification(
        case_id: str,
        phone: str,
        text: str,
        strategy: str = "sms",
    ) -> dict:
        """Подготовить черновик. Отправка требует отдельного подтверждения сотрудника."""
        return tool_result(
            lambda: holder["runtime"].actions.prepare(
                **PrepareInput(
                    case_id=case_id, phone=phone, text=text, strategy=strategy
                ).model_dump(),
                actor=actor,
            )
        )

    return server


def main():
    # stdout belongs exclusively to the JSON-RPC transport.
    logging.basicConfig(level=logging.WARNING)
    create_mcp().run(transport="stdio")


if __name__ == "__main__":
    main()
