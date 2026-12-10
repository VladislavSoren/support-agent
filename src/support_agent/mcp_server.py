"""MCP stdio: те же прикладные операции, отправка через MCP недоступна."""

import logging
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from support_agent.audit import correlate
from support_agent.config import Settings
from support_agent.domain import DomainError
from support_agent.runtime import Runtime
from support_agent.tools import NotificationInput, PrepareInput, SearchInput


class PublicToolError(ToolError):
    pass


class SupportMCP(FastMCP):
    async def call_tool(self, name, arguments):
        try:
            listed = (item for item in await self.list_tools() if item.name == name)
            public = next(listed, None)
            if public is None or set(arguments) - set(public.inputSchema.get("properties", {})):
                raise ToolError("Некорректные аргументы инструмента")
            return await super().call_tool(name, arguments)
        except PublicToolError:
            raise
        except Exception as error:
            if isinstance(error.__cause__, PublicToolError):
                raise error.__cause__ from None
            raise ToolError("Некорректный или недоступный инструмент") from None


def tool_result(runtime, actor, operation):
    """Ошибки не содержат входных аргументов и исключений зависимостей."""
    with correlate():
        try:
            with runtime.budget.admit(actor):
                return operation()
        except DomainError as error:
            raise PublicToolError(str(error)) from None
        except ValueError:
            raise PublicToolError("Некорректные аргументы инструмента") from None
        except Exception:
            logging.getLogger(__name__).warning("mcp_operation_failed")
            raise PublicToolError("Операция временно недоступна") from None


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

    server = SupportMCP(
        "support-agent",
        instructions="Помощник технической поддержки. Инструменты чтения и подготовки черновика. "
        "Для отправки сотрудник подтверждает действие в веб-интерфейсе.",
        lifespan=lifespan,
    )

    @server.tool()
    def search_knowledge(query: str, limit: int = 4) -> list[dict]:
        """Найти фрагменты базы знаний с источниками."""
        return tool_result(
            holder["runtime"],
            actor,
            lambda: holder["runtime"].knowledge.search(
                **SearchInput(query=query, limit=limit).model_dump(),
                actor=actor,
            ),
        )

    @server.tool()
    def get_notification_status(notification_id: str, case_id: str | None = None) -> dict:
        """Получить статус и историю уведомления через HTTP API."""
        return tool_result(
            holder["runtime"],
            actor,
            lambda: holder["runtime"].notification_access.read(
                NotificationInput(notification_id=notification_id).notification_id,
                actor=actor,
                case_id=case_id,
            ),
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
            holder["runtime"],
            actor,
            lambda: holder["runtime"].actions.prepare(
                **PrepareInput(
                    case_id=case_id, phone=phone, text=text, strategy=strategy
                ).model_dump(),
                actor=actor,
            ),
        )

    return server


def main():
    # stdout belongs exclusively to the JSON-RPC transport.
    logging.basicConfig(level=logging.WARNING)
    create_mcp().run(transport="stdio")


if __name__ == "__main__":
    main()
