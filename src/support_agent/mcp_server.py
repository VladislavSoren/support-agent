"""MCP stdio: те же прикладные операции, отправка через MCP недоступна."""

import logging
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP

from support_agent.config import Settings
from support_agent.runtime import Runtime
from support_agent.tools import NotificationInput, PrepareInput, SearchInput


def create_mcp(settings=None, runtime=None):
    settings = settings or Settings()
    holder = {"runtime": runtime}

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
        data = SearchInput(query=query, limit=limit)
        return holder["runtime"].knowledge.search(**data.model_dump())

    @server.tool()
    def get_notification_status(notification_id: str) -> dict:
        """Получить статус и историю уведомления через HTTP API."""
        data = NotificationInput(notification_id=notification_id)
        return holder["runtime"].notifications.get(data.notification_id)

    @server.tool()
    def prepare_notification(
        case_id: str,
        phone: str,
        text: str,
        strategy: str = "sms",
    ) -> dict:
        """Подготовить черновик. Отправка требует отдельного подтверждения сотрудника."""
        data = PrepareInput(case_id=case_id, phone=phone, text=text, strategy=strategy)
        return holder["runtime"].actions.prepare(**data.model_dump())

    return server


def main():
    # stdout belongs exclusively to the JSON-RPC transport.
    logging.basicConfig(level=logging.WARNING)
    create_mcp().run(transport="stdio")


if __name__ == "__main__":
    main()
