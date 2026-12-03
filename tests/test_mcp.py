import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from support_agent.domain import CaseInput


def result_data(result):
    if result.structuredContent is not None:
        content = result.structuredContent
        return content.get("result", content)
    return json.loads(result.content[0].text)


async def test_real_mcp_discovery_search_and_preparation(runtime_factory):
    runtime = runtime_factory()
    runtime.knowledge.ingest()
    case = runtime.cases.create(CaseInput(question="Нужна помощь с SMS"))
    env = {
        **os.environ,
        "SUPPORT_DATABASE_URL": runtime.settings.database_url,
        "SUPPORT_CHECKPOINT_PATH": str(runtime.settings.checkpoint_path),
        "SUPPORT_SOURCES_CONFIG": str(runtime.settings.sources_config),
        "SUPPORT_KNOWLEDGE_DIR": str(runtime.settings.knowledge_dir),
        "SUPPORT_CHAT_PROVIDER": "demo",
        "SUPPORT_DEMO_MODE": "true",
        "SUPPORT_EMBEDDINGS_PROVIDER": "demo",
        "SUPPORT_EMBEDDINGS_BASE_URL": "demo://test",
        "SUPPORT_MIN_SIMILARITY": "0.05",
    }
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "support_agent.mcp_server"],
        env=env,
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            discovered = await session.list_tools()
            assert {tool.name for tool in discovered.tools} == {
                "search_knowledge",
                "get_notification_status",
                "prepare_notification",
            }
            search = await session.call_tool("search_knowledge", {"query": "unknown SMS доставка"})
            assert not search.isError
            assert result_data(search)[0]["source_id"] == "instructions:delivery.md"
            prepared = await session.call_tool(
                "prepare_notification",
                {
                    "case_id": case["id"],
                    "phone": "+79991234567",
                    "text": "Ответ готов",
                },
            )
            assert not prepared.isError
            draft = result_data(prepared)
            assert draft["status"] == "pending"
            assert runtime.actions.get(draft["id"])["status"] == "pending"
            invalid = await session.call_tool("search_knowledge", {"query": "SMS", "limit": 100})
            assert invalid.isError
            unavailable = await session.call_tool(
                "send_notification",
                {
                    "phone": "+79991234567",
                    "text": "Обход подтверждения",
                },
            )
            assert unavailable.isError
