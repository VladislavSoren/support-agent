import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from support_agent.domain import CaseInput


def result_data(result):
    if result.structuredContent is not None:
        content = result.structuredContent
        return content.get("result", content)
    return json.loads(result.content[0].text)


@pytest.fixture
def notification_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            body = json.dumps(
                {
                    "notification_id": "from-api",
                    "status": "unknown",
                    "reason": "sms_network_outcome_unknown",
                    "updated_at": 1796303482.0,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()
    server.server_close()
    thread.join()


async def test_real_mcp_discovery_search_and_preparation(runtime_factory, notification_server):
    runtime = runtime_factory()
    runtime.knowledge.ingest()
    case = runtime.cases.create(CaseInput(question="Нужна помощь с SMS"))
    env = {
        **os.environ,
        "SUPPORT_DATABASE_URL": runtime.settings.database_url,
        "SUPPORT_CHECKPOINT_PATH": str(runtime.settings.checkpoint_path),
        "SUPPORT_SOURCES_CONFIG": str(runtime.settings.sources_config),
        "SUPPORT_NOTIFICATION_POLICY_FILE": str(runtime.settings.notification_policy_file),
        "SUPPORT_KNOWLEDGE_DIR": str(runtime.settings.knowledge_dir),
        "SUPPORT_CHAT_PROVIDER": "demo",
        "SUPPORT_DEMO_MODE": "true",
        "SUPPORT_EMBEDDINGS_PROVIDER": "demo",
        "SUPPORT_EMBEDDINGS_BASE_URL": "demo://test",
        "SUPPORT_MIN_SIMILARITY": "0.05",
        "SUPPORT_NOTIFICATION_URL": notification_server[0],
        "SUPPORT_NOTIFICATION_TOKEN": "mcp-test-token",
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
            status = await session.call_tool(
                "get_notification_status",
                {
                    "notification_id": "from-api",
                },
            )
            assert not status.isError
            assert result_data(status)["status"] == "unknown"
            assert notification_server[1] == [
                ("/v1/notifications/from-api", "Bearer mcp-test-token"),
            ]
            orphan = await session.call_tool(
                "get_notification_status",
                {"notification_id": "private-1"},
            )
            assert orphan.isError
            forged_role = await session.call_tool(
                "get_notification_status",
                {"notification_id": "private-1", "actor_role": "specialist"},
            )
            assert forged_role.isError
            assert len(notification_server[1]) == 1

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


async def test_mcp_stdio_filters_specialist_sources_and_cases(runtime_factory):
    from support_agent.access import Actor

    runtime = runtime_factory()
    runtime.settings.sources_config.write_text(
        "sources:\n  - kind: files\n    name: instructions\n    access_role: specialist\n"
    )
    runtime.knowledge.ingest()
    case = runtime.cases.create(
        CaseInput(question="Найди инструкцию по SMS", intent="documentation"),
        actor=Actor("specialist-a", "specialist"),
    )
    assert case["sources"]
    env = {
        **os.environ,
        "SUPPORT_DATABASE_URL": runtime.settings.database_url,
        "SUPPORT_CHECKPOINT_PATH": str(runtime.settings.checkpoint_path),
        "SUPPORT_SOURCES_CONFIG": str(runtime.settings.sources_config),
        "SUPPORT_NOTIFICATION_POLICY_FILE": str(runtime.settings.notification_policy_file),
        "SUPPORT_KNOWLEDGE_DIR": str(runtime.settings.knowledge_dir),
        "SUPPORT_CHAT_PROVIDER": "demo",
        "SUPPORT_EMBEDDINGS_PROVIDER": "demo",
        "SUPPORT_EMBEDDINGS_BASE_URL": "demo://test",
        "SUPPORT_DEMO_MODE": "true",
        "SUPPORT_SEARCH_MODE": "bm25",
        "SUPPORT_EMPLOYEES": "[]",
        "SUPPORT_MCP_EMPLOYEE_ID": "local-operator",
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
            search = await session.call_tool("search_knowledge", {"query": "unknown SMS"})
            assert not search.isError
            assert result_data(search) == []
            draft = await session.call_tool(
                "prepare_notification",
                {"case_id": case["id"], "phone": "+79990000000", "text": "Ответ клиента"},
            )
            assert draft.isError
            assert "Обращение не найдено" in str(draft.content)
