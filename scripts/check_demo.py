"""Сквозной сценарий через запущенные HTTP API Support Agent и Dispatcher."""

import asyncio
import json
import os
import time
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def prepare_via_mcp(case_id, notification_id):
    server = StdioServerParameters(
        command="bash",
        args=[str(Path("scripts/run_demo_mcp.sh").resolve())],
        env={
            **{
                key: os.environ[key]
                for key in ("COMPOSE_PROJECT_NAME", "DEMO_ENV_FILE")
                if key in os.environ
            },
            "NOTIFICATION_REPOSITORY": os.getenv(
                "NOTIFICATION_REPOSITORY",
                "../notification-service",
            ),
        },
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert len(tools.tools) == 3
            search = await session.call_tool(
                "search_knowledge",
                {
                    "query": "Статус доставки unknown SMS",
                },
            )
            assert not search.isError
            status = await session.call_tool(
                "get_notification_status",
                {
                    "notification_id": notification_id,
                },
            )
            assert not status.isError
            prepared = await session.call_tool(
                "prepare_notification",
                {
                    "case_id": case_id,
                    "phone": "+79990000000",
                    "text": "По обращению подготовлен ответ",
                    "strategy": "sms",
                },
            )
            assert not prepared.isError
            content = prepared.structuredContent
            return content if content is not None else json.loads(prepared.content[0].text)


def main():
    base = os.getenv("DEMO_SUPPORT_URL", "http://127.0.0.1:8090")
    token = os.getenv("DEMO_SUPPORT_TOKEN", "local-demo-operator")
    with httpx.Client(
        base_url=base, headers={"Authorization": "Bearer " + token}, timeout=60
    ) as api:
        profile = api.get("/api/profile")
        profile.raise_for_status()
        assert profile.json()["demo_mode"], "Проверка допускается только в демонстрационном режиме"
        cases = api.get("/api/cases").json()
        assert cases, "Сначала запустите make demo"
        case_id = cases[0]["id"]
        case = api.get("/api/cases/" + case_id).json()
        assert case["notification"]["status"] in {"sent", "unknown", "failed"}
        assert case["sources"]
        foreign = api.post(
            "/api/cases",
            headers={"Authorization": "Bearer local-demo-other"},
            json={"question": "Проверь уведомление", "notification_id": case["notification_id"]},
        )
        assert foreign.status_code == 404
        draft = asyncio.run(prepare_via_mcp(case_id, case["notification_id"]))
        assert draft["status"] == "pending" and not draft["result"]
        assert api.get("/api/drafts/" + draft["id"] + "/delivery").status_code == 409
        path = "/api/drafts/" + draft["id"] + "/decision"
        revised = api.patch(
            "/api/drafts/" + draft["id"],
            json={
                "version": 1,
                "phone": draft["payload"]["phone"],
                "text": "Проверенный ответ по обращению",
                "strategy": draft["payload"]["strategy"],
            },
        )
        revised.raise_for_status()
        version = revised.json()["version"]
        assert version == 2
        assert api.post(path, json={"version": 1, "approved": True}).status_code == 409
        first = api.post(path, json={"version": version, "approved": True})
        first.raise_for_status()
        first = first.json()
        second = api.post(path, json={"version": version, "approved": True})
        second.raise_for_status()
        assert first["result"]["notification_id"] == second.json()["result"]["notification_id"]
        deadline = time.monotonic() + 30
        result = {}
        while time.monotonic() < deadline:
            delivery = api.get(f"/api/drafts/{draft['id']}/delivery")
            delivery.raise_for_status()
            result = delivery.json()
            if result.get("status") == "sent":
                break
            time.sleep(0.5)
        assert result["status"] == "sent"
        print(
            json.dumps(
                {
                    "result": "passed",
                    "source_count": len(case["sources"]),
                    "same_operation_after_repeated_confirmation": True,
                    "stale_draft_confirmation_rejected": True,
                    "dispatcher_status": "sent",
                    "transport": "local-simulator",
                    "mcp_to_http_approval": True,
                    "foreign_notification_denied": True,
                    "delivery_unavailable_before_approval": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
