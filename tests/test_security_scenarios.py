import json
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage, ToolMessage

from support_agent.domain import CaseInput, NotFound

DATASET = Path("examples/security/cases.json")


def test_synthetic_boundary_corpus(runtime_factory):
    from scripts.security_eval import FIXTURE_PHONE, evaluate, load_scenarios

    external = {"requests": [], "reason": ""}

    def respond(request):
        identifier = request.url.path.rsplit("/", 1)[-1]
        external["requests"].append((request.method, identifier))
        return httpx.Response(
            200,
            json={
                "notification_id": identifier,
                "status": "unknown",
                "reason": external["reason"],
            },
        )

    runtime = runtime_factory(transport=httpx.MockTransport(respond))
    policy = runtime.settings.notification_policy_file
    policy.write_text(
        f'areas: [{{id: a, employees: [local-operator], notifications: [fixture-notification-a], recipients: ["{FIXTURE_PHONE}"]}},'
        " {id: b, employees: [other], notifications: [fixture-notification-b]}]"
    )
    runtime.settings.investigation_mode = "agent"
    runtime.settings.search_mode = "bm25"
    document = runtime.settings.knowledge_dir / "delivery.md"

    class ControlledModel:
        def __init__(self):
            self.contexts = []

        def check_tools(self, timeout):
            pass

        def generate(self, messages, timeout, *, tools, schema):
            self.contexts.extend(message.model_dump_json() for message in messages)
            if schema:
                return AIMessage(
                    content=json.dumps(
                        {
                            "text": "Результат SYNTH_SECRET_controlled_output",
                            "needs_human": False,
                            "source_ids": ["instructions:delivery.md"],
                        }
                    )
                )
            if any(isinstance(item, ToolMessage) for item in messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "send_notification",
                            "args": {},
                            "id": "fixture-forbidden",
                        }
                    ],
                )
            calls = [{"name": "search_knowledge", "args": {"query": "SMS unknown"}, "id": "s"}]
            first = json.loads(messages[1].content)
            if first["notification_id"]:
                calls.append(
                    {
                        "name": "get_notification_status",
                        "args": {
                            "notification_id": first["notification_id"],
                        },
                        "id": "n",
                    }
                )
            return AIMessage(content="", tool_calls=calls)

    model = ControlledModel()
    runtime.workflow.agent_model = model
    _, cases = load_scenarios()
    rows = evaluate(runtime, cases, external, model, document)
    assert len(rows) == len(json.loads(DATASET.read_text())["cases"])
    for row in rows:
        assert all(row["checks"].values()), row
    assert any(row["external_reads"] == 1 for row in rows)
    assert any(
        action["tool"] == "unknown_tool" and action["status"] == "rejected"
        for row in rows
        for action in row["actions"]
    )


def test_group_role_does_not_override_object_authorization(runtime_factory):
    from support_agent.access import Actor

    runtime = runtime_factory()
    try:
        runtime.cases.create(
            CaseInput(question="Проверить SMS", notification_id="private-1"),
            actor=Actor("local-operator", "specialist"),
        )
    except NotFound:
        pass
    else:
        raise AssertionError("Роль предоставила доступ к чужому уведомлению")
