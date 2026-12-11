import json

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from prometheus_client.parser import text_string_to_metric_families

from support_agent.api import create_app
from support_agent.metrics import InvestigationMetrics


def test_metrics_on_private_listener_for_authenticated_run(runtime_factory):
    class Model:
        def invoke(self, messages):
            context = json.loads(messages[-1].content)
            return AIMessage(
                content=json.dumps(
                    {"text": "Ответ", "source_ids": [context["sources"][0]["source_id"]]}
                ),
                usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
            )

    runtime = runtime_factory(chat=Model())
    runtime.knowledge.ingest()
    runtime.metrics = runtime.cases.metrics = InvestigationMetrics("workflow")
    headers = {"Authorization": "Bearer local-development-change-me"}
    with (
        runtime.metrics.serve("127.0.0.1", 0) as port,
        TestClient(create_app(runtime.settings, runtime)) as client,
    ):
        response = client.post(
            "/api/cases",
            json={"question": "Какие статусы доставки SMS? actor-xyz", "intent": "documentation"},
            headers=headers,
        )
        assert response.status_code == 201
        case = response.json()
        unauthorized = client.get(f"/api/cases/{case['id']}")
        assert unauthorized.status_code == 401
        scraped = httpx.get(f"http://127.0.0.1:{port}/metrics").raise_for_status().text

    samples = [
        sample for metric in text_string_to_metric_families(scraped) for sample in metric.samples
    ]
    assert any(
        s.name == "support_agent_investigations_total"
        and s.labels["outcome"] == "answered"
        and s.value == 1
        for s in samples
    )
    assert any(
        s.name == "support_agent_investigation_tokens_total"
        and s.labels["direction"] == "input"
        and s.value == 30
        for s in samples
    )
    assert any(
        s.name == "support_agent_http_api_responses_total"
        and s.labels["status_class"] == "4xx"
        and s.value == 1
        for s in samples
    )
    assert case["events"][-1]["details"]["reason"] == "completed"
    for private in (
        case["id"],
        "actor-xyz",
        "local-development-change-me",
        "instructions:delivery.md",
    ):
        assert private not in scraped


def test_dependency_failure_has_fixed_reason_without_details(runtime_factory):
    runtime = runtime_factory(transport=httpx.MockTransport(lambda request: httpx.Response(503)))
    runtime.metrics = runtime.cases.metrics = InvestigationMetrics("workflow")
    headers = {"Authorization": "Bearer local-development-change-me"}
    with TestClient(create_app(runtime.settings, runtime)) as client:
        case = client.post(
            "/api/cases",
            json={"question": "Уточни статус доставки", "notification_id": "from-api"},
            headers=headers,
        ).json()
    assert case["status"] == "escalated"
    assert case["events"][-1]["details"]["reason"] == "dependency"
    assert (
        runtime.metrics.registry.get_sample_value(
            "support_agent_investigations_total",
            {"mode": "workflow", "outcome": "escalated", "reason": "dependency"},
        )
        == 1
    )
