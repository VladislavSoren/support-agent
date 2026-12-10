import asyncio
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from support_agent.access import LOCAL_ACTOR
from support_agent.api import create_app
from support_agent.domain import CaseInput, ResourceLimit


async def test_actual_body_limit_with_no_or_false_header(runtime_factory):
    runtime = runtime_factory()
    token = runtime.settings.api_token.get_secret_value()
    runtime.settings.http_body_limit = 1024
    app = create_app(runtime.settings, runtime)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            for provided in ({}, {"Content-Length": "10"}):

                async def large():
                    yield b" " * 1000
                    await asyncio.sleep(0)
                    yield b" " * 100

                response = await client.post(
                    "/api/cases",
                    content=large(),
                    headers={"Authorization": "Bearer " + token, **provided},
                )
                assert response.status_code == 413
                assert response.headers["X-Request-ID"]
            ordinary = await client.post(
                "/api/cases",
                json={"question": "Состояние SMS"},
                headers={"Authorization": "Bearer " + token},
            )
            assert ordinary.status_code == 201


def test_rate_window_and_slots_shared_between_runtimes(runtime_factory):
    first = runtime_factory()
    second = runtime_factory(settings=first.settings)
    first.settings.actor_parallelism = 1
    first.settings.actor_starts_per_minute = 2
    first.budget.clock = second.budget.clock = lambda: 60
    with pytest.raises(RuntimeError, match="synthetic"):
        with first.budget.admit(LOCAL_ACTOR):
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(second.cases.create, CaseInput(question="Новый вопрос"))
                with pytest.raises(ResourceLimit):
                    future.result(timeout=5)
            raise RuntimeError("synthetic")
    assert second.cases.create(CaseInput(question="Проверь доставку"))["status"] == "needs_input"
    with pytest.raises(ResourceLimit):
        first.cases.create(CaseInput(question="Лишнее обращение"))
    actors = first.audit.recent()
    assert {event["reason"] for event in actors} >= {"concurrency_limit", "rate_limit"}
    first.budget.clock = lambda: 120
    assert first.cases.create(CaseInput(question="Следующее окно"))["status"] == "needs_input"


async def test_invalid_request_does_not_echo_input(runtime_factory):
    runtime = runtime_factory()
    token = runtime.settings.api_token.get_secret_value()
    app = create_app(runtime.settings, runtime)
    secret = "SYNTH_SECRET_do_not_echo"
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            result = await client.post(
                "/api/cases",
                json={"question": "Вопрос", "intent": secret},
                headers={"Authorization": "Bearer " + token},
            )
    assert result.status_code == 422
    assert secret not in result.text
    assert "msg" in result.json()["detail"][0]
