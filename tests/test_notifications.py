import json

import httpx
import pytest

from support_agent.domain import Conflict, DependencyUnavailable, NotFound
from support_agent.notifications import NotificationClient


def test_http_client_validates_response_and_preserves_idempotency():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            202,
            json={
                "notification_id": "abc",
                "status": "queued",
                "phone": "must-not-be-returned",
            },
        )

    client = NotificationClient(
        "http://notification.test", "secret", transport=httpx.MockTransport(handle)
    )
    result = client.send({"phone": "+79990000000", "text": "Ответ готов"}, "stable-key")
    assert result["status"] == "queued"
    assert "phone" not in result
    assert requests[0].headers["Idempotency-Key"] == "stable-key"
    assert requests[0].headers["Authorization"] == "Bearer secret"
    assert json.loads(requests[0].content)["text"] == "Ответ готов"
    client.close()


@pytest.mark.parametrize(
    "status, error",
    [
        (404, NotFound),
        (409, Conflict),
        (401, DependencyUnavailable),
        (500, DependencyUnavailable),
        (302, DependencyUnavailable),
    ],
)
def test_http_errors_are_explicit(status, error):
    client = NotificationClient(
        "http://test",
        "secret",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status, json={"message": "internal-data"}),
        ),
    )
    with pytest.raises(error) as exc:
        client.get("abc")
    assert "internal-data" not in str(exc.value)
    assert "secret" not in str(exc.value)
    client.close()


def test_network_timeout_is_unknown_to_caller():
    def handle(request):
        raise httpx.ReadTimeout("sensitive internal URL", request=request)

    client = NotificationClient("http://test", "secret", transport=httpx.MockTransport(handle))
    with pytest.raises(DependencyUnavailable) as exc:
        client.get("abc")
    assert "sensitive" not in str(exc.value)
    client.close()


def test_dispatcher_unix_timestamp_is_normalized():
    client = NotificationClient(
        "http://test",
        "secret",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "notification_id": "abc",
                    "status": "sent",
                    "updated_at": 1796303482.2813323,
                },
            ),
        ),
    )
    result = client.get("abc")
    assert result["updated_at"].startswith("2026-12-03T")
    client.close()
