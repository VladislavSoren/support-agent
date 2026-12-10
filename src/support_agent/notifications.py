from datetime import datetime
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from support_agent.context import deadline_remaining
from support_agent.domain import Conflict, DependencyUnavailable, NotFound


class DeliveryAttempt(BaseModel):
    model_config = ConfigDict(extra="ignore")
    provider: str
    operation: str
    status: str
    reason: str | None = None


class NotificationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    notification_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    status: str
    reason: str | None = None
    provider: str | None = None
    updated_at: datetime | None = None
    attempts: list[DeliveryAttempt] = Field(default_factory=list, max_length=200)


class NotificationClient:
    def __init__(self, base_url: str, token: str, timeout=10, transport=None):
        self.timeout = timeout
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers={"Authorization": "Bearer " + token},
            transport=transport,
            follow_redirects=False,
        )

    def close(self):
        self.client.close()

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            remaining = deadline_remaining()
            if remaining is not None:
                kwargs["timeout"] = min(remaining, self.timeout)
            response = self.client.request(method, path, **kwargs)
            if response.status_code == 404:
                raise NotFound("Уведомление не найдено, проверьте идентификатор")
            if response.status_code == 409:
                raise Conflict("Ключ уведомления уже связан с другим содержимым")
            response.raise_for_status()
            if len(response.content) > 1024 * 1024:
                raise ValueError("Ответ API превышает допустимый размер")
            return NotificationResult.model_validate(response.json()).model_dump(mode="json")
        except (httpx.HTTPError, ValueError) as error:
            raise DependencyUnavailable(
                "API уведомлений недоступен или вернул неверный ответ"
            ) from error

    def get(self, notification_id: str) -> dict:
        if not notification_id or len(notification_id) > 128:
            raise ValueError("Некорректный идентификатор уведомления")
        return self._request("GET", "/v1/notifications/" + quote(notification_id, safe=""))

    def send(self, payload: dict, request_key: str) -> dict:
        return self._request(
            "POST",
            "/v1/notifications",
            json=payload,
            headers={"Idempotency-Key": request_key},
        )
