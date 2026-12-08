"""Ограничение данных для модели при отсутствии её точного токенизатора."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

from langchain_core.messages import message_to_dict

_deadline = ContextVar("tool_deadline", default=None)


@contextmanager
def tool_deadline(deadline):
    active = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(active)


def deadline_remaining():
    current = _deadline.get()
    return None if current is None else max(0.001, current - monotonic())


def as_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate(value) -> int:
    # Conservative approximation for UTF-8, excluding provider-side chat templates.
    return len(as_json(value).encode())


def clip(text: str, size: int, *, tail=False) -> str:
    if size <= 0:
        return ""
    encoded = text.encode()
    clipped = encoded[-size:] if tail else encoded[:size]
    return clipped.decode(errors="ignore")


def message_cost(messages) -> int:
    return estimate([message_to_dict(message) for message in messages])


def notification_context(notification: dict) -> dict:
    fields = ("notification_id", "status", "reason", "provider", "updated_at")
    snapshot = {
        key: clip(str(notification[key]), 256)
        for key in fields
        if notification.get(key) is not None
    }
    if notification.get("attempts"):
        snapshot["attempts"] = [
            {key: clip(str(value), 128) for key, value in row.items() if value is not None}
            for row in notification["attempts"][-4:]
        ]
    return snapshot


def evidence(question, notification, sources, budget):
    payload = {"question": clip(question, min(1600, budget // 3), tail=True), "sources": []}
    status = notification_context(notification)
    if status:
        payload["notification"] = status
        if estimate(payload) > budget // 2:
            status.pop("attempts", None)
    for hit in sources:
        row = {"source_id": hit["source_id"], "text": ""}
        available = budget - estimate(payload) - estimate(row) - 8
        if available < 96:
            continue
        row["text"] = clip(hit["text"], min(1000, available))
        payload["sources"].append(row)
        if estimate(payload) > budget:
            payload["sources"].pop()
    return payload
