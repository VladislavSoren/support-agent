"""Локальная имитация транспорта, внешние сообщения не отправляются."""

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Local SMS simulator")


class DemoMessage(BaseModel):
    to: str
    text: str
    reference: str


@app.get("/health")
def health():
    return {"demo_mode": True}


@app.post("/send")
def send(payload: DemoMessage):
    if payload.text.startswith("DEMO_FAILED"):
        status = "failed"
    elif payload.text.startswith("DEMO_UNKNOWN"):
        status = "unknown"
    else:
        status = "sent"
    return {"id": payload.reference, "status": status, "simulated": True}
