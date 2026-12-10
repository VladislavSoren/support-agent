import argparse
import json
import logging
import time

from alembic import command
from alembic.config import Config
from sqlalchemy import select

from support_agent.access import LOCAL_ACTOR
from support_agent.config import Settings
from support_agent.db import Case
from support_agent.domain import CaseInput, DomainError
from support_agent.runtime import Runtime


def seed_demo(runtime):
    if not runtime.settings.demo_mode:
        raise ValueError("seed-demo доступен только при SUPPORT_DEMO_MODE=true")
    from urllib.parse import urlparse

    if urlparse(runtime.settings.notification_url).hostname not in {
        "127.0.0.1",
        "localhost",
        "dispatcher",
    }:
        raise ValueError("Демонстрация требует локальный Dispatcher")
    results = []
    area = runtime.notification_access.require_recipient("+79990000000", LOCAL_ACTOR)
    for name, marker in [
        ("sent", "DEMO_SENT"),
        ("unknown", "DEMO_UNKNOWN"),
        ("failed", "DEMO_FAILED"),
    ]:
        result = runtime.notifications.send(
            {
                "phone": "+79990000000",
                "text": marker,
                "strategy": "sms",
                "route": "priority",
            },
            "support-demo-fixture-" + name + "-v1",
        )
        notification_id = result["notification_id"]
        with runtime.sessions.begin() as db:
            runtime.notification_access.bind_confirmed(db, notification_id, area)
        deadline = time.monotonic() + 45
        while result["status"] == "queued" and time.monotonic() < deadline:
            time.sleep(0.3)
            result = runtime.notification_access.read(notification_id, actor=LOCAL_ACTOR)
        with runtime.sessions() as db:
            existing = db.scalar(select(Case).where(Case.notification_id == notification_id))
            existing_id = existing.id if existing else None
        case = (
            runtime.cases.run(existing_id)
            if existing_id
            else runtime.cases.create(
                CaseInput(
                    question="Клиент не получил SMS. Проверь статус доставки и подготовь ответ",
                    notification_id=notification_id,
                )
            )
        )
        results.append(
            {"scenario": name, "notification_id": notification_id, "case_id": case["id"]}
        )
    return results


def run():
    parser = argparse.ArgumentParser(description="Support Agent")
    parser.add_argument(
        "command", choices=["migrate", "ingest", "seed-demo", "check-models", "security-audit"]
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.command == "migrate":
        command.upgrade(Config("alembic.ini"), "head")
        return
    with Runtime(Settings()) as runtime:
        if args.command == "ingest":
            result = runtime.knowledge.ingest()
        elif args.command == "seed-demo":
            result = seed_demo(runtime)
        elif args.command == "security-audit":
            result = runtime.audit.recent()
        else:
            if "demo" in (
                runtime.settings.chat_provider,
                runtime.settings.embeddings_provider,
            ):
                raise ValueError(
                    "check-models требует настоящие модели, выберите Ollama или Yandex"
                )
            vector = runtime.knowledge.embeddings.embed_query("Проверка модели")
            from langchain_core.messages import HumanMessage

            response = runtime.chat.invoke([HumanMessage(content="Ответь одним словом: готово")])
            if runtime.settings.investigation_mode != "workflow":
                runtime.agent_model.check_tools(runtime.settings.model_timeout)
            result = {
                "investigation_mode": runtime.settings.investigation_mode,
                "chat_provider": runtime.settings.chat_provider,
                "embeddings_provider": runtime.settings.embeddings_provider,
                "embedding_dimension": len(vector),
                "chat_response_received": bool(response.content),
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    try:
        run()
    except DomainError as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        logging.getLogger(__name__).error("command_failed type=%s", type(error).__name__)
        raise SystemExit(
            "Команда не выполнена. Проверьте настройки и доступность источников и моделей"
        ) from None


if __name__ == "__main__":
    main()
