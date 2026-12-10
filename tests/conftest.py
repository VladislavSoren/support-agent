import httpx
import pytest
from sqlalchemy import text

from support_agent.config import Settings
from support_agent.db import Base, make_database
from support_agent.notifications import NotificationClient
from support_agent.runtime import Runtime


@pytest.fixture
def runtime_factory(tmp_path):
    policy = tmp_path / "notification-policy.yaml"
    policy.write_text(
        'version: fixture-v1\nareas:\n  - id: local\n    employees: [local-operator]\n    notifications: [notification-1, test-42, from-api, missing]\n    recipients: ["+79991234567", "+79990000000", "+79990000001"]\n  - id: specialist\n    employees: [alice, specialist-a]\n    notifications: [private-1]\n    recipients: ["+79990001234"]\n'
    )
    runtimes = []
    counter = 0

    def factory(*, transport=None, chat=None, settings=None):
        nonlocal counter
        counter += 1
        directory = tmp_path / str(counter)
        directory.mkdir()
        files = directory / "knowledge"
        files.mkdir()
        (files / "delivery.md").write_text(
            "Доставка уведомлений и SMS. Статус unknown означает неизвестный результат "
            "отправки. При сетевом сбое нельзя определить доставку. Не повторяйте SMS автоматически.\n"
            "Статус sent означает принятие провайдером. delivered означает подтверждение доставки.",
        )
        config = directory / "sources.yaml"
        config.write_text("sources:\n  - kind: files\n    name: instructions\n")
        settings = settings or Settings(
            _env_file=None,
            database_url=f"sqlite:///{directory}/app.sqlite",
            checkpoint_path=directory / "checkpoints.sqlite",
            sources_config=config,
            knowledge_dir=files,
            chat_provider="demo",
            embeddings_provider="demo",
            embeddings_base_url="demo://test",
            demo_mode=True,
            min_similarity=0.05,
        )
        if settings.notification_policy_file is None:
            settings.notification_policy_file = policy
        engine, _ = make_database(settings.database_url)
        Base.metadata.create_all(engine)
        with engine.begin() as db:
            db.execute(text("CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(32))"))
            if not db.execute(text("SELECT version_num FROM alembic_version")).first():
                db.execute(text("INSERT INTO alembic_version VALUES ('0003')"))
        engine.dispose()
        transport = transport or httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "notification_id": request.url.path.rsplit("/", 1)[-1]
                    if request.method == "GET"
                    else "notification-1",
                    "status": "unknown",
                    "reason": "sms_network_outcome_unknown",
                    "attempts": [],
                },
            )
        )
        runtime = Runtime(
            settings,
            chat=chat,
            notifications=NotificationClient(
                "http://notifications.test",
                "test-token",
                transport=transport,
            ),
        )
        runtime.__enter__()
        runtimes.append(runtime)
        return runtime

    yield factory
    for runtime in reversed(runtimes):
        runtime.__exit__(None, None, None)
