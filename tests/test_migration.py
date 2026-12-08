from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from support_agent.access import Actor
from support_agent.domain import NotFound


def test_old_cases_survive_migration_and_remain_scoped(tmp_path, monkeypatch, runtime_factory):
    import pytest

    url = "sqlite:///" + str(tmp_path / "legacy.db")
    monkeypatch.setenv("SUPPORT_DATABASE_URL", url)
    config = Config("alembic.ini")
    command.upgrade(config, "0001")
    engine = create_engine(url)
    with engine.begin() as db:
        db.execute(
            text(
                "INSERT INTO support_cases "
                "(id, question, intent, status, answer, sources, notification, created_at) "
                "VALUES ('old-case', 'Вопрос', 'general', 'open', '{}', '[]', '{}', CURRENT_TIMESTAMP)"
            )
        )
    engine.dispose()
    command.upgrade(config, "head")
    old = runtime_factory()
    settings = old.settings.model_copy(update={"database_url": url})
    migrated = runtime_factory(settings=settings)
    assert migrated.ready()["status"] == "ready"
    assert migrated.cases.get("old-case")["question"] == "Вопрос"
    with pytest.raises(NotFound):
        migrated.cases.get("old-case", actor=Actor("another"))
