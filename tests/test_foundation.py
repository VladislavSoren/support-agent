from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from support_agent.config import Settings
from support_agent.db import Base, make_database


def test_settings_separate_chat_and_index():
    first = Settings(_env_file=None)
    changed = first.model_copy(update={"chat_model": "other-chat"})
    assert changed.embedding_signature == first.embedding_signature
    changed = first.model_copy(update={"embeddings_model": "other-embeddings"})
    assert changed.embedding_signature != first.embedding_signature


def test_demo_requires_explicit_flag():
    import pytest

    with pytest.raises(ValueError, match="DEMO_MODE"):
        Settings(_env_file=None, chat_provider="demo")


def test_migration_roundtrip(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path}/migration.sqlite"
    monkeypatch.setenv("SUPPORT_DATABASE_URL", url)
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    engine, _ = make_database(url)
    assert set(Base.metadata.tables).issubset(inspect(engine).get_table_names())
    command.downgrade(config, "base")
    assert "support_cases" not in inspect(engine).get_table_names()
    engine.dispose()
