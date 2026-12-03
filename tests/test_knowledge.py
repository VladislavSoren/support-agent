from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from support_agent.config import Settings
from support_agent.db import Base, make_database
from support_agent.domain import IndexMismatch
from support_agent.knowledge import DatabaseLoader, KnowledgeService, SourceConfig
from support_agent.models import DemoEmbeddings


@pytest.fixture
def runtime_factory(tmp_path):
    resources = []

    def factory():
        directory = tmp_path / str(len(resources))
        directory.mkdir()
        files = directory / "knowledge"
        files.mkdir()
        (files / "delivery.md").write_text(
            "Доставка уведомлений и SMS. Статус unknown означает неизвестный результат "
            "отправки. При сетевом сбое нельзя определить доставку.",
        )
        config = directory / "sources.yaml"
        config.write_text("sources:\n  - kind: files\n    name: instructions\n")
        settings = Settings(
            _env_file=None,
            database_url=f"sqlite:///{directory}/knowledge.sqlite",
            sources_config=config,
            knowledge_dir=files,
            demo_mode=True,
            embeddings_provider="demo",
            min_similarity=0.05,
        )
        engine, sessions = make_database(settings.database_url)
        Base.metadata.create_all(engine)
        resources.append(engine)
        return SimpleNamespace(
            settings=settings, knowledge=KnowledgeService(settings, sessions, DemoEmbeddings())
        )

    yield factory
    for engine in resources:
        engine.dispose()


def test_search_retains_source_and_locator(runtime_factory):
    runtime = runtime_factory()
    runtime.knowledge.ingest()
    hits = runtime.knowledge.search("Статус unknown доставка SMS")
    assert hits[0]["source_id"] == "instructions:delivery.md"
    assert hits[0]["locator"] == "delivery.md"
    assert "неизвестный результат" in hits[0]["text"]


def test_reindex_replaces_changed_and_deleted_sources(runtime_factory):
    runtime = runtime_factory()
    root = runtime.settings.knowledge_dir
    (root / "extra.txt").write_text("Идемпотентность означает повтор одного запроса")
    assert runtime.knowledge.ingest()["documents"] == 2
    (root / "extra.txt").unlink()
    (root / "delivery.md").write_text("Обновлённая инструкция: отправка уведомления")
    assert runtime.knowledge.ingest()["documents"] == 1
    hits = runtime.knowledge.search("Обновлённая инструкция отправка уведомления")
    assert len(hits) == 1
    assert "Обновлённая" in hits[0]["text"]


def test_failed_reindex_keeps_previous_generation(runtime_factory, monkeypatch):
    runtime = runtime_factory()
    runtime.knowledge.ingest()
    monkeypatch.setattr(
        runtime.knowledge.embeddings, "embed_documents", lambda texts: [[float("nan")]] * len(texts)
    )
    with pytest.raises(ValueError):
        runtime.knowledge.ingest()
    assert runtime.knowledge.search("unknown доставка SMS")


def test_model_signature_and_dimension_changes_require_reindex(runtime_factory, monkeypatch):
    runtime = runtime_factory()
    runtime.knowledge.ingest()
    original = runtime.settings.embeddings_model
    runtime.settings.embeddings_model = "different"
    with pytest.raises(IndexMismatch):
        runtime.knowledge.search("доставка SMS")
    runtime.settings.embeddings_model = original
    monkeypatch.setattr(runtime.knowledge.embeddings, "embed_query", lambda query: [1.0])
    with pytest.raises(IndexMismatch, match="Размерность"):
        runtime.knowledge.search("доставка SMS")


def test_empty_index_is_valid(runtime_factory):
    runtime = runtime_factory()
    assert runtime.knowledge.search("неизвестный запрос") == []
    (runtime.settings.knowledge_dir / "delivery.md").unlink()
    assert runtime.knowledge.ingest()["chunks"] == 0
    assert runtime.knowledge.search("отправка") == []


def test_ingestion_rejects_symlink_escape(runtime_factory, tmp_path):
    runtime = runtime_factory()
    outside = tmp_path / "outside.txt"
    outside.write_text("секрет")
    (runtime.settings.knowledge_dir / "link.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="ссылка"):
        runtime.knowledge.ingest()


def test_database_loader_reads_configured_columns(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/source.sqlite")
    with engine.begin() as db:
        db.execute(text("CREATE TABLE articles(id INTEGER, title TEXT, body TEXT)"))
        db.execute(text("INSERT INTO articles VALUES (7, 'Инструкция', 'Проверка статуса')"))
    loader = DatabaseLoader(
        str(engine.url),
        SourceConfig(
            kind="database",
            name="regulations",
            table="articles",
        ),
    )
    documents = loader.load()
    assert documents[0].metadata["source_id"] == "regulations:7"
    assert documents[0].page_content == "Проверка статуса"
    engine.dispose()


def test_database_identifier_is_not_sql(tmp_path):
    loader = DatabaseLoader(
        f"sqlite:///{tmp_path}/source.sqlite",
        SourceConfig(
            kind="database",
            name="docs",
            table="articles; DROP TABLE accounts",
        ),
    )
    with pytest.raises(ValueError, match="Недопустимое"):
        loader.load()
