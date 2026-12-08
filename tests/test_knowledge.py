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


def test_pdf_text_layer_keeps_page_reference(runtime_factory):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    runtime = runtime_factory()
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        }
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 20 250 Td (Status unknown means uncertain delivery) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    with (runtime.settings.knowledge_dir / "manual.pdf").open("wb") as target:
        writer.write(target)
    runtime.knowledge.ingest()
    hits = runtime.knowledge.search("Status unknown means uncertain delivery")
    assert hits[0]["source_id"] == "instructions:manual.pdf#page=1"
    assert "страница 1" in hits[0]["locator"]


def test_related_fragments_of_one_source_are_kept(runtime_factory):
    runtime = runtime_factory()
    runtime.settings.chunk_size = 180
    runtime.settings.chunk_overlap = 20
    path = runtime.settings.knowledge_dir / "delivery.md"
    path.write_text(
        "Статус unknown означает неопределённость результата доставки SMS.\n\n"
        + "Общие сведения о доставке уведомления. " * 8
        + "\n\nsms_network_outcome_unknown означает сетевой сбой при доставке SMS.",
    )
    runtime.knowledge.ingest()
    result = runtime.knowledge.search("Статус unknown сетевой сбой доставки SMS")
    assert len(result) == 1
    assert "неопределённость" in result[0]["text"]
    assert "sms_network_outcome_unknown" in result[0]["text"]


def test_hybrid_combines_candidates_and_replaces_lexical_generation(runtime_factory):
    runtime = runtime_factory()
    runtime.settings.search_mode = "hybrid"
    source = runtime.settings.knowledge_dir / "integration.md"
    source.write_text("Ошибка PROVIDER_TIMEOUT означает истечение времени ожидания.")
    first = runtime.knowledge.ingest()
    result = runtime.knowledge.retrieve("PROVIDER_TIMEOUT", 5)
    assert result.mode == "hybrid"
    assert result.generation == first["generation"]
    assert result.hits[0]["source_id"] == "instructions:integration.md"
    source.unlink()
    second = runtime.knowledge.ingest()
    runtime.settings.search_mode = "bm25"
    result = runtime.knowledge.retrieve("PROVIDER_TIMEOUT", 5)
    assert second["generation"] != first["generation"]
    assert result.generation == second["generation"]
    assert result.hits == []


def test_hybrid_decides_explicit_lexical_fallback(runtime_factory, monkeypatch):
    import httpx

    runtime = runtime_factory()
    runtime.knowledge.ingest()
    runtime.settings.search_mode = "hybrid"

    def unavailable(query):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(runtime.knowledge.embeddings, "embed_query", unavailable)
    from support_agent.domain import DependencyUnavailable

    with pytest.raises(DependencyUnavailable):
        runtime.knowledge.retrieve("unknown")
    runtime.settings.lexical_fallback = True
    result = runtime.knowledge.retrieve("unknown")
    assert result.mode == "bm25"
    assert result.degradation == "embeddings_unavailable"
    assert result.hits[0]["search_degradation"] == result.degradation


def test_rankers_keep_technical_tokens_and_count_unique_ranks():
    from support_agent.ranking import BM25, reciprocal_rank_fusion

    index = BM25(
        [
            ("identifier", "Код IDEMPOTENCY_CONFLICT. HTTP 409."),
            ("prose", "Уведомления получены. Обращение по доставке."),
        ]
    )
    assert index.rank("idempotency_conflict")[0][0] == "identifier"
    assert index.rank("УВЕДОМЛЕНИЯ")[0][0] == "prose"
    scores = reciprocal_rank_fusion(["a", "b", "b"], ["b", "c"], k=10)
    assert list(scores) == ["b", "a", "c"]
    assert scores["b"] == pytest.approx(1 / 11 + 1 / 12)


def test_rerank_orders_hybrid_candidates_and_reports_failure(runtime_factory):
    class Reranker:
        def score(self, query, passages):
            assert query == "unknown"
            assert len(passages) == 2
            return [0.5, 1.5]

    class BrokenReranker:
        def score(self, query, passages):
            raise RuntimeError("error")

    runtime = runtime_factory()
    runtime.settings.search_mode = "hybrid"
    (runtime.settings.knowledge_dir / "alternate.md").write_text("unknown в справочнике")
    runtime.knowledge.ingest()
    before = runtime.knowledge.retrieve("unknown", limit=2)
    runtime.knowledge.reranker = Reranker()
    result = runtime.knowledge.retrieve("unknown", limit=1)
    assert result.mode == "hybrid+reranker"
    assert result.hits[0]["source_id"] == before.hits[1]["source_id"]
    assert result.hits[0]["reranker_score"] == 1.5
    runtime.knowledge.reranker = BrokenReranker()
    result = runtime.knowledge.retrieve("unknown", limit=1)
    assert result.hits[0]["source_id"] == before.hits[0]["source_id"]
    assert result.mode == "hybrid"
    assert result.degradation == "reranker_unavailable"
