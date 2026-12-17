import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from support_agent.access import LOCAL_ACTOR
from support_agent.config import Settings
from support_agent.domain import CaseInput, Conflict, DraftInput, NotFound

pytestmark = pytest.mark.postgres


@pytest.fixture
def pg_settings(tmp_path, monkeypatch):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Запустите make test-postgres")
    admin = create_engine(url)
    schema = "test_" + uuid.uuid4().hex
    with admin.begin() as db:
        db.execute(text("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public"))
        db.execute(text(f'CREATE SCHEMA "{schema}"'))
    scoped_url = make_url(url).update_query_dict({"options": f"-csearch_path={schema},public"})
    scoped = scoped_url.render_as_string(hide_password=False)
    monkeypatch.setenv("SUPPORT_DATABASE_URL", scoped)
    command.upgrade(Config("alembic.ini"), "head")
    files = tmp_path / "knowledge"
    files.mkdir()
    (files / "delivery.md").write_text("Статус unknown означает неизвестный результат доставки SMS")
    config = tmp_path / "sources.yaml"
    config.write_text("sources:\n  - kind: files\n    name: instructions\n")
    yield Settings(
        _env_file=None,
        database_url=scoped,
        checkpoint_path=tmp_path / "unused.sqlite",
        knowledge_dir=files,
        sources_config=config,
        chat_provider="demo",
        embeddings_provider="demo",
        embeddings_base_url="demo://test",
        demo_mode=True,
        min_similarity=0.05,
    )
    with admin.begin() as db:
        db.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    admin.dispose()


def test_postgres_migrations_and_vector_search(pg_settings, runtime_factory):
    runtime = runtime_factory(settings=pg_settings)
    assert runtime.ready()["status"] == "ready"
    assert runtime.knowledge.ingest()["chunks"] == 1
    result = runtime.knowledge.search("Статус unknown доставка SMS")
    assert result[0]["source_id"] == "instructions:delivery.md"
    runtime.knowledge.ingest()
    assert len(runtime.knowledge.search("Статус unknown доставка SMS")) == 1


def test_postgres_approval_concurrency_between_runtimes(pg_settings, runtime_factory):
    requests = []

    def handler(request):
        if request.method == "POST":
            requests.append(request.headers["Idempotency-Key"])
        return httpx.Response(
            202,
            json={
                "notification_id": "created-1",
                "status": "queued",
                "attempts": [],
            },
        )

    first = runtime_factory(settings=pg_settings, transport=httpx.MockTransport(handler))
    case = first.cases.create(CaseInput(question="Проверь SMS"))
    draft = first.actions.prepare(case["id"], "+79991234567", "Ответ готов")
    second = runtime_factory(settings=pg_settings, transport=httpx.MockTransport(handler))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda service: service.approvals.decide(draft["id"], 1, True),
                [first, second, first, second],
            )
        )
    assert all(result["status"] == "submitted" for result in results)
    assert len(requests) == 1
    assert (
        second.approvals.graph.get_state(
            second.approvals.config(draft["id"]),
        ).values["result"]["status"]
        == "submitted"
    )


def test_postgres_index_survives_restart(pg_settings, runtime_factory):
    first = runtime_factory(settings=pg_settings)
    first.knowledge.ingest()
    case = first.cases.create(CaseInput(question="Проверь SMS"))
    second = runtime_factory(settings=pg_settings)
    assert second.cases.get(case["id"])["status"] == "needs_input"
    assert second.knowledge.search("Статус unknown доставка SMS")


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_postgres_search_uses_consistent_generation_during_reindex(
    pg_settings,
    runtime_factory,
    monkeypatch,
    mode,
):
    pg_settings.search_mode = mode
    runtime = runtime_factory(settings=pg_settings)
    generation = runtime.knowledge.ingest()["generation"]
    read_started = threading.Event()
    write_finished = threading.Event()
    original_query = runtime.knowledge.embeddings.embed_query

    def wait_for_reindex(query):
        vector = original_query(query)
        read_started.set()
        assert write_finished.wait(10)
        return vector

    monkeypatch.setattr(runtime.knowledge.embeddings, "embed_query", wait_for_reindex)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(runtime.knowledge.search, "Статус unknown доставка SMS")
        assert read_started.wait(10)
        monkeypatch.setattr(
            runtime.knowledge.embeddings,
            "embed_documents",
            lambda documents: [[1.0] * 128 for _ in documents],
        )
        original = pg_settings.knowledge_dir / "delivery.md"
        original.unlink()
        (pg_settings.knowledge_dir / "new.md").write_text("Статус unknown доставки")
        new_generation = runtime.knowledge.ingest()["generation"]
        write_finished.set()
        hit = pending.result(timeout=10)[0]
        assert hit["source_id"] == "instructions:delivery.md"
        assert hit["index_generation"] == generation
        assert new_generation != generation


def test_postgres_expired_approval_across_runtimes(pg_settings, runtime_factory):
    sends = []

    def handler(request):
        sends.append(request.headers["Idempotency-Key"])
        return httpx.Response(
            202, json={"notification_id": "fixture-pg-delivery", "status": "queued"}
        )

    transport = httpx.MockTransport(handler)
    first = runtime_factory(settings=pg_settings, transport=transport)
    second = runtime_factory(settings=pg_settings, transport=transport)
    first.actions.clock = lambda: 100.0
    second.actions.clock = lambda: 100.0 + pg_settings.approval_ttl_seconds
    case = first.cases.create(CaseInput(question="Подготовить SMS"))
    draft = first.actions.prepare(case["id"], "+79991234567", "Синтетический ответ")
    first.actions.decide(draft["id"], 1, True)
    with pytest.raises(Conflict, match="истекло"):
        second.actions.execute(draft["id"])
    assert not sends
    assert any(event["reason"] == "stale_approval" for event in second.audit.recent())
    second.actions.decide(draft["id"], 1, True)
    assert second.actions.execute(draft["id"])["status"] == "submitted"
    assert second.actions.execute(draft["id"])["status"] == "submitted"
    assert len(sends) == 1


def test_postgres_run_slots_are_shared(pg_settings, runtime_factory):
    from support_agent.domain import ResourceLimit

    pg_settings.actor_parallelism = 1
    first = runtime_factory(settings=pg_settings)
    second = runtime_factory(settings=pg_settings)
    with first.budget.admit(LOCAL_ACTOR):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(second.cases.create, CaseInput(question="Новый вопрос"))
            with pytest.raises(ResourceLimit):
                pending.result(timeout=10)
    assert second.cases.create(CaseInput(question="Следующий вопрос"))["status"] == "needs_input"


def test_postgres_telegram_code_can_be_redeemed_only_once(pg_settings, runtime_factory):
    first = runtime_factory(settings=pg_settings)
    second = runtime_factory(settings=pg_settings)
    code = first.telegram_links.issue(LOCAL_ACTOR)
    barrier = threading.Barrier(2)

    def redeem(attempt):
        runtime, user_id = attempt
        barrier.wait(timeout=10)
        try:
            runtime.telegram_links.redeem(user_id, code)
        except NotFound:
            return None
        return user_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(redeem, [(first, 2**40), (second, 2**40 + 1)]))
    linked = [user_id for user_id in results if user_id is not None]
    assert len(linked) == 1
    assert second.telegram_links.actor(linked[0]) == LOCAL_ACTOR
    first.telegram_links.revoke(LOCAL_ACTOR)
    with pytest.raises(NotFound):
        second.telegram_links.actor(linked[0])


def test_postgres_telegram_draft_confirmed_once_across_runtimes(pg_settings, runtime_factory):
    """Оба процесса возвращают одну принятую заявку после двойного нажатия."""
    attempts = []
    pg_settings.telegram_drafts_enabled = True

    def dispatcher(request):
        attempts.append(request.headers["Idempotency-Key"])
        return httpx.Response(
            202, json={"notification_id": "postgres-telegram", "status": "queued"}
        )

    first = runtime_factory(settings=pg_settings, transport=httpx.MockTransport(dispatcher))
    second = runtime_factory(settings=pg_settings, transport=httpx.MockTransport(dispatcher))
    user = 2**40 + 1
    first.telegram_links.redeem(user, first.telegram_links.issue(LOCAL_ACTOR))
    menu = first.telegram_drafts.menu(user, None)
    first.telegram_drafts.bind(user, menu.control, 10)
    form = second.telegram_drafts.button(user, menu.control, 10, 1, "manual")
    second.telegram_drafts.bind(user, form.control, 11)
    card = first.telegram_drafts.reply(user, 11, 2, "+79991234567 sms\nТест PostgreSQL.")
    assert not attempts
    second.telegram_drafts.bind(user, card.control, 12)
    barrier = threading.Barrier(2)

    def approve(pair):
        runtime, update = pair
        barrier.wait(timeout=10)
        return runtime.telegram_drafts.button(user, card.control, 12, update, "confirm")

    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(approve, [(first, 3), (second, 4)])
    assert left == right
    assert left.notification_id == "postgres-telegram"
    assert attempts == ["support-" + str(card.draft_id)]


def test_postgres_migration_preserves_existing_telegram_link(pg_settings):
    """Миграция сохраняет активный аккаунт и добавляет поколение привязки."""
    config = Config("alembic.ini")
    command.downgrade(config, "0006")
    engine = create_engine(pg_settings.database_url)
    try:
        with engine.begin() as db:
            db.execute(
                text(
                    "INSERT INTO telegram_links (employee_id, telegram_user_id) VALUES (:id, :tg)"
                ),
                {"id": "local-operator", "tg": 9000},
            )
        command.upgrade(config, "head")
        with engine.connect() as db:
            result = db.execute(
                text(
                    "SELECT telegram_user_id, generation FROM telegram_links WHERE employee_id=:id"
                ),
                {"id": "local-operator"},
            ).one()
        assert result.telegram_user_id == 9000
        assert uuid.UUID(result.generation).version == 4
    finally:
        engine.dispose()


def test_postgres_telegram_review_races_http_edit(pg_settings, runtime_factory):
    """Правка и согласие на исходную версию не могут одновременно пройти."""
    requests = []

    def dispatcher(request):
        requests.append(request.content)
        return httpx.Response(202, json={"notification_id": "race-telegram", "status": "queued"})

    telegram = runtime_factory(settings=pg_settings, transport=httpx.MockTransport(dispatcher))
    web = runtime_factory(settings=pg_settings, transport=httpx.MockTransport(dispatcher))
    case = web.cases.create(CaseInput(question="Синтетическое обращение"))
    draft = web.actions.prepare(case["id"], "+79991234567", "Первая версия.")
    user = 2**40 + 2
    telegram.telegram_links.redeem(user, telegram.telegram_links.issue(LOCAL_ACTOR))
    card = telegram.telegram_drafts.show(user, draft["id"])
    telegram.telegram_drafts.bind(user, card.control, 10)
    barrier = threading.Barrier(2)

    def approve():
        barrier.wait(timeout=10)
        try:
            return telegram.telegram_drafts.button(user, card.control, 10, 1, "confirm")
        except Conflict:
            return None

    def edit():
        barrier.wait(timeout=10)
        try:
            return web.actions.edit(
                draft["id"], 1, DraftInput(phone="+79991234567", text="Новая версия.")
            )
        except Conflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        edit_future = pool.submit(edit)
        confirm_future = pool.submit(approve)
        edited, confirmed = edit_future.result(timeout=15), confirm_future.result(timeout=15)
    if edited:
        assert edited["version"] == 2 and confirmed is None
        assert requests == []
    else:
        assert confirmed and confirmed.status == "submitted"
        assert len(requests) == 1 and "Первая версия." in requests[0].decode()
