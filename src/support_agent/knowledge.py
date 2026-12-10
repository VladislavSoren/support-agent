import hashlib
import logging
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import httpx
import yaml
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import ResponseError
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader
from sqlalchemy import MetaData, Table, delete, select

from support_agent.access import LOCAL_ACTOR, Actor, Role
from support_agent.config import Settings
from support_agent.data_policy import DataPolicy
from support_agent.db import IndexState, KnowledgeChunk, identifier, make_database
from support_agent.domain import DependencyUnavailable, IndexMismatch, SourceHit
from support_agent.locks import OperationLocks
from support_agent.ranking import BM25, reciprocal_rank_fusion
from support_agent.reranking import OnnxReranker

logger = logging.getLogger(__name__)


class SourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    path: str = "."
    access_role: Role = "support"
    table: str = "knowledge_articles"
    id_column: str = "id"
    title_column: str = "title"
    text_column: str = "body"


class SourceList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[SourceConfig] = Field(min_length=1, max_length=20)


class FilesLoader(BaseLoader):
    def __init__(self, root: Path, source: SourceConfig):
        self.root = root.resolve()
        self.source = source

    def lazy_load(self) -> Iterator[Document]:
        directory = (self.root / self.source.path).resolve()
        if not directory.is_relative_to(self.root) or not directory.is_dir():
            raise ValueError("Источник файлов должен быть каталогом внутри KNOWLEDGE_DIR")
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".pdf"}:
                continue
            if not path.resolve().is_relative_to(self.root):
                raise ValueError("Символьная ссылка выходит за каталог документов")
            if path.stat().st_size > 20 * 1024 * 1024:
                raise ValueError("Файл базы знаний превышает 20 МиБ")
            relative = path.relative_to(self.root).as_posix()
            base_id = f"{self.source.name}:{relative}"
            if path.suffix.lower() == ".pdf":
                for page_number, page in enumerate(PdfReader(path).pages, 1):
                    yield Document(
                        page_content=page.extract_text() or "",
                        metadata={
                            "source_id": f"{base_id}#page={page_number}",
                            "document_key": (str(path.resolve()), page_number),
                            "title": path.stem,
                            "locator": f"{relative}, страница {page_number}",
                        },
                    )
            else:
                yield Document(
                    page_content=path.read_text(encoding="utf-8"),
                    metadata={
                        "source_id": base_id,
                        "document_key": (str(path.resolve()), None),
                        "title": path.stem,
                        "locator": relative,
                    },
                )


class DatabaseLoader(BaseLoader):
    def __init__(self, database_url: str, source: SourceConfig):
        self.database_url = database_url
        self.source = source

    def lazy_load(self) -> Iterator[Document]:
        if not self.database_url:
            raise ValueError("Источник БД требует SUPPORT_KNOWLEDGE_DATABASE_URL")
        names = [
            self.source.table,
            self.source.id_column,
            self.source.title_column,
            self.source.text_column,
        ]
        if not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names):
            raise ValueError("Недопустимое имя таблицы или поля источника")
        engine, _ = make_database(self.database_url)
        try:
            with engine.connect() as connection:
                if engine.dialect.name == "postgresql":
                    connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                table = Table(self.source.table, MetaData(), autoload_with=connection)
                columns = [table.c[name] for name in names[1:]]
                for row in connection.execute(select(*columns)).yield_per(100):
                    key, title, body = row
                    yield Document(
                        page_content=str(body or ""),
                        metadata={
                            "source_id": f"{self.source.name}:{key}",
                            "document_key": (self.source.table, key),
                            "title": str(title),
                            "locator": f"{self.source.table}/{key}",
                        },
                    )
        finally:
            engine.dispose()


def valid_vector(value: list[float]) -> list[float]:
    if not value or not all(math.isfinite(float(n)) for n in value):
        raise ValueError("Модель вернула некорректный вектор")
    if not any(value):
        raise ValueError("Модель вернула нулевой вектор")
    return [float(n) for n in value]


def cosine(left, right) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    return numerator / math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))


@dataclass(frozen=True)
class SearchResult:
    hits: list[dict]
    mode: str
    generation: str | None
    degradation: str | None = None


class KnowledgeService:
    def __init__(
        self, settings: Settings, sessions, embeddings, reranker=None, *, data_policy=None
    ):
        self.settings = settings
        self.sessions = sessions
        self.embeddings = embeddings
        self.data_policy = data_policy or DataPolicy(settings)
        self.locks = OperationLocks(sessions.kw["bind"])
        self.lexical_lock = Lock()
        self.lexical_snapshot = None
        self.reranker = reranker
        if self.reranker is None and settings.reranker_dir is not None:
            self.reranker = OnnxReranker(
                settings.reranker_dir,
                settings.reranker_batch,
                settings.reranker_max_tokens,
                settings.reranker_threads,
            )

    def documents(self) -> list[Document]:
        config = SourceList.model_validate(
            yaml.safe_load(self.settings.sources_config.read_text(encoding="utf-8")),
        )
        if len({source.name for source in config.sources}) != len(config.sources):
            raise ValueError("Названия источников должны быть уникальны")
        docs = []
        roles = {}
        for source in config.sources:
            if source.kind == "files":
                loader = FilesLoader(self.settings.knowledge_dir, source)
            elif source.kind == "database":
                loader = DatabaseLoader(
                    self.settings.knowledge_database_url.get_secret_value(),
                    source,
                )
            else:
                raise ValueError("Неизвестный тип источника")
            for doc in loader.lazy_load():
                key = (source.kind, doc.metadata["document_key"])
                if roles.setdefault(key, source.access_role) != source.access_role:
                    raise ValueError("Документ принадлежит источникам с разными правами")
                doc.metadata["access_role"] = source.access_role
                doc.metadata["document_hash"] = hashlib.sha256(
                    doc.page_content.encode()
                ).hexdigest()
                docs.append(doc)
        return docs

    def ingest(self) -> dict:
        with self.locks.acquire("knowledge-index"):
            docs = self.documents()
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            chunks = splitter.split_documents([doc for doc in docs if doc.page_content.strip()])
            if len(chunks) > 10000:
                raise ValueError("Первый выпуск поддерживает до 10000 фрагментов")
            vectors = self.embeddings.embed_documents(
                [self.data_policy.text(doc.page_content) for doc in chunks]
            )
            if len(vectors) != len(chunks):
                raise ValueError("Число эмбеддингов не соответствует числу фрагментов")
            vectors = [valid_vector(vector) for vector in vectors]
            dimension = len(vectors[0]) if vectors else 0
            if any(len(vector) != dimension for vector in vectors):
                raise ValueError("Размерности эмбеддингов различаются")
            # A full replacement is atomic: source/embedding failures preserve the previous index.
            with self.sessions.begin() as db:
                db.execute(delete(KnowledgeChunk))
                db.execute(delete(IndexState))
                for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
                    source_id = chunk.metadata["source_id"]
                    content = chunk.page_content
                    checksum = hashlib.sha256(content.encode()).hexdigest()
                    chunk_id = hashlib.sha256(
                        f"{source_id}:{index}:{checksum}".encode()
                    ).hexdigest()
                    db.add(
                        KnowledgeChunk(
                            id=chunk_id,
                            source_id=source_id,
                            title=chunk.metadata["title"],
                            locator=chunk.metadata["locator"],
                            content=content,
                            embedding=vector,
                            checksum=checksum,
                            access_role=chunk.metadata["access_role"],
                            document_hash=chunk.metadata["document_hash"],
                            signature=self.settings.embedding_signature,
                        )
                    )
                generation = identifier()
                db.add(
                    IndexState(
                        id=1,
                        signature=self.settings.embedding_signature,
                        dimension=dimension,
                        generation=generation,
                    )
                )
            return {
                "documents": len(docs),
                "chunks": len(chunks),
                "dimension": dimension,
                "generation": generation,
            }

    def search(self, query: str, limit: int = 4, *, actor: Actor = LOCAL_ACTOR) -> list[dict]:
        return self.retrieve(query, limit, actor=actor).hits

    def retrieve(self, query: str, limit: int = 4, *, actor: Actor = LOCAL_ACTOR) -> SearchResult:
        if not query.strip() or len(query) > 4000 or not 1 <= limit <= 10:
            raise ValueError("Некорректный запрос поиска или лимит")
        query = self.data_policy.text(query)
        mode = self.settings.search_mode
        depth = self.settings.search_candidates if mode == "hybrid" else limit
        with self.sessions() as db:
            if db.bind.dialect.name == "postgresql":
                db.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            elif db.bind.dialect.name == "sqlite":
                db.connection().exec_driver_sql("BEGIN")
            state = db.get(IndexState, 1)
            if state is None or state.dimension == 0:
                return SearchResult([], mode, state.generation if state else None)
            generation = state.generation
            degradation = None
            allowed = ["support", "specialist"] if actor.role == "specialist" else ["support"]
            access_filter = KnowledgeChunk.access_role.in_(allowed)
            semantic = {}
            if mode != "bm25":
                try:
                    semantic = dict(
                        list(self._semantic(db, state, query, depth, access_filter).items())[:depth]
                    )
                except DependencyUnavailable:
                    if mode != "hybrid" or not self.settings.lexical_fallback:
                        raise
                    mode, degradation = "bm25", "embeddings_unavailable"
            lexical = (
                self._lexical(db, (generation, actor.role), query, depth, access_filter)
                if mode in {"bm25", "hybrid"}
                else {}
            )
            if mode == "hybrid":
                scores = reciprocal_rank_fusion(semantic, lexical, k=self.settings.rrf_k)
            else:
                scores = {
                    source: fragments[0][1]
                    for source, fragments in (lexical if mode == "bm25" else semantic).items()
                }
            hits = []
            rerank = self.reranker is not None and mode == "hybrid"
            for source in list(scores)[: depth if rerank else limit]:
                fragments = {
                    row.id: row for row, _ in lexical.get(source, []) + semantic.get(source, [])
                }
                row = next(iter(fragments.values()))
                hit = SourceHit(
                    source_id=source,
                    title=row.title,
                    locator=row.locator,
                    text="\n\n".join(chunk.content for chunk in list(fragments.values())[:3]),
                    score=round(scores[source], 5),
                ).model_dump(exclude_unset=True)
                hit["index_generation"] = generation
                if row.document_hash:
                    hit["document_sha256"] = row.document_hash
                if mode != "vector":
                    hit["search_mode"] = mode
                if degradation:
                    hit["search_degradation"] = degradation
                if safe := self.data_policy.source(hit):
                    hits.append(safe)
        if rerank and hits:
            try:
                reranked = self.reranker.score(query, [hit["text"] for hit in hits])
                if len(reranked) != len(hits) or not all(
                    math.isfinite(score) for score in reranked
                ):
                    raise ValueError("Некорректные оценки реранкера")
                for hit, score in zip(hits, reranked, strict=True):
                    hit["reranker_score"] = round(score, 5)
                hits.sort(key=lambda hit: -hit["reranker_score"])
                mode = "hybrid+reranker"
            except Exception as error:
                logger.warning("reranker_failed type=%s", type(error).__name__)
                degradation = "reranker_unavailable"
            for hit in hits:
                hit["search_mode"] = mode
                if degradation:
                    hit["search_degradation"] = degradation
        return SearchResult(hits[:limit], mode, generation, degradation)

    def _semantic(self, db, state, query, depth, access_filter):
        if state.signature != self.settings.embedding_signature:
            raise IndexMismatch("Модель эмбеддингов изменена, выполните переиндексацию")
        try:
            vector = valid_vector(self.embeddings.embed_query(query))
        except (OSError, RuntimeError, httpx.HTTPError, ResponseError) as error:
            raise DependencyUnavailable("Сервис эмбеддингов недоступен") from error
        if len(vector) != state.dimension:
            raise IndexMismatch("Размерность эмбеддингов изменилась, нужна переиндексация")
        if db.bind.dialect.name == "postgresql":
            distance = KnowledgeChunk.embedding.cosine_distance(vector)
            rows = [
                (row, 1.0 - float(dist))
                for row, dist in db.execute(
                    select(KnowledgeChunk, distance)
                    .where(access_filter)
                    .order_by(distance, KnowledgeChunk.id)
                    .limit(depth * 3)
                )
            ]
        else:
            rows = sorted(
                (
                    (row, cosine(row.embedding, vector))
                    for row in db.scalars(select(KnowledgeChunk).where(access_filter))
                ),
                key=lambda pair: (-pair[1], pair[0].id),
            )
        if not rows:
            return {}
        cutoff = max(self.settings.min_similarity, rows[0][1] * self.settings.relative_similarity)
        grouped = self._group(row for row in rows if row[1] >= self.settings.min_similarity)
        return dict(
            (source, fragments)
            for source, fragments in grouped.items()
            if fragments[0][1] >= cutoff
        )

    def _lexical(self, db, cache_key, query, depth, access_filter):
        with self.lexical_lock:
            if self.lexical_snapshot is None or self.lexical_snapshot[0] != cache_key:
                documents = db.execute(
                    select(KnowledgeChunk.id, KnowledgeChunk.content).where(access_filter)
                ).all()
                self.lexical_snapshot = (cache_key, BM25(documents))
            index = self.lexical_snapshot[1]
        scores = dict(index.rank(query))
        references = list(scores)[: depth * 3]
        if not references:
            return {}
        rows = {
            row.id: row
            for row in db.scalars(
                select(KnowledgeChunk).where(access_filter, KnowledgeChunk.id.in_(references))
            )
        }
        return dict(
            list(self._group((rows[key], scores[key]) for key in references).items())[:depth]
        )

    @staticmethod
    def _group(rows):
        grouped = {}
        for row, score in rows:
            grouped.setdefault(row.source_id, []).append((row, score))
        return grouped
