import hashlib
import math
import re
from collections.abc import Iterator
from pathlib import Path

import yaml
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader
from sqlalchemy import MetaData, Table, delete, select

from support_agent.config import Settings
from support_agent.db import IndexState, KnowledgeChunk, identifier, make_database
from support_agent.domain import DependencyUnavailable, IndexMismatch, SourceHit
from support_agent.locks import OperationLocks


class SourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    path: str = "."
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
                            "title": path.stem,
                            "locator": f"{relative}, страница {page_number}",
                        },
                    )
            else:
                yield Document(
                    page_content=path.read_text(encoding="utf-8"),
                    metadata={
                        "source_id": base_id,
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


class KnowledgeService:
    def __init__(self, settings: Settings, sessions, embeddings):
        self.settings = settings
        self.sessions = sessions
        self.embeddings = embeddings
        self.locks = OperationLocks(sessions.kw["bind"])

    def documents(self) -> list[Document]:
        config = SourceList.model_validate(
            yaml.safe_load(self.settings.sources_config.read_text(encoding="utf-8")),
        )
        if len({source.name for source in config.sources}) != len(config.sources):
            raise ValueError("Названия источников должны быть уникальны")
        docs = []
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
            docs.extend(loader.load())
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
            vectors = self.embeddings.embed_documents([doc.page_content for doc in chunks])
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
                            signature=self.settings.embedding_signature,
                        )
                    )
                db.add(
                    IndexState(
                        id=1,
                        signature=self.settings.embedding_signature,
                        dimension=dimension,
                        generation=identifier(),
                    )
                )
            return {"documents": len(docs), "chunks": len(chunks), "dimension": dimension}

    def search(self, query: str, limit: int = 4) -> list[dict]:
        if not query.strip() or len(query) > 4000 or not 1 <= limit <= 10:
            raise ValueError("Некорректный запрос поиска или лимит")
        with self.sessions() as db:
            if db.bind.dialect.name == "postgresql":
                db.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            state = db.get(IndexState, 1)
            if state is None or state.dimension == 0:
                return []
            if state.signature != self.settings.embedding_signature:
                raise IndexMismatch("Модель эмбеддингов изменена, выполните переиндексацию")
            try:
                vector = valid_vector(self.embeddings.embed_query(query))
            except (OSError, RuntimeError) as error:
                raise DependencyUnavailable("Сервис эмбеддингов недоступен") from error
            if len(vector) != state.dimension:
                raise IndexMismatch("Размерность эмбеддингов изменилась, нужна переиндексация")
            if db.bind.dialect.name == "postgresql":
                distance = KnowledgeChunk.embedding.cosine_distance(vector)
                rows = [
                    (row, 1.0 - float(dist))
                    for row, dist in db.execute(
                        select(KnowledgeChunk, distance).order_by(distance).limit(limit * 3)
                    )
                ]
            else:
                rows = [
                    (row, cosine(row.embedding, vector))
                    for row in db.scalars(select(KnowledgeChunk))
                ]
            grouped = {}
            for row, score in sorted(rows, key=lambda pair: pair[1], reverse=True):
                if score < self.settings.min_similarity:
                    continue
                grouped.setdefault(row.source_id, []).append((row, score))
            if not grouped:
                return []
            best_score = next(iter(grouped.values()))[0][1]
            cutoff = max(
                self.settings.min_similarity, best_score * self.settings.relative_similarity
            )
            hits = []
            for fragments in grouped.values():
                row, score = fragments[0]
                if score < cutoff:
                    continue
                hits.append(
                    SourceHit(
                        source_id=row.source_id,
                        title=row.title,
                        locator=row.locator,
                        text="\n\n".join(chunk.content for chunk, _ in fragments[:3]),
                        score=round(score, 5),
                    ).model_dump()
                )
                if len(hits) == limit:
                    break
            return hits
