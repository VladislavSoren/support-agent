"""Сериализация операций одного обращения между HTTP и MCP процессами."""

import hashlib
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import text


class OperationLocks:
    def __init__(self, engine):
        self.engine = engine

    @contextmanager
    def acquire(self, key: str, *, wait=True):
        digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
        if self.engine.dialect.name == "postgresql":
            number = int.from_bytes(digest, signed=True)
            with self.engine.connect() as connection:
                operation = "pg_advisory_lock" if wait else "pg_try_advisory_lock"
                result = connection.execute(text(f"SELECT {operation}(:key)"), {"key": number})
                locked = wait or result.scalar() is True
                connection.commit()
                try:
                    yield locked
                finally:
                    if locked:
                        connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": number})
                        connection.commit()
        else:
            import fcntl

            database = Path(self.engine.url.database or "data/support.db").resolve()
            directory = database.parent / ".support-locks"
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / digest.hex()).open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    yield False
                else:
                    try:
                        yield True
                    finally:
                        fcntl.flock(handle, fcntl.LOCK_UN)
