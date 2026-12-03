"""Сериализация операций одного обращения между HTTP и MCP процессами."""

import hashlib
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import text


class OperationLocks:
    def __init__(self, engine):
        self.engine = engine

    @contextmanager
    def acquire(self, key: str):
        digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
        if self.engine.dialect.name == "postgresql":
            number = int.from_bytes(digest, signed=True)
            with self.engine.connect() as connection:
                connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": number})
                connection.commit()
                try:
                    yield
                finally:
                    connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": number})
                    connection.commit()
        else:
            import fcntl

            database = Path(self.engine.url.database or "data/support.db").resolve()
            directory = database.parent / ".support-locks"
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / digest.hex()).open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)
