"""Каждый запуск создаёт и удаляет только свой контейнер PostgreSQL."""

import os
import subprocess
import sys
import time
import uuid


def main():
    name = "support-agent-test-" + uuid.uuid4().hex[:10]
    try:
        subprocess.run(
            [
                "docker",
                "run",
                "--detach",
                "--name",
                name,
                "-e",
                "POSTGRES_PASSWORD=local-test-password",
                "-e",
                "POSTGRES_DB=support_test",
                "-p",
                "127.0.0.1::5432",
                "pgvector/pgvector:pg16",
            ],
            check=True,
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = subprocess.run(
                ["docker", "exec", name, "pg_isready", "-U", "postgres", "-d", "support_test"],
                capture_output=True,
            )
            if status.returncode == 0:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("Тестовый PostgreSQL не запустился")
        port = (
            subprocess.check_output(
                ["docker", "port", name, "5432/tcp"],
                text=True,
            )
            .strip()
            .split(":")[-1]
        )
        environment = {
            **os.environ,
            "TEST_DATABASE_URL": f"postgresql+psycopg://postgres:local-test-password@127.0.0.1:{port}/support_test",
        }
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "postgres", "-q"],
            env=environment,
        )
        return result.returncode
    finally:
        subprocess.run(["docker", "rm", "--force", name], capture_output=True)


if __name__ == "__main__":
    raise SystemExit(main())
