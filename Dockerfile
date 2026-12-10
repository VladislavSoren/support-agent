FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock requirements-reranker.txt ./
ARG SUPPORT_INSTALL_RERANKER=0
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./
COPY config ./config
COPY examples ./examples
RUN uv sync --frozen --no-dev \
    && if [ "$SUPPORT_INSTALL_RERANKER" = 1 ]; then uv pip install --python /app/.venv/bin/python -r requirements-reranker.txt; fi \
    && mkdir -p /app/data && chown -R 10001:10001 /app/data
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "support_agent.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
