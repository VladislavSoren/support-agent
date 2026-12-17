import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from support_agent.access import LOCAL_ACTOR, Actor, Employee

InvestigationMode = Literal["workflow", "agent", "plan", "react"]
TELEGRAM_SERVICE_TOKEN_PATTERN = r"[A-Za-z0-9_-]{32,128}"
DEMO_TOKENS = {"local-development-change-me", "local-demo-operator", "local-demo-other"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="SUPPORT_")

    database_url: str = "sqlite:///data/support.db"
    checkpoint_path: Path = Path("data/checkpoints.sqlite")
    api_token: SecretStr = SecretStr("local-development-change-me")
    employees: list[Employee] = Field(default_factory=list)
    telegram_service_token: SecretStr = SecretStr("")
    telegram_drafts_enabled: bool = False
    mcp_employee_id: str = LOCAL_ACTOR.id
    sources_config: Path = Path("config/sources.yaml")
    knowledge_dir: Path = Path("examples/knowledge")
    knowledge_database_url: SecretStr = SecretStr("")
    http_body_limit: int = Field(default=65536, ge=1024, le=1_048_576)
    metrics_host: str = "127.0.0.1"
    metrics_port: int = Field(default=0, ge=0, le=65535)
    actor_parallelism: int = Field(default=2, ge=1, le=8)
    actor_starts_per_minute: int = Field(default=30, ge=1, le=10000)
    approval_ttl_seconds: int = Field(default=900, ge=1, le=86400)
    notification_policy_file: Path | None = None
    notification_url: str = "http://127.0.0.1:8080"
    notification_token: SecretStr = SecretStr("development-only-dispatcher-api")
    http_timeout: float = Field(default=10, gt=0, le=120)
    allow_external_models: bool = False
    chat_provider: Literal["yandex", "ollama", "openai_compatible", "demo"] = "ollama"
    chat_model: str = "qwen3:8b"
    chat_base_url: str = "http://127.0.0.1:11434"
    chat_api_key: SecretStr = SecretStr("")
    yandex_folder_id: str = ""
    embeddings_provider: Literal["yandex", "ollama", "openai_compatible", "demo"] = "ollama"
    embeddings_model: str = "embeddinggemma"
    embeddings_query_model: str = ""
    embeddings_base_url: str = "http://127.0.0.1:11434"
    embeddings_api_key: SecretStr = SecretStr("")
    model_timeout: float = Field(default=60, gt=0, le=300)
    investigation_mode: InvestigationMode = "workflow"
    agent_timeout: float = Field(default=120, gt=0, le=300)
    context_tokens: int = Field(default=8192, ge=4096, le=32768)
    response_tokens: int = Field(default=1200, ge=128, le=2048)
    max_model_calls: int = Field(default=3, ge=1, le=10)
    max_graph_steps: int = Field(default=16, ge=6, le=64)
    max_tool_calls: int = Field(default=4, ge=2, le=10)
    react_max_steps: int = Field(default=4, ge=2, le=4)
    search_mode: Literal["vector", "bm25", "hybrid"] = "vector"
    search_candidates: int = Field(default=16, ge=10, le=50)
    rrf_k: int = Field(default=60, ge=1, le=100)
    lexical_fallback: bool = False
    reranker_dir: Path | None = None
    reranker_batch: int = Field(default=4, ge=1, le=8)
    reranker_max_tokens: int = Field(default=256, ge=64, le=512)
    reranker_threads: int = Field(default=4, ge=1, le=8)
    search_limit: int = Field(default=4, ge=1, le=10)
    min_similarity: float = Field(default=0.25, ge=0, le=1)
    relative_similarity: float = Field(default=0.8, ge=0, le=1)
    chunk_size: int = Field(default=1100, ge=100, le=5000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    demo_mode: bool = False

    @model_validator(mode="after")
    def validate_profiles(self):
        ids = [LOCAL_ACTOR.id, *(employee.id for employee in self.employees)]
        tokens = [
            self.api_token.get_secret_value(),
            *(employee.token.get_secret_value() for employee in self.employees),
        ]
        if len(set(ids)) != len(ids) or len(set(tokens)) != len(tokens) or not all(tokens):
            raise ValueError("Идентификаторы и токены сотрудников должны быть уникальны")
        telegram_token = self.telegram_service_token.get_secret_value()
        if telegram_token and (
            not re.fullmatch(TELEGRAM_SERVICE_TOKEN_PATTERN, telegram_token)
            or telegram_token in {*tokens, self.notification_token.get_secret_value()}
        ):
            raise ValueError("Задайте отдельный ключ SUPPORT_TELEGRAM_SERVICE_TOKEN")
        if self.mcp_employee_id not in ids:
            raise ValueError("SUPPORT_MCP_EMPLOYEE_ID отсутствует в настройках сотрудников")
        if self.reranker_dir is not None and self.search_mode != "hybrid":
            raise ValueError("Реранкер доступен для SUPPORT_SEARCH_MODE=hybrid")
        model_connections = (
            (self.chat_provider, self.chat_model, self.chat_base_url),
            (self.embeddings_provider, self.embeddings_model, self.embeddings_base_url),
        )
        for provider, model, base_url in model_connections:
            if provider in {"yandex", "openai_compatible"} and not self.allow_external_models:
                raise ValueError("Внешние модели требуют SUPPORT_ALLOW_EXTERNAL_MODELS=true")
            if provider == "ollama":
                url = urlsplit(base_url)
                if (
                    "cloud" in model.casefold()
                    or url.scheme not in {"http", "https"}
                    or url.hostname
                    not in {"127.0.0.1", "::1", "localhost", "ollama", "host.docker.internal"}
                    or url.username is not None
                    or url.query
                    or url.fragment
                ):
                    raise ValueError(
                        "Ollama требует разрешённый локальный адрес и локальную модель"
                    )
        if self.investigation_mode != "workflow":
            if self.chat_provider != "ollama" or "cloud" in self.chat_model.casefold():
                raise ValueError("Агентный режим требует локальную Ollama chat-модель")
            if self.max_model_calls < 2:
                raise ValueError("Агенту нужны отдельные вызовы инструментов и ответа")
        if self.investigation_mode == "plan" and self.max_tool_calls < 3:
            raise ValueError("Для плана нужны чтение статуса и два поиска")
        if self.investigation_mode == "react" and self.max_model_calls < 6:
            raise ValueError("Для ReAct установите SUPPORT_MAX_MODEL_CALLS не ниже 6")
        if self.response_tokens > self.context_tokens // 2:
            raise ValueError("Резерв ответа должен помещаться в половину контекста")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap должен быть меньше chunk_size")
        if "demo" in (self.chat_provider, self.embeddings_provider) and not self.demo_mode:
            raise ValueError("Демонстрационные адаптеры требуют SUPPORT_DEMO_MODE=true")
        return self

    def http_identities(self) -> list[tuple[Actor, SecretStr]]:
        """Вернуть сотрудников, которым доступен вход по HTTP."""
        identities = [
            (LOCAL_ACTOR, self.api_token),
            *((employee.actor, employee.token) for employee in self.employees),
        ]
        return [
            (actor, token)
            for actor, token in identities
            if self.demo_mode or token.get_secret_value() not in DEMO_TOKENS
        ]

    def actor_by_id(self, actor_id):
        if actor_id == LOCAL_ACTOR.id:
            return LOCAL_ACTOR
        return next(
            (employee.actor for employee in self.employees if employee.id == actor_id), None
        )

    @property
    def mcp_actor(self):
        return self.actor_by_id(self.mcp_employee_id)

    @property
    def embedding_signature(self) -> str:
        # Endpoint identifies the served weights as well as the model name.
        return "|".join(
            (
                self.embeddings_provider,
                self.embeddings_model,
                self.embeddings_query_model,
                self.embeddings_base_url,
                "filtered-v1",
            )
        )
