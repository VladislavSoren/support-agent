from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="SUPPORT_")

    database_url: str = "sqlite:///data/support.db"
    checkpoint_path: Path = Path("data/checkpoints.sqlite")
    api_token: SecretStr = SecretStr("local-development-change-me")
    sources_config: Path = Path("config/sources.yaml")
    knowledge_dir: Path = Path("examples/knowledge")
    knowledge_database_url: SecretStr = SecretStr("")
    notification_url: str = "http://127.0.0.1:8080"
    notification_token: SecretStr = SecretStr("development-only-dispatcher-api")
    http_timeout: float = Field(default=10, gt=0, le=120)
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
    max_model_calls: int = Field(default=3, ge=1, le=10)
    max_graph_steps: int = Field(default=16, ge=6, le=64)
    max_tool_calls: int = Field(default=4, ge=2, le=10)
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
        if self.reranker_dir is not None and self.search_mode != "hybrid":
            raise ValueError("Реранкер доступен для SUPPORT_SEARCH_MODE=hybrid")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap должен быть меньше chunk_size")
        if "demo" in (self.chat_provider, self.embeddings_provider) and not self.demo_mode:
            raise ValueError("Демонстрационные адаптеры требуют SUPPORT_DEMO_MODE=true")
        return self

    @property
    def embedding_signature(self) -> str:
        # Endpoint identifies the served weights as well as the model name.
        return "|".join(
            (
                self.embeddings_provider,
                self.embeddings_model,
                self.embeddings_query_model,
                self.embeddings_base_url,
            )
        )
