"""Подключение chat-моделей и эмбеддингов через интерфейсы LangChain."""

import hashlib
import json
import re
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI

from support_agent.config import Settings
from support_agent.context import deadline_remaining
from support_agent.domain import DependencyUnavailable


class YandexEmbeddings(Embeddings):
    """Yandex использует парные модели документов и запросов, input - одна строка."""

    def __init__(self, client: OpenAI, document_model: str, query_model: str):
        self.client = client
        self.document_model = document_model
        self.query_model = query_model

    def _embed(self, text: str, model: str) -> list[float]:
        response = self.client.embeddings.create(
            model=model,
            input=" ".join(text.split()),
            encoding_format="float",
        )
        return response.data[0].embedding

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text, self.document_model) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text, self.query_model)


class DemoEmbeddings(Embeddings):
    """Детерминированный лексический стенд, не нейросетевая модель."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for word in set(re.findall(r"[a-zа-я0-9]{3,}", text.lower().replace("ё", "е"))):
            digest = hashlib.blake2b(word[:6].encode(), digest_size=2).digest()
            vector[int.from_bytes(digest) % len(vector)] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


STATUS_EXPLANATIONS = {
    "sent": "Сообщение принято провайдером. Подтверждения доставки пока нет",
    "delivered": "В системе зарегистрировано подтверждение доставки",
    "failed": "Зарегистрирован подтверждённый отказ доставки",
    "unknown": "Результат отправки не подтверждён. Нельзя установить, доставлено ли сообщение",
    "queued": "Запрос сохранён и ожидает обработки",
    "processing": "Запрос находится в обработке",
}


class DemoChat(BaseChatModel):
    """Сценарный ответ для локальной демонстрации инфраструктуры без LLM."""

    @property
    def _llm_type(self) -> str:
        return "scripted-demo"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        payload = json.loads(messages[-1].content)
        sources = payload["sources"]
        notification = payload.get("notification", {})
        if notification.get("status"):
            status = notification["status"]
            text = STATUS_EXPLANATIONS.get(status, "Получен статус: " + status)
            if notification.get("reason"):
                text += ". Код причины: " + notification["reason"]
            needs_human = status in {"unknown", "failed"}
        elif sources:
            text = sources[0]["text"][:1000]
            needs_human = False
        else:
            text = "В доступных документах ответа нет. Нужны дополнительные сведения специалиста"
            needs_human = True
        result = {
            "text": text,
            "source_ids": [source["source_id"] for source in sources[:2]],
            "needs_human": needs_human,
        }
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content=json.dumps(result, ensure_ascii=False)),
                )
            ]
        )


def _uri(name: str, folder: str, prefix: str) -> str:
    if "://" in name:
        return name
    if not folder:
        raise ValueError("Для Yandex Cloud требуется SUPPORT_YANDEX_FOLDER_ID")
    return f"{prefix}://{folder}/{name}/latest"


def build_chat(settings: Settings) -> BaseChatModel:
    common = {"model": settings.chat_model, "temperature": 0}
    if settings.chat_provider == "demo":
        return DemoChat()
    if settings.chat_provider == "ollama":
        return ChatOllama(
            **common,
            base_url=settings.chat_base_url,
            client_kwargs={
                "timeout": settings.model_timeout,
                "trust_env": False,
                "follow_redirects": False,
            },
            reasoning=False,
            format="json",
            num_ctx=settings.context_tokens,
            num_predict=settings.response_tokens,
        )
    key = settings.chat_api_key.get_secret_value()
    if not key:
        raise ValueError("Не задан SUPPORT_CHAT_API_KEY")
    if settings.chat_provider == "yandex":
        common["model"] = _uri(settings.chat_model, settings.yandex_folder_id, "gpt")
    return ChatOpenAI(
        **common,
        api_key=key,
        base_url=settings.chat_base_url,
        timeout=settings.model_timeout,
        max_retries=1,
        max_completion_tokens=1500,
        default_headers=(
            {"OpenAI-Project": settings.yandex_folder_id}
            if settings.chat_provider == "yandex"
            else {}
        ),
    )


class LocalOllamaEmbeddings(OllamaEmbeddings):
    def embed_query(self, text):
        remaining = deadline_remaining()
        if remaining is None:
            return super().embed_query(text)
        response = httpx.post(
            self.base_url.rstrip("/") + "/api/embed",
            json={"model": self.model, "input": [text]},
            timeout=min(remaining, self.client_kwargs["timeout"]),
            trust_env=False,
        )
        response.raise_for_status()
        return response.json()["embeddings"][0]


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embeddings_provider == "demo":
        return DemoEmbeddings()
    if settings.embeddings_provider == "ollama":
        return LocalOllamaEmbeddings(
            model=settings.embeddings_model,
            base_url=settings.embeddings_base_url,
            client_kwargs={
                "timeout": settings.model_timeout,
                "trust_env": False,
                "follow_redirects": False,
            },
        )
    key = settings.embeddings_api_key.get_secret_value()
    if not key:
        raise ValueError("Не задан SUPPORT_EMBEDDINGS_API_KEY")
    if settings.embeddings_provider == "yandex":
        doc_model = _uri(settings.embeddings_model, settings.yandex_folder_id, "emb")
        query_name = settings.embeddings_query_model or settings.embeddings_model
        query_model = _uri(query_name, settings.yandex_folder_id, "emb")
        client = OpenAI(
            api_key=key,
            project=settings.yandex_folder_id,
            base_url=settings.embeddings_base_url,
            timeout=settings.model_timeout,
            max_retries=1,
        )
        return YandexEmbeddings(client, doc_model, query_model)
    return OpenAIEmbeddings(
        model=settings.embeddings_model,
        api_key=key,
        base_url=settings.embeddings_base_url,
        check_embedding_ctx_length=False,
        timeout=settings.model_timeout,
        max_retries=1,
    )


class OllamaAgentModel:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.verified = False

    def check_tools(self, timeout):
        if self.verified:
            return
        response = httpx.post(
            self.settings.chat_base_url.rstrip("/") + "/api/show",
            json={"model": self.settings.chat_model},
            timeout=min(self.settings.model_timeout, timeout),
            trust_env=False,
        )
        response.raise_for_status()
        if "tools" not in response.json().get("capabilities", ()):
            raise DependencyUnavailable("Модель Ollama не поддерживает вызовы инструментов")
        self.verified = True

    def generate(self, messages, timeout, *, tools=None, schema=None):
        chat = ChatOllama(
            model=self.settings.chat_model,
            temperature=0,
            base_url=self.settings.chat_base_url,
            client_kwargs={
                "timeout": min(self.settings.model_timeout, timeout),
                "trust_env": False,
                "follow_redirects": False,
            },
            reasoning=False,
            num_ctx=self.settings.context_tokens,
            num_predict=self.settings.response_tokens,
        )
        return chat.invoke(messages, tools=tools or [], format=schema or "", stream=False)
