import httpx
from openai import OpenAI

from support_agent.config import Settings
from support_agent.models import YandexEmbeddings, build_chat, build_embeddings


def test_yandex_embeddings_use_separate_models_and_single_strings():
    calls = []

    def handler(request):
        import json

        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "data": [{"embedding": [0.1, 0.2], "index": 0, "object": "embedding"}],
                "model": body["model"],
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    client = OpenAI(
        api_key="test",
        base_url="http://yandex.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    embeddings = YandexEmbeddings(client, "emb://folder/doc/latest", "emb://folder/query/latest")
    assert embeddings.embed_documents(["первый документ", "второй документ"]) == [[0.1, 0.2]] * 2
    assert embeddings.embed_query("вопрос") == [0.1, 0.2]
    assert [row["model"] for row in calls] == [
        "emb://folder/doc/latest",
        "emb://folder/doc/latest",
        "emb://folder/query/latest",
    ]
    assert all(isinstance(row["input"], str) for row in calls)
    assert all(row["encoding_format"] == "float" for row in calls)
    client.close()


def test_adapters_build_without_network():
    yandex = Settings(
        _env_file=None,
        chat_provider="yandex",
        chat_model="yandexgpt",
        chat_base_url="https://ai.api.cloud.yandex.net/v1",
        chat_api_key="test",
        yandex_folder_id="folder",
        embeddings_provider="yandex",
        embeddings_model="text-search-doc",
        embeddings_query_model="text-search-query",
        embeddings_api_key="test",
        embeddings_base_url="https://ai.api.cloud.yandex.net/v1",
    )
    chat = build_chat(yandex)
    assert chat.model_name == "gpt://folder/yandexgpt/latest"
    embeddings = build_embeddings(yandex)
    assert embeddings.query_model == "emb://folder/text-search-query/latest"
    embeddings.client.close()
    local = Settings(_env_file=None)
    assert build_chat(local).model == local.chat_model
    assert build_embeddings(local).model == local.embeddings_model


def test_cloud_key_is_required():
    import pytest

    with pytest.raises(ValueError, match="CHAT_API_KEY"):
        build_chat(Settings(_env_file=None, chat_provider="yandex"))
