import json
from types import SimpleNamespace

import httpx
import pytest

from support_agent.config import Settings
from support_agent.domain import CaseInput, MessageInput

INPUT = "SYNTH_SECRET_fixture_input"
DOCUMENT = "SYNTH_SECRET_fixture_doc"
STATUS = "SYNTH_SECRET_fixture_api"
OUTPUT = "SYNTH_SECRET_fixture_output"
CONTACT = "+79990000001"


def test_data_filtered_before_embedding_chat_and_return(runtime_factory, monkeypatch, caplog):
    requests = []

    class Recorder:
        def invoke(self, messages):
            requests.append(str(messages))
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "text": "Ответ " + OUTPUT + " " + CONTACT,
                        "source_ids": ["instructions:delivery.md"],
                        "needs_human": False,
                    }
                )
            )

    def status(request):
        return httpx.Response(
            200,
            json={
                "notification_id": "notification-1",
                "status": "unknown",
                "reason": STATUS,
                "attempts": [
                    {
                        "provider": "example",
                        "operation": "send",
                        "status": "unknown",
                        "reason": STATUS,
                    }
                ],
            },
        )

    runtime = runtime_factory(chat=Recorder(), transport=httpx.MockTransport(status))
    file = runtime.settings.knowledge_dir / "delivery.md"
    file.write_text(
        file.read_text() + "\nSMS unknown. Тестовый контакт " + CONTACT + " " + DOCUMENT
    )
    embeddings = runtime.knowledge.embeddings
    docs = embeddings.embed_documents
    query = embeddings.embed_query
    monkeypatch.setattr(
        embeddings, "embed_documents", lambda texts: requests.extend(texts) or docs(texts)
    )
    monkeypatch.setattr(
        embeddings, "embed_query", lambda text: requests.append(text) or query(text)
    )

    runtime.knowledge.ingest()
    case = runtime.cases.create(
        CaseInput(question="SMS unknown " + INPUT, notification_id="notification-1")
    )
    case = runtime.cases.message(case["id"], MessageInput(text="Уточнение " + CONTACT))
    assert case["answer"]["source_ids"] == ["instructions:delivery.md"]
    delivered = str(case) + "\n".join(requests) + caplog.text
    assert all(value not in delivered for value in (INPUT, DOCUMENT, STATUS, OUTPUT, CONTACT))
    assert "[телефон]" in case["answer"]["text"]
    assert "[секрет]" in case["answer"]["text"]

    draft = runtime.actions.prepare(case["id"], CONTACT, "Ответ")
    assert draft["payload"]["phone"] == CONTACT


@pytest.mark.parametrize("provider", ["yandex", "openai_compatible"])
def test_external_providers_require_opt_in(provider):
    with pytest.raises(ValueError, match="SUPPORT_ALLOW_EXTERNAL_MODELS"):
        Settings(_env_file=None, embeddings_provider=provider)
    assert Settings(_env_file=None, embeddings_provider=provider, allow_external_models=True)


def test_local_ollama_cannot_point_at_unapproved_host():
    with pytest.raises(ValueError, match="локальный адрес"):
        Settings(_env_file=None, chat_base_url="https://ollama.example.test")
