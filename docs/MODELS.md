# Настройка моделей

Профили chat и embeddings независимы. Например, ответы могут формироваться в Yandex Cloud, а эмбеддинги вычисляться в Ollama. При выборе обоих локальных адаптеров обработка модели выполняется на собственном компьютере.

## Yandex Cloud

Скопировать .env.yandex.example в .env. Указать API-ключи и SUPPORT_YANDEX_FOLDER_ID.
SUPPORT_CHAT_MODEL принимает имя модели или полный URI gpt://folder/model/version.
Адрес API: https://ai.api.cloud.yandex.net/v1.

Для эмбеддингов задаются SUPPORT_EMBEDDINGS_MODEL и SUPPORT_EMBEDDINGS_QUERY_MODEL.
В примере используются text-search-doc и text-search-query. Адаптер отправляет одну строку на запрос с encoding_format=float, как предусмотрено API Yandex. Он не использует токенизацию и пакетирование, специфичные для другого провайдера.

Ключи требуют доступа к выбранным моделям. Изменение каталога или используемых версий отражается в профиле эмбеддингов и требует обновить индекс.

## Ollama

Для локальной установки Ollama:

```bash
ollama pull qwen3:8b
ollama pull embeddinggemma
```

Можно выбрать другую chat-модель, например qwen3:1.7b для компьютера с меньшим объёмом памяти. Сервис запрашивает JSON-ответ, валидирует структуру и идентификаторы источников. Качество ответа оценивается на наборе примеров после выбора модели.

Ollama также запускается через Compose:

```bash
cp .env.example .env
docker compose --profile local-models up -d ollama
docker compose exec ollama ollama pull qwen3:8b
docker compose exec ollama ollama pull embeddinggemma
```

Для HTTP-приложения на хосте используется http://127.0.0.1:11434.
Для приложения в том же Compose используется http://ollama:11434.
При обращении из контейнера к Ollama на хосте Linux используется http://host.docker.internal:11434.
Эти адреса отдельно задаются в SUPPORT_CHAT_BASE_URL и SUPPORT_EMBEDDINGS_BASE_URL.

## Другие API

Профиль openai_compatible подключает базовый Chat Completions и embeddings-контракт.
Указываются адрес, ключ и модель соответствующего сервера. Для дополнительных полей и особенностей API добавляется отдельный адаптер в models.py. Основной граф и правила подтверждения остаются общими.

## Проверка

```bash
make models
make ingest
uv run python scripts/evaluate.py --answers
```

make models проверяет получение chat-ответа и размерность эмбеддинга.
evaluate.py проверяет поиск ожидаемых источников и сохраняет ответы для анализа.
После смены модели эмбеддингов или обновления весов под тем же именем выполняется переиндексация.

API-ключи берутся из .env. Настроенный внешний профиль используется явно, автоматического перехода с локальной модели на облачную нет.

Документация провайдеров: [Yandex Chat Completions](https://aistudio.yandex.ru/ru/docs/ai-studio/api/Chat-Completions/createChatCompletion), [эмбеддинги Yandex](https://aistudio.yandex.ru/ru/docs/ai-studio/operations/embeddings/search-openai), [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama).
