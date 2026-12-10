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

## Локальные режимы разбора

`SUPPORT_INVESTIGATION_MODE=workflow` использует фиксированный сценарий. Для `agent` требуется возможность `tools` в ответе Ollama `/api/show`. Модель выбирает инструменты чтения, получает их результаты и отдельным вызовом возвращает ответ по JSON Schema. Профиль `plan` для разбора уведомления сначала получает фактический статус, затем запрашивает два коротких поисковых запроса по JSON Schema. Ответ проверяется по покрытию подзадач, источникам и наличию фактического статуса. При недостатке данных запрос передаётся специалисту. Если при `unknown` сотрудник спрашивает о повторе, приложение сверяет ссылки с правилом идемпотентности и формулирует предписанный порядок действий. При отсутствии подтверждённого правила обращение передаётся специалисту.

`SUPPORT_MAX_MODEL_CALLS`, `SUPPORT_MAX_TOOL_CALLS` и `SUPPORT_AGENT_TIMEOUT` ограничивают цикл. Для оценки входного контекста используется консервативное приближение по байтам UTF-8 без точного учёта шаблона провайдера. Часть контекста резервируется под ответ через `SUPPORT_RESPONSE_TOKENS`. При переполнении агент убирает старые пары вызовов и наблюдений, а последние уточнения и актуальные результаты имеют приоритет. Показатели токенов из Ollama хранятся отдельно от оценки.

### ReAct

`SUPPORT_INVESTIGATION_MODE=react` включает короткую оценку до инструмента и после его результата. Для оценки и итогового ответа используются вызовы с JSON Schema. Для действия используется отдельный вызов с нативным Tool Calling. Чтение статуса и один поиск с итоговым ответом требуют до шести модельных вызовов. С повторным поиском — до восьми. Проверьте, что `SUPPORT_MAX_MODEL_CALLS` позволяет нужное число вызовов. `SUPPORT_REACT_MAX_STEPS` ограничивает количество действий вместе с `SUPPORT_MAX_TOOL_CALLS`. При исчерпании лимита приложение возвращает понятную причину передачи специалисту.

Для проверенного локального профиля с `qwen3:1.7b` оставьте общий лимит `SUPPORT_AGENT_TIMEOUT=120`. Значение даёт запас относительно замеренных сценариев. Длительность модельных вызовов отображается в `model_ms` в истории обработки. Для сравнения двух режимов на одной модели и одинаковых вопросах используйте [проверку ReAct](DEMO.md#react-неизвестный-статус-доставки).

## Реранкер на CPU

Профиль для ONNX Runtime ожидает локальные `model.onnx` и `tokenizer.json` модели BGE с выходом `logits` по одной оценке на пару. Для модели с внешними тензорами рядом требуются её дополнительные файлы. Загрузите совместимый ONNX-экспорт и токенизатор одного выпуска. Исходные веса и лицензия опубликованы в карточке модели. [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)

```bash
make install
uv pip install --python .venv/bin/python -r requirements-reranker.txt
export SUPPORT_SEARCH_MODE=hybrid
export SUPPORT_RERANKER_DIR=/absolute/path/to/bge-onnx
make run
```

Индексация использует прежний профиль эмбеддингов. `SUPPORT_SEARCH_CANDIDATES` задаёт верхнюю границу кандидатов, `SUPPORT_RERANKER_BATCH`, `SUPPORT_RERANKER_MAX_TOKENS` и `SUPPORT_RERANKER_THREADS` задают размер пакета, обрезку пары и число потоков CPU. Контейнерный вариант запускается командой `SUPPORT_RERANKER_HOST_DIR=/absolute/path/to/bge-onnx make up-reranker`. Модель доступна контейнеру только для чтения.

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
