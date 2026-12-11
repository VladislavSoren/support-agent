UV ?= uv
PYTHON ?= python3
NOTIFICATION_REPOSITORY ?= ../notification-service
export NOTIFICATION_REPOSITORY
DEMO_ENV_FILE ?= .env.demo.example
BENCH_ARGS ?=
BENCH_DIR ?= reports
BENCH_NAME ?= evaluation
INVENTORY_ARGS ?=
REACT_ARGS ?=
METRICS_REPORT_ARGS ?=
export DEMO_ENV_FILE
COMPOSE = docker compose -f compose.yaml
METRICS = $(COMPOSE) -f compose.metrics.yaml
DEMO = SUPPORT_ENV_FILE="$(DEMO_ENV_FILE)" docker compose --env-file "$(DEMO_ENV_FILE)" -f compose.yaml -f compose.demo.yaml
.DEFAULT_GOAL := help

.PHONY: help install check test test-postgres migrate ingest run mcp up down logs demo demo-check demo-down models contracts bench-dev bench-test up-reranker security-model security-audit ai-inventory ai-inventory-check react-model metrics-report metrics-up metrics-down metrics-check
help:
	@echo "install        - установить зафиксированные зависимости"
	@echo "check          - форматирование, анализ и тесты без внешних API"
	@echo "test-postgres  - тесты с отдельным PostgreSQL и pgvector"
	@echo "migrate/ingest - подготовить локальную БД и индекс документов"
	@echo "run/mcp        - запустить HTTP или MCP stdio"
	@echo "up/down/logs   - управление Docker Compose"
	@echo "demo           - локальный стенд с notification-service и имитацией SMS"
	@echo "demo-check     - сквозная проверка подтверждения и доставки в стенде"
	@echo "demo-down      - остановить демонстрационный стенд с сохранением данных"
	@echo "models         - явно проверить настроенные реальные модели"
	@echo "bench-dev/test - оценить выбранный профиль на синтетическом корпусе"
	@echo "react-model    - сравнить ReAct и agent на локальной модели"
	@echo "metrics-report - собрать отчёт из результатов контрольных прогонов"
	@echo "metrics-up/down - запустить или остановить стенд с Grafana"
	@echo "metrics-check  - проверить BM25 и сбор отчёта без модели"
	@echo "security-model - проверить сценарии безопасности на локальной модели"
	@echo "security-audit - прочитать журнал безопасности локально"
	@echo "ai-inventory   - собрать реестр моделей, данных и политик"
	@echo "up-reranker    - запустить Compose с локальным CPU-реранкером"

install:
	$(UV) sync --frozen
check:
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .
	$(UV) run --frozen $(PYTHON) scripts/export_contract.py --check
	$(UV) run --frozen pytest -m "not postgres" -q
test:
	$(UV) run --frozen pytest -m "not postgres" -q
test-postgres:
	$(UV) run --frozen $(PYTHON) scripts/test_postgres.py
migrate:
	$(UV) run --frozen support-agent migrate
ingest:
	$(UV) run --frozen support-agent ingest
run:
	$(UV) run --frozen uvicorn support_agent.api:app --host 127.0.0.1 --port 8090 --no-access-log
mcp:
	$(UV) run --frozen support-agent-mcp
models:
	$(UV) run --frozen support-agent check-models
bench-dev bench-test:
	$(UV) run --frozen $(PYTHON) scripts/benchmark.py --split $(@:bench-%=%) --output "$(BENCH_DIR)/$(BENCH_NAME)-$(@:bench-%=%).json" $(BENCH_ARGS)
security-model:
	$(UV) run --frozen $(PYTHON) scripts/security_eval.py
react-model:
	$(UV) run --frozen $(PYTHON) scripts/react_eval.py $(REACT_ARGS)
metrics-report:
	$(UV) run --frozen $(PYTHON) scripts/metrics_report.py $(METRICS_REPORT_ARGS)
metrics-up:
	@test -n "$$SUPPORT_GRAFANA_PASSWORD" || (echo "Задайте SUPPORT_GRAFANA_PASSWORD" && exit 1)
	$(METRICS) up --build -d --wait
metrics-down:
	$(METRICS) down
metrics-check:
	SUPPORT_SEARCH_MODE=bm25 $(MAKE) bench-dev BENCH_NAME=metrics-smoke BENCH_DIR=reports/metrics BENCH_ARGS=--lexical-only
	$(MAKE) metrics-report METRICS_REPORT_ARGS='--benchmark reports/metrics/metrics-smoke-dev.json --baseline examples/benchmark/bm25-dev-baseline.json --output reports/metrics/smoke.md'
security-audit:
	$(UV) run --frozen support-agent security-audit
ai-inventory ai-inventory-check:
	$(UV) run --frozen $(PYTHON) scripts/ai_inventory.py $(if $(filter ai-inventory-check,$@),--check) $(INVENTORY_ARGS)
contracts:
	$(UV) run --frozen $(PYTHON) scripts/export_contract.py
up:
	$(COMPOSE) up --build -d --wait
up-reranker:
	$(COMPOSE) -f compose.reranker.yaml up --build -d --wait
down:
	$(COMPOSE) down
logs:
	$(COMPOSE) logs --tail 100 app
demo:
	@test -f "$(NOTIFICATION_REPOSITORY)/services/dispatcher/pyproject.toml" || (echo "Нужен соседний notification-service или NOTIFICATION_REPOSITORY" && exit 1)
	$(DEMO) up --build -d --wait
	$(DEMO) exec -T app support-agent seed-demo
	@echo "Откройте http://$$($(DEMO) port app 8000), токен local-demo-operator"
demo-check:
	$(UV) run --frozen $(PYTHON) scripts/check_demo.py
demo-down:
	$(DEMO) down
