#!/usr/bin/env bash
set -euo pipefail
APP_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$APP_ROOT"
export SUPPORT_ENV_FILE=.env.demo.example
exec docker compose --env-file .env.demo.example -f compose.yaml -f compose.demo.yaml exec -T app support-agent-mcp
