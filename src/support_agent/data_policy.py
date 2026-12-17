"""Узкая политика данных на границе модели и результатов разбора."""

import re

from support_agent.telegram_draft_views import DRAFT_CONTROL_PATTERN
from support_agent.telegram_links import LINK_CODE_PATTERN

CREDENTIAL = re.compile(
    r"(?i)\b(?:Bearer\s+[A-Za-z0-9_.~+/=-]{6,}|"
    r"(?:sk-|gh[pousr]_|xox[baprs]-|SYNTH_SECRET_)[A-Za-z0-9_-]{6,})"
)
LABELED = re.compile(
    r"(?i)\b(?:api[_ -]?key|access[_ -]?token|password|secret|пароль)"
    r"\s*[:=]\s*([\"']?)([^\s,\"';]{6,})\1"
)
EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}\b")
PHONE = re.compile(r"(?<![\w+])(?:\+\d[\d ()-]{8,20}\d|[78]\d{10})(?!\w)")
SQL_CREDENTIAL = re.compile(
    r"(?i)\b(?:postgres(?:ql)?(?:\+\w+)?|mysql)://[^\s/@]+:[^\s/@]+@[^\s\"']+"
)
TELEGRAM_CREDENTIAL = re.compile(
    rf"\b(?:\d{{5,20}}:[A-Za-z0-9_-]{{30,100}}|{LINK_CODE_PATTERN}|{DRAFT_CONTROL_PATTERN})(?![A-Za-z0-9_-])"
)


class DataPolicy:
    def __init__(self, settings):
        configured = (
            settings.api_token,
            settings.notification_token,
            settings.chat_api_key,
            settings.embeddings_api_key,
            settings.knowledge_database_url,
            settings.telegram_service_token,
            *(employee.token for employee in settings.employees),
        )
        self.secrets = tuple(
            sorted(
                {
                    secret.get_secret_value()
                    for secret in configured
                    if len(secret.get_secret_value()) >= 6
                },
                key=lambda value: (-len(value), value),
            )
        )

    def credentials(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, "[секрет]")
        value = CREDENTIAL.sub("[секрет]", value)
        value = LABELED.sub("[секрет]", value)
        value = TELEGRAM_CREDENTIAL.sub("[секрет]", value)
        return SQL_CREDENTIAL.sub("[секрет]", value)

    def text(self, value: str) -> str:
        value = EMAIL.sub("[почта]", self.credentials(value))
        return PHONE.sub("[телефон]", value)

    def result(self, value):
        if isinstance(value, dict):
            # Identifiers are opaque keys. A source whose identifier is unsafe is withheld.
            return {
                key: item if key == "notification_id" else self.result(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.result(item) for item in value]
        if isinstance(value, str):
            return self.text(value)
        return value

    def source(self, item):
        if self.text(item["source_id"]) != item["source_id"]:
            return None
        return {
            key: value if key == "source_id" else self.result(value) for key, value in item.items()
        }
