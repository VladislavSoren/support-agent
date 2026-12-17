from contextlib import ExitStack

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy import text

from support_agent.actions import ActionService
from support_agent.audit import SecurityAudit
from support_agent.budget import RunBudget
from support_agent.config import Settings
from support_agent.data_policy import DataPolicy
from support_agent.db import make_database
from support_agent.knowledge import KnowledgeService
from support_agent.locks import OperationLocks
from support_agent.metrics import InvestigationMetrics
from support_agent.models import OllamaAgentModel, build_chat, build_embeddings
from support_agent.notification_access import NotificationAccess
from support_agent.notifications import NotificationClient
from support_agent.service import CaseService
from support_agent.telegram_drafts import TelegramDrafts
from support_agent.telegram_links import TelegramLinks
from support_agent.tools import build_tools
from support_agent.workflow import ApprovalWorkflow, InvestigationWorkflow


class Runtime:
    def __init__(
        self,
        settings: Settings,
        *,
        chat=None,
        embeddings=None,
        notifications=None,
        agent_model=None,
    ):
        self.settings = settings
        self.engine, self.sessions = make_database(settings.database_url)
        self.stack = ExitStack()
        self.locks = OperationLocks(self.engine)
        self.metrics = (
            InvestigationMetrics(settings.investigation_mode) if settings.metrics_port else None
        )
        self.data_policy = DataPolicy(settings)
        self.knowledge = KnowledgeService(
            settings,
            self.sessions,
            embeddings or build_embeddings(settings),
            data_policy=self.data_policy,
        )
        self.chat = chat or build_chat(settings)
        self.agent_model = agent_model or OllamaAgentModel(settings)
        self.notifications = notifications or NotificationClient(
            settings.notification_url,
            settings.notification_token.get_secret_value(),
            settings.http_timeout,
        )
        self.notification_access = NotificationAccess(self.sessions, self.notifications, settings)
        self.notification_access.data_policy = self.data_policy
        self.audit = SecurityAudit(self.sessions)
        self.notification_access.audit = self.audit
        self.budget = RunBudget(settings, self.sessions, self.locks, self.notification_access)
        self.telegram_links = TelegramLinks(
            settings, self.sessions, self.locks, self.notification_access
        )
        self.actions = ActionService(self.sessions, self.notifications, self.notification_access)

    def __enter__(self):
        try:
            if self.engine.dialect.name == "postgresql":
                dsn = self.settings.database_url.replace("postgresql+psycopg://", "postgresql://")
                self.checkpointer = self.stack.enter_context(PostgresSaver.from_conn_string(dsn))
                with self.locks.acquire("checkpoint-setup"):
                    self.checkpointer.setup()
            else:
                self.settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                self.checkpointer = self.stack.enter_context(
                    SqliteSaver.from_conn_string(str(self.settings.checkpoint_path)),
                )
                self.checkpointer.setup()
            self.tools = build_tools(self.knowledge, self.notification_access, self.actions)
            self.workflow = InvestigationWorkflow(
                self.settings,
                self.tools,
                self.chat,
                self.checkpointer,
                self.knowledge,
                self.agent_model,
                self.notification_access,
                self.data_policy,
            )
            self.approvals = ApprovalWorkflow(self.actions, self.checkpointer, self.locks)
            self.actions.on_prepare = self.approvals.start
            self.cases = CaseService(
                self.sessions,
                self.workflow,
                self.locks,
                self.settings.max_graph_steps,
                self.notification_access,
                self.data_policy,
                self.budget,
                self.metrics,
            )
            self.telegram_drafts = TelegramDrafts(self)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        self.stack.close()
        self.notifications.close()
        self.engine.dispose()

    def ready(self):
        with self.engine.connect() as db:
            db.execute(text("SELECT 1 FROM support_cases LIMIT 1"))
            revision = db.execute(text("SELECT version_num FROM alembic_version")).scalar()
            if revision != "0007":
                raise RuntimeError("Схема приложения требует миграции")
        return {
            "status": "ready",
            "demo_mode": self.settings.demo_mode,
            "chat_provider": self.settings.chat_provider,
            "embeddings_provider": self.settings.embeddings_provider,
        }
