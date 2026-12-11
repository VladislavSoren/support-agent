import logging
import secrets
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime, BaseModel, Field

from support_agent.access import LOCAL_ACTOR, Actor
from support_agent.config import InvestigationMode, Settings
from support_agent.domain import (
    CaseInput,
    Conflict,
    DecisionInput,
    DependencyUnavailable,
    DomainError,
    DraftInput,
    MessageInput,
    NotFound,
    ResourceLimit,
    SourceHit,
)
from support_agent.http_boundary import RequestBoundary
from support_agent.runtime import Runtime

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class ProfileView(BaseModel):
    demo_mode: bool
    chat_provider: str
    chat_model: str
    embeddings_provider: str
    embeddings_model: str
    search_mode: str | None = None
    investigation_mode: InvestigationMode | None = None
    reranker_enabled: bool | None = None


class CaseView(BaseModel):
    id: str
    question: str
    intent: str
    notification_id: str | None
    status: str
    answer: dict
    sources: list[SourceHit]
    notification: dict
    draft_ids: list[str]
    events: list[dict]


class DraftEdit(DraftInput):
    version: int = Field(ge=1)


def create_app(settings: Settings | None = None, runtime: Runtime | None = None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        logging.basicConfig(
            level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        logging.getLogger("support_agent").setLevel(logging.INFO)
        with nullcontext(runtime) if runtime is not None else Runtime(settings) as active:
            app.state.runtime = active
            listener = (
                active.metrics.serve(settings.metrics_host, settings.metrics_port)
                if active.metrics is not None and settings.metrics_port
                else nullcontext()
            )
            with listener:
                yield

    app = FastAPI(title="Support Agent", version="0.1.0", lifespan=lifespan)
    security = HTTPBearer(auto_error=False)

    def authorize(credentials: HTTPAuthorizationCredentials | None = Depends(security)):
        if credentials:
            candidates = [
                (LOCAL_ACTOR, settings.api_token),
                *((employee.actor, employee.token) for employee in settings.employees),
            ]
            for actor, token in candidates:
                if not settings.demo_mode and token.get_secret_value() in {
                    "local-development-change-me",
                    "local-demo-operator",
                    "local-demo-other",
                }:
                    continue
                if secrets.compare_digest(
                    credentials.credentials.encode("utf-8"),
                    token.get_secret_value().encode("utf-8"),
                ):
                    return actor
        raise HTTPException(
            401, "Требуется токен сотрудника", headers={"WWW-Authenticate": "Bearer"}
        )

    protected = Depends(authorize)

    app.add_middleware(RequestBoundary, limit=settings.http_body_limit)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        return JSONResponse(
            {
                "detail": [
                    {"loc": ["body"], "msg": "Некорректные поля запроса", "type": "value_error"}
                ]
            },
            status_code=422,
        )

    @app.exception_handler(DomainError)
    async def domain_error(request, error):
        status = next(
            (
                code
                for kind, code in (
                    (NotFound, 404),
                    (Conflict, 409),
                    (DependencyUnavailable, 503),
                    (ResourceLimit, 429),
                )
                if isinstance(error, kind)
            ),
            400,
        )
        return JSONResponse({"detail": str(error)}, status_code=status)

    @app.get("/health/live")
    def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready(request: Request):
        try:
            return request.app.state.runtime.ready()
        except Exception:
            return JSONResponse({"status": "not_ready"}, status_code=503)

    @app.get("/api/profile", dependencies=[protected], response_model=ProfileView)
    def profile():
        return {
            "demo_mode": settings.demo_mode,
            "chat_provider": settings.chat_provider,
            "chat_model": settings.chat_model,
            "embeddings_provider": settings.embeddings_provider,
            "embeddings_model": settings.embeddings_model,
            "search_mode": settings.search_mode,
            "investigation_mode": settings.investigation_mode,
            "reranker_enabled": settings.reranker_dir is not None,
        }

    @app.get("/api/cases")
    def cases(
        request: Request,
        actor: Actor = protected,
        mode: InvestigationMode | None = None,
        completed_from: AwareDatetime | None = None,
        completed_to: AwareDatetime | None = None,
    ):
        if (
            completed_from is not None
            and completed_to is not None
            and completed_from > completed_to
        ):
            raise HTTPException(422, "Начало периода должно быть раньше окончания")
        return request.app.state.runtime.cases.list(
            actor=actor, mode=mode, completed_from=completed_from, completed_to=completed_to
        )

    @app.post(
        "/api/cases", status_code=201, response_model=CaseView, response_model_exclude_unset=True
    )
    def create_case(payload: CaseInput, request: Request, actor: Actor = protected):
        return request.app.state.runtime.cases.create(payload, actor=actor)

    @app.get("/api/cases/{case_id}", response_model=CaseView, response_model_exclude_unset=True)
    def get_case(case_id: str, request: Request, actor: Actor = protected):
        return request.app.state.runtime.cases.get(case_id, actor=actor)

    @app.post(
        "/api/cases/{case_id}/messages", response_model=CaseView, response_model_exclude_unset=True
    )
    def message(case_id: str, payload: MessageInput, request: Request, actor: Actor = protected):
        return request.app.state.runtime.cases.message(case_id, payload, actor=actor)

    @app.post("/api/cases/{case_id}/drafts", status_code=201)
    def prepare(case_id: str, payload: DraftInput, request: Request, actor: Actor = protected):
        return request.app.state.runtime.actions.prepare(
            case_id, **payload.model_dump(), actor=actor
        )

    @app.get("/api/drafts/{draft_id}")
    def draft(draft_id: str, request: Request, actor: Actor = protected):
        return request.app.state.runtime.actions.get(draft_id, actor=actor)

    @app.get("/api/drafts/{draft_id}/delivery")
    def delivery(draft_id: str, request: Request, actor: Actor = protected):
        runtime = request.app.state.runtime
        with runtime.budget.admit(actor):
            return runtime.actions.delivery(draft_id, actor=actor)

    @app.patch("/api/drafts/{draft_id}")
    def edit(draft_id: str, payload: DraftEdit, request: Request, actor: Actor = protected):
        return request.app.state.runtime.actions.edit(
            draft_id,
            payload.version,
            DraftInput.model_validate(payload.model_dump(exclude={"version"})),
            actor=actor,
        )

    @app.post("/api/drafts/{draft_id}/decision")
    def decide(draft_id: str, payload: DecisionInput, request: Request, actor: Actor = protected):
        runtime = request.app.state.runtime
        with runtime.budget.admit(actor):
            return runtime.approvals.decide(
                draft_id, payload.version, payload.approved, actor=actor
            )

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
