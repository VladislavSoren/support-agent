import logging
import secrets
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from support_agent.access import LOCAL_ACTOR, Actor
from support_agent.config import Settings
from support_agent.domain import (
    CaseInput,
    Conflict,
    DecisionInput,
    DependencyUnavailable,
    DomainError,
    DraftInput,
    MessageInput,
    NotFound,
    SourceHit,
)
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
    investigation_mode: str | None = None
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
        if runtime is not None:
            app.state.runtime = runtime
            yield
        else:
            with Runtime(settings) as active:
                app.state.runtime = active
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
                if secrets.compare_digest(
                    credentials.credentials.encode("utf-8"),
                    token.get_secret_value().encode("utf-8"),
                ):
                    return actor
        raise HTTPException(
            401, "Требуется токен сотрудника", headers={"WWW-Authenticate": "Bearer"}
        )

    protected = Depends(authorize)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        correlation_id = str(uuid.uuid4())
        request.state.correlation_id = correlation_id
        try:
            content_length = int(request.headers.get("content-length", "0"))
        except ValueError:
            return JSONResponse({"detail": "Некорректная длина запроса"}, status_code=400)
        if content_length < 0:
            return JSONResponse({"detail": "Некорректная длина запроса"}, status_code=400)
        if content_length > 65536:
            return JSONResponse({"detail": "Слишком большой запрос"}, status_code=413)
        try:
            response = await call_next(request)
        except Exception as error:
            logger.warning("request_failed id=%s type=%s", correlation_id, type(error).__name__)
            response = JSONResponse({"detail": "Операция временно недоступна"}, status_code=500)
        response.headers["X-Request-ID"] = correlation_id
        logger.info(
            "request id=%s method=%s status=%s",
            correlation_id,
            request.method,
            response.status_code,
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        return JSONResponse({"detail": "Некорректные поля запроса"}, status_code=422)

    @app.exception_handler(DomainError)
    async def domain_error(request, error):
        status = (
            404
            if isinstance(error, NotFound)
            else (
                409
                if isinstance(error, Conflict)
                else (503 if isinstance(error, DependencyUnavailable) else 400)
            )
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
    def cases(request: Request, actor: Actor = protected):
        return request.app.state.runtime.cases.list(actor=actor)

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
        return request.app.state.runtime.actions.delivery(draft_id, actor=actor)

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
        return request.app.state.runtime.approvals.decide(
            draft_id,
            payload.version,
            payload.approved,
            actor=actor,
        )

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
