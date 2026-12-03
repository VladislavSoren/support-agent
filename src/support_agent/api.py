import logging
import secrets
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import Field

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
)
from support_agent.runtime import Runtime

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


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
        expected = settings.api_token.get_secret_value()
        if not credentials or not secrets.compare_digest(
            credentials.credentials.encode("utf-8"),
            expected.encode("utf-8"),
        ):
            raise HTTPException(
                401, "Требуется токен сотрудника", headers={"WWW-Authenticate": "Bearer"}
            )

    protected = [Depends(authorize)]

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
        response = await call_next(request)
        response.headers["X-Request-ID"] = correlation_id
        logger.info(
            "request id=%s method=%s status=%s",
            correlation_id,
            request.method,
            response.status_code,
        )
        return response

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

    @app.get("/api/profile", dependencies=protected)
    def profile():
        return {
            "demo_mode": settings.demo_mode,
            "chat_provider": settings.chat_provider,
            "chat_model": settings.chat_model,
            "embeddings_provider": settings.embeddings_provider,
            "embeddings_model": settings.embeddings_model,
        }

    @app.get("/api/cases", dependencies=protected)
    def cases(request: Request):
        return request.app.state.runtime.cases.list()

    @app.post("/api/cases", dependencies=protected, status_code=201)
    def create_case(payload: CaseInput, request: Request):
        return request.app.state.runtime.cases.create(payload)

    @app.get("/api/cases/{case_id}", dependencies=protected)
    def get_case(case_id: str, request: Request):
        return request.app.state.runtime.cases.get(case_id)

    @app.post("/api/cases/{case_id}/messages", dependencies=protected)
    def message(case_id: str, payload: MessageInput, request: Request):
        return request.app.state.runtime.cases.message(case_id, payload)

    @app.post("/api/cases/{case_id}/drafts", dependencies=protected, status_code=201)
    def prepare(case_id: str, payload: DraftInput, request: Request):
        return request.app.state.runtime.tools["prepare_notification"].invoke(
            {**payload.model_dump(), "case_id": case_id},
        )

    @app.get("/api/drafts/{draft_id}", dependencies=protected)
    def draft(draft_id: str, request: Request):
        return request.app.state.runtime.actions.get(draft_id)

    @app.get("/api/drafts/{draft_id}/delivery", dependencies=protected)
    def delivery(draft_id: str, request: Request):
        return request.app.state.runtime.actions.delivery(draft_id)

    @app.patch("/api/drafts/{draft_id}", dependencies=protected)
    def edit(draft_id: str, payload: DraftEdit, request: Request):
        return request.app.state.runtime.actions.edit(
            draft_id,
            payload.version,
            DraftInput.model_validate(payload.model_dump(exclude={"version"})),
        )

    @app.post("/api/drafts/{draft_id}/decision", dependencies=protected)
    def decide(draft_id: str, payload: DecisionInput, request: Request):
        return request.app.state.runtime.approvals.decide(
            draft_id,
            payload.version,
            payload.approved,
        )

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
