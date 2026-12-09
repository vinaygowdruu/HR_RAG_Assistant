"""FastAPI application factory."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select, text

from .. import __version__
from ..core.db import Chunk, init_db, session_scope
from ..core.logging import configure_logging, get_logger, log_event, request_id_var
from ..core.settings import get_settings
from .deps import Principal, get_principal
from .errors import envelope, install_error_handlers
from .routes import chat, documents, threads

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db()
    log_event(
        log,
        "api started",
        environment=settings.environment,
        auth_mode=settings.auth_mode,
        llm_provider=settings.llm_provider,
    )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name, version=__version__, lifespan=lifespan, docs_url="/docs", redoc_url=None
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex[:20]}"
        token = request_id_var.set(rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        if request.url.path not in ("/v1/health",):
            log_event(
                log,
                "request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=int((time.perf_counter() - start) * 1000),
                request_id=rid,
            )
        return response

    install_error_handlers(app)

    @app.get("/v1/health", tags=["ops"])
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/ready", tags=["ops"])
    def ready():
        checks: dict[str, object] = {}
        try:
            with session_scope() as s:
                s.execute(text("SELECT 1"))
                checks["chunks_indexed"] = s.scalar(select(func.count()).select_from(Chunk)) or 0
            checks["database"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["database"] = f"error: {type(exc).__name__}"
        checks["llm_configured"] = settings.llm_provider == "fake" or bool(settings.openai_api_key)
        ok = checks["database"] == "ok" and checks["llm_configured"]
        if not ok:
            return envelope(503, "not ready", [checks])
        return {"status": "ready", **checks}

    @app.get("/v1/me", tags=["ops"])
    def me(p: Principal = Depends(get_principal)) -> dict:
        return {"user_id": p.user_id, "roles": sorted(p.roles)}

    app.include_router(chat.router)
    app.include_router(threads.router)
    app.include_router(documents.router)
    return app


app = create_app()
