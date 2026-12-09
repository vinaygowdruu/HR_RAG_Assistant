"""One error envelope for every failure: ``{request_id, error: {code, message, details}}``."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..agent.service import ThreadAccessError
from ..core.logging import get_logger, request_id_var

log = get_logger(__name__)

_CODES = {
    400: "BAD_REQUEST",
    401: "UNAUTHENTICATED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    413: "FILE_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMITED",
    500: "INTERNAL_ERROR",
    503: "UPSTREAM_UNAVAILABLE",
}


def envelope(status: int, message: str, details: list | None = None, code: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "request_id": request_id_var.get() or "",
            "error": {
                "code": code or _CODES.get(status, "ERROR"),
                "message": message,
                "details": details or [],
            },
        },
    )


def _is_upstream(exc: Exception) -> bool:
    name = type(exc).__module__ + "." + type(exc).__name__
    return any(x in name for x in ("openai", "httpx", "APIConnection", "RateLimit", "Timeout", "psycopg"))


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        resp = envelope(exc.status_code, str(exc.detail))
        for k, v in (exc.headers or {}).items():
            resp.headers[k] = v
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [
            {"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
            for e in exc.errors()
        ]
        return envelope(422, "request validation failed", details)

    @app.exception_handler(ThreadAccessError)
    async def thread_error(request: Request, exc: ThreadAccessError):
        return envelope(403, "thread not found or not owned by the caller")

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        if _is_upstream(exc):
            log.error("upstream failure: %s", type(exc).__name__)
            return envelope(503, "a dependency (model or database) is unavailable, please retry")
        log.exception("unhandled error")
        return envelope(500, "internal error")
