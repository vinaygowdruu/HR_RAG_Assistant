"""Authentication, role checks, rate limiting and shared singletons for the API."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache

import jwt
from fastapi import Depends, Header, HTTPException, status

from ..agent.service import AssistantService
from ..core.settings import get_settings

ROLES = {"employee", "hr_agent", "doc_admin", "reviewer", "admin"}


@dataclass(frozen=True)
class Principal:
    user_id: str
    roles: frozenset[str] = field(default_factory=frozenset)

    def has(self, *roles: str) -> bool:
        return "admin" in self.roles or any(r in self.roles for r in roles)


@lru_cache(maxsize=1)
def _api_keys() -> dict[str, Principal]:
    keys: dict[str, Principal] = {}
    for entry in get_settings().api_keys.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) < 2:
            continue
        key, user = parts[0], parts[1]
        roles = {r for r in (parts[2].split("|") if len(parts) > 2 else ["employee"]) if r in ROLES}
        keys[key] = Principal(user, frozenset(roles | {"employee"}))
    return keys


def _unauth(msg: str = "missing or invalid credentials") -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=msg, headers={"WWW-Authenticate": "Bearer"})


def get_principal(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> Principal:
    s = get_settings()
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()

    if s.auth_mode == "none":
        return Principal("dev-user", frozenset(ROLES))

    if s.auth_mode == "api_key":
        key = x_api_key or token
        if not key or key not in _api_keys():
            raise _unauth()
        return _api_keys()[key]

    # jwt
    if not token:
        raise _unauth()
    if not s.jwt_secret:
        raise HTTPException(500, detail="JWT auth is enabled but JWT_SECRET is not configured")
    try:
        claims = jwt.decode(
            token,
            s.jwt_secret,
            algorithms=[s.jwt_algorithm],
            audience=s.jwt_audience,
            issuer=s.jwt_issuer,
            options={"require": ["sub", "exp"], "verify_aud": bool(s.jwt_audience)},
        )
    except jwt.PyJWTError as exc:
        raise _unauth(f"invalid token: {exc}") from exc
    raw = claims.get("roles") or claims.get("groups") or []
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    roles = {r for r in raw if r in ROLES} | {"employee"}
    return Principal(str(claims["sub"]), frozenset(roles))


def require_role(*roles: str):
    def checker(p: Principal = Depends(get_principal)) -> Principal:
        if not p.has(*roles):
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail=f"requires role: {' or '.join(roles)}")
        return p

    return checker


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS, detail="rate limit exceeded, try again shortly"
                )
            q.append(now)


_limiter: RateLimiter | None = None
_service: AssistantService | None = None
_service_lock = threading.Lock()


def rate_limited(p: Principal = Depends(get_principal)) -> Principal:
    global _limiter
    if _limiter is None:
        _limiter = RateLimiter(get_settings().rate_limit_per_minute)
    _limiter.check(p.user_id)
    return p


def get_service() -> AssistantService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = AssistantService()
    return _service


def reset_singletons() -> None:
    global _service, _limiter
    _service = None
    _limiter = None
    _api_keys.cache_clear()
