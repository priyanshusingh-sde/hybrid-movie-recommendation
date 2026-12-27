"""Thread-safe sliding-window rate limiter middleware (no external Redis required in dev)."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

from app.backend.errors import error_payload
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


class SlidingWindowRateLimiter:
    """In-memory per-key sliding 60-second window limiter."""

    def __init__(self, *, window_seconds: float = 60.0) -> None:
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str, limit: int) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Applies general & stricter auth rate limits per client IP + bucket."""

    def __init__(
        self,
        app: Callable,
        *,
        limiter: SlidingWindowRateLimiter,
        default_limit: int,
        auth_limit: int,
    ) -> None:
        super().__init__(app)
        self.limiter = limiter
        self.default_limit = int(default_limit)
        self.auth_limit = int(auth_limit)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if path in {"/health", "/api/v1/health", "/openapi.json", "/docs", "/redoc"}:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        is_auth = path.startswith("/api/v1/auth/login") or path.startswith("/api/v1/auth/register")
        bucket = f"{client_ip}:{'auth' if is_auth else 'api'}"
        limit = self.auth_limit if is_auth else self.default_limit
        allowed, retry_after = self.limiter.allow(bucket, limit)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content=error_payload(
                    "rate_limited",
                    f"Rate limit exceeded ({limit} requests/min). Please retry shortly.",
                    {"retry_after_seconds": retry_after},
                ),
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)
