"""Structured JSON request-logging middleware (never logs secrets, tokens, or bodies)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from recsys.logger import get_logger

logger = get_logger("app.backend.requests")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs method, path, status, latency_ms, request_id, and client IP as JSON."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id

        # Explicitly omit Authorization, Cookie, and request body to prevent secret leakage.
        record = {
            "event": "http_request",
            "request_id": req_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "client_ip": request.client.host if request.client else "unknown",
        }
        logger.info("%s", json.dumps(record))
        return response
