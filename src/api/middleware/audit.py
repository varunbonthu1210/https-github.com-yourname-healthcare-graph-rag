"""HIPAA audit middleware — logs all API access events."""
from __future__ import annotations

import time
import uuid

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = structlog.get_logger(__name__)

# Endpoints that may access PHI — always audit
PHI_ENDPOINTS = {"/api/v1/clinical/", "/api/v1/compliance/"}


class HIPAAAuditMiddleware(BaseHTTPMiddleware):
    """
    HIPAA-compliant audit middleware.
    Logs all requests to clinical/compliance endpoints with user identity,
    resource accessed, and outcome.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        start_time = time.monotonic()

        # Determine if this endpoint accesses PHI
        path = request.url.path
        is_phi_endpoint = any(path.startswith(ep) for ep in PHI_ENDPOINTS)

        # Extract user identity
        user_id = request.headers.get("X-User-ID", "anonymous")
        auth_header = request.headers.get("Authorization", "")
        is_authenticated = bool(auth_header)

        try:
            response = await call_next(request)
            duration_ms = (time.monotonic() - start_time) * 1000

            if is_phi_endpoint:
                logger.info(
                    "hipaa_access",
                    request_id=request_id,
                    method=request.method,
                    path=path,
                    user_id=user_id,
                    authenticated=is_authenticated,
                    status_code=response.status_code,
                    duration_ms=round(duration_ms, 2),
                    phi_endpoint=True,
                )
            else:
                logger.debug(
                    "api_access",
                    request_id=request_id,
                    method=request.method,
                    path=path,
                    status_code=response.status_code,
                    duration_ms=round(duration_ms, 2),
                )

            response.headers["X-Request-ID"] = request_id
            return response

        except Exception as e:
            duration_ms = (time.monotonic() - start_time) * 1000
            logger.error(
                "request_error",
                request_id=request_id,
                path=path,
                user_id=user_id,
                error=str(e),
                duration_ms=round(duration_ms, 2),
            )
            raise
