from __future__ import annotations

import asyncio
from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.user import User
from app.schemas.system import ReadinessResponse, VectorTelemetryResponse
from app.security import get_current_user
from app.services.vector_store import create_vector_store, get_last_vector_store
from app.services.vector_store.outbox_service import get_vector_sync_backlog_stats
from app.services.vector_store.retrieval_service import get_sanitized_vector_telemetry

health_router = APIRouter(prefix="/health", tags=["Health"])
system_router = APIRouter(prefix="/system", tags=["System"])


def _inspect_breaker() -> tuple[str, int]:
    store = get_last_vector_store()
    if store is None:
        return "closed", 0
    cb = getattr(store, "circuit_breaker", None)
    if cb is None:
        return "closed", 0
    return str(cb.state), int(cb.failure_count)


@health_router.get("/readiness", response_model=ReadinessResponse)
async def readiness_check(
    response: Response,
    strict: bool = Query(False, description="When true and QDRANT_ENABLED=true, degrade HTTP status to 503 if Qdrant is unavailable."),
    db: Session = Depends(get_db),
):
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_status = "error"

    qdrant_status = "disabled"
    breaker_state, _failures = _inspect_breaker()

    if settings.QDRANT_ENABLED:
        shared_store = get_last_vector_store()
        ephemeral = False
        probe_store = shared_store
        if probe_store is None:
            probe_store = create_vector_store()
            ephemeral = True
        try:
            if probe_store.enabled:
                probe_timeout = min(max(0.2, float(settings.QDRANT_TIMEOUT_SECONDS)), 2.5)
                cold_sdk_grace = 6.0 if getattr(probe_store, "_models", None) is None else 0.5
                ok = await asyncio.wait_for(
                    probe_store.health_check(),
                    timeout=probe_timeout + cold_sdk_grace,
                )
                qdrant_status = "healthy" if ok else "degraded"
                cb = getattr(probe_store, "circuit_breaker", None)
                if cb is not None:
                    breaker_state = str(cb.state)
            else:
                qdrant_status = "disabled"
        except Exception:
            qdrant_status = "degraded"
            cb = getattr(probe_store, "circuit_breaker", None)
            if cb is not None:
                breaker_state = str(cb.state)
        finally:
            if ephemeral and hasattr(probe_store, "close"):
                probe_store.close()

    overall = "ok" if db_status == "ok" and qdrant_status in {"disabled", "healthy"} else "degraded"
    if db_status != "ok" or (strict and settings.QDRANT_ENABLED and qdrant_status != "healthy"):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status=overall,
        db=db_status,
        qdrant=qdrant_status,
        effective_retrieval_mode=settings.effective_qdrant_retrieval_mode,
        circuit_breaker_state=breaker_state,
    )


@system_router.get("/vector-telemetry", response_model=VectorTelemetryResponse)
def vector_telemetry(
    recent_limit: int = Query(20, ge=1, le=50),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _ = current_user
    breaker_state, breaker_failures = _inspect_breaker()
    sync_stats = get_vector_sync_backlog_stats(db)
    payload = get_sanitized_vector_telemetry(
        circuit_breaker_state=breaker_state,
        circuit_breaker_failure_count=breaker_failures,
        sync_stats=sync_stats,
        recent_limit=recent_limit,
    )
    return VectorTelemetryResponse(**payload)
