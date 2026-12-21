import asyncio
from contextlib import asynccontextmanager, suppress
import logging
from pathlib import Path
from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import Base, SessionLocal, engine, is_in_memory_sqlite, migrate_user_ownership
import app.models  # noqa: F401
from app.services.code_indexing_service import cancel_background_indexing_tasks
from app.services.ingestion_service import recover_interrupted_jobs
from app.routers import (
    analysis,
    architecture,
    auth,
    conversations,
    issues,
    jobs,
    pull_requests,
    repositories,
    search,
    system,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure tables and safe migrations/FTS5 are initialized on startup
    try:
        Base.metadata.create_all(bind=engine)
        migration_status = migrate_user_ownership()
        if (
            getattr(engine.dialect, "name", "") == "sqlite"
            and isinstance(migration_status, dict)
            and not migration_status.get("fts_ready", False)
        ):
            logger.warning(
                "SQLite FTS5 initialization did not complete cleanly; "
                "retrieval will fall back to SQL LIKE candidate matching."
            )
        recovery_db = SessionLocal()
        try:
            recover_interrupted_jobs(recovery_db)
        finally:
            recovery_db.close()
        jwt_warning = settings.validate_jwt_secret()
        if jwt_warning:
            logger.warning("Security configuration warning: %s", jwt_warning)
    except Exception as e:
        logger.error(f"Database initialization error on startup: {e}", exc_info=True)

    drain_task: asyncio.Task | None = None
    if settings.QDRANT_ENABLED and settings.VECTOR_SYNC_ENABLED:
        from app.services.vector_store import get_last_vector_store
        from app.services.vector_store.outbox_service import (
            get_vector_sync_backlog_stats,
            run_background_drain_once,
            run_scheduled_pass3_once,
        )
        from app.services.vector_store.retrieval_service import get_sanitized_vector_telemetry

        async def _periodic_outbox_drain():
            cycle = 0
            while True:
                await run_background_drain_once()
                if settings.VECTOR_PASS3_ENABLED:
                    await run_scheduled_pass3_once()
                cycle += 1
                if cycle % 10 == 0:
                    try:
                        tdb = SessionLocal()
                        try:
                            stats = get_vector_sync_backlog_stats(tdb)
                        finally:
                            tdb.close()
                        st = get_last_vector_store()
                        cb = getattr(st, "circuit_breaker", None) if st is not None else None
                        snap = get_sanitized_vector_telemetry(
                            circuit_breaker_state=cb.state if cb is not None else "closed",
                            circuit_breaker_failure_count=cb.failure_count if cb is not None else 0,
                            sync_stats=stats,
                        )
                        logger.info("vector_sync_periodic_summary %s", snap["sync"])
                    except Exception as log_exc:
                        logger.warning("Periodic vector telemetry summary failed: %s", log_exc)
                await asyncio.sleep(30.0)

        drain_task = asyncio.create_task(_periodic_outbox_drain())

    try:
        yield
    finally:
        await cancel_background_indexing_tasks()
        if drain_task is not None:
            drain_task.cancel()
            with suppress(asyncio.CancelledError):
                await drain_task
        if not is_in_memory_sqlite(engine):
            engine.dispose()

app = FastAPI(
    title="RepoMind API",
    description="Open-Source Project Intelligence & Issue Triage Agent Backend API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health & Root endpoints
@app.get("/")
def root():
    return {
        "name": "RepoMind API",
        "description": "Open-Source Project Intelligence & Issue Triage Agent",
        "version": "1.0.0",
        "status": "online",
        "docs_url": "/docs",
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "RepoMind API",
        "version": "1.0.0",
    }

# API Router mounted under /api
api_router = APIRouter(prefix="/api")
api_router.add_api_route("/health", health_check, methods=["GET"], tags=["Health"])
api_router.include_router(auth.router)
api_router.include_router(repositories.router)
api_router.include_router(issues.router)
api_router.include_router(jobs.router)
api_router.include_router(analysis.router)
api_router.include_router(pull_requests.router)
api_router.include_router(search.router)
api_router.include_router(conversations.router)
api_router.include_router(system.health_router)
api_router.include_router(system.system_router)
api_router.include_router(architecture.router)

app.include_router(api_router)

# Frontend static build serving at /app
frontend_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if frontend_dist.exists() and (frontend_dist / "index.html").exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
