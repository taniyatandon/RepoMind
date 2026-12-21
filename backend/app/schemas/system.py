from __future__ import annotations

from typing import Literal
from pydantic import BaseModel


class ReadinessResponse(BaseModel):
    status: Literal["ok", "degraded"]
    db: Literal["ok", "error"]
    qdrant: Literal["disabled", "healthy", "degraded"]
    effective_retrieval_mode: Literal["disabled", "shadow", "vector_only"]
    circuit_breaker_state: Literal["closed", "open", "half_open"]


class VectorRuntimeStatus(BaseModel):
    qdrant_enabled: bool
    effective_retrieval_mode: Literal["disabled", "shadow", "vector_only"]
    collection_name: str
    embedding_version: str
    circuit_breaker_state: Literal["closed", "open", "half_open"]
    circuit_breaker_failure_count: int


class SanitizedRetrievalEventSummary(BaseModel):
    mode: str
    serving_path: str
    sqlite_latency_ms: float
    qdrant_latency_ms: float | None = None
    sqlite_count: int
    sqlite_code_count: int | None = None
    qdrant_count: int
    comparison_scope: str | None = None
    chunk_id_jaccard: float
    file_path_jaccard: float
    rank_agreement_top1: bool
    hydrated_filtered_count: int
    fallback_reason: str | None = None
    has_error: bool


class RetrievalTelemetrySummary(BaseModel):
    counters: dict[str, int]
    fallback_reasons: dict[str, int]
    averages: dict[str, float]
    recent_events: list[SanitizedRetrievalEventSummary]


class VectorCheckpointSummary(BaseModel):
    collection_name: str
    status: str
    last_acknowledged_chunk_id: int
    chunks_processed: int
    updated_at: str | None = None


class VectorSyncBacklogSummary(BaseModel):
    outbox_pending: int = 0
    outbox_processing: int = 0
    outbox_dead_letter: int = 0
    outbox_oldest_pending_age_seconds: float | None = None
    needs_reconcile_repo_count: int = 0
    uncleaned_tombstones_count: int = 0
    pass3_status: str = "IDLE"
    pass3_last_completed_at: str | None = None
    pass3_next_due_at: str | None = None
    pass3_lag_seconds: float | None = None
    checkpoints: list[VectorCheckpointSummary] = []
    alert_flags: list[str] = []


class VectorTelemetryResponse(BaseModel):
    runtime: VectorRuntimeStatus
    retrieval: RetrievalTelemetrySummary
    sync: VectorSyncBacklogSummary
