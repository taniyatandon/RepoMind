from datetime import datetime, timezone
from sqlalchemy import BigInteger, Boolean, Column, DateTime, Index, Integer, String, Text
from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


_BIGINT_SQLITE = BigInteger().with_variant(Integer, "sqlite")


class FileVectorVersion(Base):
    """
    Monotonic per-file synchronization version scoped by `(repository_id, repo_generation, source_type, file_path)`.
    Updating `file_a.py` only increments `file_a.py`, leaving `file_b.py` untouched.
    Intentionally has NO foreign key cascade so version fencing remains isolated and controllable.
    """

    __tablename__ = "file_vector_versions"

    repository_id = Column(Integer, primary_key=True, nullable=False)
    repo_generation = Column(String(36), primary_key=True, nullable=False)
    source_type = Column(String(32), primary_key=True, nullable=False, default="code")
    file_path = Column(String(1000), primary_key=True, nullable=False)
    file_sync_version = Column(_BIGINT_SQLITE, nullable=False, default=1)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class RepositoryVectorTombstone(Base):
    """
    Retained deletion tombstone for a deleted `(repository_id, repo_generation)` pair.
    Retained past initial deletion (24h default grace window) so delayed in-flight
    RPC zombies arriving after DELETE_REPO are cleaned by subsequent sweeps.
    Must NOT declare an ON DELETE CASCADE FK to `repositories.id`.
    """

    __tablename__ = "repository_vector_tombstones"

    repo_generation = Column(String(36), primary_key=True, nullable=False)
    repository_id = Column(Integer, nullable=False, index=True)
    deleted_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)
    cleaned_at = Column(DateTime(timezone=True), nullable=True)


class VectorSyncLease(Base):
    """
    Per-repository single-consumer coordination lease with monotonic `fencing_token`.
    Prevents concurrent backend processes or background tasks from draining the same repo out of order.
    """

    __tablename__ = "vector_sync_leases"

    lease_key = Column(String(128), primary_key=True, nullable=False)
    lease_owner = Column(String(128), nullable=False)
    fencing_token = Column(_BIGINT_SQLITE, nullable=False, default=1)
    lease_expires_at = Column(DateTime(timezone=True), nullable=False, index=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class RepositoryReconcileFlag(Base):
    """
    Tracks whether a repository generation experienced outbox overflow or requires full drift reconciliation.
    """

    __tablename__ = "repository_reconcile_flags"

    repository_id = Column(Integer, primary_key=True, nullable=False)
    repo_generation = Column(String(36), primary_key=True, nullable=False)
    needs_reconcile = Column(Boolean, nullable=False, default=False)
    reason = Column(String(255), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class VectorSyncOutbox(Base):
    """
    Transactional outbox queue for SQLite -> Qdrant vector synchronization.
    Intentionally has NO `ForeignKey("repositories.id", ondelete="CASCADE")` so `DELETE_REPO`
    events survive `db.delete(repo)` intact in the same atomic commit.
    """

    __tablename__ = "vector_sync_outbox"
    __table_args__ = (
        Index("ix_vector_sync_outbox_status_retry", "status", "next_retry_at", "id"),
        Index(
            "ix_vector_sync_outbox_repo_file_status",
            "repository_id",
            "repo_generation",
            "source_type",
            "file_path",
            "status",
        ),
    )

    id = Column(_BIGINT_SQLITE, primary_key=True, autoincrement=True)
    op_type = Column(String(32), nullable=False)  # 'UPSERT_FILE' | 'DELETE_FILE' | 'DELETE_REPO'
    repository_id = Column(Integer, nullable=False, index=True)
    repo_generation = Column(String(36), nullable=False, index=True)
    source_type = Column(String(32), nullable=False, default="code")
    file_path = Column(String(1000), nullable=True)
    collection_name = Column(String(128), nullable=False)
    sync_version = Column(_BIGINT_SQLITE, nullable=False, default=1)
    status = Column(String(24), nullable=False, default="PENDING", index=True)
    lease_owner = Column(String(128), nullable=True)
    lease_token = Column(_BIGINT_SQLITE, nullable=True)
    lease_expires_at = Column(DateTime(timezone=True), nullable=True)
    retry_count = Column(Integer, nullable=False, default=0)
    next_retry_at = Column(DateTime(timezone=True), nullable=True)
    last_error = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class VectorSyncCheckpoint(Base):
    """
    Persistent crash-safe backfill checkpoint keyed by `(scope_key)` (e.g. `global` or `repo:{id}`).
    Advanced ONLY after Qdrant confirms `upsert_points(..., wait=True)` for the complete batch,
    and fenced by monotonic `fence_token` so stale interrupted backfill workers cannot regress progress.
    """

    __tablename__ = "vector_sync_checkpoints"

    scope_key = Column(String(128), primary_key=True, nullable=False)
    collection_name = Column(String(128), nullable=False)
    repository_id = Column(Integer, nullable=True, index=True)
    last_acknowledged_chunk_id = Column(_BIGINT_SQLITE, nullable=False, default=0)
    chunks_processed = Column(_BIGINT_SQLITE, nullable=False, default=0)
    status = Column(String(24), nullable=False, default="RUNNING")
    worker_owner = Column(String(128), nullable=True)
    fence_token = Column(_BIGINT_SQLITE, nullable=False, default=1)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class VectorSyncSchedule(Base):
    """
    Restart-safe persistent schedule & resumable Qdrant cursor for bounded global Pass 3 sweeps.
    Coordinated across processes via `vector_sync_leases` (`pass3:<collection>`).
    """

    __tablename__ = "vector_sync_schedules"

    schedule_key = Column(String(128), primary_key=True, nullable=False)
    collection_name = Column(String(128), nullable=False)
    status = Column(String(24), nullable=False, default="IDLE")  # IDLE | RUNNING | COMPLETED | FAILED
    resume_cursor = Column(String(128), nullable=True)
    last_started_at = Column(DateTime(timezone=True), nullable=True)
    last_completed_at = Column(DateTime(timezone=True), nullable=True)
    next_due_at = Column(DateTime(timezone=True), nullable=True, index=True)
    worker_owner = Column(String(128), nullable=True)
    fence_token = Column(_BIGINT_SQLITE, nullable=False, default=1)
    last_error = Column(Text, nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
