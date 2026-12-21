from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
import os
from typing import Any, Callable, Sequence
import uuid

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.vector_sync import (
    FileVectorVersion,
    RepositoryReconcileFlag,
    RepositoryVectorTombstone,
    VectorSyncCheckpoint,
    VectorSyncLease,
    VectorSyncOutbox,
    VectorSyncSchedule,
)
from app.services.vector_store import (
    CodeChunkSyncSpec,
    MiniLMEmbedder,
    MiniLMEmbedderUnavailableError,
    VectorPoint,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
    build_code_window_points,
    create_vector_store,
    get_minilm_embedder,
    redact_qdrant_secrets,
)

logger = logging.getLogger(__name__)

OUTBOX_STATUS_PENDING = "PENDING"
OUTBOX_STATUS_PROCESSING = "PROCESSING"
OUTBOX_STATUS_DONE = "DONE"
OUTBOX_STATUS_SUPERSEDED = "SUPERSEDED"
OUTBOX_STATUS_DEAD_LETTER = "DEAD_LETTER"

OP_UPSERT_FILE = "UPSERT_FILE"
OP_DELETE_FILE = "DELETE_FILE"
OP_DELETE_REPO = "DELETE_REPO"

FILE_MUTATION_OPS = (OP_UPSERT_FILE, OP_DELETE_FILE)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _ensure_repo_generation(repository_id: int, repo_generation: str | None) -> str:
    clean = (repo_generation or "").strip()
    if not clean:
        raise ValueError(f"Repository {repository_id} missing non-empty vector_generation")
    return clean


def _mark_needs_reconcile(
    db: Session,
    *,
    repository_id: int,
    repo_generation: str,
    reason: str,
    now: datetime,
) -> None:
    flag = (
        db.query(RepositoryReconcileFlag)
        .filter(
            RepositoryReconcileFlag.repository_id == repository_id,
            RepositoryReconcileFlag.repo_generation == repo_generation,
        )
        .first()
    )
    if flag is None:
        flag = RepositoryReconcileFlag(
            repository_id=repository_id,
            repo_generation=repo_generation,
            needs_reconcile=True,
            reason=reason[:255],
            updated_at=now,
        )
        db.add(flag)
    else:
        flag.needs_reconcile = True
        flag.reason = reason[:255]
        flag.updated_at = now


def _bump_file_sync_version(
    db: Session,
    *,
    repository_id: int,
    repo_generation: str,
    source_type: str,
    file_path: str,
    now: datetime,
) -> int:
    row = (
        db.query(FileVectorVersion)
        .filter(
            FileVectorVersion.repository_id == repository_id,
            FileVectorVersion.repo_generation == repo_generation,
            FileVectorVersion.source_type == source_type,
            FileVectorVersion.file_path == file_path,
        )
        .first()
    )
    if row is None:
        row = FileVectorVersion(
            repository_id=repository_id,
            repo_generation=repo_generation,
            source_type=source_type,
            file_path=file_path,
            file_sync_version=1,
            updated_at=now,
        )
        db.add(row)
        return 1
    next_version = int(row.file_sync_version) + 1
    row.file_sync_version = next_version
    row.updated_at = now
    return next_version


def _enqueue_file_operation(
    db: Session,
    *,
    op_type: str,
    repository_id: int,
    repo_generation: str,
    file_path: str,
    source_type: str = "code",
    collection_name: str | None = None,
    enabled: bool | None = None,
    now: datetime | None = None,
) -> VectorSyncOutbox | None:
    """
    Appends a file-level vector sync outbox operation inside the caller's uncommitted transaction.

    Enforces Condition S1 (only supersedes earlier PENDING file ops for the exact same
    `(repository_id, repo_generation, source_type, file_path)`) and overflow bounds.
    Never calls `db.commit()` or `db.rollback()`.
    """
    is_enabled = settings.QDRANT_ENABLED if enabled is None else bool(enabled)
    if not is_enabled:
        return None

    clean_gen = _ensure_repo_generation(repository_id, repo_generation)
    ts = _as_utc(now) or _utcnow()
    col_name = (collection_name or settings.QDRANT_COLLECTION).strip()

    new_version = _bump_file_sync_version(
        db,
        repository_id=repository_id,
        repo_generation=clean_gen,
        source_type=source_type,
        file_path=file_path,
        now=ts,
    )

    # Condition S1: file-scoped supersession only (unrelated files & DELETE_REPO untouched)
    db.query(VectorSyncOutbox).filter(
        VectorSyncOutbox.repository_id == repository_id,
        VectorSyncOutbox.repo_generation == clean_gen,
        VectorSyncOutbox.source_type == source_type,
        VectorSyncOutbox.file_path == file_path,
        VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
        VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
        VectorSyncOutbox.sync_version < new_version,
    ).update(
        {
            "status": OUTBOX_STATUS_SUPERSEDED,
            "updated_at": ts,
        },
        synchronize_session=False,
    )

    # Check per-repo and global overflow ceiling (DELETE_REPO / tombstones never purged)
    max_repo_pending = max(1, int(settings.VECTOR_OUTBOX_MAX_PENDING))
    max_global_pending = max(1, int(settings.VECTOR_OUTBOX_MAX_GLOBAL_PENDING))

    repo_pending_count = (
        db.query(func.count(VectorSyncOutbox.id))
        .filter(
            VectorSyncOutbox.repository_id == repository_id,
            VectorSyncOutbox.repo_generation == clean_gen,
            VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
            VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
        )
        .scalar()
        or 0
    )
    global_pending_count = (
        db.query(func.count(VectorSyncOutbox.id))
        .filter(
            VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
            VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
        )
        .scalar()
        or 0
    )

    if repo_pending_count >= max_repo_pending or global_pending_count >= max_global_pending:
        logger.warning(
            "Vector outbox overflow threshold reached (repo_id=%s pending=%d/%d global=%d/%d); "
            "purging pending file rows and flagging repository for reconciliation.",
            repository_id,
            repo_pending_count,
            max_repo_pending,
            global_pending_count,
            max_global_pending,
        )
        db.query(VectorSyncOutbox).filter(
            VectorSyncOutbox.repository_id == repository_id,
            VectorSyncOutbox.repo_generation == clean_gen,
            VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
            VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
        ).update(
            {
                "status": OUTBOX_STATUS_SUPERSEDED,
                "updated_at": ts,
            },
            synchronize_session=False,
        )
        _mark_needs_reconcile(
            db,
            repository_id=repository_id,
            repo_generation=clean_gen,
            reason="outbox_overflow",
            now=ts,
        )
        db.flush()
        return None

    op = VectorSyncOutbox(
        op_type=op_type,
        repository_id=repository_id,
        repo_generation=clean_gen,
        source_type=source_type,
        file_path=file_path,
        collection_name=col_name,
        sync_version=new_version,
        status=OUTBOX_STATUS_PENDING,
        retry_count=0,
        created_at=ts,
        updated_at=ts,
    )
    db.add(op)
    db.flush()
    return op


def enqueue_file_upsert(
    db: Session,
    *,
    repository_id: int,
    repo_generation: str,
    file_path: str,
    source_type: str = "code",
    collection_name: str | None = None,
    enabled: bool | None = None,
    now: datetime | None = None,
) -> VectorSyncOutbox | None:
    return _enqueue_file_operation(
        db,
        op_type=OP_UPSERT_FILE,
        repository_id=repository_id,
        repo_generation=repo_generation,
        file_path=file_path,
        source_type=source_type,
        collection_name=collection_name,
        enabled=enabled,
        now=now,
    )


def enqueue_file_deletes(
    db: Session,
    *,
    repository_id: int,
    repo_generation: str,
    file_paths: Sequence[str],
    source_type: str = "code",
    collection_name: str | None = None,
    enabled: bool | None = None,
    now: datetime | None = None,
) -> list[VectorSyncOutbox]:
    is_enabled = settings.QDRANT_ENABLED if enabled is None else bool(enabled)
    if not is_enabled:
        return []

    ops: list[VectorSyncOutbox] = []
    for file_path in sorted({fp for fp in file_paths if fp}):
        op = _enqueue_file_operation(
            db,
            op_type=OP_DELETE_FILE,
            repository_id=repository_id,
            repo_generation=repo_generation,
            file_path=file_path,
            source_type=source_type,
            collection_name=collection_name,
            enabled=True,
            now=now,
        )
        if op is not None:
            ops.append(op)
    return ops


def enqueue_repo_delete(
    db: Session,
    *,
    repository_id: int,
    repo_generation: str,
    source_type: str = "code",
    collection_name: str | None = None,
    enabled: bool | None = None,
    now: datetime | None = None,
) -> VectorSyncOutbox | None:
    """
    Records a deletion tombstone, supersedes all PENDING file operations for `(repository_id, repo_generation)`
    (Condition S2), and enqueues `DELETE_REPO` inside the caller's atomic transaction.
    """
    is_enabled = settings.QDRANT_ENABLED if enabled is None else bool(enabled)
    if not is_enabled:
        return None

    clean_gen = _ensure_repo_generation(repository_id, repo_generation)
    ts = _as_utc(now) or _utcnow()
    col_name = (collection_name or settings.QDRANT_COLLECTION).strip()

    tombstone = (
        db.query(RepositoryVectorTombstone)
        .filter(RepositoryVectorTombstone.repo_generation == clean_gen)
        .first()
    )
    if tombstone is None:
        tombstone = RepositoryVectorTombstone(
            repo_generation=clean_gen,
            repository_id=repository_id,
            deleted_at=ts,
            cleaned_at=None,
        )
        db.add(tombstone)
    else:
        tombstone.deleted_at = ts
        tombstone.cleaned_at = None

    # Condition S2: supersede all queued PENDING file ops for this deleted generation
    db.query(VectorSyncOutbox).filter(
        VectorSyncOutbox.repository_id == repository_id,
        VectorSyncOutbox.repo_generation == clean_gen,
        VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
        VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
    ).update(
        {
            "status": OUTBOX_STATUS_SUPERSEDED,
            "updated_at": ts,
        },
        synchronize_session=False,
    )

    # Supersede any duplicate prior PENDING DELETE_REPO rows for same generation
    max_ver = (
        db.query(func.max(VectorSyncOutbox.sync_version))
        .filter(
            VectorSyncOutbox.repository_id == repository_id,
            VectorSyncOutbox.repo_generation == clean_gen,
            VectorSyncOutbox.op_type == OP_DELETE_REPO,
        )
        .scalar()
        or 0
    )
    next_ver = int(max_ver) + 1
    db.query(VectorSyncOutbox).filter(
        VectorSyncOutbox.repository_id == repository_id,
        VectorSyncOutbox.repo_generation == clean_gen,
        VectorSyncOutbox.op_type == OP_DELETE_REPO,
        VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
    ).update(
        {
            "status": OUTBOX_STATUS_SUPERSEDED,
            "updated_at": ts,
        },
        synchronize_session=False,
    )

    op = VectorSyncOutbox(
        op_type=OP_DELETE_REPO,
        repository_id=repository_id,
        repo_generation=clean_gen,
        source_type=source_type,
        file_path=None,
        collection_name=col_name,
        sync_version=next_ver,
        status=OUTBOX_STATUS_PENDING,
        retry_count=0,
        created_at=ts,
        updated_at=ts,
    )
    db.add(op)
    db.flush()
    return op


class _ClaimedSnapshot:
    __slots__ = (
        "op_id",
        "op_type",
        "repository_id",
        "repo_generation",
        "source_type",
        "file_path",
        "collection_name",
        "op_sync_version",
        "lease_token",
        "retry_count",
        "tombstoned",
        "repo_matches_gen",
        "authoritative_sync_version",
        "chunks",
    )

    def __init__(
        self,
        *,
        op_id: int,
        op_type: str,
        repository_id: int,
        repo_generation: str,
        source_type: str,
        file_path: str | None,
        collection_name: str,
        op_sync_version: int,
        lease_token: int,
        retry_count: int,
        tombstoned: bool,
        repo_matches_gen: bool,
        authoritative_sync_version: int,
        chunks: list[tuple[int, str, str, str, int, int]],
    ):
        self.op_id = op_id
        self.op_type = op_type
        self.repository_id = repository_id
        self.repo_generation = repo_generation
        self.source_type = source_type
        self.file_path = file_path
        self.collection_name = collection_name
        self.op_sync_version = op_sync_version
        self.lease_token = lease_token
        self.retry_count = retry_count
        self.tombstoned = tombstoned
        self.repo_matches_gen = repo_matches_gen
        self.authoritative_sync_version = authoritative_sync_version
        self.chunks = chunks


class OutboxDrainWorker:
    """
    Lease-fenced transactional outbox drain worker.

    Guarantees:
    - Single-consumer per repository via `vector_sync_leases` (`fencing_token`).
    - Short SQLite claim & completion transactions (never holding SQLite write locks during network RPC or CPU encoding).
    - `wait=True` upsert acknowledgement gate before pruning obsolete content-incarnation points.
    - CAS completion fencing (`WHERE id=:id AND status='PROCESSING' AND lease_token=:tok`).
    - Layer-3 post-RPC compensating delete if a repository generation is tombstoned while an upsert was in flight.
    - Retained tombstone sweeps for Layer-4 eventual convergence against delayed post-crash packets.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session] | None = None,
        vector_store: VectorStoreProtocol | None = None,
        embedder: MiniLMEmbedder | None = None,
        worker_id: str | None = None,
        lease_ttl_seconds: float = 60.0,
        max_retries: int = 10,
        tombstone_retention_hours: float = 24.0,
        embedding_version: str | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ):
        self.session_factory = session_factory or SessionLocal
        self._vector_store = vector_store
        self._embedder = embedder
        self.worker_id = worker_id or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.lease_ttl_seconds = max(1.0, float(lease_ttl_seconds))
        self.max_retries = max(1, int(max_retries))
        self.tombstone_retention_hours = max(1.0, float(tombstone_retention_hours))
        self.embedding_version = (embedding_version or settings.QDRANT_COLLECTION_VERSION).strip()
        self.clock = clock

    def _get_vector_store(self) -> VectorStoreProtocol:
        if self._vector_store is None:
            self._vector_store = create_vector_store()
        return self._vector_store

    def _get_embedder(self) -> MiniLMEmbedder:
        if self._embedder is None:
            self._embedder = get_minilm_embedder()
        return self._embedder

    def _acquire_repo_lease(self, db: Session, repository_id: int, now: datetime) -> int | None:
        lease_key = f"repo:{repository_id}"
        expires_at = now + timedelta(seconds=self.lease_ttl_seconds)

        lease = (
            db.query(VectorSyncLease)
            .filter(VectorSyncLease.lease_key == lease_key)
            .first()
        )
        if lease is None:
            try:
                with db.begin_nested():
                    lease = VectorSyncLease(
                        lease_key=lease_key,
                        lease_owner=self.worker_id,
                        fencing_token=1,
                        lease_expires_at=expires_at,
                        updated_at=now,
                    )
                    db.add(lease)
                    db.flush()
                return 1
            except IntegrityError:
                return None

        current_exp = _as_utc(lease.lease_expires_at)
        if lease.lease_owner != self.worker_id and current_exp is not None and current_exp > now:
            return None

        old_token = int(lease.fencing_token)
        new_token = old_token + 1
        updated = (
            db.query(VectorSyncLease)
            .filter(
                VectorSyncLease.lease_key == lease_key,
                VectorSyncLease.fencing_token == old_token,
            )
            .update(
                {
                    "lease_owner": self.worker_id,
                    "fencing_token": new_token,
                    "lease_expires_at": expires_at,
                    "updated_at": now,
                },
                synchronize_session=False,
            )
        )
        if updated != 1:
            return None
        db.flush()
        return new_token

    def _release_repo_lease(self, db: Session, repository_id: int, token: int, now: datetime) -> None:
        lease_key = f"repo:{repository_id}"
        db.query(VectorSyncLease).filter(
            VectorSyncLease.lease_key == lease_key,
            VectorSyncLease.lease_owner == self.worker_id,
            VectorSyncLease.fencing_token == token,
        ).update(
            {
                "lease_expires_at": now,
                "updated_at": now,
            },
            synchronize_session=False,
        )

    def _reclaim_expired_processing(self, db: Session, now: datetime) -> int:
        expired_rows = (
            db.query(VectorSyncOutbox)
            .filter(
                VectorSyncOutbox.status == OUTBOX_STATUS_PROCESSING,
                VectorSyncOutbox.lease_expires_at.isnot(None),
                VectorSyncOutbox.lease_expires_at <= now,
            )
            .all()
        )
        reclaimed = 0
        for row in expired_rows:
            next_retry = int(row.retry_count) + 1
            if next_retry >= self.max_retries:
                new_status = OUTBOX_STATUS_DEAD_LETTER
                err = "lease_expired_max_retries"
            else:
                new_status = OUTBOX_STATUS_PENDING
                err = "lease_expired_reclaimed"
            changed = (
                db.query(VectorSyncOutbox)
                .filter(
                    VectorSyncOutbox.id == row.id,
                    VectorSyncOutbox.status == OUTBOX_STATUS_PROCESSING,
                    VectorSyncOutbox.lease_token == row.lease_token,
                )
                .update(
                    {
                        "status": new_status,
                        "retry_count": next_retry,
                        "next_retry_at": now if new_status == OUTBOX_STATUS_PENDING else row.next_retry_at,
                        "lease_owner": None,
                        "lease_token": None,
                        "lease_expires_at": None,
                        "last_error": err,
                        "updated_at": now,
                    },
                    synchronize_session=False,
                )
            )
            reclaimed += int(changed or 0)
        return reclaimed

    def _claim_next_snapshot(self) -> tuple[_ClaimedSnapshot | None, int]:
        db = self.session_factory()
        try:
            now = _as_utc(self.clock()) or _utcnow()
            reclaimed = self._reclaim_expired_processing(db, now)
            if reclaimed:
                db.commit()

            candidates = (
                db.query(VectorSyncOutbox)
                .filter(
                    VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
                    (VectorSyncOutbox.next_retry_at.is_(None))
                    | (VectorSyncOutbox.next_retry_at <= now),
                )
                .order_by(VectorSyncOutbox.id.asc())
                .limit(20)
                .all()
            )

            for cand in candidates:
                token = self._acquire_repo_lease(db, cand.repository_id, now)
                if token is None:
                    db.rollback()
                    continue

                expires_at = now + timedelta(seconds=self.lease_ttl_seconds)
                claimed = (
                    db.query(VectorSyncOutbox)
                    .filter(
                        VectorSyncOutbox.id == cand.id,
                        VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
                    )
                    .update(
                        {
                            "status": OUTBOX_STATUS_PROCESSING,
                            "lease_owner": self.worker_id,
                            "lease_token": token,
                            "lease_expires_at": expires_at,
                            "updated_at": now,
                        },
                        synchronize_session=False,
                    )
                )
                if claimed != 1:
                    db.rollback()
                    continue

                tombstoned = (
                    db.query(RepositoryVectorTombstone)
                    .filter(RepositoryVectorTombstone.repo_generation == cand.repo_generation)
                    .first()
                    is not None
                )
                repo = db.query(Repository).filter(Repository.id == cand.repository_id).first()
                repo_matches_gen = repo is not None and repo.vector_generation == cand.repo_generation

                chunks: list[tuple[int, str, str, str]] = []
                auth_sync_version = int(cand.sync_version)
                if cand.op_type == OP_UPSERT_FILE and not tombstoned and repo_matches_gen and cand.file_path:
                    ver_row = (
                        db.query(FileVectorVersion)
                        .filter(
                            FileVectorVersion.repository_id == cand.repository_id,
                            FileVectorVersion.repo_generation == cand.repo_generation,
                            FileVectorVersion.source_type == cand.source_type,
                            FileVectorVersion.file_path == cand.file_path,
                        )
                        .first()
                    )
                    if ver_row is not None:
                        auth_sync_version = int(ver_row.file_sync_version)

                    chunk_rows = (
                        db.query(
                            CodeChunk.id,
                            CodeChunk.chunk_hash,
                            CodeChunk.content,
                            CodeChunk.file_path,
                            CodeChunk.start_line,
                            CodeChunk.end_line,
                        )
                        .filter(
                            CodeChunk.repository_id == cand.repository_id,
                            CodeChunk.source_type == cand.source_type,
                            CodeChunk.file_path == cand.file_path,
                        )
                        .order_by(CodeChunk.id.asc())
                        .all()
                    )
                    chunks = [
                        (
                            int(r.id),
                            str(r.chunk_hash),
                            str(r.content),
                            str(r.file_path),
                            int(r.start_line or 1),
                            int(r.end_line or r.start_line or 1),
                        )
                        for r in chunk_rows
                    ]

                snap = _ClaimedSnapshot(
                    op_id=int(cand.id),
                    op_type=str(cand.op_type),
                    repository_id=int(cand.repository_id),
                    repo_generation=str(cand.repo_generation),
                    source_type=str(cand.source_type),
                    file_path=cand.file_path,
                    collection_name=str(cand.collection_name),
                    op_sync_version=int(cand.sync_version),
                    lease_token=int(token),
                    retry_count=int(cand.retry_count),
                    tombstoned=tombstoned,
                    repo_matches_gen=repo_matches_gen,
                    authoritative_sync_version=auth_sync_version,
                    chunks=chunks,
                )
                db.commit()
                return snap, reclaimed

            db.commit()
            return None, reclaimed
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _finish_cas_success(self, snap: _ClaimedSnapshot, *, mark_tombstone_cleaned: bool) -> bool:
        db = self.session_factory()
        try:
            now = _as_utc(self.clock()) or _utcnow()
            updated = (
                db.query(VectorSyncOutbox)
                .filter(
                    VectorSyncOutbox.id == snap.op_id,
                    VectorSyncOutbox.status == OUTBOX_STATUS_PROCESSING,
                    VectorSyncOutbox.lease_token == snap.lease_token,
                )
                .update(
                    {
                        "status": OUTBOX_STATUS_DONE,
                        "lease_owner": None,
                        "lease_token": None,
                        "lease_expires_at": None,
                        "last_error": None,
                        "updated_at": now,
                    },
                    synchronize_session=False,
                )
            )
            if updated != 1:
                db.rollback()
                logger.warning(
                    "Vector outbox CAS completion rejected for op_id=%s repo=%s gen=%s token=%s",
                    snap.op_id,
                    snap.repository_id,
                    snap.repo_generation,
                    snap.lease_token,
                )
                return False

            if mark_tombstone_cleaned:
                db.query(RepositoryVectorTombstone).filter(
                    RepositoryVectorTombstone.repo_generation == snap.repo_generation
                ).update(
                    {"cleaned_at": now},
                    synchronize_session=False,
                )

            self._release_repo_lease(db, snap.repository_id, snap.lease_token, now)
            db.commit()
            return True
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _finish_cas_failure(self, snap: _ClaimedSnapshot, error_msg: str) -> bool:
        db = self.session_factory()
        try:
            now = _as_utc(self.clock()) or _utcnow()
            next_retry = snap.retry_count + 1
            if next_retry >= self.max_retries:
                next_status = OUTBOX_STATUS_DEAD_LETTER
                next_retry_at = None
            else:
                next_status = OUTBOX_STATUS_PENDING
                backoff = min(300.0, float(2 ** min(next_retry, 9)))
                next_retry_at = now + timedelta(seconds=backoff)

            safe_err = redact_qdrant_secrets(error_msg, settings.QDRANT_API_KEY)[:500]
            updated = (
                db.query(VectorSyncOutbox)
                .filter(
                    VectorSyncOutbox.id == snap.op_id,
                    VectorSyncOutbox.status == OUTBOX_STATUS_PROCESSING,
                    VectorSyncOutbox.lease_token == snap.lease_token,
                )
                .update(
                    {
                        "status": next_status,
                        "retry_count": next_retry,
                        "next_retry_at": next_retry_at,
                        "last_error": safe_err,
                        "lease_owner": None,
                        "lease_token": None,
                        "lease_expires_at": None,
                        "updated_at": now,
                    },
                    synchronize_session=False,
                )
            )
            if updated != 1:
                db.rollback()
                return False

            self._release_repo_lease(db, snap.repository_id, snap.lease_token, now)
            db.commit()
            return True
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _check_tombstoned_or_stale_generation(self, snap: _ClaimedSnapshot) -> bool:
        db = self.session_factory()
        try:
            tombstone = (
                db.query(RepositoryVectorTombstone)
                .filter(RepositoryVectorTombstone.repo_generation == snap.repo_generation)
                .first()
            )
            if tombstone is not None:
                return True
            repo = db.query(Repository).filter(Repository.id == snap.repository_id).first()
            return repo is None or repo.vector_generation != snap.repo_generation
        finally:
            db.close()

    def _is_lease_and_version_current(self, snap: _ClaimedSnapshot) -> bool:
        """
        Verifies this worker still holds the active PROCESSING lease_token AND no newer
        `file_sync_version` or tombstone has superseded this snapshot before pruning old points.
        """
        db = self.session_factory()
        try:
            op = (
                db.query(VectorSyncOutbox.status, VectorSyncOutbox.lease_token)
                .filter(VectorSyncOutbox.id == snap.op_id)
                .first()
            )
            if op is None or op.status != OUTBOX_STATUS_PROCESSING or op.lease_token != snap.lease_token:
                return False

            tombstone = (
                db.query(RepositoryVectorTombstone.repo_generation)
                .filter(RepositoryVectorTombstone.repo_generation == snap.repo_generation)
                .first()
            )
            if tombstone is not None:
                return False

            if snap.file_path:
                ver_row = (
                    db.query(FileVectorVersion.file_sync_version)
                    .filter(
                        FileVectorVersion.repository_id == snap.repository_id,
                        FileVectorVersion.repo_generation == snap.repo_generation,
                        FileVectorVersion.source_type == snap.source_type,
                        FileVectorVersion.file_path == snap.file_path,
                    )
                    .first()
                )
                if ver_row is not None and int(ver_row.file_sync_version) > snap.authoritative_sync_version:
                    return False

            return True
        finally:
            db.close()

    async def _execute_snapshot(self, snap: _ClaimedSnapshot) -> tuple[bool, bool]:
        """
        Executes Qdrant operations without holding any SQLite lock.
        Returns `(succeeded, cas_rejected)`.
        """
        store = self._get_vector_store()
        if not store.enabled:
            raise VectorStoreUnavailableError("VectorStore is disabled")

        try:
            if snap.op_type == OP_DELETE_REPO or snap.tombstoned or not snap.repo_matches_gen:
                if not await store.ensure_collection():
                    raise VectorStoreUnavailableError("ensure_collection returned False during delete_repo")
                await store.delete_by_filter(
                    repository_id=snap.repository_id,
                    repo_generation=snap.repo_generation,
                    wait=True,
                )
                remaining = await store.count_points(
                    repository_id=snap.repository_id,
                    repo_generation=snap.repo_generation,
                )
                if remaining != 0:
                    raise VectorStoreUnavailableError(
                        f"Expected 0 remaining vectors after DELETE_REPO for gen={snap.repo_generation}; found {remaining}"
                    )
                cas_ok = self._finish_cas_success(
                    snap,
                    mark_tombstone_cleaned=(snap.op_type == OP_DELETE_REPO or snap.tombstoned),
                )
                return cas_ok, not cas_ok

            if snap.op_type == OP_DELETE_FILE or not snap.chunks:
                if not await store.ensure_collection():
                    raise VectorStoreUnavailableError("ensure_collection returned False during delete_file")
                if snap.file_path:
                    await store.delete_by_filter(
                        repository_id=snap.repository_id,
                        repo_generation=snap.repo_generation,
                        source_type=snap.source_type,
                        file_path=snap.file_path,
                        wait=True,
                    )
                cas_ok = self._finish_cas_success(snap, mark_tombstone_cleaned=False)
                return cas_ok, not cas_ok

            # OP_UPSERT_FILE with non-empty chunks
            if not await store.ensure_collection():
                raise VectorStoreUnavailableError("ensure_collection returned False during upsert_file")

            embedder = self._get_embedder()
            chunk_specs = [
                CodeChunkSyncSpec(
                    sqlite_chunk_id=chunk_id,
                    repository_id=snap.repository_id,
                    repo_generation=snap.repo_generation,
                    source_type=snap.source_type,
                    file_path=fpath,
                    chunk_hash=chunk_hash,
                    content=chunk_content,
                    start_line=start_line,
                    end_line=end_line,
                    sync_version=snap.authoritative_sync_version,
                )
                for chunk_id, chunk_hash, chunk_content, fpath, start_line, end_line in snap.chunks
            ]
            points = await build_code_window_points(
                chunk_specs=chunk_specs,
                embedder=embedder,
                embedding_version=self.embedding_version,
                batch_size=16,
            )

            # Acknowledgement Gate: wait=True upsert BEFORE pruning obsolete content incarnations.
            # If upsert_points raises (error / timeout / non-completed), old points are preserved!
            await store.upsert_points(points, wait=True)

            if snap.file_path and self._is_lease_and_version_current(snap):
                await store.delete_by_filter(
                    repository_id=snap.repository_id,
                    repo_generation=snap.repo_generation,
                    source_type=snap.source_type,
                    file_path=snap.file_path,
                    exclude_point_ids=[p.id for p in points],
                    wait=True,
                )

            # Layer-3 Post-RPC Compensating Check:
            # If this repository generation was tombstoned/deleted while our upsert RPC was in flight,
            # perform a compensating delete before checking CAS so live workers clean up immediately.
            became_stale = self._check_tombstoned_or_stale_generation(snap)
            if became_stale:
                logger.warning(
                    "Generation %s for repository %s became stale during in-flight upsert; executing compensating delete.",
                    snap.repo_generation,
                    snap.repository_id,
                )
                await store.delete_by_filter(
                    repository_id=snap.repository_id,
                    repo_generation=snap.repo_generation,
                    wait=True,
                )

            cas_ok = self._finish_cas_success(snap, mark_tombstone_cleaned=False)
            return cas_ok, not cas_ok

        except (VectorStoreUnavailableError, MiniLMEmbedderUnavailableError, Exception) as exc:
            safe_exc = redact_qdrant_secrets(str(exc), settings.QDRANT_API_KEY)
            logger.warning(
                "Outbox operation failed (op_id=%s type=%s repo=%s gen=%s): %s",
                snap.op_id,
                snap.op_type,
                snap.repository_id,
                snap.repo_generation,
                safe_exc,
            )
            self._finish_cas_failure(snap, safe_exc)
            return False, False

    async def drain_once(self, batch_limit: int = 25) -> dict[str, int]:
        stats = {
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "reclaimed": 0,
            "cas_rejected": 0,
        }
        for _ in range(max(1, int(batch_limit))):
            snap, reclaimed = self._claim_next_snapshot()
            stats["reclaimed"] += reclaimed
            if snap is None:
                break
            stats["processed"] += 1
            ok, cas_rejected = await self._execute_snapshot(snap)
            if cas_rejected:
                stats["cas_rejected"] += 1
            elif ok:
                stats["succeeded"] += 1
            else:
                stats["failed"] += 1
        return stats

    async def sweep_retained_tombstones(self) -> dict[str, int]:
        """
        Layer-4 retained tombstone sweep:
        - Re-verifies and deletes any Qdrant points belonging to tombstoned generations within retention (`24h`),
          cleaning up delayed zombie packets even if a previous worker crashed post-TCP-send.
        - Purges expired tombstone rows older than retention only once `count_points == 0` is confirmed.
        """
        store = self._get_vector_store()
        if not store.enabled:
            return {"checked": 0, "zombies_cleaned": 0, "pruned_tombstones": 0}

        if not await store.ensure_collection():
            return {"checked": 0, "zombies_cleaned": 0, "pruned_tombstones": 0}

        db = self.session_factory()
        try:
            now = _as_utc(self.clock()) or _utcnow()
            cutoff = now - timedelta(hours=self.tombstone_retention_hours)
            tombstones = [
                (int(t.repository_id), str(t.repo_generation), _as_utc(t.deleted_at), _as_utc(t.cleaned_at))
                for t in db.query(RepositoryVectorTombstone).all()
            ]
        finally:
            db.close()

        checked = 0
        zombies_cleaned = 0
        cleaned_gens: list[str] = []
        pruned_gens: list[str] = []

        for repo_id, repo_gen, deleted_at, _cleaned_at in tombstones:
            checked += 1
            lease_token: int | None = None
            lease_db = self.session_factory()
            try:
                now = _as_utc(self.clock()) or _utcnow()
                lease_token = self._acquire_repo_lease(lease_db, repo_id, now)
                if lease_token is None:
                    lease_db.rollback()
                    continue
                active_repo = lease_db.query(Repository).filter(Repository.id == repo_id).first()
                if active_repo is not None and active_repo.vector_generation == repo_gen:
                    # Active generation matches: never delete an active repository!
                    self._release_repo_lease(lease_db, repo_id, lease_token, now)
                    lease_db.commit()
                    lease_token = None
                    continue
                lease_db.commit()
            except Exception:
                lease_db.rollback()
                raise
            finally:
                lease_db.close()

            try:
                remaining = await store.count_points(repository_id=repo_id, repo_generation=repo_gen)
                if remaining > 0:
                    await store.delete_by_filter(repository_id=repo_id, repo_generation=repo_gen, wait=True)
                    remaining = await store.count_points(repository_id=repo_id, repo_generation=repo_gen)
                    if remaining == 0:
                        zombies_cleaned += 1

                if remaining == 0:
                    if deleted_at is not None and deleted_at < cutoff:
                        pruned_gens.append(repo_gen)
                    else:
                        cleaned_gens.append(repo_gen)
            finally:
                if lease_token is not None:
                    rel_db = self.session_factory()
                    try:
                        rel_now = _as_utc(self.clock()) or _utcnow()
                        self._release_repo_lease(rel_db, repo_id, lease_token, rel_now)
                        rel_db.commit()
                    except Exception:
                        rel_db.rollback()
                    finally:
                        rel_db.close()

        if cleaned_gens or pruned_gens:
            db = self.session_factory()
            try:
                now = _as_utc(self.clock()) or _utcnow()
                if cleaned_gens:
                    db.query(RepositoryVectorTombstone).filter(
                        RepositoryVectorTombstone.repo_generation.in_(cleaned_gens)
                    ).update({"cleaned_at": now}, synchronize_session=False)
                if pruned_gens:
                    db.query(RepositoryVectorTombstone).filter(
                        RepositoryVectorTombstone.repo_generation.in_(pruned_gens)
                    ).delete(synchronize_session=False)
                db.commit()
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        return {
            "checked": checked,
            "zombies_cleaned": zombies_cleaned,
            "pruned_tombstones": len(pruned_gens),
        }


_DRAIN_TASK_LOCK = asyncio.Lock()
_ACTIVE_DRAIN_TASK: asyncio.Task | None = None


async def run_scheduled_pass3_once() -> None:
    if not (settings.QDRANT_ENABLED and settings.VECTOR_SYNC_ENABLED and settings.VECTOR_PASS3_ENABLED):
        return
    try:
        from app.services.vector_store.reconciler import DriftReconciler

        reconciler = DriftReconciler()
        await reconciler.run_scheduled_pass3_if_due()
    except Exception as exc:
        logger.warning("Scheduled Pass 3 check failed: %s", exc)


async def run_background_drain_once() -> None:
    if not (settings.QDRANT_ENABLED and settings.VECTOR_SYNC_ENABLED):
        return
    async with _DRAIN_TASK_LOCK:
        worker = OutboxDrainWorker()
        try:
            await worker.drain_once(batch_limit=50)
            from app.services.vector_store.reconciler import DriftReconciler

            reconciler = DriftReconciler()
            reconcile_res = await reconciler.reconcile_all(only_flagged=True, include_pass3=False)
            if any(
                repo_stats.get("repairs_enqueued", 0) > 0
                for repo_stats in reconcile_res.get("repositories", {}).values()
            ):
                await worker.drain_once(batch_limit=100)
        except Exception as exc:
            logger.warning("Background outbox drain pass failed: %s", exc)


def schedule_outbox_drain() -> None:
    """
    Triggers a non-blocking async outbox drain on the running event loop when
    both QDRANT_ENABLED and VECTOR_SYNC_ENABLED are true. Safe no-op otherwise.
    """
    global _ACTIVE_DRAIN_TASK
    if not (settings.QDRANT_ENABLED and settings.VECTOR_SYNC_ENABLED):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _ACTIVE_DRAIN_TASK is not None and not _ACTIVE_DRAIN_TASK.done():
        return
    _ACTIVE_DRAIN_TASK = loop.create_task(run_background_drain_once())


def get_vector_sync_backlog_stats(
    db: Session,
    *,
    collection_name: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """
    Computes sanitized, aggregate vector-sync backlog & schedule metrics without
    exposing repository names, file paths, chunk contents, or secret credentials.
    """
    cur_now = _as_utc(now) or _utcnow()
    col_name = (collection_name or settings.QDRANT_COLLECTION).strip()

    pending_cnt = int(
        db.query(func.count(VectorSyncOutbox.id))
        .filter(VectorSyncOutbox.status == OUTBOX_STATUS_PENDING)
        .scalar()
        or 0
    )
    processing_cnt = int(
        db.query(func.count(VectorSyncOutbox.id))
        .filter(VectorSyncOutbox.status == OUTBOX_STATUS_PROCESSING)
        .scalar()
        or 0
    )
    dead_letter_cnt = int(
        db.query(func.count(VectorSyncOutbox.id))
        .filter(VectorSyncOutbox.status == OUTBOX_STATUS_DEAD_LETTER)
        .scalar()
        or 0
    )
    oldest_pending = (
        db.query(func.min(VectorSyncOutbox.created_at))
        .filter(VectorSyncOutbox.status == OUTBOX_STATUS_PENDING)
        .scalar()
    )
    oldest_age_s: float | None = None
    if oldest_pending is not None:
        oldest_dt = _as_utc(oldest_pending)
        if oldest_dt is not None:
            oldest_age_s = round(max(0.0, (cur_now - oldest_dt).total_seconds()), 2)

    needs_reconcile_cnt = int(
        db.query(func.count(RepositoryReconcileFlag.repository_id))
        .filter(RepositoryReconcileFlag.needs_reconcile.is_(True))
        .scalar()
        or 0
    )
    uncleaned_tombstones_cnt = int(
        db.query(func.count(RepositoryVectorTombstone.repo_generation))
        .filter(RepositoryVectorTombstone.cleaned_at.is_(None))
        .scalar()
        or 0
    )

    sched = (
        db.query(VectorSyncSchedule)
        .filter(VectorSyncSchedule.schedule_key == f"pass3:{col_name}")
        .first()
    )
    pass3_status = str(sched.status) if sched is not None else "IDLE"
    last_completed_at = _as_utc(sched.last_completed_at).isoformat() if (sched and sched.last_completed_at) else None
    next_due_at = _as_utc(sched.next_due_at).isoformat() if (sched and sched.next_due_at) else None
    pass3_lag_s: float | None = None
    if sched is not None and sched.next_due_at is not None:
        due_dt = _as_utc(sched.next_due_at)
        if due_dt is not None and cur_now > due_dt:
            pass3_lag_s = round((cur_now - due_dt).total_seconds(), 2)

    cp_rows = db.query(VectorSyncCheckpoint).order_by(VectorSyncCheckpoint.scope_key.asc()).all()
    checkpoints = [
        {
            "collection_name": str(cp.collection_name),
            "status": str(cp.status),
            "last_acknowledged_chunk_id": int(cp.last_acknowledged_chunk_id),
            "chunks_processed": int(cp.chunks_processed),
            "updated_at": _as_utc(cp.updated_at).isoformat() if cp.updated_at else None,
        }
        for cp in cp_rows
    ]

    alert_flags: list[str] = []
    if dead_letter_cnt > 0:
        alert_flags.append("outbox_dead_letter")
    if pending_cnt > 500:
        alert_flags.append("outbox_backlog_count")
    if oldest_age_s is not None and oldest_age_s > 300.0:
        alert_flags.append("outbox_backlog_age")
    if needs_reconcile_cnt > 0:
        alert_flags.append("needs_reconcile_repos")
    sweep_interval = max(60.0, float(settings.VECTOR_PASS3_SWEEP_INTERVAL_SECONDS))
    if pass3_lag_s is not None and pass3_lag_s > (2.0 * sweep_interval):
        alert_flags.append("pass3_sweep_stale")

    return {
        "outbox_pending": pending_cnt,
        "outbox_processing": processing_cnt,
        "outbox_dead_letter": dead_letter_cnt,
        "outbox_oldest_pending_age_seconds": oldest_age_s,
        "needs_reconcile_repo_count": needs_reconcile_cnt,
        "uncleaned_tombstones_count": uncleaned_tombstones_cnt,
        "pass3_status": pass3_status,
        "pass3_last_completed_at": last_completed_at,
        "pass3_next_due_at": next_due_at,
        "pass3_lag_seconds": pass3_lag_s,
        "checkpoints": checkpoints,
        "alert_flags": alert_flags,
    }


def replay_dead_letter_outbox_ops(
    db: Session,
    *,
    repository_id: int | None = None,
    limit: int = 500,
    now: datetime | None = None,
) -> int:
    """
    Re-queues DEAD_LETTER outbox rows back to PENDING with reset retry backoff so
    operators can recover after resolving an extended Qdrant outage.
    """
    cur_now = _as_utc(now) or _utcnow()
    q = db.query(VectorSyncOutbox.id).filter(VectorSyncOutbox.status == OUTBOX_STATUS_DEAD_LETTER)
    if repository_id is not None:
        q = q.filter(VectorSyncOutbox.repository_id == int(repository_id))
    target_ids = [int(r[0]) for r in q.order_by(VectorSyncOutbox.id.asc()).limit(max(1, int(limit))).all()]
    if not target_ids:
        return 0
    updated = (
        db.query(VectorSyncOutbox)
        .filter(
            VectorSyncOutbox.id.in_(target_ids),
            VectorSyncOutbox.status == OUTBOX_STATUS_DEAD_LETTER,
        )
        .update(
            {
                "status": OUTBOX_STATUS_PENDING,
                "retry_count": 0,
                "next_retry_at": None,
                "last_error": None,
                "lease_owner": None,
                "lease_token": None,
                "lease_expires_at": None,
                "updated_at": cur_now,
            },
            synchronize_session=False,
        )
    )
    db.commit()
    return int(updated)
