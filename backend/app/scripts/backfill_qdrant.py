"""
Resumable, crash-safe Qdrant MiniLM 384D backfill CLI for `code_chunks` (`source_type='code'`).

Safety & Checkpointing Guarantees:
- `--dry-run` performs ZERO SQLite writes, ZERO schema/migration calls, ZERO Qdrant calls,
  ZERO ONNX model loads, and ZERO checkpoint advances.
- Live runs never select rows via `embedding_model != 'all-MiniLM-L6-v2'` (because legacy
  128D SHA-256 hash rows in `repomind.db` carry that label); only `source_type='code'` is used.
- Progress checkpoints in `vector_sync_checkpoints` advance ONLY AFTER Qdrant confirms
  `upsert_points(..., wait=True)` for the complete batch, fenced by `fence_token`.
- Revalidates authoritative SQLite state (`CodeChunk`, `Repository.vector_generation`,
  `RepositoryVectorTombstone`, `FileVectorVersion`, active outbox ops) around RPCs so
  concurrent normal indexing or repository deletion cannot resurrect stale vectors.

Usage (from `backend/` or with `PYTHONPATH=backend`):
    python -m app.scripts.backfill_qdrant --dry-run
    python -m app.scripts.backfill_qdrant --batch-size 16
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from typing import Any, Callable
import uuid

from sqlalchemy import func, inspect, text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal, migrate_user_ownership
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.vector_sync import (
    FileVectorVersion,
    RepositoryVectorTombstone,
    VectorSyncCheckpoint,
    VectorSyncLease,
    VectorSyncOutbox,
)
from app.services.embedding_service import classify_stored_embedding
from app.services.vector_store import (
    CodeChunkSyncSpec,
    MiniLMEmbedder,
    VectorPoint,
    VectorStoreProtocol,
    build_vector_point_from_window,
    create_vector_store,
    expand_code_window_specs,
    get_minilm_embedder,
)
from app.services.vector_store.outbox_service import (
    FILE_MUTATION_OPS,
    OUTBOX_STATUS_PENDING,
    OUTBOX_STATUS_PROCESSING,
    OutboxDrainWorker,
)
from app.services.vector_store.reconciler import DriftReconciler

logger = logging.getLogger(__name__)


class BackfillStaleWorkerError(RuntimeError):
    """Raised when a backfill worker's checkpoint fence_token or lease was superseded."""


class BackfillLeaseConflictError(RuntimeError):
    """Raised when another active worker already holds the backfill lease for this scope."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _checkpoint_scope_key(repository_id: int | None, collection_name: str) -> str:
    base = f"repo:{int(repository_id)}" if repository_id is not None else "global"
    return f"{base}:{collection_name}"


def run_backfill_dry_run(
    *,
    session_factory: Callable[[], Session] = SessionLocal,
    repository_id: int | None = None,
    batch_size: int = 16,
    resume_after_id: int | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    """
    Strictly read-only analysis of eligible repositories, files, chunks, skipped records,
    and legacy embedding metadata anomalies. Performs ZERO SQLite writes, ZERO DDL/migrations,
    ZERO Qdrant calls, and ZERO ONNX loads.
    """
    effective_batch = max(1, int(batch_size))
    active_collection = (collection_name or settings.QDRANT_COLLECTION).strip()
    scope_key = _checkpoint_scope_key(repository_id, active_collection)

    db = session_factory()
    is_sqlite = False
    try:
        conn = db.connection()
        is_sqlite = getattr(getattr(conn, "dialect", None), "name", "") == "sqlite"
        if is_sqlite:
            db.execute(text("PRAGMA query_only = ON"))
        inspector = inspect(conn)
        tables = set(inspector.get_table_names())

        current_checkpoint_id = 0
        if "vector_sync_checkpoints" in tables:
            cp_row = db.execute(
                text(
                    "SELECT last_acknowledged_chunk_id FROM vector_sync_checkpoints WHERE scope_key = :sk"
                ),
                {"sk": scope_key},
            ).fetchone()
            if cp_row is not None and cp_row[0] is not None:
                current_checkpoint_id = int(cp_row[0])

        effective_after_id = (
            max(0, int(resume_after_id))
            if resume_after_id is not None
            else current_checkpoint_id
        )

        repositories_missing_generation = 0
        existing_repo_ids: set[int] = set()
        if "repositories" in tables:
            repo_cols = {c["name"] for c in inspector.get_columns("repositories")}
            repo_q = db.execute(text("SELECT id FROM repositories"))
            existing_repo_ids = {int(r[0]) for r in repo_q.fetchall()}
            if "vector_generation" in repo_cols:
                if repository_id is not None:
                    missing_gen_row = db.execute(
                        text(
                            "SELECT COUNT(*) FROM repositories "
                            "WHERE id = :rid AND (vector_generation IS NULL OR vector_generation = '')"
                        ),
                        {"rid": int(repository_id)},
                    ).fetchone()
                else:
                    missing_gen_row = db.execute(
                        text(
                            "SELECT COUNT(*) FROM repositories "
                            "WHERE vector_generation IS NULL OR vector_generation = ''"
                        )
                    ).fetchone()
                repositories_missing_generation = int(missing_gen_row[0] or 0) if missing_gen_row else 0
            else:
                repositories_missing_generation = (
                    1 if (repository_id is not None and repository_id in existing_repo_ids) else len(existing_repo_ids)
                )

        if "code_chunks" not in tables:
            return {
                "dry_run": True,
                "repository_id": repository_id,
                "collection_name": active_collection,
                "resume_after_id": effective_after_id,
                "current_checkpoint_id": current_checkpoint_id,
                "batch_size": effective_batch,
                "eligible_repositories": 0,
                "repositories_missing_generation": repositories_missing_generation,
                "eligible_files": 0,
                "eligible_chunks": 0,
                "estimated_batches": 0,
                "skipped_records": {
                    "non_code_source_types": 0,
                    "blank_or_invalid_code_chunks": 0,
                    "orphan_missing_repository": 0,
                },
                "invalid_embedding_metadata": {
                    "mislabelled_128d_minilm": 0,
                    "legacy_hash_128d": 0,
                    "unknown_or_missing": 0,
                    "already_genuine_minilm_384d": 0,
                },
            }

        # Aggregate non-code records cleanly without scanning content blobs in Python
        non_code_q = db.query(func.count(CodeChunk.id)).filter(
            (CodeChunk.source_type != "code") | (CodeChunk.source_type.is_(None)),
            CodeChunk.id > effective_after_id,
        )
        if repository_id is not None:
            non_code_q = non_code_q.filter(CodeChunk.repository_id == int(repository_id))
        non_code_skipped = int(non_code_q.scalar() or 0)

        # Bounded keyset pagination over `source_type='code'` chunks (`id > effective_after_id`)
        scan_batch = 500
        cursor = effective_after_id
        eligible_chunks = 0
        blank_or_invalid = 0
        orphan_missing_repo = 0
        mislabelled_128d_minilm = 0
        legacy_hash_128d = 0
        unknown_or_missing = 0
        already_genuine_minilm_384d = 0

        # Track eligible repositories cleanly and count distinct files via SQL after scanning
        eligible_repo_ids: set[int] = set()

        while True:
            q = (
                db.query(
                    CodeChunk.id,
                    CodeChunk.repository_id,
                    CodeChunk.file_path,
                    CodeChunk.chunk_hash,
                    CodeChunk.content,
                    CodeChunk.embedding_provider,
                    CodeChunk.embedding_model,
                    CodeChunk.embedding_dim,
                    CodeChunk.embedding_version,
                )
                .filter(
                    CodeChunk.source_type == "code",
                    CodeChunk.id > cursor,
                )
            )
            if repository_id is not None:
                q = q.filter(CodeChunk.repository_id == int(repository_id))

            rows = q.order_by(CodeChunk.id.asc()).limit(scan_batch).all()
            if not rows:
                break

            for row in rows:
                cursor = int(row.id)
                rid = int(row.repository_id)
                if rid not in existing_repo_ids:
                    orphan_missing_repo += 1
                    continue

                content_ok = isinstance(row.content, str) and len(row.content.strip()) > 0
                hash_ok = isinstance(row.chunk_hash, str) and len(row.chunk_hash.strip()) > 0
                path_ok = isinstance(row.file_path, str) and len(row.file_path.strip()) > 0
                if not (content_ok and hash_ok and path_ok):
                    blank_or_invalid += 1
                    continue

                eligible_chunks += 1
                eligible_repo_ids.add(rid)

                classified = classify_stored_embedding(
                    provider=row.embedding_provider,
                    model=row.embedding_model,
                    dim=row.embedding_dim,
                    version=row.embedding_version,
                )
                if classified["is_genuine_minilm"]:
                    already_genuine_minilm_384d += 1
                elif classified["is_mislabelled"]:
                    mislabelled_128d_minilm += 1
                elif classified["is_hash"]:
                    legacy_hash_128d += 1
                else:
                    unknown_or_missing += 1

        # Exact distinct eligible file count computed inside SQLite without keeping all paths in Python RAM
        if eligible_chunks > 0:
            if repository_id is not None:
                eligible_files_row = db.execute(
                    text(
                        "SELECT COUNT(*) FROM ("
                        "  SELECT DISTINCT repository_id, file_path FROM code_chunks "
                        "  WHERE source_type = 'code' AND id > :after_id AND repository_id = :rid "
                        "  AND content IS NOT NULL AND TRIM(content) != '' "
                        "  AND chunk_hash IS NOT NULL AND TRIM(chunk_hash) != '' "
                        "  AND file_path IS NOT NULL AND TRIM(file_path) != ''"
                        ")"
                    ),
                    {"after_id": effective_after_id, "rid": int(repository_id)},
                ).fetchone()
            else:
                eligible_files_row = db.execute(
                    text(
                        "SELECT COUNT(*) FROM ("
                        "  SELECT DISTINCT c.repository_id, c.file_path FROM code_chunks c "
                        "  JOIN repositories r ON r.id = c.repository_id "
                        "  WHERE c.source_type = 'code' AND c.id > :after_id "
                        "  AND c.content IS NOT NULL AND TRIM(c.content) != '' "
                        "  AND c.chunk_hash IS NOT NULL AND TRIM(c.chunk_hash) != '' "
                        "  AND c.file_path IS NOT NULL AND TRIM(c.file_path) != ''"
                        ")"
                    ),
                    {"after_id": effective_after_id},
                ).fetchone()
            eligible_files = int(eligible_files_row[0] or 0) if eligible_files_row else 0
        else:
            eligible_files = 0

        estimated_batches = int(math.ceil(eligible_chunks / effective_batch)) if eligible_chunks > 0 else 0

        return {
            "dry_run": True,
            "repository_id": repository_id,
            "collection_name": active_collection,
            "resume_after_id": effective_after_id,
            "current_checkpoint_id": current_checkpoint_id,
            "batch_size": effective_batch,
            "eligible_repositories": len(eligible_repo_ids),
            "repositories_missing_generation": repositories_missing_generation,
            "eligible_files": eligible_files,
            "eligible_chunks": eligible_chunks,
            "estimated_batches": estimated_batches,
            "skipped_records": {
                "non_code_source_types": non_code_skipped,
                "blank_or_invalid_code_chunks": blank_or_invalid,
                "orphan_missing_repository": orphan_missing_repo,
            },
            "invalid_embedding_metadata": {
                "mislabelled_128d_minilm": mislabelled_128d_minilm,
                "legacy_hash_128d": legacy_hash_128d,
                "unknown_or_missing": unknown_or_missing,
                "already_genuine_minilm_384d": already_genuine_minilm_384d,
            },
        }
    finally:
        try:
            if is_sqlite:
                try:
                    db.execute(text("PRAGMA query_only = OFF"))
                except Exception:
                    pass
            db.rollback()
        finally:
            db.close()


def _claim_checkpoint(
    db: Session,
    *,
    scope_key: str,
    collection_name: str,
    repository_id: int | None,
    worker_id: str,
    resume: bool,
    resume_after_id: int | None,
    reset_checkpoint: bool,
    lease_ttl_seconds: float = 300.0,
    now: datetime | None = None,
) -> tuple[int, int, int]:
    ts = _as_utc(now) or _utcnow()
    lease_key = f"backfill:{scope_key}"
    expires_at = ts + timedelta(seconds=max(1.0, float(lease_ttl_seconds)))

    lease = (
        db.query(VectorSyncLease)
        .filter(VectorSyncLease.lease_key == lease_key)
        .first()
    )
    if lease is None:
        lease_token = 1
        db.add(
            VectorSyncLease(
                lease_key=lease_key,
                lease_owner=worker_id,
                fencing_token=1,
                lease_expires_at=expires_at,
                updated_at=ts,
            )
        )
    else:
        exp = _as_utc(lease.lease_expires_at)
        if lease.lease_owner != worker_id and exp is not None and exp > ts:
            raise BackfillLeaseConflictError(
                f"Active backfill lease '{lease_key}' held by '{lease.lease_owner}' until {exp.isoformat()}"
            )
        old_ltok = int(lease.fencing_token)
        lease_token = old_ltok + 1
        lease_upd = (
            db.query(VectorSyncLease)
            .filter(
                VectorSyncLease.lease_key == lease_key,
                VectorSyncLease.fencing_token == old_ltok,
            )
            .update(
                {
                    "lease_owner": worker_id,
                    "fencing_token": lease_token,
                    "lease_expires_at": expires_at,
                    "updated_at": ts,
                },
                synchronize_session=False,
            )
        )
        if lease_upd != 1:
            db.rollback()
            raise BackfillLeaseConflictError(
                f"Concurrent backfill lease contention on '{lease_key}'"
            )

    cp = (
        db.query(VectorSyncCheckpoint)
        .filter(VectorSyncCheckpoint.scope_key == scope_key)
        .first()
    )
    if cp is None:
        start_after = max(0, int(resume_after_id or 0))
        cp = VectorSyncCheckpoint(
            scope_key=scope_key,
            collection_name=collection_name,
            repository_id=repository_id,
            last_acknowledged_chunk_id=start_after,
            chunks_processed=0,
            status="RUNNING",
            worker_owner=worker_id,
            fence_token=1,
            updated_at=ts,
        )
        db.add(cp)
        db.commit()
        return start_after, 1, lease_token

    old_fence = int(cp.fence_token)
    new_fence = old_fence + 1
    if reset_checkpoint:
        start_after = max(0, int(resume_after_id or 0))
    elif resume_after_id is not None:
        start_after = max(0, int(resume_after_id))
    elif resume:
        start_after = int(cp.last_acknowledged_chunk_id or 0)
    else:
        start_after = 0

    updated = (
        db.query(VectorSyncCheckpoint)
        .filter(
            VectorSyncCheckpoint.scope_key == scope_key,
            VectorSyncCheckpoint.fence_token == old_fence,
        )
        .update(
            {
                "last_acknowledged_chunk_id": start_after,
                "status": "RUNNING",
                "worker_owner": worker_id,
                "fence_token": new_fence,
                "updated_at": ts,
            },
            synchronize_session=False,
        )
    )
    if updated != 1:
        db.rollback()
        raise BackfillStaleWorkerError(
            f"Concurrent backfill worker contended on checkpoint '{scope_key}'"
        )
    db.commit()
    return start_after, new_fence, lease_token


def _verify_and_renew_backfill_fence(
    db: Session,
    *,
    scope_key: str,
    worker_id: str,
    fence_token: int,
    lease_token: int,
    lease_ttl_seconds: float,
    now: datetime | None = None,
) -> None:
    ts = _as_utc(now) or _utcnow()
    lease_key = f"backfill:{scope_key}"
    expires_at = ts + timedelta(seconds=max(1.0, float(lease_ttl_seconds)))

    lease_ok = (
        db.query(VectorSyncLease)
        .filter(
            VectorSyncLease.lease_key == lease_key,
            VectorSyncLease.lease_owner == worker_id,
            VectorSyncLease.fencing_token == lease_token,
        )
        .update({"lease_expires_at": expires_at, "updated_at": ts}, synchronize_session=False)
    )
    cp_ok = (
        db.query(VectorSyncCheckpoint)
        .filter(
            VectorSyncCheckpoint.scope_key == scope_key,
            VectorSyncCheckpoint.fence_token == fence_token,
            VectorSyncCheckpoint.worker_owner == worker_id,
        )
        .count()
    )
    if lease_ok != 1 or cp_ok != 1:
        db.rollback()
        raise BackfillStaleWorkerError(
            f"Backfill worker '{worker_id}' lost lease or checkpoint fence on '{scope_key}'"
        )
    db.commit()


def _release_backfill_lease(
    db: Session,
    *,
    scope_key: str,
    worker_id: str,
    lease_token: int,
    now: datetime | None = None,
) -> None:
    ts = _as_utc(now) or _utcnow()
    db.query(VectorSyncLease).filter(
        VectorSyncLease.lease_key == f"backfill:{scope_key}",
        VectorSyncLease.lease_owner == worker_id,
        VectorSyncLease.fencing_token == lease_token,
    ).update({"lease_expires_at": ts, "updated_at": ts}, synchronize_session=False)
    db.commit()


def _advance_checkpoint_cas(
    db: Session,
    *,
    scope_key: str,
    fence_token: int,
    last_acknowledged_chunk_id: int,
    chunks_added: int,
    status: str = "RUNNING",
    now: datetime | None = None,
) -> None:
    ts = _as_utc(now) or _utcnow()
    updated = (
        db.query(VectorSyncCheckpoint)
        .filter(
            VectorSyncCheckpoint.scope_key == scope_key,
            VectorSyncCheckpoint.fence_token == fence_token,
        )
        .update(
            {
                "last_acknowledged_chunk_id": int(last_acknowledged_chunk_id),
                "chunks_processed": VectorSyncCheckpoint.chunks_processed + int(chunks_added),
                "status": status,
                "updated_at": ts,
            },
            synchronize_session=False,
        )
    )
    if updated != 1:
        db.rollback()
        raise BackfillStaleWorkerError(
            f"Stale backfill checkpoint rejected (scope={scope_key}, fence={fence_token})"
        )
    db.commit()


def _ensure_backfill_generations_and_versions(
    db: Session,
    rows: list[Any],
) -> tuple[dict[int, str], dict[tuple[int, str, str], int]]:
    now = _utcnow()
    repo_gens: dict[int, str] = {}
    file_versions: dict[tuple[int, str, str], int] = {}

    repo_ids = sorted({int(r.repository_id) for r in rows})
    repos = db.query(Repository).filter(Repository.id.in_(repo_ids)).all() if repo_ids else []
    dirty = False
    for repo in repos:
        if not getattr(repo, "vector_generation", None):
            repo.vector_generation = str(uuid.uuid4())
            dirty = True
        repo_gens[int(repo.id)] = str(repo.vector_generation)

    # Filter out any tombstoned repository generation just in case
    if repo_gens:
        tombstoned_gens = {
            str(r[0])
            for r in db.query(RepositoryVectorTombstone.repo_generation)
            .filter(RepositoryVectorTombstone.repo_generation.in_(list(repo_gens.values())))
            .all()
        }
        repo_gens = {rid: gen for rid, gen in repo_gens.items() if gen not in tombstoned_gens}

    distinct_files = sorted(
        {
            (int(r.repository_id), repo_gens[int(r.repository_id)], str(r.file_path))
            for r in rows
            if int(r.repository_id) in repo_gens
        }
    )
    for rid, rgen, fpath in distinct_files:
        ver_row = (
            db.query(FileVectorVersion)
            .filter(
                FileVectorVersion.repository_id == rid,
                FileVectorVersion.repo_generation == rgen,
                FileVectorVersion.source_type == "code",
                FileVectorVersion.file_path == fpath,
            )
            .first()
        )
        if ver_row is None:
            db.add(
                FileVectorVersion(
                    repository_id=rid,
                    repo_generation=rgen,
                    source_type="code",
                    file_path=fpath,
                    file_sync_version=1,
                    updated_at=now,
                )
            )
            file_versions[(rid, rgen, fpath)] = 1
            dirty = True
        else:
            file_versions[(rid, rgen, fpath)] = int(ver_row.file_sync_version)

    if dirty:
        db.commit()

    return repo_gens, file_versions


def _revalidate_batch_authoritative(
    db: Session,
    *,
    snapshot: list[tuple[int, int, str, str, str, str, int, int, int]],
) -> list[tuple[int, int, str, str, str, str, int, int, int]]:
    """
    Re-checks committed SQLite state immediately before Qdrant upsert so concurrent
    normal indexing updates or repository deletions cannot cause backfill to write
    stale/obsolete chunk points or overwrite newer file_sync_version updates.
    """
    if not snapshot:
        return []

    chunk_ids = [item[0] for item in snapshot]
    repo_ids = sorted({item[1] for item in snapshot})
    gens = sorted({item[2] for item in snapshot})

    repos = {
        int(r.id): str(r.vector_generation)
        for r in db.query(Repository.id, Repository.vector_generation)
        .filter(Repository.id.in_(repo_ids))
        .all()
        if r.vector_generation
    }
    tombstones = {
        str(r[0])
        for r in db.query(RepositoryVectorTombstone.repo_generation)
        .filter(RepositoryVectorTombstone.repo_generation.in_(gens))
        .all()
    }
    live_chunks = {
        int(r.id): (int(r.repository_id), str(r.file_path), str(r.chunk_hash))
        for r in db.query(CodeChunk.id, CodeChunk.repository_id, CodeChunk.file_path, CodeChunk.chunk_hash)
        .filter(
            CodeChunk.id.in_(chunk_ids),
            CodeChunk.source_type == "code",
        )
        .all()
    }
    active_outbox = {
        (int(r.repository_id), str(r.repo_generation), str(r.file_path))
        for r in db.query(
            VectorSyncOutbox.repository_id,
            VectorSyncOutbox.repo_generation,
            VectorSyncOutbox.file_path,
        )
        .filter(
            VectorSyncOutbox.repository_id.in_(repo_ids),
            VectorSyncOutbox.source_type == "code",
            VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
            VectorSyncOutbox.status.in_([OUTBOX_STATUS_PENDING, OUTBOX_STATUS_PROCESSING]),
            VectorSyncOutbox.file_path.isnot(None),
        )
        .all()
    }
    current_versions = {
        (int(r.repository_id), str(r.repo_generation), str(r.file_path)): int(r.file_sync_version)
        for r in db.query(
            FileVectorVersion.repository_id,
            FileVectorVersion.repo_generation,
            FileVectorVersion.file_path,
            FileVectorVersion.file_sync_version,
        )
        .filter(
            FileVectorVersion.repository_id.in_(repo_ids),
            FileVectorVersion.repo_generation.in_(gens),
            FileVectorVersion.source_type == "code",
        )
        .all()
    }

    valid: list[tuple[int, int, str, str, str, str, int, int, int]] = []
    for cid, rid, rgen, fpath, chash, content, start_line, end_line, snap_sv in snapshot:
        if rgen in tombstones or repos.get(rid) != rgen:
            continue
        live = live_chunks.get(cid)
        if live is None or live != (rid, fpath, chash):
            continue
        if (rid, rgen, fpath) in active_outbox:
            continue
        latest_sv = current_versions.get((rid, rgen, fpath), snap_sv)
        if latest_sv > snap_sv:
            continue
        valid.append((cid, rid, rgen, fpath, chash, content, start_line, end_line, latest_sv))
    return valid


async def run_backfill(
    *,
    session_factory: Callable[[], Session] = SessionLocal,
    vector_store: VectorStoreProtocol | None = None,
    embedder: MiniLMEmbedder | None = None,
    repository_id: int | None = None,
    batch_size: int = 16,
    resume_after_id: int | None = None,
    resume: bool = True,
    reset_checkpoint: bool = False,
    run_reconcile: bool = True,
    dry_run: bool = False,
    worker_id: str | None = None,
    lease_ttl_seconds: float = 300.0,
    clock: Callable[[], datetime] = _utcnow,
    embedding_version: str | None = None,
    batch_hook: Callable[[int, list[VectorPoint]], Any] | None = None,
    sleep_between_batches_ms: int = 0,
) -> dict[str, Any]:
    """
    Executes deterministic, crash-safe backfill over `code_chunks` (`source_type='code'`)
    ordered by `CodeChunk.id ASC`.

    - When `dry_run=True`, performs zero SQLite/Qdrant/ONNX writes and returns the dry-run report.
    - Never advances checkpoint `last_acknowledged_chunk_id` before Qdrant confirms
      `upsert_points(..., wait=True)` for the complete batch.
    - Guards concurrent backfill invocations with a `VectorSyncLease` (`backfill:{scope_key}`)
      plus monotonic checkpoint `fence_token`.
    """
    if dry_run:
        return run_backfill_dry_run(
            session_factory=session_factory,
            repository_id=repository_id,
            batch_size=batch_size,
            resume_after_id=resume_after_id,
        )

    store = vector_store or create_vector_store()
    if not store.enabled:
        raise RuntimeError("Cannot run Qdrant backfill when vector store is disabled (QDRANT_ENABLED=false)")
    if not await store.ensure_collection():
        raise RuntimeError("Qdrant collection failed schema verification or is unavailable")

    active_embedder = embedder or get_minilm_embedder()
    active_version = (embedding_version or settings.QDRANT_COLLECTION_VERSION).strip()
    active_collection = getattr(store, "collection_name", settings.QDRANT_COLLECTION)
    effective_batch = max(1, int(batch_size))
    active_worker = worker_id or f"backfill-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    scope_key = _checkpoint_scope_key(repository_id, active_collection)

    db = session_factory()
    try:
        cursor_id, fence_token, lease_token = _claim_checkpoint(
            db,
            scope_key=scope_key,
            collection_name=active_collection,
            repository_id=repository_id,
            worker_id=active_worker,
            resume=resume,
            resume_after_id=resume_after_id,
            reset_checkpoint=reset_checkpoint,
            lease_ttl_seconds=lease_ttl_seconds,
            now=clock(),
        )
    finally:
        db.close()

    chunks_upserted = 0
    windows_upserted = 0
    batches_completed = 0
    last_acknowledged_chunk_id = cursor_id

    try:
        while True:
            db = session_factory()
            try:
                q = (
                    db.query(
                        CodeChunk.id,
                        CodeChunk.repository_id,
                        CodeChunk.file_path,
                        CodeChunk.chunk_hash,
                        CodeChunk.content,
                        CodeChunk.start_line,
                        CodeChunk.end_line,
                    )
                    .filter(
                        CodeChunk.source_type == "code",
                        CodeChunk.id > cursor_id,
                    )
                )
                if repository_id is not None:
                    q = q.filter(CodeChunk.repository_id == int(repository_id))

                rows = q.order_by(CodeChunk.id.asc()).limit(effective_batch).all()
                if not rows:
                    break

                eligible_rows = [
                    r
                    for r in rows
                    if isinstance(r.content, str)
                    and len(r.content.strip()) > 0
                    and isinstance(r.chunk_hash, str)
                    and len(r.chunk_hash.strip()) > 0
                    and isinstance(r.file_path, str)
                    and len(r.file_path.strip()) > 0
                ]

                repo_gens, file_versions = _ensure_backfill_generations_and_versions(db, eligible_rows)
                snapshot = [
                    (
                        int(r.id),
                        int(r.repository_id),
                        repo_gens[int(r.repository_id)],
                        str(r.file_path),
                        str(r.chunk_hash),
                        str(r.content),
                        int(r.start_line or 1),
                        int(r.end_line or r.start_line or 1),
                        file_versions[(int(r.repository_id), repo_gens[int(r.repository_id)], str(r.file_path))],
                    )
                    for r in eligible_rows
                    if int(r.repository_id) in repo_gens
                ]
            finally:
                db.close()

            points: list[VectorPoint] = []
            valid_pairs_in_batch: set[tuple[int, str]] = set()
            revalidated: list[tuple[int, int, str, str, str, str, int, int, int]] = []
            if snapshot:
                pre_specs = [
                    CodeChunkSyncSpec(
                        sqlite_chunk_id=cid,
                        repository_id=rid,
                        repo_generation=rgen,
                        source_type="code",
                        file_path=fpath,
                        chunk_hash=chash,
                        content=content,
                        start_line=start_line,
                        end_line=end_line,
                        sync_version=snap_sv,
                    )
                    for cid, rid, rgen, fpath, chash, content, start_line, end_line, snap_sv in snapshot
                ]
                expanded = expand_code_window_specs(pre_specs, active_embedder)
                vectors = await active_embedder.embed_texts(
                    [win.text for _spec, win in expanded],
                    batch_size=effective_batch,
                )
                encoded_by_cid: dict[int, list[tuple[Any, list[float]]]] = {}
                for (spec, win), vec in zip(expanded, vectors):
                    encoded_by_cid.setdefault(spec.sqlite_chunk_id, []).append((win, vec))

                db = session_factory()
                try:
                    revalidated = _revalidate_batch_authoritative(db, snapshot=snapshot)
                finally:
                    db.close()

                for cid, rid, rgen, fpath, chash, content, start_line, end_line, sync_ver in revalidated:
                    valid_pairs_in_batch.add((rid, rgen))
                    reval_spec = CodeChunkSyncSpec(
                        sqlite_chunk_id=cid,
                        repository_id=rid,
                        repo_generation=rgen,
                        source_type="code",
                        file_path=fpath,
                        chunk_hash=chash,
                        content=content,
                        start_line=start_line,
                        end_line=end_line,
                        sync_version=sync_ver,
                    )
                    for win, vec in encoded_by_cid.get(cid, ()):
                        points.append(
                            build_vector_point_from_window(
                                spec=reval_spec,
                                win=win,
                                vector=vec,
                                embedding_version=active_version,
                            )
                        )

            batch_end_id = int(rows[-1].id)
            if points:
                if batch_hook is not None:
                    hook_res = batch_hook(batches_completed + 1, points)
                    if asyncio.iscoroutine(hook_res):
                        await hook_res

                # Verify & renew lease + checkpoint fence immediately before Qdrant upsert
                db = session_factory()
                try:
                    _verify_and_renew_backfill_fence(
                        db,
                        scope_key=scope_key,
                        worker_id=active_worker,
                        fence_token=fence_token,
                        lease_token=lease_token,
                        lease_ttl_seconds=lease_ttl_seconds,
                        now=clock(),
                    )
                finally:
                    db.close()

                await store.upsert_points(points, wait=True)

                # Post-RPC tombstone check for generations touched in this batch
                if valid_pairs_in_batch:
                    db = session_factory()
                    try:
                        tombstoned_now = {
                            (int(t.repository_id), str(t.repo_generation))
                            for t in db.query(
                                RepositoryVectorTombstone.repository_id,
                                RepositoryVectorTombstone.repo_generation,
                            )
                            .filter(
                                RepositoryVectorTombstone.repo_generation.in_(
                                    [gen for _rid, gen in valid_pairs_in_batch]
                                )
                            )
                            .all()
                        }
                    finally:
                        db.close()
                    for t_rid, t_gen in tombstoned_now:
                        await store.delete_by_filter(repository_id=t_rid, repo_generation=t_gen, wait=True)

            # Checkpoint advances ONLY AFTER full-batch wait=True acknowledgement succeeds
            db = session_factory()
            try:
                _advance_checkpoint_cas(
                    db,
                    scope_key=scope_key,
                    fence_token=fence_token,
                    last_acknowledged_chunk_id=batch_end_id,
                    chunks_added=len(revalidated),
                    status="RUNNING",
                    now=clock(),
                )
            finally:
                db.close()

            cursor_id = batch_end_id
            last_acknowledged_chunk_id = batch_end_id
            chunks_upserted += len(revalidated)
            windows_upserted += len(points)
            batches_completed += 1
            logger.info(
                "Backfill checkpoint acknowledged: batch=%d last_acknowledged_chunk_id=%d total_chunks_upserted=%d total_windows_upserted=%d",
                batches_completed,
                last_acknowledged_chunk_id,
                chunks_upserted,
                windows_upserted,
            )
            if sleep_between_batches_ms > 0:
                await asyncio.sleep(float(sleep_between_batches_ms) / 1000.0)

        db = session_factory()
        try:
            _advance_checkpoint_cas(
                db,
                scope_key=scope_key,
                fence_token=fence_token,
                last_acknowledged_chunk_id=last_acknowledged_chunk_id,
                chunks_added=0,
                status="COMPLETED",
                now=clock(),
            )
        finally:
            db.close()
    finally:
        rel_db = session_factory()
        try:
            _release_backfill_lease(
                rel_db,
                scope_key=scope_key,
                worker_id=active_worker,
                lease_token=lease_token,
                now=clock(),
            )
        except Exception:
            rel_db.rollback()
        finally:
            rel_db.close()

    reconcile_summary: dict[str, Any] | None = None
    if run_reconcile:
        reconciler = DriftReconciler(
            session_factory=session_factory,
            vector_store=store,
            embedding_version=active_version,
        )
        if repository_id is not None:
            repo_res = await reconciler.reconcile_repository(int(repository_id))
            pass3 = await reconciler.run_pass3_global_sweep()
            reconcile_summary = {"repositories": {int(repository_id): repo_res}, "pass3": pass3}
        else:
            reconcile_summary = await reconciler.reconcile_all(include_pass3=True)

        worker = OutboxDrainWorker(
            session_factory=session_factory,
            vector_store=store,
            embedder=active_embedder,
            embedding_version=active_version,
        )
        await worker.drain_once(batch_limit=200)

    return {
        "dry_run": False,
        "scope_key": scope_key,
        "chunks_upserted": chunks_upserted,
        "windows_upserted": windows_upserted,
        "batches_completed": batches_completed,
        "last_acknowledged_chunk_id": last_acknowledged_chunk_id,
        "last_chunk_id": last_acknowledged_chunk_id,
        "reconcile": reconcile_summary,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill RepoMind code chunks into Qdrant MiniLM 384D.")
    parser.add_argument("--repo-id", type=int, default=None, help="Optional single repository ID to backfill.")
    parser.add_argument("--batch-size", type=int, default=16, help="Chunk batch size (default: 16).")
    parser.add_argument(
        "--resume-after-id",
        type=int,
        default=None,
        help="Explicit CodeChunk.id cursor override (defaults to stored checkpoint when present).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start from CodeChunk.id > 0 instead of resuming stored checkpoint.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only analysis reporting eligible counts and metadata anomalies with zero writes.",
    )
    parser.add_argument("--skip-reconcile", action="store_true", help="Skip post-backfill DriftReconciler pass.")
    parser.add_argument(
        "--sleep-between-batches-ms",
        type=int,
        default=0,
        help="Optional pause (ms) between backfill batches to yield CPU/SQLite locks (default: 0).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()

    if args.dry_run:
        report = run_backfill_dry_run(
            repository_id=args.repo_id,
            batch_size=args.batch_size,
            resume_after_id=args.resume_after_id,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    migrate_user_ownership()
    result = asyncio.run(
        run_backfill(
            repository_id=args.repo_id,
            batch_size=args.batch_size,
            resume_after_id=args.resume_after_id,
            resume=not args.no_resume,
            run_reconcile=not args.skip_reconcile,
            sleep_between_batches_ms=max(0, int(args.sleep_between_batches_ms)),
        )
    )
    logger.info("Backfill complete: %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
