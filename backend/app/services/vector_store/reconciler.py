from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import os
from typing import Any, Callable
import uuid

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
    VectorSyncLease,
    VectorSyncOutbox,
    VectorSyncSchedule,
)
from app.services.vector_store.base import (
    VectorStoreProtocol,
    VectorStoreUnavailableError,
    build_qdrant_point_id,
)
from app.services.vector_store import create_vector_store
from app.services.vector_store.outbox_service import (
    FILE_MUTATION_OPS,
    OP_UPSERT_FILE,
    OUTBOX_STATUS_PENDING,
    OUTBOX_STATUS_PROCESSING,
    OUTBOX_STATUS_SUPERSEDED,
    OutboxDrainWorker,
)

logger = logging.getLogger(__name__)

RECONCILE_BATCH_FILES = 25
RECONCILE_SCROLL_LIMIT = 250


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed >= 1 else None
    return None


def _parse_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _parse_window_meta(pl: dict[str, Any]) -> tuple[int, int, bool]:
    """
    Validates Stage 2F.2 window metadata on a Qdrant payload.
    Returns `(window_index, window_count, is_valid)`. Legacy payloads without
    `window_index`/`window_count` default cleanly to `(0, 1, True)`.
    """
    has_idx = "window_index" in pl and pl.get("window_index") is not None
    has_cnt = "window_count" in pl and pl.get("window_count") is not None
    if not has_idx and not has_cnt:
        return 0, 1, True
    if not has_idx or not has_cnt:
        return 0, 0, False
    w_idx = _parse_nonneg_int(pl.get("window_index"))
    w_cnt = _parse_positive_int(pl.get("window_count"))
    if w_idx is None or w_cnt is None or w_idx >= w_cnt:
        return 0, 0, False
    return w_idx, w_cnt, True


class DriftReconciler:
    """
    Bounded, two-pass (+ Pass 3 global tombstone/unknown-gen) Qdrant drift reconciler.

    Implements Section 5.2–5.3 of Phase 2.5.20.5:
    - Pass 1: Keyset-paginated file-scoped SQLite -> Qdrant scan (`BATCH_FILES = 25`)
      with strict 6-step anomaly precedence (validating `repo_generation`, `source_type`,
      SQLite `id`, `file_path`, `chunk_hash`, and 4-tuple `UUID5` BEFORE `sync_version`).
    - Pass 2: Point-probed Qdrant -> SQLite orphan & generation sweep (`SCROLL_LIMIT = 250`),
      querying SQLite by exact primary key `id IN (:qd_chunk_ids)` across the full repository.
    - Pass 3: Retained tombstone sweep + global unknown `(repository_id, repo_generation)` purge.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session] | None = None,
        vector_store: VectorStoreProtocol | None = None,
        worker_id: str | None = None,
        batch_files: int = RECONCILE_BATCH_FILES,
        scroll_limit: int = RECONCILE_SCROLL_LIMIT,
        lease_ttl_seconds: float = 120.0,
        embedding_version: str | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ):
        self.session_factory = session_factory or SessionLocal
        self._vector_store = vector_store
        self.worker_id = worker_id or f"reconciler-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.batch_files = max(1, int(batch_files))
        self.scroll_limit = max(1, int(scroll_limit))
        self.lease_ttl_seconds = max(5.0, float(lease_ttl_seconds))
        self.embedding_version = (embedding_version or settings.QDRANT_COLLECTION_VERSION).strip()
        self.clock = clock

    def _get_vector_store(self) -> VectorStoreProtocol:
        if self._vector_store is None:
            self._vector_store = create_vector_store()
        return self._vector_store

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
                    db.add(
                        VectorSyncLease(
                            lease_key=lease_key,
                            lease_owner=self.worker_id,
                            fencing_token=1,
                            lease_expires_at=expires_at,
                            updated_at=now,
                        )
                    )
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

    def _release_repo_lease(self, repository_id: int, token: int) -> None:
        db = self.session_factory()
        try:
            now = _as_utc(self.clock()) or _utcnow()
            db.query(VectorSyncLease).filter(
                VectorSyncLease.lease_key == f"repo:{repository_id}",
                VectorSyncLease.lease_owner == self.worker_id,
                VectorSyncLease.fencing_token == token,
            ).update(
                {"lease_expires_at": now, "updated_at": now},
                synchronize_session=False,
            )
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

    def _load_batch_sqlite_state(
        self,
        *,
        repository_id: int,
        repo_generation: str,
        file_cursor: str | None,
    ) -> tuple[list[str], dict[int, tuple[str, str]], dict[str, int], set[str]]:
        db = self.session_factory()
        try:
            fp_query = (
                db.query(CodeChunk.file_path)
                .filter(
                    CodeChunk.repository_id == repository_id,
                    CodeChunk.source_type == "code",
                )
            )
            if file_cursor is not None:
                fp_query = fp_query.filter(CodeChunk.file_path > file_cursor)

            batch_files = [
                row[0]
                for row in fp_query.distinct().order_by(CodeChunk.file_path.asc()).limit(self.batch_files).all()
                if row[0]
            ]
            if not batch_files:
                return [], {}, {}, set()

            chunk_rows = (
                db.query(CodeChunk.id, CodeChunk.file_path, CodeChunk.chunk_hash)
                .filter(
                    CodeChunk.repository_id == repository_id,
                    CodeChunk.source_type == "code",
                    CodeChunk.file_path.in_(batch_files),
                )
                .order_by(CodeChunk.id.asc())
                .all()
            )
            sqlite_chunks = {
                int(r.id): (str(r.file_path), str(r.chunk_hash))
                for r in chunk_rows
            }

            ver_rows = (
                db.query(FileVectorVersion.file_path, FileVectorVersion.file_sync_version)
                .filter(
                    FileVectorVersion.repository_id == repository_id,
                    FileVectorVersion.repo_generation == repo_generation,
                    FileVectorVersion.source_type == "code",
                    FileVectorVersion.file_path.in_(batch_files),
                )
                .all()
            )
            expected_versions = {fp: 1 for fp in batch_files}
            for r in ver_rows:
                expected_versions[str(r.file_path)] = int(r.file_sync_version)

            active_rows = (
                db.query(VectorSyncOutbox.file_path)
                .filter(
                    VectorSyncOutbox.repository_id == repository_id,
                    VectorSyncOutbox.repo_generation == repo_generation,
                    VectorSyncOutbox.source_type == "code",
                    VectorSyncOutbox.file_path.in_(batch_files),
                    VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
                    VectorSyncOutbox.status.in_([OUTBOX_STATUS_PENDING, OUTBOX_STATUS_PROCESSING]),
                )
                .distinct()
                .all()
            )
            outbox_active_files = {str(r[0]) for r in active_rows if r[0]}
            return batch_files, sqlite_chunks, expected_versions, outbox_active_files
        finally:
            db.close()

    def _lookup_sqlite_chunks_by_ids(
        self,
        *,
        repository_id: int,
        chunk_ids: list[int],
    ) -> dict[int, tuple[str, str]]:
        if not chunk_ids:
            return {}
        db = self.session_factory()
        try:
            rows = (
                db.query(CodeChunk.id, CodeChunk.file_path, CodeChunk.chunk_hash)
                .filter(
                    CodeChunk.repository_id == repository_id,
                    CodeChunk.source_type == "code",
                    CodeChunk.id.in_(chunk_ids),
                )
                .all()
            )
            return {int(r.id): (str(r.file_path), str(r.chunk_hash)) for r in rows}
        finally:
            db.close()

    def _load_all_active_outbox_files(self, *, repository_id: int, repo_generation: str) -> set[str]:
        db = self.session_factory()
        try:
            rows = (
                db.query(VectorSyncOutbox.file_path)
                .filter(
                    VectorSyncOutbox.repository_id == repository_id,
                    VectorSyncOutbox.repo_generation == repo_generation,
                    VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
                    VectorSyncOutbox.status.in_([OUTBOX_STATUS_PENDING, OUTBOX_STATUS_PROCESSING]),
                    VectorSyncOutbox.file_path.isnot(None),
                )
                .distinct()
                .all()
            )
            return {str(r[0]) for r in rows if r[0]}
        finally:
            db.close()

    def _is_generation_still_active(self, *, repository_id: int, repo_generation: str) -> bool:
        """
        Verifies in SQLite that `(repository_id, repo_generation)` is still the live,
        untombstoned repository generation. Prevents a paused or stale reconciler from
        deleting points of a newly recreated repository generation (`g2`).
        """
        db = self.session_factory()
        try:
            tombstoned = (
                db.query(RepositoryVectorTombstone.repo_generation)
                .filter(RepositoryVectorTombstone.repo_generation == repo_generation)
                .first()
                is not None
            )
            if tombstoned:
                return False
            repo = db.query(Repository.vector_generation).filter(Repository.id == repository_id).first()
            return repo is not None and repo.vector_generation == repo_generation
        finally:
            db.close()

    def _commit_repairs(
        self,
        *,
        repository_id: int,
        repo_generation: str,
        repair_files: set[str],
        version_ahead_files: set[str],
    ) -> dict[str, int]:
        """
        Commits Pass 1 repair outbox rows atomically:
        - `version_ahead_files`: Idempotent Per-File Version-Ahead Commit Rule (§5.3).
          If an active PENDING/PROCESSING UPSERT_FILE already exists for that file,
          logs `qdrant_version_ahead_pending_repair` and skips bumping or inserting.
          Otherwise increments `file_sync_version` at most once (`+1`), logs
          `qdrant_version_ahead_inconsistency`, supersedes via S1, and inserts one UPSERT_FILE.
        - `repair_files`: Enqueues UPSERT_FILE at authoritative `expected_version`
          (skipping if active PENDING/PROCESSING UPSERT_FILE already exists).
        """
        enqueued_repairs = 0
        version_ahead_bumped = 0
        version_ahead_skipped_pending = 0

        if not repair_files and not version_ahead_files:
            return {
                "enqueued_repairs": 0,
                "version_ahead_bumped": 0,
                "version_ahead_skipped_pending": 0,
            }

        db = self.session_factory()
        try:
            now = _as_utc(self.clock()) or _utcnow()

            # Ensure repository generation is still active and untombstoned
            tombstoned = (
                db.query(RepositoryVectorTombstone)
                .filter(RepositoryVectorTombstone.repo_generation == repo_generation)
                .first()
                is not None
            )
            repo = db.query(Repository).filter(Repository.id == repository_id).first()
            if tombstoned or repo is None or repo.vector_generation != repo_generation:
                return {
                    "enqueued_repairs": 0,
                    "version_ahead_bumped": 0,
                    "version_ahead_skipped_pending": 0,
                }

            for fp in sorted(version_ahead_files):
                active_existing = (
                    db.query(VectorSyncOutbox.id)
                    .filter(
                        VectorSyncOutbox.repository_id == repository_id,
                        VectorSyncOutbox.repo_generation == repo_generation,
                        VectorSyncOutbox.source_type == "code",
                        VectorSyncOutbox.file_path == fp,
                        VectorSyncOutbox.op_type == OP_UPSERT_FILE,
                        VectorSyncOutbox.status.in_([OUTBOX_STATUS_PENDING, OUTBOX_STATUS_PROCESSING]),
                    )
                    .first()
                )
                if active_existing is not None:
                    logger.info(
                        "qdrant_version_ahead_pending_repair repo_id=%s gen=%s file_path=%s",
                        repository_id,
                        repo_generation,
                        fp,
                    )
                    version_ahead_skipped_pending += 1
                    continue

                ver_row = (
                    db.query(FileVectorVersion)
                    .filter(
                        FileVectorVersion.repository_id == repository_id,
                        FileVectorVersion.repo_generation == repo_generation,
                        FileVectorVersion.source_type == "code",
                        FileVectorVersion.file_path == fp,
                    )
                    .first()
                )
                current_ver = int(ver_row.file_sync_version) if ver_row is not None else 1
                next_ver = current_ver + 1
                if ver_row is None:
                    db.add(
                        FileVectorVersion(
                            repository_id=repository_id,
                            repo_generation=repo_generation,
                            source_type="code",
                            file_path=fp,
                            file_sync_version=next_ver,
                            updated_at=now,
                        )
                    )
                else:
                    ver_row.file_sync_version = next_ver
                    ver_row.updated_at = now

                logger.warning(
                    "qdrant_version_ahead_inconsistency repo_id=%s gen=%s file_path=%s sqlite_ver=%d bumped_to=%d",
                    repository_id,
                    repo_generation,
                    fp,
                    current_ver,
                    next_ver,
                )

                # Condition S1 supersession before inserting single repair row
                db.query(VectorSyncOutbox).filter(
                    VectorSyncOutbox.repository_id == repository_id,
                    VectorSyncOutbox.repo_generation == repo_generation,
                    VectorSyncOutbox.source_type == "code",
                    VectorSyncOutbox.file_path == fp,
                    VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
                    VectorSyncOutbox.status == OUTBOX_STATUS_PENDING,
                    VectorSyncOutbox.sync_version < next_ver,
                ).update({"status": OUTBOX_STATUS_SUPERSEDED, "updated_at": now}, synchronize_session=False)

                db.add(
                    VectorSyncOutbox(
                        op_type=OP_UPSERT_FILE,
                        repository_id=repository_id,
                        repo_generation=repo_generation,
                        source_type="code",
                        file_path=fp,
                        collection_name=settings.QDRANT_COLLECTION,
                        sync_version=next_ver,
                        status=OUTBOX_STATUS_PENDING,
                        retry_count=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
                version_ahead_bumped += 1
                enqueued_repairs += 1

            for fp in sorted(repair_files - version_ahead_files):
                active_existing = (
                    db.query(VectorSyncOutbox.id)
                    .filter(
                        VectorSyncOutbox.repository_id == repository_id,
                        VectorSyncOutbox.repo_generation == repo_generation,
                        VectorSyncOutbox.source_type == "code",
                        VectorSyncOutbox.file_path == fp,
                        VectorSyncOutbox.op_type == OP_UPSERT_FILE,
                        VectorSyncOutbox.status.in_([OUTBOX_STATUS_PENDING, OUTBOX_STATUS_PROCESSING]),
                    )
                    .first()
                )
                if active_existing is not None:
                    continue

                ver_row = (
                    db.query(FileVectorVersion)
                    .filter(
                        FileVectorVersion.repository_id == repository_id,
                        FileVectorVersion.repo_generation == repo_generation,
                        FileVectorVersion.source_type == "code",
                        FileVectorVersion.file_path == fp,
                    )
                    .first()
                )
                if ver_row is None:
                    expected_ver = 1
                    db.add(
                        FileVectorVersion(
                            repository_id=repository_id,
                            repo_generation=repo_generation,
                            source_type="code",
                            file_path=fp,
                            file_sync_version=1,
                            updated_at=now,
                        )
                    )
                else:
                    expected_ver = int(ver_row.file_sync_version)

                db.add(
                    VectorSyncOutbox(
                        op_type=OP_UPSERT_FILE,
                        repository_id=repository_id,
                        repo_generation=repo_generation,
                        source_type="code",
                        file_path=fp,
                        collection_name=settings.QDRANT_COLLECTION,
                        sync_version=expected_ver,
                        status=OUTBOX_STATUS_PENDING,
                        retry_count=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
                enqueued_repairs += 1

            db.commit()
            return {
                "enqueued_repairs": enqueued_repairs,
                "version_ahead_bumped": version_ahead_bumped,
                "version_ahead_skipped_pending": version_ahead_skipped_pending,
            }
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    async def reconcile_repository(self, repository_id: int) -> dict[str, int]:
        """
        Runs Bounded Pass 1 (SQLite -> Qdrant) + Pass 2 (Qdrant -> SQLite) for one repository
        while holding a per-repo coordination lease without holding open DB write locks across RPCs.
        """
        stats = {
            "files_scanned": 0,
            "points_deleted": 0,
            "repairs_enqueued": 0,
            "version_ahead_bumped": 0,
            "version_ahead_skipped_pending": 0,
            "orphans_deleted": 0,
            "skipped_lease_or_missing": 0,
        }
        store = self._get_vector_store()
        if not store.enabled:
            return stats
        if not await store.ensure_collection():
            raise VectorStoreUnavailableError("Qdrant collection failed validation or is unavailable")

        # Short DB check & lease acquisition
        db = self.session_factory()
        try:
            now = _as_utc(self.clock()) or _utcnow()
            repo = db.query(Repository).filter(Repository.id == repository_id).first()
            if repo is None or not getattr(repo, "vector_generation", None):
                stats["skipped_lease_or_missing"] = 1
                return stats
            active_gen = str(repo.vector_generation)
            tombstoned = (
                db.query(RepositoryVectorTombstone)
                .filter(RepositoryVectorTombstone.repo_generation == active_gen)
                .first()
                is not None
            )
            if tombstoned:
                stats["skipped_lease_or_missing"] = 1
                return stats

            lease_token = self._acquire_repo_lease(db, repository_id, now)
            if lease_token is None:
                db.rollback()
                stats["skipped_lease_or_missing"] = 1
                return stats
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        try:
            # ------------------------------------------------------------------
            # Pass 1: Keyset-paginated file-scoped SQLite -> Qdrant check
            # ------------------------------------------------------------------
            cursor: str | None = None
            while True:
                batch_files, sqlite_chunks, expected_versions, outbox_active_files = self._load_batch_sqlite_state(
                    repository_id=repository_id,
                    repo_generation=active_gen,
                    file_cursor=cursor,
                )
                if not batch_files:
                    break
                cursor = batch_files[-1]
                stats["files_scanned"] += len(batch_files)

                # Scroll Qdrant strictly filtered by Must(repository_id=R, file_path IN batch_files)
                batch_records = []
                scroll_offset = None
                while True:
                    recs, scroll_offset = await store.scroll_records(
                        repository_id=repository_id,
                        repo_generation=None,
                        source_type=None,
                        file_paths=batch_files,
                        limit=self.scroll_limit,
                        offset=scroll_offset,
                        with_payload=True,
                    )
                    batch_records.extend(recs)
                    if scroll_offset is None:
                        break

                # Fetch any SQLite chunk IDs referenced in Qdrant batch that didn't sit in `sqlite_chunks`
                # so Step 2 vs Step 3 precedence accurately distinguishes deleted chunks vs moved paths.
                extra_ids = sorted(
                    {
                        cid
                        for rec in batch_records
                        if (cid := _parse_positive_int(rec.payload.get("sqlite_chunk_id"))) is not None
                        and cid not in sqlite_chunks
                    }
                )
                extra_chunks = self._lookup_sqlite_chunks_by_ids(
                    repository_id=repository_id,
                    chunk_ids=extra_ids,
                )
                all_lookup_chunks = {**sqlite_chunks, **extra_chunks}

                delete_point_ids: list[str] = []
                present_windows: dict[int, set[tuple[int, int]]] = {}
                repair_files: set[str] = set()
                version_ahead_files: set[str] = set()

                for rec in batch_records:
                    pl = rec.payload or {}
                    rec_file_path = pl.get("file_path")

                    # Step 1: Generation & Source Type Check
                    if pl.get("repo_generation") != active_gen or pl.get("source_type") != "code":
                        delete_point_ids.append(rec.id)
                        continue

                    # Skip active outbox files for valid-generation points so we don't race in-flight writes
                    if isinstance(rec_file_path, str) and rec_file_path in outbox_active_files:
                        continue

                    # Step 2: Authoritative SQLite Chunk Lookup
                    cid = _parse_positive_int(pl.get("sqlite_chunk_id"))
                    if cid is None or cid not in all_lookup_chunks:
                        delete_point_ids.append(rec.id)
                        continue

                    sqlite_fp, sqlite_hash = all_lookup_chunks[cid]

                    # Step 3: Path & Content Hash Check (sync_version MUST NOT be inspected if mismatch!)
                    if rec_file_path != sqlite_fp or pl.get("chunk_hash") != sqlite_hash:
                        delete_point_ids.append(rec.id)
                        continue

                    # Step 4: Window Metadata & Deterministic UUID5 Verification
                    w_idx, w_cnt, win_valid = _parse_window_meta(pl)
                    if not win_valid:
                        delete_point_ids.append(rec.id)
                        continue

                    expected_uuid5 = build_qdrant_point_id(
                        active_gen,
                        "code",
                        cid,
                        sqlite_hash,
                        window_index=w_idx,
                    )
                    if rec.id != expected_uuid5:
                        delete_point_ids.append(rec.id)
                        continue

                    present_windows.setdefault(cid, set()).add((w_idx, w_cnt))

                    if sqlite_fp in outbox_active_files:
                        continue

                    # Step 5: Embedding Version Check
                    if pl.get("embedding_version") != self.embedding_version:
                        repair_files.add(sqlite_fp)
                        continue

                    # Step 6: sync_version Comparison (Current Incarnation Only!)
                    expected_ver = expected_versions.get(sqlite_fp, 1)
                    point_sv = _parse_positive_int(pl.get("sync_version"))
                    if point_sv is None or point_sv < expected_ver:
                        repair_files.add(sqlite_fp)
                    elif point_sv > expected_ver:
                        version_ahead_files.add(sqlite_fp)

                # Missing / Incomplete Window Check across all SQLite chunks in batch B
                for cid, (fp, _chash) in sqlite_chunks.items():
                    if fp in outbox_active_files:
                        continue
                    win_pairs = present_windows.get(cid)
                    if not win_pairs:
                        repair_files.add(fp)
                        continue
                    counts = {wc for _wi, wc in win_pairs}
                    if len(counts) != 1:
                        repair_files.add(fp)
                        continue
                    expected_cnt = next(iter(counts))
                    seen_idxs = {wi for wi, _wc in win_pairs}
                    if seen_idxs != set(range(expected_cnt)):
                        repair_files.add(fp)

                if delete_point_ids:
                    if not self._is_generation_still_active(repository_id=repository_id, repo_generation=active_gen):
                        stats["aborted_generation_changed"] = 1
                        return stats
                    unique_del = list(dict.fromkeys(delete_point_ids))
                    await store.delete_by_ids(unique_del, wait=True)
                    stats["points_deleted"] += len(unique_del)

                commit_res = self._commit_repairs(
                    repository_id=repository_id,
                    repo_generation=active_gen,
                    repair_files=repair_files,
                    version_ahead_files=version_ahead_files,
                )
                stats["repairs_enqueued"] += commit_res["enqueued_repairs"]
                stats["version_ahead_bumped"] += commit_res["version_ahead_bumped"]
                stats["version_ahead_skipped_pending"] += commit_res["version_ahead_skipped_pending"]

            # ------------------------------------------------------------------
            # Pass 2: Point-Probed Qdrant -> SQLite Orphan & Generation Sweep
            # ------------------------------------------------------------------
            active_outbox_all = self._load_all_active_outbox_files(
                repository_id=repository_id,
                repo_generation=active_gen,
            )
            pass2_offset = None
            while True:
                p_qd, pass2_offset = await store.scroll_records(
                    repository_id=repository_id,
                    repo_generation=None,
                    source_type=None,
                    file_paths=None,
                    limit=self.scroll_limit,
                    offset=pass2_offset,
                    with_payload=True,
                )
                if not p_qd:
                    if pass2_offset is None:
                        break
                    continue

                qd_chunk_ids = sorted(
                    {
                        cid
                        for pt in p_qd
                        if (cid := _parse_positive_int((pt.payload or {}).get("sqlite_chunk_id"))) is not None
                    }
                )
                # Query SQLite across the ENTIRE repository R by PK (`id IN (:qd_chunk_ids)`), NO offset/page limit!
                matched_sqlite = self._lookup_sqlite_chunks_by_ids(
                    repository_id=repository_id,
                    chunk_ids=qd_chunk_ids,
                )

                orphan_ids: list[str] = []
                for pt in p_qd:
                    pl = pt.payload or {}
                    if pl.get("repo_generation") != active_gen or pl.get("source_type") != "code":
                        orphan_ids.append(pt.id)
                        continue

                    pt_fp = pl.get("file_path")
                    if isinstance(pt_fp, str) and pt_fp in active_outbox_all:
                        continue

                    cid = _parse_positive_int(pl.get("sqlite_chunk_id"))
                    if cid is None or cid not in matched_sqlite:
                        orphan_ids.append(pt.id)
                        continue

                    sqlite_fp, sqlite_hash = matched_sqlite[cid]
                    if sqlite_fp in active_outbox_all:
                        continue

                    if pt_fp != sqlite_fp or pl.get("chunk_hash") != sqlite_hash:
                        orphan_ids.append(pt.id)
                        continue

                    w_idx, _w_cnt, win_valid = _parse_window_meta(pl)
                    if not win_valid:
                        orphan_ids.append(pt.id)
                        continue

                    expected_uuid5 = build_qdrant_point_id(
                        active_gen,
                        "code",
                        cid,
                        sqlite_hash,
                        window_index=w_idx,
                    )
                    if pt.id != expected_uuid5:
                        orphan_ids.append(pt.id)

                if orphan_ids:
                    if not self._is_generation_still_active(repository_id=repository_id, repo_generation=active_gen):
                        stats["aborted_generation_changed"] = 1
                        return stats
                    unique_orphans = list(dict.fromkeys(orphan_ids))
                    await store.delete_by_ids(unique_orphans, wait=True)
                    stats["orphans_deleted"] += len(unique_orphans)
                    stats["points_deleted"] += len(unique_orphans)

                if pass2_offset is None:
                    break

            # Clear `needs_reconcile` flag cleanly for this repository generation
            db = self.session_factory()
            try:
                now = _as_utc(self.clock()) or _utcnow()
                db.query(RepositoryReconcileFlag).filter(
                    RepositoryReconcileFlag.repository_id == repository_id,
                    RepositoryReconcileFlag.repo_generation == active_gen,
                ).update(
                    {
                        "needs_reconcile": False,
                        "reason": "reconciled",
                        "updated_at": now,
                    },
                    synchronize_session=False,
                )
                db.commit()
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

            return stats
        finally:
            self._release_repo_lease(repository_id, lease_token)

    async def run_pass3_global_sweep(
        self,
        *,
        start_cursor: Any | None = None,
        on_page_complete: Callable[[Any | None], None] | None = None,
    ) -> dict[str, int]:
        """
        Pass 3 — Bounded, Lease-Fenced Global Tombstone & Unknown-Generation Sweep:
        1. Re-sweeps retained tombstones via `OutboxDrainWorker.sweep_retained_tombstones()`.
        2. Scrolls Qdrant in bounded pages (`limit=self.scroll_limit`, default 250) starting
           from `start_cursor` and validates ONLY the distinct `(repository_id, repo_generation)`
           pairs present on each page against current SQLite `repositories`.
        3. Before purging any candidate `(rid, rgen)`, acquires `vector_sync_leases` (`repo:{rid}`)
           and re-verifies in SQLite inside the lease that `(rid, rgen)` is neither newly created
           nor actively held by an in-flight outbox op—eliminating deletion/recreation races.
        4. Invokes `on_page_complete(next_offset)` after each completed page so scheduled/resumable
           runs can persist cursors cleanly.
        """
        store = self._get_vector_store()
        if not store.enabled:
            return {"tombstone_zombies_cleaned": 0, "unknown_generations_purged": 0, "pages_scanned": 0}
        if not await store.ensure_collection():
            raise VectorStoreUnavailableError("Qdrant collection unavailable during Pass 3 global sweep")

        tombstone_worker = OutboxDrainWorker(
            session_factory=self.session_factory,
            vector_store=store,
            clock=self.clock,
        )
        tombstone_res = await tombstone_worker.sweep_retained_tombstones()

        purged = 0
        pages_scanned = 0
        skipped_busy_repos: set[int] = set()
        offset = start_cursor

        while True:
            recs, next_offset = await store.scroll_records(
                repository_id=None,
                repo_generation=None,
                source_type=None,
                file_paths=None,
                limit=self.scroll_limit,
                offset=offset,
                with_payload=["repository_id", "repo_generation"],
            )
            pages_scanned += 1
            if not recs:
                if on_page_complete is not None:
                    on_page_complete(next_offset)
                if next_offset is None:
                    break
                offset = next_offset
                continue

            page_pairs: set[tuple[int, str]] = set()
            malformed_ids: list[str] = []
            for rec in recs:
                pl = rec.payload or {}
                rid = _parse_positive_int(pl.get("repository_id"))
                rgen = pl.get("repo_generation")
                if rid is None or not isinstance(rgen, str) or not rgen.strip():
                    malformed_ids.append(rec.id)
                    continue
                page_pairs.add((rid, rgen.strip()))

            if malformed_ids:
                await store.delete_by_ids(malformed_ids, wait=True)

            if page_pairs:
                page_repo_ids = sorted({rid for rid, _ in page_pairs})
                db = self.session_factory()
                try:
                    rows = (
                        db.query(Repository.id, Repository.vector_generation)
                        .filter(Repository.id.in_(page_repo_ids))
                        .all()
                    )
                    active_map = {
                        int(r.id): str(r.vector_generation)
                        for r in rows
                        if r.vector_generation
                    }
                finally:
                    db.close()

                candidate_unknown = sorted(
                    (rid, rgen)
                    for rid, rgen in page_pairs
                    if active_map.get(rid) != rgen and rid not in skipped_busy_repos
                )

                for rid, rgen in candidate_unknown:
                    lease_token: int | None = None
                    should_delete = False
                    db = self.session_factory()
                    try:
                        now = _as_utc(self.clock()) or _utcnow()
                        lease_token = self._acquire_repo_lease(db, rid, now)
                        if lease_token is None:
                            db.rollback()
                            skipped_busy_repos.add(rid)
                            continue

                        repo_now = db.query(Repository).filter(Repository.id == rid).first()
                        active_gen_now = str(repo_now.vector_generation) if (repo_now and repo_now.vector_generation) else None
                        if active_gen_now == rgen:
                            should_delete = False
                        else:
                            pending_non_delete = (
                                db.query(VectorSyncOutbox.id)
                                .filter(
                                    VectorSyncOutbox.repository_id == rid,
                                    VectorSyncOutbox.repo_generation == rgen,
                                    VectorSyncOutbox.op_type.in_(FILE_MUTATION_OPS),
                                    VectorSyncOutbox.status.in_([OUTBOX_STATUS_PENDING, OUTBOX_STATUS_PROCESSING]),
                                )
                                .first()
                                is not None
                            )
                            should_delete = not pending_non_delete
                        db.commit()
                    except Exception:
                        db.rollback()
                        raise
                    finally:
                        db.close()

                    try:
                        if should_delete:
                            await store.delete_by_filter(repository_id=rid, repo_generation=rgen, wait=True)
                            purged += 1
                    finally:
                        if lease_token is not None:
                            self._release_repo_lease(rid, lease_token)

            if on_page_complete is not None:
                on_page_complete(next_offset)

            if next_offset is None:
                break
            offset = next_offset

        return {
            "tombstone_zombies_cleaned": tombstone_res["zombies_cleaned"],
            "unknown_generations_purged": purged,
            "pages_scanned": pages_scanned,
        }

    async def run_scheduled_pass3_if_due(
        self,
        *,
        interval_seconds: float | None = None,
        retry_cooldown_seconds: float | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> dict[str, Any]:
        """
        Restart-safe, distributed-lease-coordinated periodic Pass 3 executor.

        - Does zero Qdrant RPCs when not due or when another worker holds the Pass 3 lease.
        - Persists resumable Qdrant page cursors in `vector_sync_schedules` so interrupted sweeps
          resume from the last completed page after `retry_cooldown_seconds`.
        """
        store = self._get_vector_store()
        if not store.enabled:
            return {"executed": False, "reason": "disabled"}

        col_name = getattr(store, "collection_name", settings.QDRANT_COLLECTION)
        schedule_key = f"pass3:{col_name}"
        lease_key = f"pass3:{col_name}"
        interval_s = max(1.0, float(interval_seconds if interval_seconds is not None else settings.VECTOR_PASS3_SWEEP_INTERVAL_SECONDS))
        retry_s = max(1.0, float(retry_cooldown_seconds if retry_cooldown_seconds is not None else settings.VECTOR_PASS3_RETRY_COOLDOWN_SECONDS))
        ttl_s = max(5.0, float(lease_ttl_seconds if lease_ttl_seconds is not None else settings.VECTOR_PASS3_LEASE_TTL_SECONDS))

        # 1. Fast SQLite check: is Pass 3 due AND can we acquire the distributed lease?
        db = self.session_factory()
        lease_token: int | None = None
        fence_token = 1
        start_cursor: str | None = None
        try:
            now = _as_utc(self.clock()) or _utcnow()
            sched = (
                db.query(VectorSyncSchedule)
                .filter(VectorSyncSchedule.schedule_key == schedule_key)
                .first()
            )
            if sched is not None and sched.next_due_at is not None:
                due_at = _as_utc(sched.next_due_at)
                if due_at is not None and due_at > now:
                    return {
                        "executed": False,
                        "reason": "not_due",
                        "next_due_at": due_at.isoformat(),
                    }

            # Check/acquire Pass 3 distributed lease
            expires_at = now + timedelta(seconds=ttl_s)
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
                        lease_owner=self.worker_id,
                        fencing_token=1,
                        lease_expires_at=expires_at,
                        updated_at=now,
                    )
                )
            else:
                exp = _as_utc(lease.lease_expires_at)
                if lease.lease_owner != self.worker_id and exp is not None and exp > now:
                    db.rollback()
                    return {"executed": False, "reason": "lease_held"}
                old_tok = int(lease.fencing_token)
                lease_token = old_tok + 1
                updated = (
                    db.query(VectorSyncLease)
                    .filter(
                        VectorSyncLease.lease_key == lease_key,
                        VectorSyncLease.fencing_token == old_tok,
                    )
                    .update(
                        {
                            "lease_owner": self.worker_id,
                            "fencing_token": lease_token,
                            "lease_expires_at": expires_at,
                            "updated_at": now,
                        },
                        synchronize_session=False,
                    )
                )
                if updated != 1:
                    db.rollback()
                    return {"executed": False, "reason": "lease_contended"}

            if sched is None:
                fence_token = 1
                start_cursor = None
                db.add(
                    VectorSyncSchedule(
                        schedule_key=schedule_key,
                        collection_name=col_name,
                        status="RUNNING",
                        resume_cursor=None,
                        last_started_at=now,
                        next_due_at=None,
                        worker_owner=self.worker_id,
                        fence_token=1,
                        updated_at=now,
                    )
                )
            else:
                old_fence = int(sched.fence_token)
                fence_token = old_fence + 1
                start_cursor = sched.resume_cursor
                sched_upd = (
                    db.query(VectorSyncSchedule)
                    .filter(
                        VectorSyncSchedule.schedule_key == schedule_key,
                        VectorSyncSchedule.fence_token == old_fence,
                    )
                    .update(
                        {
                            "status": "RUNNING",
                            "last_started_at": now,
                            "worker_owner": self.worker_id,
                            "fence_token": fence_token,
                            "last_error": None,
                            "updated_at": now,
                        },
                        synchronize_session=False,
                    )
                )
                if sched_upd != 1:
                    db.rollback()
                    return {"executed": False, "reason": "schedule_contended"}

            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        def _checkpoint_page(next_offset: Any | None) -> None:
            pdb = self.session_factory()
            try:
                pnow = _as_utc(self.clock()) or _utcnow()
                pexp = pnow + timedelta(seconds=ttl_s)
                lease_ok = (
                    pdb.query(VectorSyncLease)
                    .filter(
                        VectorSyncLease.lease_key == lease_key,
                        VectorSyncLease.fencing_token == lease_token,
                    )
                    .update({"lease_expires_at": pexp, "updated_at": pnow}, synchronize_session=False)
                )
                sched_ok = (
                    pdb.query(VectorSyncSchedule)
                    .filter(
                        VectorSyncSchedule.schedule_key == schedule_key,
                        VectorSyncSchedule.fence_token == fence_token,
                    )
                    .update(
                        {
                            "resume_cursor": str(next_offset) if next_offset is not None else None,
                            "updated_at": pnow,
                        },
                        synchronize_session=False,
                    )
                )
                if lease_ok != 1 or sched_ok != 1:
                    pdb.rollback()
                    raise RuntimeError("Pass 3 schedule fence/lease superseded mid-sweep")
                pdb.commit()
            except Exception:
                pdb.rollback()
                raise
            finally:
                pdb.close()

        def _release_pass3_lease(fdb: Session, fnow: datetime) -> None:
            fdb.query(VectorSyncLease).filter(
                VectorSyncLease.lease_key == lease_key,
                VectorSyncLease.lease_owner == self.worker_id,
                VectorSyncLease.fencing_token == lease_token,
            ).update({"lease_expires_at": fnow, "updated_at": fnow}, synchronize_session=False)

        try:
            res = await self.run_pass3_global_sweep(
                start_cursor=start_cursor,
                on_page_complete=_checkpoint_page,
            )
            fdb = self.session_factory()
            try:
                fnow = _as_utc(self.clock()) or _utcnow()
                fdb.query(VectorSyncSchedule).filter(
                    VectorSyncSchedule.schedule_key == schedule_key,
                    VectorSyncSchedule.fence_token == fence_token,
                ).update(
                    {
                        "status": "COMPLETED",
                        "resume_cursor": None,
                        "last_completed_at": fnow,
                        "next_due_at": fnow + timedelta(seconds=interval_s),
                        "last_error": None,
                        "updated_at": fnow,
                    },
                    synchronize_session=False,
                )
                _release_pass3_lease(fdb, fnow)
                fdb.commit()
            except Exception:
                fdb.rollback()
                raise
            finally:
                fdb.close()
            return {"executed": True, "resumed_from": start_cursor, **res}
        except Exception as exc:
            logger.warning("Scheduled Pass 3 global sweep failed: %s", exc)
            edb = self.session_factory()
            try:
                enow = _as_utc(self.clock()) or _utcnow()
                edb.query(VectorSyncSchedule).filter(
                    VectorSyncSchedule.schedule_key == schedule_key,
                    VectorSyncSchedule.fence_token == fence_token,
                ).update(
                    {
                        "status": "FAILED",
                        "next_due_at": enow + timedelta(seconds=retry_s),
                        "last_error": str(exc)[:500],
                        "updated_at": enow,
                    },
                    synchronize_session=False,
                )
                _release_pass3_lease(edb, enow)
                edb.commit()
            except Exception:
                edb.rollback()
            finally:
                edb.close()
            return {"executed": False, "reason": "error", "error": str(exc)}

    async def reconcile_all(
        self,
        *,
        only_flagged: bool = False,
        include_pass3: bool | None = None,
    ) -> dict[str, Any]:
        """
        Reconciles all (or only overflow-flagged) repositories.
        Pass 3 global sweep executes only when `include_pass3` is True (defaults to True for
        full reconciliations and False when `only_flagged=True` for ordinary background drains).
        """
        run_pass3 = (not only_flagged) if include_pass3 is None else bool(include_pass3)
        db = self.session_factory()
        try:
            if only_flagged:
                repo_ids = [
                    int(r[0])
                    for r in db.query(RepositoryReconcileFlag.repository_id)
                    .filter(RepositoryReconcileFlag.needs_reconcile.is_(True))
                    .distinct()
                    .order_by(RepositoryReconcileFlag.repository_id.asc())
                    .all()
                ]
            else:
                repo_ids = [
                    int(r[0])
                    for r in db.query(Repository.id).order_by(Repository.id.asc()).all()
                ]
        finally:
            db.close()

        per_repo: dict[int, dict[str, int]] = {}
        for rid in repo_ids:
            per_repo[rid] = await self.reconcile_repository(rid)

        pass3 = (
            await self.run_pass3_global_sweep()
            if run_pass3
            else {"tombstone_zombies_cleaned": 0, "unknown_generations_purged": 0, "pages_scanned": 0, "skipped": True}
        )
        return {
            "repositories": per_repo,
            "pass3": pass3,
        }
