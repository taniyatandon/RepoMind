"""
Phase 2.5.20.5 — Stage 2C Corrective Work: Failure, Concurrency, Dry-Run, Checkpointing & Stress Tests.

Tests all 10 mandatory Stage 2C corrective scenarios verifying concrete SQLite & Qdrant
state invariants (zero shallow mock-only assertions, zero `repomind.db` access, zero
model downloads).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import AsyncMock, patch
import uuid

import pytest
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.models.vector_sync import (
    FileVectorVersion,
    RepositoryReconcileFlag,
    RepositoryVectorTombstone,
    VectorSyncCheckpoint,
    VectorSyncLease,
    VectorSyncOutbox,
    VectorSyncSchedule,
)
from app.scripts.backfill_qdrant import (
    BackfillLeaseConflictError,
    BackfillStaleWorkerError,
    run_backfill,
    run_backfill_dry_run,
)
from app.services.code_indexing_service import CodeIndexingService
from app.services.github_client import GitHubClient
from app.services.vector_store.base import (
    VectorPoint,
    VectorRecord,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
    build_qdrant_point_id,
)
from app.services.vector_store.outbox_service import (
    OUTBOX_STATUS_PENDING,
    OutboxDrainWorker,
    enqueue_repo_delete,
    run_background_drain_once,
)
from app.services.vector_store.reconciler import DriftReconciler


class _StrictBoundedMemoryVectorStore(VectorStoreProtocol):
    """
    Stateful in-memory Qdrant simulator supporting Qdrant-style keyset UUID scroll cursors,
    telemetry on page sizes, optional fault injection, and async RPC hooks.
    """

    enabled: bool = True

    def __init__(self):
        self.points: dict[str, VectorPoint] = {}
        self.upsert_calls = 0
        self.scroll_page_sizes: list[int] = []
        self.scroll_hooks: list = []
        self.fail_upsert_on_call: int | None = None
        self.fail_all_rpcs: bool = False
        self.on_upsert = None
        self.on_scroll = None

    async def health_check(self) -> bool:
        return not self.fail_all_rpcs

    async def ensure_collection(self) -> bool:
        if self.fail_all_rpcs:
            return False
        return True

    async def upsert_points(self, points, wait: bool = True) -> bool:
        self.upsert_calls += 1
        if self.fail_all_rpcs or (
            self.fail_upsert_on_call is not None and self.upsert_calls == self.fail_upsert_on_call
        ):
            raise VectorStoreUnavailableError(f"Simulated upsert failure on call #{self.upsert_calls}")
        if self.on_upsert is not None:
            res = self.on_upsert(self.upsert_calls, list(points))
            if asyncio.iscoroutine(res):
                await res
        for p in points:
            self.points[p.id] = VectorPoint(id=p.id, vector=list(p.vector), payload=dict(p.payload))
        return True

    async def delete_by_ids(self, point_ids, wait: bool = True) -> bool:
        if self.fail_all_rpcs:
            raise VectorStoreUnavailableError("Qdrant unavailable during delete_by_ids")
        for pid in point_ids:
            self.points.pop(str(pid), None)
        return True

    async def delete_by_filter(
        self,
        repository_id: int,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
        exclude_point_ids=None,
        wait: bool = True,
    ) -> bool:
        if self.fail_all_rpcs:
            raise VectorStoreUnavailableError("Qdrant unavailable during delete_by_filter")
        excluded = {str(x) for x in (exclude_point_ids or [])}
        to_del = []
        for pid, pt in self.points.items():
            if pid in excluded:
                continue
            pl = pt.payload
            if pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if file_path is not None and pl.get("file_path") != file_path:
                continue
            to_del.append(pid)
        for pid in to_del:
            self.points.pop(pid, None)
        return True

    async def search(self, query_vector, **kwargs):
        if self.fail_all_rpcs:
            raise VectorStoreUnavailableError("Qdrant unavailable during search")
        return []

    async def scroll_records(
        self,
        repository_id=None,
        repo_generation=None,
        source_type="code",
        file_paths=None,
        limit=250,
        offset=None,
        with_payload=True,
    ):
        if self.fail_all_rpcs:
            raise VectorStoreUnavailableError("Qdrant unavailable during scroll")
        if self.on_scroll is not None:
            res = self.on_scroll(repository_id, offset)
            if asyncio.iscoroutine(res):
                await res

        fp_set = set(file_paths) if file_paths is not None else None
        matched: list[VectorRecord] = []
        for pid in sorted(self.points.keys()):
            if offset is not None and pid <= str(offset):
                continue
            pt = self.points[pid]
            pl = pt.payload
            if repository_id is not None and pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if fp_set is not None and pl.get("file_path") not in fp_set:
                continue
            matched.append(VectorRecord(id=pid, payload=dict(pl)))

        cap = max(1, int(limit))
        page = matched[:cap]
        self.scroll_page_sizes.append(len(page))
        next_off = page[-1].id if len(matched) > cap else None
        return page, next_off

    async def count_points(self, repository_id=None, repo_generation=None, source_type=None, file_path=None) -> int:
        if self.fail_all_rpcs:
            raise VectorStoreUnavailableError("Qdrant unavailable during count")
        cnt = 0
        for pt in self.points.values():
            pl = pt.payload
            if repository_id is not None and pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if file_path is not None and pl.get("file_path") != file_path:
                continue
            cnt += 1
        return cnt

    def close(self) -> None:
        return None


class _FakeMiniLMEmbedder:
    async def embed_texts(self, texts, batch_size: int = 32):
        return [[float((sum(ord(c) for c in t) % 50) + 1) / 50.0] + [0.0] * 383 for t in texts]


@pytest.fixture
def isolated_stress_db(tmp_path):
    db_file = tmp_path / "stage2c_stress.db"
    eng = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(eng, "connect")
    def _pragmas(conn, _rec):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    Base.metadata.create_all(bind=eng)
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    yield db_file, eng, SessionMaker
    eng.dispose()


def _seed_user_and_repo(db, *, repo_id: int | None = None, github_id: int = 1001, gen: str | None = None):
    user = db.query(User).first()
    if user is None:
        user = User(email="stress@repomind.local", username="stress_user", password_hash="h", is_active=True)
        db.add(user)
        db.flush()
    repo = Repository(
        id=repo_id,
        user_id=user.id,
        vector_generation=gen or str(uuid.uuid4()),
        github_repo_id=github_id,
        full_name=f"org/stress-{github_id}",
        name=f"stress-{github_id}",
        owner="org",
        html_url=f"https://github.com/org/stress-{github_id}",
    )
    db.add(repo)
    db.commit()
    db.refresh(repo)
    return user, repo


# ==============================================================================
# Scenario 1: Concurrent Normal Indexing While Backfill Is Running
# ==============================================================================


async def test_1_concurrent_normal_indexing_while_backfill_running(
    monkeypatch, isolated_stress_db
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", False)
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    db = SessionMaker()
    try:
        _u, repo = _seed_user_and_repo(db, github_id=7001)
        repo_id = repo.id
        gen = repo.vector_generation
        b_text = "def b(): return 2"
        b_file_hash = CodeIndexingService.compute_content_hash(b_text)
        c_a_old = CodeChunk(repository_id=repo_id, file_path="a.py", chunk_hash="h_a_old", content="def a(): return 1", source_type="code", file_hash="fh_old")
        c_b = CodeChunk(
            repository_id=repo_id,
            file_path="b.py",
            chunk_hash="h_b",
            content=b_text,
            source_type="code",
            file_hash=b_file_hash,
            commit_sha="sha_b",
            embedding=[0.1] * 128,
            embedding_provider="local",
            embedding_model="hybrid-sha256-128d",
            embedding_dim=128,
            embedding_version="1.0",
        )
        db.add_all([c_a_old, c_b])
        db.flush()
        a_old_id = c_a_old.id
        b_id = c_b.id
        db.commit()
    finally:
        db.close()

    # Slow embedder pauses AFTER backfill reads snapshot (c_a_old, c_b) BEFORE revalidation & upsert
    pause_started = asyncio.Event()
    pause_release = asyncio.Event()

    class _BarrierEmbedder:
        async def embed_texts(self, texts, batch_size: int = 32):
            if any("return 1" in t for t in texts):
                pause_started.set()
                await pause_release.wait()
            return await embedder.embed_texts(texts, batch_size=batch_size)

    bf_task = asyncio.create_task(
        run_backfill(
            session_factory=SessionMaker,
            vector_store=store,
            embedder=_BarrierEmbedder(),
            repository_id=repo_id,
            batch_size=10,
            run_reconcile=False,
        )
    )
    await pause_started.wait()

    # Concurrently run normal CodeIndexingService update for a.py while preserving b.py
    db = SessionMaker()
    try:
        repo_cur = db.query(Repository).filter(Repository.id == repo_id).one()
        gh = GitHubClient()
        with patch.object(
            gh,
            "get_repository_tree_with_metadata",
            AsyncMock(
                return_value={
                    "tree": [
                        {"path": "a.py", "type": "blob", "size": 40, "sha": "sha_a2"},
                        {"path": "b.py", "type": "blob", "size": 40, "sha": "sha_b"},
                    ],
                    "truncated": False,
                }
            ),
        ), patch.object(
            gh,
            "get_file_content",
            AsyncMock(side_effect=["def a(): return 999  # updated!", "def b(): return 2"]),
        ):
            idx_svc = CodeIndexingService(github_client=gh)
            await idx_svc.index_repository_code(db, repo_cur)

        a_new_row = (
            db.query(CodeChunk)
            .filter(CodeChunk.repository_id == repo_id, CodeChunk.file_path == "a.py")
            .one()
        )
        a_new_id = a_new_row.id
        a_new_hash = a_new_row.chunk_hash
    finally:
        db.close()

    # Drain normal indexing outbox -> a_new_id written to Qdrant with latest sync_version
    worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=embedder)
    assert (await worker.drain_once())["succeeded"] >= 1

    # Release backfill: backfill revalidates and skips stale c_a_old, safely writing b.py only!
    pause_release.set()
    bf_res = await bf_task
    assert bf_res["chunks_upserted"] >= 1

    stale_a_pid = build_qdrant_point_id(gen, "code", a_old_id, "h_a_old")
    new_a_pid = build_qdrant_point_id(gen, "code", a_new_id, a_new_hash)
    b_pid = build_qdrant_point_id(gen, "code", b_id, "h_b")
    assert stale_a_pid not in store.points
    assert new_a_pid in store.points
    assert b_pid in store.points
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 2


# ==============================================================================
# Scenario 2 & Scenario 10: Process Interruption & Partial Batch Failure Resume
# ==============================================================================


async def test_2_and_10_interruption_and_partial_batch_failure_accurate_resume(
    isolated_stress_db,
):
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    db = SessionMaker()
    try:
        _u, repo = _seed_user_and_repo(db, github_id=7002)
        repo_id = repo.id
        gen = repo.vector_generation
        chunk_ids = []
        for idx in range(1, 8):
            c = CodeChunk(repository_id=repo_id, file_path=f"m{idx}.py", chunk_hash=f"hm_{idx}", content=f"code {idx}", source_type="code")
            db.add(c)
            db.flush()
            chunk_ids.append(c.id)
        db.commit()
    finally:
        db.close()

    # Batch size = 3 -> batches are [1,2,3], [4,5,6], [7]. Fail upsert on call #2!
    store.fail_upsert_on_call = 2
    with pytest.raises(VectorStoreUnavailableError):
        await run_backfill(
            session_factory=SessionMaker,
            vector_store=store,
            embedder=embedder,
            repository_id=repo_id,
            batch_size=3,
            run_reconcile=False,
        )

    # Batch 1 acknowledged (checkpoint=3), Batch 2 failed -> checkpoint MUST NOT advance past 3!
    db = SessionMaker()
    try:
        cp = db.query(VectorSyncCheckpoint).one()
        assert cp.last_acknowledged_chunk_id == chunk_ids[2]
        assert cp.status == "RUNNING"
        assert cp.chunks_processed == 3
    finally:
        db.close()
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 3

    # Simulate process interruption during Batch 3 via BaseException after Batch 2 succeeds
    def _interrupt_on_batch2(batch_no, _pts):
        # After resuming at id > 3, batch_no=1 is [4,5,6] (succeeds), batch_no=2 is [7]
        if batch_no == 2:
            raise KeyboardInterrupt("simulated SIGKILL mid-batch")

    store.fail_upsert_on_call = None
    with pytest.raises(KeyboardInterrupt):
        await run_backfill(
            session_factory=SessionMaker,
            vector_store=store,
            embedder=embedder,
            repository_id=repo_id,
            batch_size=3,
            resume=True,
            run_reconcile=False,
            batch_hook=_interrupt_on_batch2,
        )

    db = SessionMaker()
    try:
        cp = db.query(VectorSyncCheckpoint).one()
        assert cp.last_acknowledged_chunk_id == chunk_ids[5]  # Batch 2 saved, Batch 3 NOT yet!
    finally:
        db.close()

    # Final resume finishes Batch 3 ([7]) cleanly
    final_res = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        repository_id=repo_id,
        batch_size=3,
        resume=True,
        run_reconcile=True,
    )
    assert final_res["last_acknowledged_chunk_id"] == chunk_ids[6]
    assert final_res["chunks_upserted"] == 1
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 7


# ==============================================================================
# Scenario 3: Qdrant Unavailable During Reconciliation
# ==============================================================================


async def test_3_qdrant_unavailable_during_reconciliation_preserves_state_and_leases(
    isolated_stress_db,
):
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()

    db = SessionMaker()
    try:
        _u, repo = _seed_user_and_repo(db, github_id=7003)
        repo_id = repo.id
        gen = repo.vector_generation
        db.add(CodeChunk(repository_id=repo_id, file_path="x.py", chunk_hash="hx", content="def x(): pass", source_type="code"))
        db.add(FileVectorVersion(repository_id=repo_id, repo_generation=gen, source_type="code", file_path="x.py", file_sync_version=3))
        db.add(RepositoryReconcileFlag(repository_id=repo_id, repo_generation=gen, needs_reconcile=True, reason="outage"))
        db.add(RepositoryVectorTombstone(repo_generation="old-tomb", repository_id=999))
        db.commit()
    finally:
        db.close()

    store.fail_all_rpcs = True
    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    with pytest.raises(VectorStoreUnavailableError):
        await reconciler.reconcile_repository(repo_id)

    # Pass 3 direct call surfaces unavailability (so scheduler schedules short retry, not 15m COMPLETED)
    with pytest.raises(VectorStoreUnavailableError):
        await reconciler.run_pass3_global_sweep()

    sched_outage = await reconciler.run_scheduled_pass3_if_due(retry_cooldown_seconds=60.0)
    assert sched_outage["executed"] is False
    assert sched_outage["reason"] == "error"

    db = SessionMaker()
    try:
        flag = db.query(RepositoryReconcileFlag).filter(RepositoryReconcileFlag.repository_id == repo_id).one()
        assert flag.needs_reconcile is True  # Must stay True until reconcile succeeds!
        ver = db.query(FileVectorVersion).filter(FileVectorVersion.repository_id == repo_id).one()
        assert ver.file_sync_version == 3
        assert db.query(RepositoryVectorTombstone).count() == 1
        assert db.query(VectorSyncOutbox).count() == 0
    finally:
        db.close()

    # Recovery once Qdrant returns works without deadlocked lease
    store.fail_all_rpcs = False
    ok_res = await reconciler.reconcile_repository(repo_id)
    assert ok_res["repairs_enqueued"] == 1
    assert ok_res["skipped_lease_or_missing"] == 0


# ==============================================================================
# Scenario 4 & Scenario 5: Large Repo Bounded Pagination & Repeated Backfill
# ==============================================================================


async def test_4_and_5_large_repo_bounded_pagination_and_repeated_backfill(
    isolated_stress_db,
):
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    total_files = 160
    chunks_per_file = 2  # 320 code chunks
    db = SessionMaker()
    try:
        _u, repo = _seed_user_and_repo(db, github_id=7004)
        repo_id = repo.id
        gen = repo.vector_generation
        batch = []
        for fi in range(total_files):
            fp = f"pkg/mod_{fi:03d}.py"
            for ci in range(chunks_per_file):
                batch.append(
                    CodeChunk(
                        repository_id=repo_id,
                        file_path=fp,
                        chunk_hash=f"h_{fi}_{ci}",
                        content=f"def fn_{fi}_{ci}(): return {fi + ci}",
                        source_type="code",
                    )
                )
        db.add_all(batch)
        db.commit()
    finally:
        db.close()

    # Backfill in batches of 37 across 320 chunks + bounded reconciler (batch_files=25, scroll_limit=40)
    res1 = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        repository_id=repo_id,
        batch_size=37,
        run_reconcile=False,
    )
    assert res1["chunks_upserted"] == 320
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 320

    store.scroll_page_sizes.clear()
    reconciler = DriftReconciler(
        session_factory=SessionMaker,
        vector_store=store,
        batch_files=25,
        scroll_limit=40,
    )
    rec_res = await reconciler.reconcile_all(include_pass3=True)
    repo_rec = rec_res["repositories"][repo_id]
    assert repo_rec["files_scanned"] == total_files
    assert repo_rec["points_deleted"] == 0
    assert repo_rec["repairs_enqueued"] == 0
    assert rec_res["pass3"]["unknown_generations_purged"] == 0
    assert store.scroll_page_sizes and max(store.scroll_page_sizes) <= 40

    # Scenario 5: Repeated backfill from scratch is 100% idempotent (0 duplicates, 320 points exact)
    res2 = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        repository_id=repo_id,
        batch_size=50,
        resume_after_id=0,
        run_reconcile=True,
    )
    assert res2["chunks_upserted"] == 320
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 320


# ==============================================================================
# Scenario 6: Dry-Run Zero-Write DB & Qdrant State Preservation
# ==============================================================================


async def test_6_dry_run_preserves_sqlite_and_qdrant_state_identically(
    monkeypatch, tmp_path
):
    # Use a pre-Stage-2B SQLite DB lacking `repositories.vector_generation` & `vector_sync_checkpoints`
    # to prove dry-run performs zero DDL, zero migration, and zero SQLite/Qdrant mutations!
    db_file = tmp_path / "pre_stage2b_dry_run.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    store = _StrictBoundedMemoryVectorStore()

    try:
        with eng.begin() as conn:
            conn.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(255), username VARCHAR(100), password_hash VARCHAR(255), is_active BOOLEAN DEFAULT 1)"))
            conn.execute(text("INSERT INTO users (id, email, username, password_hash) VALUES (1, 'a@b.c', 'u1', 'h')"))
            conn.execute(text("CREATE TABLE repositories (id INTEGER PRIMARY KEY, user_id INTEGER, github_repo_id BIGINT, full_name VARCHAR(255), name VARCHAR(100), owner VARCHAR(100), html_url VARCHAR(500))"))
            conn.execute(text("INSERT INTO repositories (id, user_id, github_repo_id, full_name, name, owner, html_url) VALUES (1, 1, 7006, 'o/dry', 'dry', 'o', 'u1')"))
        CodeChunk.__table__.create(bind=eng)

        repo_id = 1
        db = SessionMaker()
        try:
            db.add_all(
                [
                    CodeChunk(repository_id=repo_id, file_path="a.py", chunk_hash="h1", content="def a(): pass", source_type="code", embedding_provider="local", embedding_model="all-MiniLM-L6-v2", embedding_dim=128),
                    CodeChunk(repository_id=repo_id, file_path="a.py", chunk_hash="h2", content="def b(): pass", source_type="code", embedding_provider="local", embedding_model="all-MiniLM-L6-v2", embedding_dim=128),
                    CodeChunk(repository_id=repo_id, file_path="b.py", chunk_hash="h3", content="def c(): pass", source_type="code", embedding_provider="local", embedding_model=None, embedding_dim=128),
                    CodeChunk(repository_id=repo_id, file_path="empty.py", chunk_hash="h4", content="   ", source_type="code", embedding_provider="local", embedding_dim=128),
                    CodeChunk(repository_id=repo_id, file_path="issue/1", chunk_hash="h5", content="issue text", source_type="issue", embedding_provider="local", embedding_dim=128),
                    CodeChunk(repository_id=repo_id, file_path="pr/1", chunk_hash="h6", content="pr text", source_type="pull_request", embedding_provider="local", embedding_dim=128),
                ]
            )
            db.commit()
        finally:
            db.close()

        store.points["sentinel-1"] = VectorPoint(id="sentinel-1", vector=[0.1] * 384, payload={"repository_id": repo_id})

        def _snapshot_sqlite(path: Path) -> dict:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                tables = [
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
                ]
                snap = {}
                for tbl in tables:
                    snap[tbl] = conn.execute(f'SELECT * FROM "{tbl}"').fetchall()
                return snap
            finally:
                conn.close()

        before_sqlite = _snapshot_sqlite(db_file)
        before_qdrant = dict(store.points)

        monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
        non_readonly_sql: list[str] = []

        @event.listens_for(eng, "before_cursor_execute")
        def _audit_sql(_conn, _cursor, statement, _params, _ctx, _many):
            first_kw = (statement or "").strip().split(" ", 1)[0].upper()
            if first_kw not in ("SELECT", "PRAGMA"):
                non_readonly_sql.append(statement)

        with patch("app.scripts.backfill_qdrant.create_vector_store", side_effect=AssertionError("Must not touch Qdrant")), patch(
            "app.scripts.backfill_qdrant.get_minilm_embedder", side_effect=AssertionError("Must not load ONNX")
        ):
            report = await run_backfill(
                session_factory=SessionMaker,
                vector_store=store,
                repository_id=repo_id,
                batch_size=2,
                dry_run=True,
            )

        assert non_readonly_sql == []

        assert report["dry_run"] is True
        assert report["eligible_repositories"] == 1
        assert report["repositories_missing_generation"] == 1
        assert report["eligible_files"] == 2
        assert report["eligible_chunks"] == 3
        assert report["estimated_batches"] == 2
        assert report["skipped_records"]["non_code_source_types"] == 2
        assert report["skipped_records"]["blank_or_invalid_code_chunks"] == 1
        assert report["invalid_embedding_metadata"]["mislabelled_128d_minilm"] == 2
        assert report["invalid_embedding_metadata"]["legacy_hash_128d"] == 1

        backend_dir = str(Path(__file__).resolve().parent.parent)
        env = dict(os.environ)
        env["DATABASE_URL"] = f"sqlite:///{db_file}"
        env["QDRANT_ENABLED"] = "false"
        proc = subprocess.run(
            [sys.executable, "-m", "app.scripts.backfill_qdrant", "--dry-run", "--batch-size", "2"],
            cwd=backend_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
        cli_report = json.loads(proc.stdout)
        assert cli_report["eligible_chunks"] == 3
        assert cli_report["estimated_batches"] == 2

        after_sqlite = _snapshot_sqlite(db_file)
        assert after_sqlite == before_sqlite
        assert store.points == before_qdrant
        assert store.upsert_calls == 0
    finally:
        eng.dispose()


# ==============================================================================
# Scenario 7: Checkpoint Recovery After Qdrant Acknowledgement Before DB Commit
# ==============================================================================


async def test_7_checkpoint_recovery_when_crash_happens_post_ack_before_commit(
    isolated_stress_db,
):
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    db = SessionMaker()
    try:
        _u, repo = _seed_user_and_repo(db, github_id=7007)
        repo_id = repo.id
        gen = repo.vector_generation
        cids = []
        for idx in range(1, 5):
            c = CodeChunk(repository_id=repo_id, file_path=f"cp{idx}.py", chunk_hash=f"hc_{idx}", content=f"cp {idx}", source_type="code")
            db.add(c)
            db.flush()
            cids.append(c.id)
        db.commit()
    finally:
        db.close()

    # Batch 1 upserts [1, 2] to Qdrant (wait=True ACK succeeds!), THEN crash happens right inside checkpoint commit
    class _CrashBeforeCheckpointCommit(RuntimeError):
        pass

    with patch("app.scripts.backfill_qdrant._advance_checkpoint_cas", side_effect=_CrashBeforeCheckpointCommit("lost before commit")):
        with pytest.raises(_CrashBeforeCheckpointCommit):
            await run_backfill(
                session_factory=SessionMaker,
                vector_store=store,
                embedder=embedder,
                repository_id=repo_id,
                batch_size=2,
                run_reconcile=False,
            )

    # Batch 1 is ALREADY in Qdrant, yet persistent checkpoint remained 0
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 2
    db = SessionMaker()
    try:
        cp = db.query(VectorSyncCheckpoint).one()
        assert cp.last_acknowledged_chunk_id == 0
    finally:
        db.close()

    # Recovery re-runs from 0: re-upserts [1,2] deterministically (0 duplicates!) + upserts [3,4]
    res = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        repository_id=repo_id,
        batch_size=2,
        resume=True,
        run_reconcile=True,
    )
    assert res["last_acknowledged_chunk_id"] == cids[-1]
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 4


# ==============================================================================
# Scenario 8: Repository Deletion & Recreation During Reconciliation + Pass 3 Policy
# ==============================================================================


async def test_8_repo_deletion_and_recreation_during_reconciliation_and_pass3_safety(
    monkeypatch, isolated_stress_db
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", True)
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    gen1 = "g1-88888888-8888-4888-8888-888888888888"
    gen2 = "g2-99999999-9999-4999-8999-999999999999"
    gen_new_18 = "g18-aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"

    db = SessionMaker()
    try:
        _u, _r17 = _seed_user_and_repo(db, repo_id=17, github_id=7008, gen=gen1)
        c17 = CodeChunk(repository_id=17, file_path="f.py", chunk_hash="h1", content="repo 17 g1", source_type="code")
        db.add(c17)
        db.commit()
    finally:
        db.close()

    # Seed orphan gen in Qdrant + pause Pass 3 mid-scroll while repo 18 is concurrently created & indexed!
    stale_pid = build_qdrant_point_id("dead-gen-000", "code", 1, "hdead")
    store.points[stale_pid] = VectorPoint(
        id=stale_pid,
        vector=[0.1] * 384,
        payload={
            "sqlite_chunk_id": 1,
            "repository_id": 999,
            "repo_generation": "dead-gen-000",
            "source_type": "code",
            "file_path": "dead.py",
            "chunk_hash": "hdead",
            "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            "sync_version": 1,
        },
    )

    reconcile_paused = asyncio.Event()
    reconcile_release = asyncio.Event()

    async def _scroll_barrier(repo_id, offset):
        if repo_id == 17 and not reconcile_paused.is_set():
            reconcile_paused.set()
            await reconcile_release.wait()

    store.on_scroll = _scroll_barrier
    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store, scroll_limit=1)
    rec_task = asyncio.create_task(reconciler.reconcile_repository(17))
    await reconcile_paused.wait()

    # While reconciler for repo=17 (gen1) is paused, delete gen1, recreate repo=17 (gen2), AND create repo=18 (gen_new_18)!
    db = SessionMaker()
    try:
        enqueue_repo_delete(db, repository_id=17, repo_generation=gen1)
        db.query(CodeChunk).filter(CodeChunk.repository_id == 17).delete()
        db.query(Repository).filter(Repository.id == 17).delete()
        db.commit()

        _seed_user_and_repo(db, repo_id=17, github_id=7009, gen=gen2)
        _seed_user_and_repo(db, repo_id=18, github_id=7010, gen=gen_new_18)
        c17_g2 = CodeChunk(repository_id=17, file_path="f.py", chunk_hash="h2", content="repo 17 g2", source_type="code")
        c18 = CodeChunk(repository_id=18, file_path="g.py", chunk_hash="h18", content="repo 18", source_type="code")
        db.add_all([c17_g2, c18])
        db.flush()
        p17_g2 = build_qdrant_point_id(gen2, "code", c17_g2.id, "h2")
        p18 = build_qdrant_point_id(gen_new_18, "code", c18.id, "h18")
        store.points[p17_g2] = VectorPoint(
            id=p17_g2,
            vector=[0.2] * 384,
            payload={"sqlite_chunk_id": c17_g2.id, "repository_id": 17, "repo_generation": gen2, "source_type": "code", "file_path": "f.py", "chunk_hash": "h2", "embedding_version": settings.QDRANT_COLLECTION_VERSION, "sync_version": 1},
        )
        store.points[p18] = VectorPoint(
            id=p18,
            vector=[0.3] * 384,
            payload={"sqlite_chunk_id": c18.id, "repository_id": 18, "repo_generation": gen_new_18, "source_type": "code", "file_path": "g.py", "chunk_hash": "h18", "embedding_version": settings.QDRANT_COLLECTION_VERSION, "sync_version": 1},
        )
        db.commit()
    finally:
        db.close()

    store.on_scroll = None
    reconcile_release.set()
    rec17_res = await rec_task
    assert rec17_res["repairs_enqueued"] == 0  # g1 aborted cleanly on tombstone!

    # Run Pass 3 bounded global sweep -> deletes dead-gen-000 while keeping g2 and repo 18 intact!
    pass3_res = await reconciler.run_pass3_global_sweep()
    assert pass3_res["unknown_generations_purged"] == 1
    assert stale_pid not in store.points
    assert p17_g2 in store.points
    assert p18 in store.points
    assert await store.count_points(repository_id=17, repo_generation=gen1) == 0

    # Also verify ordinary background drain does NOT run Pass 3 global sweep!
    store.points[stale_pid] = VectorPoint(
        id=stale_pid,
        vector=[0.1] * 384,
        payload={"sqlite_chunk_id": 1, "repository_id": 999, "repo_generation": "dead-gen-000", "source_type": "code", "file_path": "dead.py", "chunk_hash": "hdead", "embedding_version": settings.QDRANT_COLLECTION_VERSION, "sync_version": 1},
    )
    with patch("app.services.vector_store.outbox_service.SessionLocal", SessionMaker), patch(
        "app.services.vector_store.reconciler.SessionLocal", SessionMaker
    ), patch(
        "app.services.vector_store.outbox_service.create_vector_store", return_value=store
    ), patch(
        "app.services.vector_store.reconciler.create_vector_store", return_value=store
    ), patch(
        "app.services.vector_store.outbox_service.get_minilm_embedder", return_value=embedder
    ):
        await run_background_drain_once()

    # Stale point untouched because Pass 3 is NOT executed on ordinary 30s background drain!
    assert stale_pid in store.points


# ==============================================================================
# Scenario 9 & Audit Checkpoints B/C/D: Simultaneous Conflict, Lease Loss & Fence
# ==============================================================================


async def test_9_stale_worker_checkpoint_fence_rejection(isolated_stress_db):
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    now = [t0]

    db = SessionMaker()
    try:
        _u, repo = _seed_user_and_repo(db, github_id=7011)
        repo_id = repo.id
        cids = []
        for idx in range(1, 5):
            c = CodeChunk(repository_id=repo_id, file_path=f"sw{idx}.py", chunk_hash=f"hsw_{idx}", content=f"sw {idx}", source_type="code")
            db.add(c)
            db.flush()
            cids.append(c.id)
        db.commit()
    finally:
        db.close()

    worker_a_paused = asyncio.Event()
    worker_a_release = asyncio.Event()

    async def _pause_before_batch2(batch_no, _pts):
        # Batch 1 persisted (checkpoint = cids[1]); pause right before Batch 2 upsert!
        if batch_no == 2 and not worker_a_paused.is_set():
            worker_a_paused.set()
            await worker_a_release.wait()

    worker_a_task = asyncio.create_task(
        run_backfill(
            session_factory=SessionMaker,
            vector_store=store,
            embedder=embedder,
            repository_id=repo_id,
            batch_size=2,
            worker_id="worker-A",
            lease_ttl_seconds=300.0,
            clock=lambda: now[0],
            run_reconcile=False,
            batch_hook=_pause_before_batch2,
        )
    )
    await worker_a_paused.wait()

    # Checkpoint Scenario D: Simultaneous second worker rejected while Worker A holds unexpired lease!
    with pytest.raises(BackfillLeaseConflictError):
        await run_backfill(
            session_factory=SessionMaker,
            vector_store=store,
            embedder=embedder,
            repository_id=repo_id,
            batch_size=2,
            worker_id="worker-B",
            lease_ttl_seconds=300.0,
            clock=lambda: now[0],
            run_reconcile=False,
        )

    # Checkpoint Scenario B: Worker A's lease expires (+305s) after Batch 1 checkpointed (`cids[1]`);
    # Worker B reclaims expired lease, steals checkpoint fence, and completes Batch 2 cleanly!
    now[0] = t0 + timedelta(seconds=305)
    res_b = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        repository_id=repo_id,
        batch_size=2,
        worker_id="worker-B",
        lease_ttl_seconds=300.0,
        clock=lambda: now[0],
        run_reconcile=False,
    )
    assert res_b["last_acknowledged_chunk_id"] == cids[-1]
    assert res_b["chunks_upserted"] == 2  # Resumed strictly after cids[1] -> upserted [3, 4] only!

    # Checkpoint Scenario C: Release stale Worker A -> rejected before Batch 2 upsert / CAS!
    worker_a_release.set()
    with pytest.raises(BackfillStaleWorkerError):
        await worker_a_task

    db = SessionMaker()
    try:
        cp = db.query(VectorSyncCheckpoint).one()
        assert cp.worker_owner == "worker-B"
        assert cp.last_acknowledged_chunk_id == cids[-1]
        assert cp.status == "COMPLETED"
        assert cp.fence_token == 2
    finally:
        db.close()


# ==============================================================================
# Checkpoint Scenarios E & F: Gen Change During Backfill + Partial Sub-Batch Fail
# ==============================================================================


async def test_11_checkpoint_e_gen_change_and_f_partial_subbatch_failure(
    isolated_stress_db,
):
    _f, _eng, SessionMaker = isolated_stress_db
    embedder = _FakeMiniLMEmbedder()

    # Part E: Repo generation changes (g1 -> g2) during backfill encode
    store_e = _StrictBoundedMemoryVectorStore()
    g1 = "g1-eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
    g2 = "g2-ffffffff-ffff-4fff-8fff-ffffffffffff"

    db = SessionMaker()
    try:
        _u, _r = _seed_user_and_repo(db, repo_id=50, github_id=7050, gen=g1)
        db.add(CodeChunk(repository_id=50, file_path="e.py", chunk_hash="he1", content="old gen1 text", source_type="code"))
        db.commit()
    finally:
        db.close()

    encode_started = asyncio.Event()
    encode_release = asyncio.Event()

    class _SlowGenEmbedder:
        async def embed_texts(self, texts, batch_size=32):
            if any("old gen1" in t for t in texts):
                encode_started.set()
                await encode_release.wait()
            return await embedder.embed_texts(texts, batch_size=batch_size)

    bf_e = asyncio.create_task(
        run_backfill(
            session_factory=SessionMaker,
            vector_store=store_e,
            embedder=_SlowGenEmbedder(),
            repository_id=50,
            batch_size=4,
            run_reconcile=False,
        )
    )
    await encode_started.wait()

    # Delete g1 and recreate repo 50 as g2 with its own vector already synced
    db = SessionMaker()
    try:
        enqueue_repo_delete(db, repository_id=50, repo_generation=g1, enabled=True)
        db.query(CodeChunk).filter(CodeChunk.repository_id == 50).delete()
        db.query(Repository).filter(Repository.id == 50).delete()
        db.commit()

        _seed_user_and_repo(db, repo_id=50, github_id=7051, gen=g2)
        c_g2 = CodeChunk(repository_id=50, file_path="e.py", chunk_hash="he2", content="new gen2 text", source_type="code")
        db.add(c_g2)
        db.flush()
        p_g2 = build_qdrant_point_id(g2, "code", c_g2.id, "he2")
        store_e.points[p_g2] = VectorPoint(
            id=p_g2,
            vector=[0.4] * 384,
            payload={"sqlite_chunk_id": c_g2.id, "repository_id": 50, "repo_generation": g2, "source_type": "code", "file_path": "e.py", "chunk_hash": "he2", "embedding_version": settings.QDRANT_COLLECTION_VERSION, "sync_version": 1},
        )
        db.commit()
    finally:
        db.close()

    encode_release.set()
    await bf_e
    assert await store_e.count_points(repository_id=50, repo_generation=g1) == 0
    assert await store_e.count_points(repository_id=50, repo_generation=g2) == 1
    assert p_g2 in store_e.points

    # Part F: Partially failed batch writes [0..1] into Qdrant then fails before [2..3] acknowledge
    class _PartialWriteFailStore(_StrictBoundedMemoryVectorStore):
        def __init__(self):
            super().__init__()
            self.fail_once_halfway = True

        async def upsert_points(self, points, wait: bool = True) -> bool:
            if self.fail_once_halfway:
                self.fail_once_halfway = False
                # Simulate partial write: first 2 points persisted before network failure on rest of batch
                for p in points[:2]:
                    self.points[p.id] = VectorPoint(id=p.id, vector=list(p.vector), payload=dict(p.payload))
                raise VectorStoreUnavailableError("mid-batch partial stream drop")
            return await super().upsert_points(points, wait=wait)

    store_f = _PartialWriteFailStore()
    db = SessionMaker()
    try:
        _u2, repo_f = _seed_user_and_repo(db, repo_id=51, github_id=7052)
        rf_id = repo_f.id
        rf_gen = repo_f.vector_generation
        f_cids = []
        for idx in range(1, 5):
            cf = CodeChunk(repository_id=rf_id, file_path=f"pf{idx}.py", chunk_hash=f"hpf_{idx}", content=f"pf {idx}", source_type="code")
            db.add(cf)
            db.flush()
            f_cids.append(cf.id)
        db.commit()
    finally:
        db.close()

    with pytest.raises(VectorStoreUnavailableError):
        await run_backfill(
            session_factory=SessionMaker,
            vector_store=store_f,
            embedder=embedder,
            repository_id=rf_id,
            batch_size=4,
            run_reconcile=False,
        )

    # 2 points sit in Qdrant, yet checkpoint MUST remain 0 because full batch wasn't ACKed!
    assert await store_f.count_points(repository_id=rf_id, repo_generation=rf_gen) == 2
    db = SessionMaker()
    try:
        cp_f = db.query(VectorSyncCheckpoint).filter(VectorSyncCheckpoint.repository_id == rf_id).one()
        assert cp_f.last_acknowledged_chunk_id == 0
    finally:
        db.close()

    # Resume replays batch cleanly with 0 duplicates and finishes all 4 chunks
    res_f = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store_f,
        embedder=embedder,
        repository_id=rf_id,
        batch_size=4,
        resume=True,
        run_reconcile=True,
    )
    assert res_f["last_acknowledged_chunk_id"] == f_cids[-1]
    assert await store_f.count_points(repository_id=rf_id, repo_generation=rf_gen) == 4


# ==============================================================================
# Pass 3 Restart-Safe Scheduling, Lease Coordination & Page-Cursor Resume
# ==============================================================================


async def test_12_pass3_scheduled_execution_coordination_and_resumable_interrupt(
    isolated_stress_db,
):
    _f, _eng, SessionMaker = isolated_stress_db
    store = _StrictBoundedMemoryVectorStore()

    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    now = [t0]

    db = SessionMaker()
    try:
        _u, repo = _seed_user_and_repo(db, repo_id=60, github_id=7060)
        g60 = repo.vector_generation
        db.add(CodeChunk(id=601, repository_id=60, file_path="ok.py", chunk_hash="h60", content="ok", source_type="code"))
        db.add(RepositoryVectorTombstone(repository_id=61, repo_generation="tomb-61", deleted_at=t0))
        db.commit()
    finally:
        db.close()

    # Seed active point + 2 orphan points across multiple scroll pages (scroll_limit=1)
    p_active = build_qdrant_point_id(g60, "code", 601, "h60")
    p_orp1 = "00000000-0000-4000-8000-000000000001"
    p_orp2 = "ffffffff-ffff-4fff-8fff-ffffffffffff"
    store.points[p_active] = VectorPoint(id=p_active, vector=[0.1] * 384, payload={"repository_id": 60, "repo_generation": g60, "source_type": "code", "file_path": "ok.py", "chunk_hash": "h60"})
    store.points[p_orp1] = VectorPoint(id=p_orp1, vector=[0.1] * 384, payload={"repository_id": 61, "repo_generation": "tomb-61", "source_type": "code", "file_path": "d1.py", "chunk_hash": "hd1"})
    store.points[p_orp2] = VectorPoint(id=p_orp2, vector=[0.1] * 384, payload={"repository_id": 999, "repo_generation": "ghost-999", "source_type": "code", "file_path": "d2.py", "chunk_hash": "hd2"})

    # 1. First scheduled Pass 3 run executes immediately and schedules next run at t0 + 900s
    r1 = DriftReconciler(session_factory=SessionMaker, vector_store=store, worker_id="w1", scroll_limit=1, clock=lambda: now[0])
    res1 = await r1.run_scheduled_pass3_if_due(interval_seconds=900.0, retry_cooldown_seconds=60.0)
    assert res1["executed"] is True
    assert p_active in store.points
    assert p_orp1 not in store.points
    assert p_orp2 not in store.points

    # 2. Simulate restart: fresh reconciler at t0 + 30s sees schedule not due -> 0 Qdrant RPCs!
    now[0] = t0 + timedelta(seconds=30)
    store.scroll_page_sizes.clear()
    r_restarted = DriftReconciler(session_factory=SessionMaker, vector_store=store, worker_id="w-restart", scroll_limit=1, clock=lambda: now[0])
    res_not_due = await r_restarted.run_scheduled_pass3_if_due(interval_seconds=900.0)
    assert res_not_due["executed"] is False
    assert res_not_due["reason"] == "not_due"
    assert store.scroll_page_sizes == []

    # 3. Advance past 900s, inject new orphan spanning pages, fail on 2nd scroll page -> cursor persisted,
    #    then retry after 60s cooldown resumes strictly from saved cursor!
    now[0] = t0 + timedelta(seconds=905)
    p_mid = "11111111-1111-4111-8111-111111111111"
    p_tail = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
    store.points[p_mid] = VectorPoint(id=p_mid, vector=[0.1] * 384, payload={"repository_id": 881, "repo_generation": "g881"})
    store.points[p_tail] = VectorPoint(id=p_tail, vector=[0.1] * 384, payload={"repository_id": 882, "repo_generation": "g882"})

    scroll_count = [0]

    async def _fail_on_page2(_rid, _off):
        scroll_count[0] += 1
        if scroll_count[0] == 2:
            raise VectorStoreUnavailableError("transient scroll interruption on page 2")

    store.on_scroll = _fail_on_page2
    err_res = await r_restarted.run_scheduled_pass3_if_due(interval_seconds=900.0, retry_cooldown_seconds=60.0)
    assert err_res["executed"] is False
    assert err_res["reason"] == "error"

    # Page 1's cursor must be persisted (`p_mid` was on Page 1), status FAILED, retry due at +60s
    db = SessionMaker()
    try:
        sched = db.query(VectorSyncSchedule).one()
        assert sched.status == "FAILED"
        assert sched.resume_cursor is not None
        saved_cursor = sched.resume_cursor
    finally:
        db.close()

    # While another worker holds the Pass 3 lease, worker-2 skips cleanly
    store.on_scroll = None
    now[0] = now[0] + timedelta(seconds=65)
    db = SessionMaker()
    try:
        col = getattr(store, "collection_name", settings.QDRANT_COLLECTION)
        db.query(VectorSyncLease).filter(VectorSyncLease.lease_key == f"pass3:{col}").update(
            {"lease_owner": "other-live-worker", "lease_expires_at": now[0] + timedelta(seconds=120)},
            synchronize_session=False,
        )
        db.commit()
    finally:
        db.close()

    r_other = DriftReconciler(session_factory=SessionMaker, vector_store=store, worker_id="w2", scroll_limit=1, clock=lambda: now[0])
    held_res = await r_other.run_scheduled_pass3_if_due(interval_seconds=900.0, retry_cooldown_seconds=60.0)
    assert held_res["executed"] is False
    assert held_res["reason"] == "lease_held"

    # Once other worker's lease expires (+125s), r_other resumes strictly from `saved_cursor` and cleans p_tail!
    now[0] = now[0] + timedelta(seconds=125)
    resume_res = await r_other.run_scheduled_pass3_if_due(interval_seconds=900.0, retry_cooldown_seconds=60.0)
    assert resume_res["executed"] is True
    assert resume_res["resumed_from"] == saved_cursor
    assert p_tail not in store.points
    assert p_active in store.points
