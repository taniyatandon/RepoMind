"""
Phase 2.5.20.5 — Stage 2B: Generation Identity, Transactional Outbox, Lease/CAS Fencing & Tombstones Tests.

All tests execute against isolated in-memory or `tmp_path` SQLite databases and an in-memory
stateful `VectorStoreProtocol` double. Never touches `repomind.db` or downloads ONNX models.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch
import uuid

import pytest
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateTable

from app.config import settings
from app.database import Base, engine as prod_engine, migrate_user_ownership
from app.models.code_chunk import CodeChunk
from app.models.ingestion_job import IngestionJob
from app.models.repository import Repository
from app.models.user import User
from app.models.vector_sync import (
    FileVectorVersion,
    RepositoryReconcileFlag,
    RepositoryVectorTombstone,
    VectorSyncLease,
    VectorSyncOutbox,
)
from app.services.code_indexing_service import CodeIndexingService
from app.services.github_client import GitHubClient
from app.services.vector_store.base import (
    VectorPoint,
    VectorRecord,
    VectorSearchHit,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
    build_qdrant_point_id,
)
from app.services.vector_store.outbox_service import (
    OP_DELETE_FILE,
    OP_DELETE_REPO,
    OP_UPSERT_FILE,
    OUTBOX_STATUS_DEAD_LETTER,
    OUTBOX_STATUS_DONE,
    OUTBOX_STATUS_PENDING,
    OUTBOX_STATUS_PROCESSING,
    OUTBOX_STATUS_SUPERSEDED,
    OutboxDrainWorker,
    enqueue_file_upsert,
    enqueue_repo_delete,
)


# ==============================================================================
# Stateful In-Memory VectorStore & Deterministic Fake Embedder
# ==============================================================================


class _StatefulMemoryVectorStore(VectorStoreProtocol):
    enabled: bool = True

    def __init__(self):
        self.points: dict[str, VectorPoint] = {}
        self.collection_ready: bool = False
        self.fail_next_upsert: Exception | None = None
        self.upsert_hook = None
        self.delete_filter_calls: list[dict] = []

    async def health_check(self) -> bool:
        return True

    async def ensure_collection(self) -> bool:
        self.collection_ready = True
        return True

    async def upsert_points(self, points, wait: bool = True) -> bool:
        if self.upsert_hook is not None:
            await self.upsert_hook(points)
        if self.fail_next_upsert is not None:
            err = self.fail_next_upsert
            self.fail_next_upsert = None
            raise err
        for p in points:
            self.points[p.id] = VectorPoint(id=p.id, vector=list(p.vector), payload=dict(p.payload))
        return True

    async def delete_by_ids(self, point_ids, wait: bool = True) -> bool:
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
        self.delete_filter_calls.append(
            {
                "repository_id": repository_id,
                "repo_generation": repo_generation,
                "source_type": source_type,
                "file_path": file_path,
                "exclude_point_ids": set(exclude_point_ids or []),
            }
        )
        excluded = {str(x) for x in (exclude_point_ids or [])}
        to_delete = []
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
            to_delete.append(pid)
        for pid in to_delete:
            self.points.pop(pid, None)
        return True

    async def search(
        self,
        query_vector,
        allowed_repository_ids=None,
        repo_generation: str | None = None,
        repo_generation_pairs=None,
        source_type: str | None = "code",
        embedding_version: str | None = None,
        limit: int = 50,
        score_threshold=None,
    ) -> list[VectorSearchHit]:
        if repo_generation_pairs is not None and len(repo_generation_pairs) == 0:
            return []
        if allowed_repository_ids is not None and len(allowed_repository_ids) == 0:
            return []
        pair_set = set(repo_generation_pairs) if repo_generation_pairs is not None else None
        repo_set = set(allowed_repository_ids) if allowed_repository_ids is not None else None
        hits: list[VectorSearchHit] = []
        for pid, pt in self.points.items():
            pl = pt.payload
            if pair_set is not None and (pl.get("repository_id"), pl.get("repo_generation")) not in pair_set:
                continue
            if repo_set is not None and pl.get("repository_id") not in repo_set:
                continue
            if repo_generation is not None and pair_set is None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if embedding_version is not None and pl.get("embedding_version") != embedding_version:
                continue
            hits.append(VectorSearchHit(id=pid, score=0.95, payload=dict(pl)))
        return hits[:limit]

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
        recs = []
        fp_set = set(file_paths) if file_paths is not None else None
        for pid, pt in self.points.items():
            pl = pt.payload
            if repository_id is not None and pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if fp_set is not None and pl.get("file_path") not in fp_set:
                continue
            recs.append(VectorRecord(id=pid, payload=dict(pl)))
        return recs[:limit], None

    async def count_points(
        self,
        repository_id=None,
        repo_generation=None,
        source_type=None,
        file_path=None,
    ) -> int:
        count = 0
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
            count += 1
        return count

    def close(self) -> None:
        return None


class _FakeMiniLMEmbedder:
    async def embed_texts(self, texts, batch_size: int = 32):
        out = []
        for idx, txt in enumerate(texts):
            seed = float((sum(ord(c) for c in txt) % 100) + idx + 1) / 100.0
            out.append([seed] + [0.0] * 383)
        return out


@pytest.fixture
def isolated_sync_db(tmp_path):
    db_file = tmp_path / "stage2b_isolated.db"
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
    yield eng, SessionMaker
    eng.dispose()


def _seed_user_repo(db, *, repo_id: int | None = None, github_id: int = 9001, gen: str | None = None):
    user = db.query(User).first()
    if user is None:
        user = User(
            email="stage2b@repomind.local",
            username="stage2b_user",
            password_hash="fakehash",
            is_active=True,
        )
        db.add(user)
        db.flush()

    repo = Repository(
        id=repo_id,
        user_id=user.id,
        vector_generation=gen or str(uuid.uuid4()),
        github_repo_id=github_id,
        full_name=f"org/repo-{github_id}",
        name=f"repo-{github_id}",
        owner="org",
        html_url=f"https://github.com/org/repo-{github_id}",
    )
    db.add(repo)
    db.commit()
    db.refresh(repo)
    return user, repo


# ==============================================================================
# 1. Additive Schema Migration, PRAGMA busy_timeout & Postgres Compilation
# ==============================================================================


def test_sqlite_busy_timeout_configured_and_pre_stage2b_migration_backfills_generations(tmp_path):
    # Verify production engine sets PRAGMA busy_timeout=5000 if sqlite
    if settings.DATABASE_URL.startswith("sqlite"):
        with prod_engine.connect() as conn:
            timeout_ms = conn.execute(text("PRAGMA busy_timeout")).scalar()
            assert timeout_ms == 5000

    # Simulate pre-Stage-2B SQLite DB missing vector_generation & sync tables
    db_path = tmp_path / "pre_stage2b.db"
    eng = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    try:
        with eng.begin() as conn:
            conn.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(255), username VARCHAR(100), password_hash VARCHAR(255), is_active BOOLEAN DEFAULT 1)"))
            conn.execute(text("INSERT INTO users (id, email, username, password_hash) VALUES (1, 'a@b.c', 'u1', 'h')"))
            conn.execute(text("CREATE TABLE repositories (id INTEGER PRIMARY KEY, user_id INTEGER, github_repo_id BIGINT, full_name VARCHAR(255), name VARCHAR(100), owner VARCHAR(100), html_url VARCHAR(500))"))
            conn.execute(text("INSERT INTO repositories (id, user_id, github_repo_id, full_name, name, owner, html_url) VALUES (1, 1, 10, 'o/r1', 'r1', 'o', 'u1'), (2, 1, 20, 'o/r2', 'r2', 'o', 'u2')"))
            conn.execute(text("CREATE TABLE ingestion_jobs (id INTEGER PRIMARY KEY, user_id INTEGER)"))
        CodeChunk.__table__.create(bind=eng)

        before_cols = {c["name"] for c in inspect(eng).get_columns("code_chunks")}
        migrate_user_ownership(eng)
        after_cols = {c["name"] for c in inspect(eng).get_columns("code_chunks")}
        assert after_cols == before_cols

        tables = set(inspect(eng).get_table_names())
        assert {
            "file_vector_versions",
            "repository_vector_tombstones",
            "vector_sync_leases",
            "repository_reconcile_flags",
            "vector_sync_outbox",
        }.issubset(tables)

        with eng.connect() as conn:
            gens = [row[0] for row in conn.execute(text("SELECT vector_generation FROM repositories ORDER BY id")).fetchall()]
            assert len(gens) == 2
            assert all(isinstance(g, str) and len(g) == 36 for g in gens)
            assert gens[0] != gens[1]

        # Idempotent second run preserves existing vector_generation UUIDs
        migrate_user_ownership(eng)
        with eng.connect() as conn:
            gens_after = [row[0] for row in conn.execute(text("SELECT vector_generation FROM repositories ORDER BY id")).fetchall()]
            assert gens_after == gens

        # Confirm NO foreign key cascades on outbox & tombstones
        assert inspect(eng).get_foreign_keys("vector_sync_outbox") == []
        assert inspect(eng).get_foreign_keys("repository_vector_tombstones") == []
    finally:
        eng.dispose()


def test_stage2b_models_compile_for_postgresql_and_sqlite():
    for model in (
        Repository,
        FileVectorVersion,
        RepositoryVectorTombstone,
        VectorSyncLease,
        RepositoryReconcileFlag,
        VectorSyncOutbox,
    ):
        ddl = str(CreateTable(model.__table__).compile(dialect=postgresql.dialect()))
        assert f"CREATE TABLE {model.__tablename__}" in ddl
        assert "ON DELETE CASCADE" not in ddl or model is Repository


# ==============================================================================
# 2. Disabled Mode Zero DB Overhead
# ==============================================================================


async def test_disabled_qdrant_writes_zero_outbox_version_or_tombstone_rows(
    monkeypatch, client, auth_headers, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", False)

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=88001,
        full_name="org/disabled-mode",
        name="disabled-mode",
        owner="org",
        html_url="https://github.com/org/disabled-mode",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    gh = GitHubClient()
    with patch.object(
        gh,
        "get_repository_tree_with_metadata",
        AsyncMock(return_value={"tree": [{"path": "app.py", "type": "blob", "size": 50, "sha": "s1"}], "truncated": False}),
    ), patch.object(
        gh,
        "get_file_content",
        AsyncMock(return_value="def disabled_mode_check():\n    return 'clean'\n"),
    ):
        svc = CodeIndexingService(github_client=gh)
        status_rec = await svc.index_repository_code(db_session, repo)
        assert status_rec.status == "indexed"

    resp = client.delete(f"/api/repositories/{repo.id}", headers=auth_headers)
    assert resp.status_code == 200

    assert db_session.query(VectorSyncOutbox).count() == 0
    assert db_session.query(FileVectorVersion).count() == 0
    assert db_session.query(RepositoryVectorTombstone).count() == 0
    assert db_session.query(VectorSyncLease).count() == 0


# ==============================================================================
# 3. 4-Tuple UUID5 Disjointness, Atomic Rollback & Crash Recovery
# ==============================================================================


async def test_recycled_repo_id_and_chunk_id_produce_disjoint_uuid5_points(
    monkeypatch, isolated_sync_db
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", False)  # manual worker drain
    _eng, SessionMaker = isolated_sync_db
    store = _StatefulMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    db = SessionMaker()
    try:
        gen1 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        _u, repo1 = _seed_user_repo(db, repo_id=17, github_id=1701, gen=gen1)
        c1 = CodeChunk(repository_id=17, file_path="a.py", chunk_hash="hash_v1", content="def a(): return 1", source_type="code")
        db.add(c1)
        db.flush()
        reused_chunk_id = c1.id
        enqueue_file_upsert(db, repository_id=17, repo_generation=gen1, file_path="a.py")
        db.commit()
    finally:
        db.close()

    worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=embedder)
    res1 = await worker.drain_once()
    assert res1["succeeded"] == 1
    old_pid = build_qdrant_point_id(gen1, "code", reused_chunk_id, "hash_v1")
    assert old_pid in store.points

    # Same repo generation + recycled CodeChunk.id + DIFFERENT chunk_hash
    db = SessionMaker()
    try:
        db.query(CodeChunk).filter(CodeChunk.id == reused_chunk_id).delete()
        c2 = CodeChunk(id=reused_chunk_id, repository_id=17, file_path="a.py", chunk_hash="hash_v2", content="def a(): return 2", source_type="code")
        db.add(c2)
        enqueue_file_upsert(db, repository_id=17, repo_generation=gen1, file_path="a.py")
        db.commit()
    finally:
        db.close()

    res2 = await worker.drain_once()
    assert res2["succeeded"] == 1
    new_pid = build_qdrant_point_id(gen1, "code", reused_chunk_id, "hash_v2")
    assert new_pid != old_pid
    assert new_pid in store.points
    assert old_pid not in store.points

    # Delete repo 17 (gen1) -> recreate repo 17 (gen2) with same chunk_id & same hash_v2
    db = SessionMaker()
    try:
        enqueue_repo_delete(db, repository_id=17, repo_generation=gen1)
        db.query(CodeChunk).filter(CodeChunk.repository_id == 17).delete()
        db.query(Repository).filter(Repository.id == 17).delete()
        db.commit()
    finally:
        db.close()

    await worker.drain_once()
    assert await store.count_points(repository_id=17, repo_generation=gen1) == 0

    db = SessionMaker()
    try:
        gen2 = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
        _u, _r2 = _seed_user_repo(db, repo_id=17, github_id=1702, gen=gen2)
        db.add(CodeChunk(id=reused_chunk_id, repository_id=17, file_path="a.py", chunk_hash="hash_v2", content="def a(): return 2", source_type="code"))
        enqueue_file_upsert(db, repository_id=17, repo_generation=gen2, file_path="a.py")
        db.commit()
    finally:
        db.close()

    await worker.drain_once()
    gen2_pid = build_qdrant_point_id(gen2, "code", reused_chunk_id, "hash_v2")
    assert gen2_pid != new_pid
    assert gen2_pid in store.points


async def test_atomic_rollback_and_post_commit_crash_recovery(monkeypatch, isolated_sync_db):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", False)
    _eng, SessionMaker = isolated_sync_db

    db = SessionMaker()
    try:
        _u, repo = _seed_user_repo(db, github_id=2201)
        repo_id = repo.id
        repo_gen = repo.vector_generation
        gh = GitHubClient()
        with patch.object(
            gh,
            "get_repository_tree_with_metadata",
            AsyncMock(return_value={"tree": [{"path": "broken.py", "type": "blob", "size": 50, "sha": "s1"}], "truncated": False}),
        ), patch.object(
            gh,
            "get_file_content",
            AsyncMock(return_value="def broken_atomic():\n    return 1\n"),
        ), patch.object(db, "add_all", side_effect=RuntimeError("simulated mid-tx failure")):
            svc = CodeIndexingService(github_client=gh)
            await svc.index_repository_code(db, repo)

        assert db.query(CodeChunk).filter(CodeChunk.repository_id == repo_id).count() == 0
        assert db.query(VectorSyncOutbox).count() == 0
        assert db.query(FileVectorVersion).count() == 0

        # Now test successful commit followed by simulated crash BEFORE drain
        with patch.object(
            gh,
            "get_repository_tree_with_metadata",
            AsyncMock(return_value={"tree": [{"path": "ok.py", "type": "blob", "size": 50, "sha": "s2"}], "truncated": False}),
        ), patch.object(
            gh,
            "get_file_content",
            AsyncMock(return_value="def ok_commit():\n    return 42\n"),
        ):
            svc = CodeIndexingService(github_client=gh)
            status_rec = await svc.index_repository_code(db, repo)
            assert status_rec.status == "indexed"

        pending_ops = db.query(VectorSyncOutbox).filter(VectorSyncOutbox.status == OUTBOX_STATUS_PENDING).all()
        assert len(pending_ops) == 1
        assert pending_ops[0].file_path == "ok.py"
        assert pending_ops[0].repo_generation == repo_gen
    finally:
        db.close()

    # Fresh worker recovers committed PENDING op cleanly on restart
    store = _StatefulMemoryVectorStore()
    worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=_FakeMiniLMEmbedder())
    res = await worker.drain_once()
    assert res["succeeded"] == 1
    assert await store.count_points(repository_id=repo_id, repo_generation=repo_gen) == 1


# ==============================================================================
# 4. Acknowledgement Gate, S1/S2 Supersession & Overflow Ceiling
# ==============================================================================


async def test_wait_true_acknowledgement_gate_preserves_old_points_on_upsert_failure(
    monkeypatch, isolated_sync_db
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", False)
    _eng, SessionMaker = isolated_sync_db
    store = _StatefulMemoryVectorStore()
    now = [datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)]

    db = SessionMaker()
    try:
        _u, repo = _seed_user_repo(db, github_id=3301)
        repo_id = repo.id
        gen = repo.vector_generation
        c1 = CodeChunk(repository_id=repo_id, file_path="mod.py", chunk_hash="h_old", content="v1", source_type="code")
        db.add(c1)
        db.flush()
        cid = c1.id
        enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="mod.py", now=now[0])
        db.commit()
    finally:
        db.close()

    worker = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=_FakeMiniLMEmbedder(),
        clock=lambda: now[0],
    )
    assert (await worker.drain_once())["succeeded"] == 1
    old_pid = build_qdrant_point_id(gen, "code", cid, "h_old")
    assert old_pid in store.points

    # Update mod.py -> h_new; inject Qdrant upsert timeout/failure
    db = SessionMaker()
    try:
        db.query(CodeChunk).filter(CodeChunk.id == cid).update({"chunk_hash": "h_new", "content": "v2"})
        enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="mod.py", now=now[0])
        db.commit()
    finally:
        db.close()

    store.delete_filter_calls.clear()
    store.fail_next_upsert = VectorStoreUnavailableError("upsert timed out")
    fail_res = await worker.drain_once()
    assert fail_res["failed"] == 1
    # Acknowledgement gate: delete_by_filter must NOT run when upsert failed!
    assert store.delete_filter_calls == []
    assert old_pid in store.points

    # Advance past retry backoff (2s) -> retry succeeds and prunes old_pid
    now[0] = now[0] + timedelta(seconds=5)
    retry_res = await worker.drain_once()
    assert retry_res["succeeded"] == 1
    new_pid = build_qdrant_point_id(gen, "code", cid, "h_new")
    assert new_pid in store.points
    assert old_pid not in store.points


def test_file_scoped_s1_and_repo_delete_s2_and_overflow_ceiling(monkeypatch, isolated_sync_db):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_OUTBOX_MAX_PENDING", 3)
    _eng, SessionMaker = isolated_sync_db
    db = SessionMaker()
    try:
        _u, repo1 = _seed_user_repo(db, github_id=4401)
        _u2, repo2 = _seed_user_repo(db, github_id=4402)

        # Updating file_a.py keeps file_b.py PENDING untouched (Condition S1)
        op_b = enqueue_file_upsert(db, repository_id=repo1.id, repo_generation=repo1.vector_generation, file_path="b.py")
        op_a1 = enqueue_file_upsert(db, repository_id=repo1.id, repo_generation=repo1.vector_generation, file_path="a.py")
        op_a2 = enqueue_file_upsert(db, repository_id=repo1.id, repo_generation=repo1.vector_generation, file_path="a.py")
        db.commit()

        db.refresh(op_b)
        db.refresh(op_a1)
        db.refresh(op_a2)
        assert op_b.status == OUTBOX_STATUS_PENDING
        assert op_a1.status == OUTBOX_STATUS_SUPERSEDED
        assert op_a2.status == OUTBOX_STATUS_PENDING
        assert op_a2.sync_version == 2

        # Condition S2: repo1 delete supersedes repo1 PENDING ops without touching repo2
        op_r2 = enqueue_file_upsert(db, repository_id=repo2.id, repo_generation=repo2.vector_generation, file_path="c.py")
        op_del = enqueue_repo_delete(db, repository_id=repo1.id, repo_generation=repo1.vector_generation)
        db.commit()

        db.refresh(op_b)
        db.refresh(op_a2)
        db.refresh(op_r2)
        db.refresh(op_del)
        assert op_b.status == OUTBOX_STATUS_SUPERSEDED
        assert op_a2.status == OUTBOX_STATUS_SUPERSEDED
        assert op_r2.status == OUTBOX_STATUS_PENDING
        assert op_del.op_type == OP_DELETE_REPO
        assert op_del.status == OUTBOX_STATUS_PENDING
        assert db.query(RepositoryVectorTombstone).filter(RepositoryVectorTombstone.repo_generation == repo1.vector_generation).count() == 1

        # Overflow test on repo2 (max_pending=3): c.py already pending (1), add d.py (2), e.py (3), f.py triggers overflow
        enqueue_file_upsert(db, repository_id=repo2.id, repo_generation=repo2.vector_generation, file_path="d.py")
        enqueue_file_upsert(db, repository_id=repo2.id, repo_generation=repo2.vector_generation, file_path="e.py")
        overflow_op = enqueue_file_upsert(db, repository_id=repo2.id, repo_generation=repo2.vector_generation, file_path="f.py")
        db.commit()

        assert overflow_op is None
        flag = (
            db.query(RepositoryReconcileFlag)
            .filter(RepositoryReconcileFlag.repository_id == repo2.id)
            .one()
        )
        assert flag.needs_reconcile is True
        assert flag.reason == "outbox_overflow"
        # Repo1 DELETE_REPO tombstone/op never purged by overflow
        db.refresh(op_del)
        assert op_del.status == OUTBOX_STATUS_PENDING
    finally:
        db.close()


# ==============================================================================
# 5. Concurrent Lease Expiration, CAS Rejection & Section 4.3 Delayed-RPC Test
# ==============================================================================


async def test_section_4_3_delayed_rpc_after_lease_steal_and_worker_crash(
    monkeypatch, isolated_sync_db
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", False)
    _eng, SessionMaker = isolated_sync_db
    store = _StatefulMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    now = [t0]

    gen1 = "g1-11111111-1111-4111-8111-111111111111"
    db = SessionMaker()
    try:
        _u, _r1 = _seed_user_repo(db, repo_id=17, github_id=4301, gen=gen1)
        c1 = CodeChunk(id=101, repository_id=17, file_path="a.py", chunk_hash="h_g1", content="def g1_fn(): pass", source_type="code")
        db.add(c1)
        enqueue_file_upsert(db, repository_id=17, repo_generation=gen1, file_path="a.py", now=now[0])
        db.commit()
    finally:
        db.close()

    # Step 1: Worker 1 pauses via barrier inside upsert_points
    worker1_started = asyncio.Event()
    worker1_release = asyncio.Event()

    class _CrashAfterSend(BaseException):
        pass

    async def _barrier_hook(points):
        if any(p.payload.get("repo_generation") == gen1 for p in points):
            worker1_started.set()
            await worker1_release.wait()

    store.upsert_hook = _barrier_hook
    worker1 = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        worker_id="worker-1",
        lease_ttl_seconds=60.0,
        clock=lambda: now[0],
    )
    w1_task = asyncio.create_task(worker1.drain_once())
    await worker1_started.wait()

    # Step 2: Expire Worker 1's lease (+65s), delete repo 17 (gen1), run Worker 2 to complete DELETE_REPO
    now[0] = t0 + timedelta(seconds=65)
    db = SessionMaker()
    try:
        enqueue_repo_delete(db, repository_id=17, repo_generation=gen1, now=now[0])
        db.query(CodeChunk).filter(CodeChunk.repository_id == 17).delete()
        db.query(Repository).filter(Repository.id == 17).delete()
        db.commit()
    finally:
        db.close()

    worker2 = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        worker_id="worker-2",
        lease_ttl_seconds=60.0,
        clock=lambda: now[0],
    )
    w2_res = await worker2.drain_once()
    assert w2_res["reclaimed"] >= 1
    assert w2_res["succeeded"] >= 1
    assert await store.count_points(repository_id=17, repo_generation=gen1) == 0

    # Step 3: Release Worker 1's delayed upsert AND simulate Worker 1 crashing right after sending
    # (so Worker 1 writes g1 zombie point into Qdrant and skips its own post-RPC compensating delete!)
    store.upsert_hook = None
    with patch.object(worker1, "_check_tombstoned_or_stale_generation", side_effect=_CrashAfterSend()):
        worker1_release.set()
        with pytest.raises(_CrashAfterSend):
            await w1_task

    assert await store.count_points(repository_id=17, repo_generation=gen1) == 1  # g1 zombie briefly present

    # Step 4: Recreate repo id=17 with gen="g2" and index g2 chunks
    gen2 = "g2-22222222-2222-4222-8222-222222222222"
    db = SessionMaker()
    try:
        _u, _r2 = _seed_user_repo(db, repo_id=17, github_id=4302, gen=gen2)
        db.add(CodeChunk(id=101, repository_id=17, file_path="a.py", chunk_hash="h_g2", content="def g2_fn(): pass", source_type="code"))
        enqueue_file_upsert(db, repository_id=17, repo_generation=gen2, file_path="a.py", now=now[0])
        db.commit()
    finally:
        db.close()

    w2_g2 = await worker2.drain_once()
    assert w2_g2["succeeded"] == 1
    assert await store.count_points(repository_id=17, repo_generation=gen2) == 1

    # Step 5a: Retrieval scoped to (17, gen2) returns 0 g1 chunks
    hits = await store.search(
        query_vector=[1.0] + [0.0] * 383,
        repo_generation_pairs=[(17, gen2)],
        source_type="code",
        embedding_version=settings.QDRANT_COLLECTION_VERSION,
    )
    assert len(hits) == 1
    assert hits[0].payload["repo_generation"] == gen2

    # Step 5b: Retained tombstone sweep deletes resurrected g1 zombie while leaving g2 100% intact
    sweep = await worker2.sweep_retained_tombstones()
    assert sweep["zombies_cleaned"] == 1
    assert await store.count_points(repository_id=17, repo_generation=gen1) == 0
    assert await store.count_points(repository_id=17, repo_generation=gen2) == 1


async def test_live_stale_worker_cas_rejection_and_retry_dead_letter(
    monkeypatch, isolated_sync_db
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", False)
    _eng, SessionMaker = isolated_sync_db
    store = _StatefulMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    now = [t0]

    # Part A: Stale Worker 1 completes delayed RPC after Worker 2 stole lease & ran v2 -> CAS rejects, v2 point survives
    db = SessionMaker()
    try:
        _u, repo = _seed_user_repo(db, github_id=5501)
        repo_id = repo.id
        gen = repo.vector_generation
        c1 = CodeChunk(repository_id=repo_id, file_path="s.py", chunk_hash="h_v1", content="v1", source_type="code")
        db.add(c1)
        db.flush()
        cid = c1.id
        op1 = enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="s.py", now=now[0])
        db.commit()
        op1_id = op1.id
    finally:
        db.close()

    started = asyncio.Event()
    release = asyncio.Event()

    async def _pause_on_v1(points):
        if any(p.payload.get("chunk_hash") == "h_v1" for p in points):
            started.set()
            await release.wait()

    store.upsert_hook = _pause_on_v1
    w1 = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=embedder, worker_id="w1", lease_ttl_seconds=60.0, clock=lambda: now[0])
    w1_task = asyncio.create_task(w1.drain_once())
    await started.wait()

    # Advance past lease TTL, update s.py to v2, let Worker 2 run v2 to DONE
    now[0] = t0 + timedelta(seconds=65)
    db = SessionMaker()
    try:
        db.query(CodeChunk).filter(CodeChunk.id == cid).update({"chunk_hash": "h_v2", "content": "v2"})
        enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="s.py", now=now[0])
        db.commit()
    finally:
        db.close()

    w2 = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=embedder, worker_id="w2", lease_ttl_seconds=60.0, clock=lambda: now[0])
    assert (await w2.drain_once())["succeeded"] >= 1
    pid_v2 = build_qdrant_point_id(gen, "code", cid, "h_v2")
    assert pid_v2 in store.points

    # Release stale Worker 1: CAS rejects (does NOT prune pid_v2!)
    release.set()
    w1_res = await w1_task
    assert w1_res["cas_rejected"] == 1
    assert pid_v2 in store.points

    # Part B: Dead-letter transition after max_retries=2
    db = SessionMaker()
    try:
        db.query(VectorSyncOutbox).delete()
        op_dl = enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="dl.py", now=now[0])
        db.commit()
        dl_id = op_dl.id
    finally:
        db.close()

    db = SessionMaker()
    try:
        db.add(CodeChunk(repository_id=repo_id, file_path="dl.py", chunk_hash="h_dl", content="dl", source_type="code"))
        db.commit()
    finally:
        db.close()

    store.upsert_hook = None
    dl_worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=embedder, worker_id="dl", max_retries=2, clock=lambda: now[0])
    store.fail_next_upsert = VectorStoreUnavailableError("err1")
    await dl_worker.drain_once()
    now[0] = now[0] + timedelta(seconds=10)
    store.fail_next_upsert = VectorStoreUnavailableError("err2")
    await dl_worker.drain_once()

    db = SessionMaker()
    try:
        op_row = db.query(VectorSyncOutbox).filter(VectorSyncOutbox.id == dl_id).one()
        assert op_row.status == OUTBOX_STATUS_DEAD_LETTER
        assert op_row.retry_count == 2
    finally:
        db.close()


def test_delete_repository_router_atomic_outbox_tombstone_and_rollback(
    monkeypatch, client, auth_headers, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_SYNC_ENABLED", False)

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=6601,
        full_name="org/delete-atomic",
        name="delete-atomic",
        owner="org",
        html_url="https://github.com/org/delete-atomic",
    )
    db_session.add(repo)
    db_session.flush()
    repo_id = repo.id
    repo_gen = repo.vector_generation
    db_session.add(CodeChunk(repository_id=repo_id, file_path="d.py", chunk_hash="hd", content="x", source_type="code"))
    enqueue_file_upsert(db_session, repository_id=repo_id, repo_generation=repo_gen, file_path="d.py")
    db_session.commit()

    # 1. Commit error must roll back Repository, CodeChunk, Tombstone AND DELETE_REPO together
    with patch.object(db_session, "commit", side_effect=SQLAlchemyError("commit boom")):
        err_resp = client.delete(f"/api/repositories/{repo_id}", headers=auth_headers)
        assert err_resp.status_code == 500

    assert db_session.query(Repository).filter(Repository.id == repo_id).count() == 1
    assert db_session.query(RepositoryVectorTombstone).filter(RepositoryVectorTombstone.repo_generation == repo_gen).count() == 0
    assert db_session.query(VectorSyncOutbox).filter(VectorSyncOutbox.op_type == OP_DELETE_REPO).count() == 0
    assert db_session.query(VectorSyncOutbox).filter(VectorSyncOutbox.op_type == OP_UPSERT_FILE, VectorSyncOutbox.status == OUTBOX_STATUS_PENDING).count() == 1

    # 2. Successful delete commits tombstone & DELETE_REPO atomically and survives db.delete(repo)
    ok_resp = client.delete(f"/api/repositories/{repo_id}", headers=auth_headers)
    assert ok_resp.status_code == 200
    assert db_session.query(Repository).filter(Repository.id == repo_id).count() == 0
    assert db_session.query(RepositoryVectorTombstone).filter(RepositoryVectorTombstone.repo_generation == repo_gen).count() == 1
    assert db_session.query(VectorSyncOutbox).filter(VectorSyncOutbox.op_type == OP_DELETE_REPO, VectorSyncOutbox.status == OUTBOX_STATUS_PENDING).count() == 1
    assert db_session.query(VectorSyncOutbox).filter(VectorSyncOutbox.op_type == OP_UPSERT_FILE, VectorSyncOutbox.status == OUTBOX_STATUS_SUPERSEDED).count() == 1
