"""
Phase 2.5.20.5 — Stage 2E Hardening Regression Tests.

Covers real-infrastructure bugs identified and fixed during Stage 2E live
validation (Qdrant v1.20.3, FastEmbed MiniLM ONNX CPU, PostgreSQL 16):
1. Concurrent `ensure_collection()` handling `ALREADY_EXISTS` (409) without failing or tripping breaker.
2. DDL timeout budget + SDK import warm-up separated from query RPC timeout.
3. Savepoint-guarded `VectorSyncLease` insert race (`IntegrityError`) across concurrent workers.
4. `run_backfill_dry_run()` resetting `PRAGMA query_only = OFF` before `db.rollback()` so `QueuePool`
   never leaks read-only SQLite connections to subsequent writes in the same process.
5. `_ensure_code_chunk_rag_columns()` resolving DDL dialect from `conn.dialect`, not global `engine`.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from app.database import Base, _ensure_code_chunk_rag_columns
import app.models  # noqa: F401
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.models.vector_sync import VectorSyncCheckpoint
from app.scripts.backfill_qdrant import run_backfill_dry_run
from app.services.vector_store.base import REQUIRED_PAYLOAD_INDEXES
from app.services.vector_store.outbox_service import OutboxDrainWorker
from app.services.vector_store.qdrant_store import QdrantVectorStore
from app.services.vector_store.reconciler import DriftReconciler


class _FakeDistance:
    COSINE = "Cosine"


class _FakePayloadSchemaType:
    KEYWORD = "keyword"
    INTEGER = "integer"


_FAKE_MODELS = SimpleNamespace(
    Distance=_FakeDistance,
    PayloadSchemaType=_FakePayloadSchemaType,
    VectorParams=lambda size, distance: SimpleNamespace(size=size, distance=distance),
)


class _AlreadyExistsRaceClient:
    def __init__(self):
        self.payload_schema = {
            name: SimpleNamespace(data_type=dtype.lower())
            for name, dtype in REQUIRED_PAYLOAD_INDEXES.items()
        }
        self.get_collection_calls = 0

    def collection_exists(self, collection_name: str) -> bool:
        return False

    def create_collection(self, collection_name: str, vectors_config):
        err = RuntimeError(f"ALREADY_EXISTS:Wrong input: Collection `{collection_name}` already exists!")
        err.status_code = 409
        raise err

    def get_collection(self, collection_name: str):
        self.get_collection_calls += 1
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=SimpleNamespace(size=384, distance="Cosine")
                )
            ),
            payload_schema=self.payload_schema,
        )

    def close(self):
        pass


async def test_ensure_collection_handles_concurrent_already_exists_race():
    fake = _AlreadyExistsRaceClient()
    store = QdrantVectorStore(
        collection_name="stage2e_race_col",
        client_factory=lambda: fake,
        models_module=_FAKE_MODELS,
    )
    try:
        assert await store.ensure_collection() is True
        assert fake.get_collection_calls == 1
        assert store.circuit_breaker.is_open is False
        assert store.circuit_breaker.failure_count == 0
    finally:
        store.close()


async def test_ensure_collection_uses_ddl_timeout_budget_beyond_short_rpc_timeout():
    import time

    created = []

    class _SlowDdlClient:
        def __init__(self):
            self.payload_schema = {}

        def collection_exists(self, collection_name: str) -> bool:
            return False

        def create_collection(self, collection_name: str, vectors_config):
            time.sleep(0.18)
            created.append(collection_name)
            return True

        def create_payload_index(self, collection_name: str, field_name: str, field_schema, wait: bool = True):
            time.sleep(0.03)
            self.payload_schema[field_name] = SimpleNamespace(data_type=str(field_schema).lower())
            return SimpleNamespace(status="completed")

        def close(self):
            pass

    store = QdrantVectorStore(
        collection_name="stage2e_ddl_budget",
        timeout_seconds=0.1,
        client_factory=_SlowDdlClient,
        models_module=_FAKE_MODELS,
    )
    try:
        # Total DDL time (~0.36s) > 0.1s query timeout, yet fits within DDL budget (>=15s).
        assert await store.ensure_collection() is True
        assert created == ["stage2e_ddl_budget"]
        assert store.circuit_breaker.is_open is False
    finally:
        store.close()


def test_acquire_repo_lease_concurrent_insert_race_returns_none_cleanly():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    w1 = OutboxDrainWorker(session_factory=Session, worker_id="w1")
    w2 = OutboxDrainWorker(session_factory=Session, worker_id="w2")
    r1 = DriftReconciler(session_factory=Session, worker_id="r1")

    db_a = Session()
    db_b = Session()
    try:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        # Worker 1 inserts and commits lease row first
        assert w1._acquire_repo_lease(db_a, 77, now) == 1
        db_a.commit()

        # Simulate stale reader where `lease is None` branch triggers IntegrityError on concurrent insert:
        # Insert directly through a separate session while `w2`/`r1` encounter conflicting PK
        from app.models.vector_sync import VectorSyncLease
        from sqlalchemy.exc import IntegrityError

        # Monkeypatch query().first() to return None once to force the initial insert race branch
        orig_query = db_b.query

        class _NullFirstQuery:
            def __init__(self, real_q):
                self._real_q = real_q

            def filter(self, *args, **kwargs):
                self._real_q = self._real_q.filter(*args, **kwargs)
                return self

            def first(self):
                return None

        db_b.query = lambda *a, **kw: _NullFirstQuery(orig_query(*a, **kw))
        try:
            assert w2._acquire_repo_lease(db_b, 77, now) is None
            assert r1._acquire_repo_lease(db_b, 77, now) is None
        finally:
            db_b.query = orig_query

        # Outer session remains usable (not poisoned by rolled-back savepoint)
        assert db_b.query(VectorSyncLease).count() == 1
    finally:
        db_a.close()
        db_b.close()
        eng.dispose()


def test_backfill_dry_run_does_not_poison_queuepool_with_query_only(tmp_path):
    db_file = tmp_path / "pool_dry_run.db"
    # Use QueuePool explicitly to mirror production file-backed SQLite engines
    eng = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        poolclass=QueuePool,
        pool_size=2,
        max_overflow=0,
    )

    @event.listens_for(eng, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    db = Session()
    try:
        u = User(email="pool@test.io", username="pooluser", password_hash="h", is_active=True)
        db.add(u)
        db.flush()
        repo = Repository(
            user_id=u.id,
            github_repo_id=1234,
            full_name="org/pool",
            owner="org",
            name="pool",
            html_url="https://github.com/org/pool",
        )
        db.add(repo)
        db.flush()
        db.add(
            CodeChunk(
                repository_id=repo.id,
                file_path="app.py",
                language="python",
                start_line=1,
                end_line=2,
                content="def hello():\n    return 'world'\n",
                chunk_hash="ch1",
                source_type="code",
            )
        )
        db.commit()
    finally:
        db.close()

    # Run dry-run multiple times so every pooled connection experiences PRAGMA query_only = ON -> OFF
    for _ in range(3):
        dry = run_backfill_dry_run(session_factory=Session)
        assert dry["eligible_chunks"] == 1

    # Subsequent writes across multiple pooled connections must succeed without `attempt to write a readonly database`
    for idx in range(3):
        wdb = Session()
        try:
            wdb.add(
                VectorSyncCheckpoint(
                    scope_key=f"test:{idx}",
                    collection_name="test_col",
                    last_acknowledged_chunk_id=idx + 1,
                    chunks_processed=1,
                    status="COMPLETED",
                    worker_owner="w",
                    fence_token=1,
                )
            )
            wdb.commit()
        finally:
            wdb.close()

    eng.dispose()


def test_ensure_code_chunk_rag_columns_uses_conn_dialect_not_global_engine():
    executed_sql: list[str] = []

    class _FakeInspector:
        def get_table_names(self):
            return ["code_chunks"]

        def get_columns(self, table_name):
            assert table_name == "code_chunks"
            return [{"name": "id"}, {"name": "source_type"}, {"name": "document_id"}, {"name": "source_url"}]

    class _FakePgConn:
        dialect = postgresql.dialect()

        def execute(self, stmt):
            executed_sql.append(str(stmt))

    import app.database as db_mod

    orig_inspect = db_mod.inspect
    db_mod.inspect = lambda _conn: _FakeInspector()
    try:
        _ensure_code_chunk_rag_columns(_FakePgConn())
    finally:
        db_mod.inspect = orig_inspect

    assert len(executed_sql) == 1
    assert "JSONB" in executed_sql[0]
