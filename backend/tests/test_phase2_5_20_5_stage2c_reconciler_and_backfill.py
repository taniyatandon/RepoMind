"""
Phase 2.5.20.5 — Stage 2C: Bounded 2-Pass DriftReconciler & Resumable Backfill CLI Tests.

Covers:
1. Cross-page safety (valid Qdrant points on SQLite Page 2+ never misclassified during Page 1).
2. Strict 6-step anomaly precedence regression: stale-hash point with sync_version=9 while
   SQLite file version is 4 is deleted without incrementing SQLite `file_sync_version`.
3. Idempotent version-ahead recovery: multiple ahead-version chunks in one file increment
   `file_sync_version` at most once (`+1`) with 1 UPSERT_FILE; repeated passes while pending
   do NOT inflate versions (`qdrant_version_ahead_pending_repair`).
4. All remaining anomaly classes: `<` sync_version, `==` sync_version (no-op), missing/invalid
   sync_version, embedding_version mismatch, bad UUID5, deleted chunk, deleted generation /
   unknown-gen Pass 3 purge, and missing vector repair.
5. Overflow `needs_reconcile=True` recovery + end-to-end convergence via `OutboxDrainWorker`.
6. Resumable idempotent `run_backfill()` over `source_type='code'` (ignoring 128D spoofed labels
   and excluding `issue`/`pull_request` rows, supporting `--resume-after-id`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import uuid

import pytest
from sqlalchemy import create_engine, event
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
    VectorSyncOutbox,
)
from app.scripts.backfill_qdrant import run_backfill
from app.services.vector_store.base import (
    VectorPoint,
    VectorRecord,
    VectorStoreProtocol,
    build_qdrant_point_id,
)
from app.services.vector_store.outbox_service import (
    OUTBOX_STATUS_DONE,
    OUTBOX_STATUS_PENDING,
    OutboxDrainWorker,
    enqueue_file_upsert,
)
from app.services.vector_store.reconciler import DriftReconciler


class _ScrollableMemoryVectorStore(VectorStoreProtocol):
    enabled: bool = True

    def __init__(self, *, reverse_scroll: bool = False):
        self.points: dict[str, VectorPoint] = {}
        self.reverse_scroll = reverse_scroll
        self.deleted_by_ids_calls: list[list[str]] = []

    async def health_check(self) -> bool:
        return True

    async def ensure_collection(self) -> bool:
        return True

    async def upsert_points(self, points, wait: bool = True) -> bool:
        for p in points:
            self.points[p.id] = VectorPoint(id=p.id, vector=list(p.vector), payload=dict(p.payload))
        return True

    async def delete_by_ids(self, point_ids, wait: bool = True) -> bool:
        ids = [str(pid) for pid in point_ids]
        self.deleted_by_ids_calls.append(ids)
        for pid in ids:
            self.points.pop(pid, None)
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
        fp_set = set(file_paths) if file_paths is not None else None
        matched: list[VectorRecord] = []
        items = list(self.points.values())
        if self.reverse_scroll:
            items.reverse()
        for pt in items:
            pl = pt.payload
            if repository_id is not None and pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if fp_set is not None and pl.get("file_path") not in fp_set:
                continue
            matched.append(VectorRecord(id=pt.id, payload=dict(pl)))

        start = int(offset or 0)
        end = start + max(1, int(limit))
        page = matched[start:end]
        next_off = end if end < len(matched) else None
        return page, next_off

    async def count_points(self, repository_id=None, repo_generation=None, source_type=None, file_path=None) -> int:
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
        return [[float((i % 10) + 1) * 0.1] + [0.0] * 383 for i, _ in enumerate(texts)]


@pytest.fixture
def isolated_reconcile_db(tmp_path):
    db_file = tmp_path / "stage2c_isolated.db"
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


def _seed_repo(db, *, github_id: int = 100, gen: str | None = None) -> Repository:
    user = db.query(User).first()
    if user is None:
        user = User(email="stage2c@repomind.local", username="stage2c_user", password_hash="h", is_active=True)
        db.add(user)
        db.flush()
    repo = Repository(
        user_id=user.id,
        vector_generation=gen or str(uuid.uuid4()),
        github_repo_id=github_id,
        full_name=f"org/r-{github_id}",
        name=f"r-{github_id}",
        owner="org",
        html_url=f"https://github.com/org/r-{github_id}",
    )
    db.add(repo)
    db.commit()
    db.refresh(repo)
    return repo


def _make_point(
    *,
    repo_id: int,
    gen: str,
    cid: int,
    file_path: str,
    chunk_hash: str,
    sync_version: int = 1,
    embedding_version: str | None = None,
    source_type: str = "code",
    point_id: str | None = None,
) -> VectorPoint:
    pid = point_id or build_qdrant_point_id(gen, source_type, cid, chunk_hash)
    return VectorPoint(
        id=pid,
        vector=[0.5] + [0.0] * 383,
        payload={
            "sqlite_chunk_id": cid,
            "repository_id": repo_id,
            "repo_generation": gen,
            "source_type": source_type,
            "file_path": file_path,
            "chunk_hash": chunk_hash,
            "embedding_version": embedding_version or settings.QDRANT_COLLECTION_VERSION,
            "sync_version": sync_version,
        },
    )


# ==============================================================================
# 1. Cross-Page Safety Regression Test
# ==============================================================================


async def test_cross_page_safety_never_deletes_valid_page2_points(isolated_reconcile_db):
    _eng, SessionMaker = isolated_reconcile_db
    # reverse_scroll=True forces Qdrant Page 1 to return id=10 (SQLite Page 5!) while Pass 1 scans Page 1!
    store = _ScrollableMemoryVectorStore(reverse_scroll=True)

    db = SessionMaker()
    try:
        repo = _seed_repo(db, github_id=201)
        repo_id = repo.id
        gen = repo.vector_generation
        chunks = []
        for idx in range(1, 11):
            fp = f"src/file_{idx:02d}.py"
            ch = CodeChunk(repository_id=repo_id, file_path=fp, chunk_hash=f"h_{idx}", content=f"def f{idx}(): pass", source_type="code")
            db.add(ch)
            db.flush()
            db.add(FileVectorVersion(repository_id=repo_id, repo_generation=gen, source_type="code", file_path=fp, file_sync_version=1))
            chunks.append(ch)
        db.commit()
        point_inputs = [(c.id, c.file_path, c.chunk_hash) for c in chunks]
    finally:
        db.close()

    for cid, fp, chash in point_inputs:
        await store.upsert_points([_make_point(repo_id=repo_id, gen=gen, cid=cid, file_path=fp, chunk_hash=chash, sync_version=1)])

    # Add one genuine orphan chunk id=99999
    orphan_pid = build_qdrant_point_id(gen, "code", 99999, "orphan_hash")
    await store.upsert_points([_make_point(repo_id=repo_id, gen=gen, cid=99999, file_path="src/deleted.py", chunk_hash="orphan_hash", point_id=orphan_pid)])

    reconciler = DriftReconciler(
        session_factory=SessionMaker,
        vector_store=store,
        batch_files=2,
        scroll_limit=2,
    )
    res = await reconciler.reconcile_repository(repo_id)

    assert res["files_scanned"] == 10
    assert res["orphans_deleted"] == 1
    assert res["repairs_enqueued"] == 0
    assert orphan_pid not in store.points
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 10


# ==============================================================================
# 2. Strict Precedence Regression Test (Old Hash + sync_version=9 vs SQLite 4)
# ==============================================================================


async def test_precedence_stale_hash_with_higher_sync_version_never_bumps_sqlite_version(
    isolated_reconcile_db,
):
    _eng, SessionMaker = isolated_reconcile_db
    store = _ScrollableMemoryVectorStore()

    db = SessionMaker()
    try:
        repo = _seed_repo(db, github_id=202)
        repo_id = repo.id
        gen = repo.vector_generation
        chunk = CodeChunk(repository_id=repo_id, file_path="app.py", chunk_hash="h_current", content="def cur(): pass", source_type="code")
        db.add(chunk)
        db.flush()
        cid = chunk.id
        db.add(FileVectorVersion(repository_id=repo_id, repo_generation=gen, source_type="code", file_path="app.py", file_sync_version=4))
        db.commit()
    finally:
        db.close()

    # Stale content-incarnation point carrying sync_version=9 while SQLite file_sync_version=4
    stale_pid = build_qdrant_point_id(gen, "code", cid, "h_obsolete")
    await store.upsert_points(
        [_make_point(repo_id=repo_id, gen=gen, cid=cid, file_path="app.py", chunk_hash="h_obsolete", sync_version=9, point_id=stale_pid)]
    )

    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    res = await reconciler.reconcile_repository(repo_id)

    assert stale_pid not in store.points
    assert res["points_deleted"] == 1
    assert res["version_ahead_bumped"] == 0
    assert res["repairs_enqueued"] == 1  # Missing current vector repair at expected_version=4

    db = SessionMaker()
    try:
        ver_row = db.query(FileVectorVersion).filter(FileVectorVersion.repository_id == repo_id, FileVectorVersion.file_path == "app.py").one()
        assert ver_row.file_sync_version == 4  # MUST NOT bump to 5 or 10!
        op = db.query(VectorSyncOutbox).filter(VectorSyncOutbox.repository_id == repo_id, VectorSyncOutbox.status == OUTBOX_STATUS_PENDING).one()
        assert op.sync_version == 4
    finally:
        db.close()


# ==============================================================================
# 3. Idempotent Version-Ahead Recovery (Multi-Chunk & Repeated Passes)
# ==============================================================================


async def test_version_ahead_idempotent_single_bump_and_no_repeated_inflation(
    caplog, isolated_reconcile_db
):
    _eng, SessionMaker = isolated_reconcile_db
    store = _ScrollableMemoryVectorStore()

    db = SessionMaker()
    try:
        repo = _seed_repo(db, github_id=203)
        repo_id = repo.id
        gen = repo.vector_generation
        chunks = []
        for idx in range(3):
            c = CodeChunk(repository_id=repo_id, file_path="multi.py", chunk_hash=f"mh_{idx}", content=f"chunk {idx}", source_type="code")
            db.add(c)
            db.flush()
            chunks.append(c)
        db.add(FileVectorVersion(repository_id=repo_id, repo_generation=gen, source_type="code", file_path="multi.py", file_sync_version=4))
        db.commit()
        chunk_info = [(c.id, c.chunk_hash) for c in chunks]
    finally:
        db.close()

    # All 3 chunks pass Steps 1-5 (current incarnation!) but carry sync_version=9 > 4
    for cid, chash in chunk_info:
        await store.upsert_points([_make_point(repo_id=repo_id, gen=gen, cid=cid, file_path="multi.py", chunk_hash=chash, sync_version=9)])

    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    with caplog.at_level(logging.INFO):
        res1 = await reconciler.reconcile_repository(repo_id)

    assert res1["version_ahead_bumped"] == 1  # incremented at most once for multi.py
    assert res1["repairs_enqueued"] == 1
    assert any("qdrant_version_ahead_inconsistency" in r.message for r in caplog.records)

    db = SessionMaker()
    try:
        ver_row = db.query(FileVectorVersion).filter(FileVectorVersion.repository_id == repo_id, FileVectorVersion.file_path == "multi.py").one()
        assert ver_row.file_sync_version == 5
        pending_ops = db.query(VectorSyncOutbox).filter(VectorSyncOutbox.repository_id == repo_id, VectorSyncOutbox.status == OUTBOX_STATUS_PENDING).all()
        assert len(pending_ops) == 1
        assert pending_ops[0].sync_version == 5
    finally:
        db.close()

    # Repeated reconciliation BEFORE OutboxDrainWorker finishes must NOT bump 5 -> 6!
    res2 = await reconciler.reconcile_repository(repo_id)
    assert res2["version_ahead_bumped"] == 0
    assert res2["repairs_enqueued"] == 0

    # Also test `_commit_repairs` directly when active repair already exists -> logs pending_repair & skips
    caplog.clear()
    with caplog.at_level(logging.INFO):
        direct_res = reconciler._commit_repairs(
            repository_id=repo_id,
            repo_generation=gen,
            repair_files=set(),
            version_ahead_files={"multi.py"},
        )
    assert direct_res["version_ahead_bumped"] == 0
    assert direct_res["version_ahead_skipped_pending"] == 1
    assert any("qdrant_version_ahead_pending_repair" in r.message for r in caplog.records)

    # Drain repair -> Qdrant now holds sync_version=5 -> next reconcile is clean no-op
    worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=_FakeMiniLMEmbedder())
    assert (await worker.drain_once())["succeeded"] == 1
    res3 = await reconciler.reconcile_repository(repo_id)
    assert res3["points_deleted"] == 0
    assert res3["repairs_enqueued"] == 0
    assert res3["version_ahead_bumped"] == 0


# ==============================================================================
# 4. Remaining Anomaly Classes & Pass 3 Unknown-Gen Purge
# ==============================================================================


async def test_all_anomaly_classes_and_pass3_unknown_generation_sweep(isolated_reconcile_db):
    _eng, SessionMaker = isolated_reconcile_db
    store = _ScrollableMemoryVectorStore()

    db = SessionMaker()
    try:
        repo = _seed_repo(db, github_id=204)
        repo_id = repo.id
        gen = repo.vector_generation

        specs = [
            ("healthy.py", "h_ok", 3, True),
            ("behind.py", "h_behind", 3, True),
            ("missing_sv.py", "h_nosv", 2, True),
            ("bad_emb_ver.py", "h_emb", 1, True),
            ("missing_vec.py", "h_miss", 1, True),
            ("bad_uuid.py", "h_uuid", 1, True),
        ]
        created: dict[str, int] = {}
        for fp, chash, sv, _ in specs:
            c = CodeChunk(repository_id=repo_id, file_path=fp, chunk_hash=chash, content=fp, source_type="code")
            db.add(c)
            db.flush()
            db.add(FileVectorVersion(repository_id=repo_id, repo_generation=gen, source_type="code", file_path=fp, file_sync_version=sv))
            created[fp] = c.id
        db.commit()
    finally:
        db.close()

    await store.upsert_points(
        [
            # Healthy (==)
            _make_point(repo_id=repo_id, gen=gen, cid=created["healthy.py"], file_path="healthy.py", chunk_hash="h_ok", sync_version=3),
            # Behind (<)
            _make_point(repo_id=repo_id, gen=gen, cid=created["behind.py"], file_path="behind.py", chunk_hash="h_behind", sync_version=1),
            # Invalid/missing sync_version
            VectorPoint(
                id=build_qdrant_point_id(gen, "code", created["missing_sv.py"], "h_nosv"),
                vector=[0.5] + [0.0] * 383,
                payload={
                    "sqlite_chunk_id": created["missing_sv.py"],
                    "repository_id": repo_id,
                    "repo_generation": gen,
                    "source_type": "code",
                    "file_path": "missing_sv.py",
                    "chunk_hash": "h_nosv",
                    "embedding_version": settings.QDRANT_COLLECTION_VERSION,
                },
            ),
            # Stale embedding_version
            _make_point(repo_id=repo_id, gen=gen, cid=created["bad_emb_ver.py"], file_path="bad_emb_ver.py", chunk_hash="h_emb", sync_version=1, embedding_version="old-v0"),
            # Invalid deterministic UUID5 (legacy numeric string or wrong UUID)
            _make_point(repo_id=repo_id, gen=gen, cid=created["bad_uuid.py"], file_path="bad_uuid.py", chunk_hash="h_uuid", sync_version=1, point_id="99999999-9999-4999-8999-999999999999"),
            # Foreign generation on same repo_id
            _make_point(repo_id=repo_id, gen="old-deleted-gen", cid=created["healthy.py"], file_path="healthy.py", chunk_hash="h_ok", sync_version=1),
            # Unknown repo absent from SQLite repositories
            _make_point(repo_id=8888, gen="ghost-gen", cid=1, file_path="ghost.py", chunk_hash="hg", sync_version=1),
        ]
    )

    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    summary = await reconciler.reconcile_all()
    repo_res = summary["repositories"][repo_id]

    assert repo_res["repairs_enqueued"] == 5  # behind, missing_sv, bad_emb_ver, missing_vec, bad_uuid
    assert summary["pass3"]["unknown_generations_purged"] == 1
    assert await store.count_points(repository_id=8888, repo_generation="ghost-gen") == 0
    assert await store.count_points(repository_id=repo_id, repo_generation="old-deleted-gen") == 0

    # Drain all repairs -> healthy.py stayed intact, all 5 repaired -> next reconcile 0/0
    worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=_FakeMiniLMEmbedder())
    assert (await worker.drain_once(batch_limit=20))["succeeded"] == 5

    verify_res = await reconciler.reconcile_repository(repo_id)
    assert verify_res["repairs_enqueued"] == 0
    assert verify_res["points_deleted"] == 0
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 6


# ==============================================================================
# 5. Overflow `needs_reconcile=True` Recovery + Resumable Backfill CLI
# ==============================================================================


async def test_overflow_flag_recovery_and_resumable_backfill_cli(
    monkeypatch, isolated_reconcile_db
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "VECTOR_OUTBOX_MAX_PENDING", 2)
    _eng, SessionMaker = isolated_reconcile_db
    store = _ScrollableMemoryVectorStore()
    embedder = _FakeMiniLMEmbedder()

    db = SessionMaker()
    try:
        repo = _seed_repo(db, github_id=205)
        repo_id = repo.id
        gen = repo.vector_generation

        # Create 3 code chunks (with spoofed 128D 'all-MiniLM-L6-v2' label!) + 1 issue chunk
        c1 = CodeChunk(repository_id=repo_id, file_path="f1.py", chunk_hash="h1", content="code 1", source_type="code", embedding_provider="local", embedding_model="all-MiniLM-L6-v2", embedding_dim=128)
        c2 = CodeChunk(repository_id=repo_id, file_path="f2.py", chunk_hash="h2", content="code 2", source_type="code", embedding_provider="local", embedding_model="all-MiniLM-L6-v2", embedding_dim=128)
        c3 = CodeChunk(repository_id=repo_id, file_path="f3.py", chunk_hash="h3", content="code 3", source_type="code", embedding_provider="local", embedding_model="all-MiniLM-L6-v2", embedding_dim=128)
        issue_c = CodeChunk(repository_id=repo_id, file_path="issue/1", chunk_hash="hi", content="issue body", source_type="issue", embedding_provider="local", embedding_dim=128)
        db.add_all([c1, c2, c3, issue_c])
        db.flush()
        c1_id = c1.id

        # Trigger outbox overflow -> needs_reconcile=True
        enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="f1.py")
        enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="f2.py")
        overflow_op = enqueue_file_upsert(db, repository_id=repo_id, repo_generation=gen, file_path="f3.py")
        assert overflow_op is None
        db.commit()
    finally:
        db.close()

    # Reconcile flagged repo -> clears flag & queues all 3 files -> drain converges Qdrant
    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    flagged_res = await reconciler.reconcile_all(only_flagged=True)
    assert flagged_res["repositories"][repo_id]["repairs_enqueued"] == 3

    worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=embedder)
    assert (await worker.drain_once())["succeeded"] == 3
    assert await store.count_points(repository_id=repo_id, repo_generation=gen) == 3

    db = SessionMaker()
    try:
        flag = db.query(RepositoryReconcileFlag).filter(RepositoryReconcileFlag.repository_id == repo_id).one()
        assert flag.needs_reconcile is False
    finally:
        db.close()

    # Now clear Qdrant and verify resumable backfill (`resume_after_id=c1_id` -> upserts c2, c3; full run -> all 3 code chunks, 0 issue chunks)
    store.points.clear()
    partial_bf = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        repository_id=repo_id,
        batch_size=1,
        resume_after_id=c1_id,
        run_reconcile=False,
    )
    assert partial_bf["chunks_upserted"] == 2  # c2, c3 only

    # Full resumable backfill + reconcile repairs c1 as well; ignores issue chunk completely!
    full_bf = await run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=embedder,
        repository_id=repo_id,
        batch_size=2,
        resume_after_id=0,
        run_reconcile=True,
    )
    assert full_bf["chunks_upserted"] == 3  # spoofed 128D 'all-MiniLM-L6-v2' rows were still backfilled!
    assert await store.count_points(repository_id=repo_id, repo_generation=gen, source_type="code") == 3
    assert await store.count_points(repository_id=repo_id, repo_generation=gen, source_type="issue") == 0
