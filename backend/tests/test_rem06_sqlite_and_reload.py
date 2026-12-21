from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import sqlite3
import time
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import (
    Base,
    configure_sqlite_engine,
    get_db,
    is_in_memory_sqlite,
    migrate_user_ownership,
)
from app.models.batch_triage_job import BatchTriageJob
from app.models.repository import Repository
from app.models.user import User


def _load_run_backend_module():
    root_runner = Path(__file__).resolve().parents[2] / "run_backend.py"
    spec = importlib.util.spec_from_file_location("repomind_run_backend", str(root_runner))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scratch_sqlite_enables_wal_and_pragmas_safely(tmp_path):
    """Verify file-backed SQLite enables WAL, busy_timeout=5000, foreign_keys=ON, and skips WAL on :memory:."""
    db_file = tmp_path / "wal_check.db"
    eng = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 5.0},
        pool_pre_ping=True,
    )
    configure_sqlite_engine(eng)
    try:
        with eng.connect() as conn:
            assert str(conn.execute(text("PRAGMA journal_mode")).scalar()).lower() == "wal"
            assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
            assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 5000
            assert conn.execute(text("PRAGMA synchronous")).scalar() == 1  # NORMAL
            assert conn.execute(text("PRAGMA temp_store")).scalar() == 2  # MEMORY
    finally:
        eng.dispose()

    mem_eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    assert is_in_memory_sqlite(mem_eng) is True
    configure_sqlite_engine(mem_eng, enable_wal=True)
    try:
        with mem_eng.connect() as conn:
            assert str(conn.execute(text("PRAGMA journal_mode")).scalar()).lower() == "memory"
            assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
            assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 5000
    finally:
        mem_eng.dispose()


def test_wal_concurrent_readers_and_writers_on_scratch_db(tmp_path):
    """Verify concurrent reads and serialized writes succeed smoothly in WAL mode."""
    db_file = tmp_path / "wal_concurrent.db"
    eng = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 5.0},
        pool_pre_ping=True,
    )
    configure_sqlite_engine(eng)
    Base.metadata.create_all(bind=eng)
    SessionLocalScratch = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    try:
        seed_db = SessionLocalScratch()
        try:
            u = User(email="wal_user@example.com", username="wal", password_hash="h", is_active=True)
            seed_db.add(u)
            seed_db.flush()
            repo = Repository(
                user_id=u.id,
                github_repo_id=50001,
                full_name="acme/wal-concurrent",
                name="wal-concurrent",
                owner="acme",
                html_url="https://github.com/acme/wal-concurrent",
            )
            seed_db.add(repo)
            seed_db.commit()
            repo_id = repo.id
        finally:
            seed_db.close()

        def _writer(worker_idx: int) -> int:
            s = SessionLocalScratch()
            try:
                job = BatchTriageJob(
                    repository_id=repo_id,
                    status="completed",
                    total_candidates=1,
                    processed=1,
                    total_analyzed=1,
                    message=f"writer-{worker_idx}",
                )
                s.add(job)
                s.commit()
                return job.id
            finally:
                s.close()

        def _reader(_: int) -> int:
            s = SessionLocalScratch()
            try:
                return s.query(BatchTriageJob).filter(BatchTriageJob.repository_id == repo_id).count()
            finally:
                s.close()

        with ThreadPoolExecutor(max_workers=6) as pool:
            write_futs = [pool.submit(_writer, i) for i in range(10)]
            read_futs = [pool.submit(_reader, i) for i in range(20)]
            written_ids = [f.result() for f in write_futs]
            read_counts = [f.result() for f in read_futs]

        assert len(set(written_ids)) == 10
        assert all(isinstance(c, int) and c >= 0 for c in read_counts)

        check_db = SessionLocalScratch()
        try:
            assert check_db.query(BatchTriageJob).filter(BatchTriageJob.repository_id == repo_id).count() == 10
            assert check_db.execute(text("PRAGMA integrity_check")).fetchall() == [("ok",)]
        finally:
            check_db.close()
    finally:
        eng.dispose()


def test_sqlite_busy_timeout_honored_during_lock_contention(tmp_path):
    """Verify PRAGMA busy_timeout waits before failing on contended write locks."""
    db_file = tmp_path / "busy_wait.db"
    eng = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 0.1},
    )
    configure_sqlite_engine(eng, enable_wal=True, busy_timeout_ms=250)
    try:
        with eng.begin() as conn:
            conn.execute(text("CREATE TABLE lock_test (id INTEGER PRIMARY KEY, val TEXT)"))

        raw_holder = sqlite3.connect(str(db_file), timeout=0.05, isolation_level=None)
        try:
            raw_holder.execute("BEGIN IMMEDIATE")
            raw_holder.execute("INSERT INTO lock_test (val) VALUES ('held')")

            t0 = time.perf_counter()
            with pytest.raises(OperationalError) as exc_info:
                with eng.begin() as conn2:
                    conn2.execute(text("INSERT INTO lock_test (val) VALUES ('contended')"))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert "locked" in str(exc_info.value).lower()
            assert elapsed_ms >= 200.0  # Honored 250ms busy_timeout rather than failing immediately
        finally:
            raw_holder.execute("ROLLBACK")
            raw_holder.close()
    finally:
        eng.dispose()


def test_get_db_session_cleanup_on_success_and_error(tmp_path):
    """Verify get_db closes sessions on both normal exit and unhandled exception."""
    closed_flags: list[bool] = []

    class _TrackedSession:
        def close(self):
            closed_flags.append(True)

    with patch("app.database.SessionLocal", return_value=_TrackedSession()):
        gen = get_db()
        _ = next(gen)
        with pytest.raises(StopIteration):
            next(gen)
        assert len(closed_flags) == 1

        gen_err = get_db()
        _ = next(gen_err)
        with pytest.raises(RuntimeError):
            gen_err.throw(RuntimeError("boom"))
        assert len(closed_flags) == 2


@pytest.mark.asyncio
async def test_startup_shutdown_lifespan_with_scratch_wal_and_rem05_recovery(tmp_path):
    """
    Verify FastAPI lifespan runs migrations, REM-05 interrupted-job recovery, and
    cleanly disposes file-backed SQLite pools on shutdown without touching repomind.db.
    """
    import app.main as app_main

    scratch_db = tmp_path / "lifespan_wal.db"
    scratch_engine = create_engine(
        f"sqlite:///{scratch_db}",
        connect_args={"check_same_thread": False, "timeout": 5.0},
        pool_pre_ping=True,
    )
    configure_sqlite_engine(scratch_engine)
    ScratchSession = sessionmaker(autocommit=False, autoflush=False, bind=scratch_engine)

    try:
        Base.metadata.create_all(bind=scratch_engine)
        seed = ScratchSession()
        try:
            u = User(email="life@example.com", username="life", password_hash="h", is_active=True)
            seed.add(u)
            seed.flush()
            repo = Repository(
                user_id=u.id,
                github_repo_id=60001,
                full_name="acme/lifespan-wal",
                name="lifespan-wal",
                owner="acme",
                html_url="https://github.com/acme/lifespan-wal",
            )
            seed.add(repo)
            seed.flush()
            orphaned_triage = BatchTriageJob(
                repository_id=repo.id,
                status="running",
                total_candidates=4,
                processed=2,
                total_analyzed=2,
                message="Running before shutdown",
            )
            seed.add(orphaned_triage)
            seed.commit()
            job_id = orphaned_triage.id
        finally:
            seed.close()

        dispose_calls: list[str] = []
        orig_dispose = scratch_engine.dispose

        def _spy_dispose():
            dispose_calls.append("disposed")
            orig_dispose()

        with (
            patch.object(app_main, "engine", scratch_engine),
            patch.object(app_main, "SessionLocal", ScratchSession),
            patch.object(app_main, "migrate_user_ownership", lambda: migrate_user_ownership(scratch_engine)),
            patch.object(app_main.settings, "QDRANT_ENABLED", False),
            patch.object(scratch_engine, "dispose", _spy_dispose),
        ):
            async with app_main.lifespan(app_main.app):
                with scratch_engine.connect() as conn:
                    assert str(conn.execute(text("PRAGMA journal_mode")).scalar()).lower() == "wal"

        assert dispose_calls == ["disposed"]

        verify_db = ScratchSession()
        try:
            recovered = verify_db.query(BatchTriageJob).filter(BatchTriageJob.id == job_id).first()
            assert recovered is not None
            assert recovered.status == "failed"
            assert "server restart" in (recovered.error or "").lower()
            assert recovered.total_analyzed == 2
            assert verify_db.execute(text("PRAGMA integrity_check")).fetchall() == [("ok",)]
        finally:
            verify_db.close()
    finally:
        scratch_engine.dispose()


def test_run_backend_disables_reload_by_default_and_scopes_opt_in_reload():
    """Verify run_backend.py defaults to reload=False and scopes reload dirs/excludes when explicitly requested."""
    mod = _load_run_backend_module()

    default_cfg = mod.build_uvicorn_config(argv=[], env={})
    assert default_cfg["reload"] is False
    assert default_cfg["workers"] == 1
    assert default_cfg["host"] == "127.0.0.1"
    assert default_cfg["port"] == 8000

    cli_reload_cfg = mod.build_uvicorn_config(argv=["--reload"], env={})
    assert cli_reload_cfg["reload"] is True
    assert "workers" not in cli_reload_cfg
    assert any(p.endswith("app") for p in cli_reload_cfg["reload_dirs"])
    assert "*.db-*" in cli_reload_cfg["reload_excludes"]
    assert "backups/*" in cli_reload_cfg["reload_excludes"]

    env_reload_cfg = mod.build_uvicorn_config(argv=[], env={"REPOMIND_RELOAD": "true"})
    assert env_reload_cfg["reload"] is True
