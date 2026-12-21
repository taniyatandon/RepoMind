import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.database import (
    _ensure_architecture_tables,
    _ensure_batch_triage_tables,
    _ensure_code_index_status_columns,
)
from app.main import app
from app.models.architecture import ArchitectureSnapshot
from app.models.batch_triage_job import BatchTriageJob
from app.models.code_index_status import CodeIndexStatus
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.models.user import User
from app.routers import analysis as analysis_router
from app.services.architecture.snapshot_service import (
    STALE_ANALYZING_SECONDS,
    ArchitectureAnalysisConflictError,
    _recover_stale_analyzing_snapshots,
    analyze_repository_architecture,
)
from app.services.code_indexing_service import (
    _BACKGROUND_INDEX_TASKS,
    STALE_CODE_INDEXING_SECONDS,
    CodeIndexingConflictError,
    CodeIndexingService,
)
from app.services.ingestion_service import recover_interrupted_jobs
from app.services.triage_service import TriageService


def _seed_repo_and_issues(db_session, user_id: int, full_name: str, gh_repo_id: int, count: int = 3):
    repo = Repository(
        user_id=user_id,
        github_repo_id=gh_repo_id,
        full_name=full_name,
        name=full_name.split("/")[-1],
        owner=full_name.split("/")[0],
        html_url=f"https://github.com/{full_name}",
    )
    db_session.add(repo)
    db_session.flush()
    issues = []
    for i in range(1, count + 1):
        iss = Issue(
            repository_id=repo.id,
            github_issue_id=gh_repo_id * 100 + i,
            issue_number=i,
            title=f"Issue {i} for {full_name}",
            body=f"Detailed bug description {i}",
            state="open",
            labels=[],
            html_url=f"https://github.com/{full_name}/issues/{i}",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        db_session.add(iss)
        issues.append(iss)
    db_session.commit()
    for iss in issues:
        db_session.refresh(iss)
    return repo, issues


@pytest.mark.asyncio
async def test_batch_triage_job_persists_across_restarts_and_avoids_duplicates(
    client, auth_headers, db_session, test_user
):
    """
    REM-05:
    - Background batch triage stores progress in DB (`batch_triage_jobs`) rather than process-local dict.
    - Completed status survives simulated backend restart / fresh TestClient session.
    - Re-running with `only_unanalyzed=True` skips already-completed issues without duplicate triage calls.
    """
    repo, issues = _seed_repo_and_issues(db_session, test_user.id, "acme/rem05-persist", 9001, count=2)

    analyzed_ids: list[int] = []
    orig_diagnose = TriageService.diagnose_issue

    async def _spy_diagnose(self, issue, db):
        analyzed_ids.append(issue.id)
        return await orig_diagnose(self, issue, db)

    with patch.object(TriageService, "diagnose_issue", _spy_diagnose):
        start_res = client.post(
            f"/api/repositories/{repo.id}/triage-all?background=true",
            headers=auth_headers,
        )
        assert start_res.status_code == 202
        start_body = start_res.json()
        assert start_body["status"] == "running"
        assert start_body["total_candidates"] == 2

        # Allow background asyncio task to finish
        for _ in range(40):
            await asyncio.sleep(0.05)
            row = (
                db_session.query(BatchTriageJob)
                .filter(BatchTriageJob.repository_id == repo.id)
                .order_by(BatchTriageJob.id.desc())
                .first()
            )
            db_session.expire_all()
            if row and row.status == "completed":
                break

    assert analyzed_ids == [issues[1].id, issues[0].id] or set(analyzed_ids) == {issues[0].id, issues[1].id}

    # Simulated restart: query status using a fresh TestClient (zero in-process triage cache)
    analysis_router._ACTIVE_BATCH_TRIAGE_JOB_IDS.clear()
    with TestClient(app) as fresh_client:
        status_res = fresh_client.get(f"/api/repositories/{repo.id}/triage-status", headers=auth_headers)
    assert status_res.status_code == 200
    status_body = status_res.json()
    assert status_body["status"] == "completed"
    assert status_body["total_analyzed"] == 2
    assert status_body["processed"] == 2

    # Second run skips already-triaged issues cleanly
    analyzed_ids.clear()
    res_again = client.post(
        f"/api/repositories/{repo.id}/triage-all?background=true",
        headers=auth_headers,
    )
    assert res_again.status_code == 200
    assert res_again.json()["status"] == "completed"
    assert res_again.json()["skipped_count"] == 2
    assert analyzed_ids == []


def test_batch_triage_concurrent_duplicate_prevention_and_db_uniqueness(
    client, auth_headers, db_session, test_user
):
    """
    REM-05:
    - Concurrent background triage for same repo returns 409 Conflict from DB state even when in-process sets are empty.
    - Partial unique index `uq_batch_triage_jobs_active_repo` enforces single running job at the DB layer.
    - Stale abandoned running jobs older than timeout are safely reclaimed.
    """
    repo, _ = _seed_repo_and_issues(db_session, test_user.id, "acme/rem05-conflict", 9002, count=1)

    now = datetime.now(timezone.utc)
    running_job = BatchTriageJob(
        repository_id=repo.id,
        status="running",
        total_candidates=3,
        processed=1,
        total_analyzed=1,
        skipped_count=0,
        failed_count=0,
        message="Running on another worker",
        started_at=now,
        heartbeat_at=now,
    )
    db_session.add(running_job)
    db_session.commit()

    # In-process active set is empty (simulating another worker holding the lock)
    analysis_router._ACTIVE_BATCH_TRIAGE_JOB_IDS.clear()
    conflict_res = client.post(
        f"/api/repositories/{repo.id}/triage-all?background=true",
        headers=auth_headers,
    )
    assert conflict_res.status_code == 409

    # DB partial unique index rejects a second concurrent running row directly
    second_running = BatchTriageJob(
        repository_id=repo.id,
        status="running",
        total_candidates=1,
        started_at=now,
        heartbeat_at=now,
    )
    db_session.add(second_running)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Simulate stale timeout -> reclaimed cleanly so a new job can run
    running_job.heartbeat_at = now - timedelta(minutes=analysis_router.STALE_BATCH_TRIAGE_MINUTES + 2)
    db_session.commit()

    status_after_stale = client.get(f"/api/repositories/{repo.id}/triage-status", headers=auth_headers)
    assert status_after_stale.status_code == 200
    assert status_after_stale.json()["status"] == "failed"
    assert "timeout" in (status_after_stale.json()["error"] or "").lower()


@pytest.mark.asyncio
async def test_interrupted_batch_triage_recovery_and_retry_preserves_completed(
    client, auth_headers, db_session, test_user
):
    """
    REM-05:
    - Startup `recover_interrupted_jobs` marks abandoned running `BatchTriageJob` failed
      while protecting live `_ACTIVE_BATCH_TRIAGE_JOB_IDS` and preserving already-completed `IssueAnalysis` rows.
    - Retrying background triage skips already-completed issues and processes remaining ones cleanly.
    """
    repo_crash, issues_crash = _seed_repo_and_issues(
        db_session, test_user.id, "acme/rem05-crash", 9003, count=2
    )
    repo_live, _ = _seed_repo_and_issues(
        db_session, test_user.id, "acme/rem05-live", 9004, count=1
    )

    # First issue was already triaged before crash
    done_analysis = IssueAnalysis(
        issue_id=issues_crash[0].id,
        category="bug",
        priority="P2_MEDIUM",
        confidence=0.9,
        model_version=TriageService.MODEL_VERSION,
        source_content_digest=TriageService.issue_content_digest(issues_crash[0].title, issues_crash[0].body),
        repository_index_status="not_indexed",
        repository_indexed_at=None,
    )
    db_session.add(done_analysis)

    crashed_job = BatchTriageJob(
        repository_id=repo_crash.id,
        status="running",
        total_candidates=2,
        processed=1,
        total_analyzed=1,
        message="In progress before restart",
    )
    live_job = BatchTriageJob(
        repository_id=repo_live.id,
        status="running",
        total_candidates=1,
        processed=0,
        total_analyzed=0,
        message="Currently active task",
    )
    db_session.add_all([crashed_job, live_job])
    db_session.commit()
    db_session.refresh(crashed_job)
    db_session.refresh(live_job)

    analysis_router._ACTIVE_BATCH_TRIAGE_JOB_IDS.add(live_job.id)
    try:
        stats = recover_interrupted_jobs(db_session)
    finally:
        analysis_router._ACTIVE_BATCH_TRIAGE_JOB_IDS.discard(live_job.id)

    assert stats["batch_triage_jobs_recovered"] == 1
    db_session.refresh(crashed_job)
    db_session.refresh(live_job)
    assert crashed_job.status == "failed"
    assert "server restart" in (crashed_job.error or "").lower()
    assert live_job.status == "running"

    # Existing analysis preserved; retrying processes ONLY issue #2
    assert db_session.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issues_crash[0].id).count() == 1
    retried_ids: list[int] = []
    orig_diagnose = TriageService.diagnose_issue

    async def _spy_retry(self, issue, db):
        retried_ids.append(issue.id)
        return await orig_diagnose(self, issue, db)

    with patch.object(TriageService, "diagnose_issue", _spy_retry):
        retry_res = client.post(
            f"/api/repositories/{repo_crash.id}/triage-all?background=true",
            headers=auth_headers,
        )
        assert retry_res.status_code == 202
        for _ in range(40):
            await asyncio.sleep(0.05)
            latest = (
                db_session.query(BatchTriageJob)
                .filter(BatchTriageJob.repository_id == repo_crash.id)
                .order_by(BatchTriageJob.id.desc())
                .first()
            )
            db_session.expire_all()
            if latest and latest.status == "completed":
                break

    assert retried_ids == [issues_crash[1].id]


@pytest.mark.asyncio
async def test_db_backed_code_indexing_and_architecture_locks_across_workers(
    db_session, test_user
):
    """
    REM-05:
    - CodeIndexingService coordinates locks purely via DB (`CodeIndexStatus`) and reclaims stale heartbeats.
    - ArchitectureSnapshot enforces cross-worker single active `analyzing`/`pending` row via DB + partial unique index.
    """
    repo, _ = _seed_repo_and_issues(db_session, test_user.id, "acme/rem05-locks", 9005, count=1)

    # 1. DB-backed CodeIndexStatus conflict & stale heartbeat reclamation
    now = datetime.now(timezone.utc)
    idx_rec = CodeIndexStatus(
        repository_id=repo.id,
        status="indexing",
        started_at=now,
        heartbeat_at=now,
    )
    db_session.add(idx_rec)
    db_session.commit()

    indexer = CodeIndexingService()
    _, queued = indexer.enqueue_repository_indexing(db_session, repo.id)
    assert queued is False
    with pytest.raises(CodeIndexingConflictError):
        await indexer.index_repository_code(db_session, repo)

    # Active local asyncio task protects CodeIndexStatus during recover_interrupted_jobs
    gate = asyncio.Event()

    async def _hold():
        await gate.wait()

    live_task = asyncio.create_task(_hold())
    _BACKGROUND_INDEX_TASKS[repo.id] = live_task
    try:
        rec_active = recover_interrupted_jobs(db_session)
        assert rec_active["index_jobs_recovered"] == 0
    finally:
        gate.set()
        await live_task
        _BACKGROUND_INDEX_TASKS.pop(repo.id, None)

    # Stale indexing heartbeat reclaims cleanly
    idx_rec.heartbeat_at = now - timedelta(seconds=STALE_CODE_INDEXING_SECONDS + 30)
    db_session.commit()
    reclaimed_rec, queued_after_stale = indexer.enqueue_repository_indexing(db_session, repo.id)
    assert queued_after_stale is True
    assert reclaimed_rec.status == "pending"

    # 2. ArchitectureSnapshot DB partial unique index + heartbeat protection
    snap_a = ArchitectureSnapshot(
        repository_id=repo.id,
        version=1,
        status="analyzing",
        coverage_summary={"progress": {"stage": "downloading_files", "updated_at": now.isoformat()}},
        created_at=now - timedelta(seconds=STALE_ANALYZING_SECONDS + 100),
    )
    db_session.add(snap_a)
    db_session.commit()

    # Recent `progress.updated_at` keeps snapshot active even if `created_at` is older than STALE_ANALYZING_SECONDS
    assert _recover_stale_analyzing_snapshots(db_session, repo.id) is True
    with pytest.raises(ArchitectureAnalysisConflictError):
        await analyze_repository_architecture(db_session, repo, force_refresh=True)

    # DB partial unique index prevents second concurrent pending/analyzing snapshot
    snap_b = ArchitectureSnapshot(repository_id=repo.id, version=2, status="pending")
    db_session.add(snap_b)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_rem05_scratch_db_migrations_and_integrity(tmp_path):
    """
    REM-05:
    Tests additive migrations (_ensure_code_index_status_columns, _ensure_batch_triage_tables,
    _ensure_architecture_tables) idempotently on an isolated scratch SQLite DB without modifying repomind.db.
    """
    scratch_db = tmp_path / "rem05_scratch_mig.db"
    eng = create_engine(f"sqlite:///{scratch_db}", connect_args={"check_same_thread": False})
    try:
        with eng.begin() as conn:
            conn.execute(text("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    username VARCHAR(100),
                    password_hash VARCHAR(255) NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT 1,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """))
            conn.execute(text("""
                CREATE TABLE repositories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                    github_repo_id INTEGER NOT NULL,
                    full_name VARCHAR(255) NOT NULL,
                    name VARCHAR(255) NOT NULL,
                    owner VARCHAR(255) NOT NULL,
                    html_url VARCHAR(500) NOT NULL,
                    open_issues_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """))
            conn.execute(text("""
                CREATE TABLE code_index_statuses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repository_id INTEGER NOT NULL UNIQUE REFERENCES repositories(id) ON DELETE CASCADE,
                    status VARCHAR(30) NOT NULL DEFAULT 'not_indexed',
                    total_files INTEGER NOT NULL DEFAULT 0,
                    indexed_chunks INTEGER NOT NULL DEFAULT 0,
                    commit_sha VARCHAR(40),
                    last_indexed_at TIMESTAMP,
                    error_message TEXT
                )
            """))
            conn.execute(text("INSERT INTO users (email, password_hash) VALUES ('u@example.com', 'h')"))
            conn.execute(text(
                "INSERT INTO repositories (user_id, github_repo_id, full_name, name, owner, html_url) "
                "VALUES (1, 42, 'octo/app', 'app', 'octo', 'https://github.com/octo/app')"
            ))
            conn.execute(text(
                "INSERT INTO code_index_statuses (repository_id, status, total_files, indexed_chunks) "
                "VALUES (1, 'indexed', 12, 30)"
            ))

            # Run migrations twice to verify idempotency and preservation of existing rows
            for _ in range(2):
                _ensure_code_index_status_columns(conn)
                _ensure_batch_triage_tables(conn)
                _ensure_architecture_tables(conn)

            integrity = conn.execute(text("PRAGMA integrity_check")).fetchall()
            assert integrity == [("ok",)]
            idx_cols = {c["name"] for c in inspect(conn).get_columns("code_index_statuses")}
            assert {"started_at", "heartbeat_at"}.issubset(idx_cols)
            assert "batch_triage_jobs" in inspect(conn).get_table_names()

            snap_indexes = {idx["name"] for idx in inspect(conn).get_indexes("architecture_snapshots")}
            triage_indexes = {idx["name"] for idx in inspect(conn).get_indexes("batch_triage_jobs")}
            assert "uq_arch_snapshots_active_repo" in snap_indexes
            assert "uq_batch_triage_jobs_active_repo" in triage_indexes

            preserved = conn.execute(
                text("SELECT status, total_files, indexed_chunks FROM code_index_statuses WHERE repository_id = 1")
            ).fetchone()
            assert tuple(preserved) == ("indexed", 12, 30)
    finally:
        eng.dispose()
