import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import create_engine, inspect, text

from app.database import migrate_user_ownership
from app.models.code_diff import CodeDiff
from app.models.commit import Commit
from app.models.ingestion_job import IngestionJob
from app.models.pull_request import PullRequest
from app.models.repository import Repository
from app.services.github_client import GitHubAPIError, GitHubRateLimitError
from app.services.ingestion_service import IngestionService


def _create_repo_and_pr(
    db_session,
    user_id: int,
    *,
    pr_number: int = 42,
    github_pr_id: int = 900042,
    updated_at: datetime | None = None,
    diff_sync_status: str | None = None,
    diffs_synced_at: datetime | None = None,
    diff_sync_error: str | None = None,
):
    repo = Repository(
        user_id=user_id,
        github_repo_id=880000 + pr_number,
        full_name=f"octo/repo-{pr_number}",
        name=f"repo-{pr_number}",
        owner="octo",
        html_url=f"https://github.com/octo/repo-{pr_number}",
    )
    db_session.add(repo)
    db_session.flush()

    now_utc = updated_at or datetime.now(timezone.utc)
    pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=github_pr_id,
        pr_number=pr_number,
        title=f"PR #{pr_number}: Improve synchronization",
        body="Fixes #10",
        state="open",
        author="dev-octo",
        html_url=f"https://github.com/octo/repo-{pr_number}/pull/{pr_number}",
        created_at=now_utc - timedelta(hours=2),
        updated_at=now_utc,
        diff_sync_status=diff_sync_status,
        diffs_synced_at=diffs_synced_at,
        diff_sync_error=diff_sync_error,
    )
    db_session.add(pr)
    db_session.commit()
    db_session.refresh(repo)
    db_session.refresh(pr)
    return repo, pr


def _gh_commit(sha: str, message: str, ts: str = "2026-01-10T10:00:00Z") -> dict:
    return {
        "sha": sha,
        "html_url": f"https://github.com/octo/repo/commit/{sha}",
        "commit": {
            "message": message,
            "author": {
                "name": "Octo Dev",
                "email": "octo@example.com",
                "date": ts,
            },
        },
        "author": {"login": "dev-octo"},
    }


def _gh_file(filename: str, patch: str, status: str = "modified", additions: int = 3, deletions: int = 1) -> dict:
    return {
        "filename": filename,
        "status": status,
        "additions": additions,
        "deletions": deletions,
        "changes": additions + deletions,
        "patch": patch,
        "raw_url": f"https://github.com/octo/repo/raw/main/{filename}",
        "sha": f"blob_{filename}",
    }


def test_rem07_normal_pr_synchronization(client, db_session, test_user, auth_headers):
    repo, pr = _create_repo_and_pr(db_session, test_user.id, pr_number=101, github_pr_id=910101)

    commits_payload = [
        _gh_commit("sha_norm_1", "feat: add validator", "2026-01-10T10:00:00Z"),
        _gh_commit("sha_norm_2", "test: add unit coverage", "2026-01-10T11:00:00Z"),
    ]
    files_payload = [
        _gh_file("app/validator.py", "@@ -1,2 +1,4 @@\n+def validate():\n+    return True", additions=2, deletions=0),
        _gh_file("tests/test_val.py", "@@ -1,1 +1,3 @@\n+assert validate()", additions=2, deletions=0),
    ]

    with patch("app.services.github_client.GitHubClient.get_pull_request_commits", new=AsyncMock(return_value=commits_payload)), \
         patch("app.services.github_client.GitHubClient.get_pull_request_files", new=AsyncMock(return_value=files_payload)):
        resp = client.get(f"/api/pulls/{pr.id}/changes", headers=auth_headers)

    assert resp.status_code == 200
    body = resp.json()
    assert body["pr_id"] == pr.id
    assert body["total_commits"] == 2
    assert body["total_files_changed"] == 2
    assert body["diff_sync_status"] == "complete"
    assert body["diffs_synced_at"] is not None
    assert body["diff_sync_error"] is None
    assert [c["sha"] for c in body["commits"]] == ["sha_norm_1", "sha_norm_2"]
    assert [f["filename"] for f in body["files"]] == ["app/validator.py", "tests/test_val.py"]


def test_rem07_force_push_reconciles_stale_commits_and_diffs(client, db_session, test_user, auth_headers):
    repo, pr = _create_repo_and_pr(db_session, test_user.id, pr_number=102, github_pr_id=910102)

    initial_commits = [
        _gh_commit("sha_before_1", "wip commit 1", "2026-01-10T09:00:00Z"),
        _gh_commit("sha_before_2", "wip commit 2", "2026-01-10T09:30:00Z"),
    ]
    initial_files = [
        _gh_file("removed_after_force_push.py", "@@ -0,0 +1,2 @@\n+old_code = 1", status="added", additions=1, deletions=0),
        _gh_file("kept.py", "@@ -1,1 +1,2 @@\n+old_line = True", additions=1, deletions=0),
    ]

    with patch("app.services.github_client.GitHubClient.get_pull_request_commits", new=AsyncMock(return_value=initial_commits)), \
         patch("app.services.github_client.GitHubClient.get_pull_request_files", new=AsyncMock(return_value=initial_files)):
        r1 = client.post(f"/api/pulls/{pr.id}/sync-diffs", headers=auth_headers)
    assert r1.status_code == 200
    assert r1.json()["total_commits"] == 2
    assert r1.json()["total_files_changed"] == 2

    # Force-push replaces history and modifies changed files
    force_pushed_commits = [
        _gh_commit("sha_after_force", "clean squashed commit", "2026-01-10T12:00:00Z"),
    ]
    force_pushed_files = [
        _gh_file("kept.py", "@@ -1,1 +1,2 @@\n+new_line = True", additions=1, deletions=0),
        _gh_file("brand_new.py", "@@ -0,0 +1,2 @@\n+clean = True", status="added", additions=1, deletions=0),
    ]

    with patch("app.services.github_client.GitHubClient.get_pull_request_commits", new=AsyncMock(return_value=force_pushed_commits)), \
         patch("app.services.github_client.GitHubClient.get_pull_request_files", new=AsyncMock(return_value=force_pushed_files)):
        r2 = client.post(f"/api/pulls/{pr.id}/sync-diffs", headers=auth_headers)

    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["diff_sync_status"] == "complete"
    assert [c["sha"] for c in b2["commits"]] == ["sha_after_force"]
    assert [f["filename"] for f in b2["files"]] == ["brand_new.py", "kept.py"]
    kept = next(f for f in b2["files"] if f["filename"] == "kept.py")
    assert "new_line = True" in (kept["diff_content"] or "")

    db_commits = db_session.query(Commit).filter(Commit.pull_request_id == pr.id).all()
    db_diffs = db_session.query(CodeDiff).filter(CodeDiff.pull_request_id == pr.id).all()
    assert [c.sha for c in db_commits] == ["sha_after_force"]
    assert sorted(d.filename for d in db_diffs) == ["brand_new.py", "kept.py"]


def test_rem07_rebase_prunes_removed_commits(client, db_session, test_user, auth_headers):
    repo, pr = _create_repo_and_pr(db_session, test_user.id, pr_number=103, github_pr_id=910103)

    base_time = datetime(2026, 1, 10, 8, 0, tzinfo=timezone.utc)
    for idx, sha in enumerate(["rebase_old_1", "rebase_old_2", "rebase_old_3"]):
        db_session.add(
            Commit(
                repository_id=repo.id,
                pull_request_id=pr.id,
                sha=sha,
                message=f"old {sha}",
                author_name="dev",
                committed_at=base_time + timedelta(minutes=idx),
            )
        )
    db_session.add(
        CodeDiff(
            repository_id=repo.id,
            pull_request_id=pr.id,
            filename="main.py",
            status="modified",
            additions=1,
            deletions=0,
            changes_count=1,
            diff_content="@@ -1 +1 @@\n+x = 1",
        )
    )
    pr.diff_sync_status = "stale"
    db_session.commit()

    rebased_commits = [
        _gh_commit("rebase_kept_1", "rebased commit 1", "2026-01-10T13:00:00Z"),
    ]
    rebased_files = [
        _gh_file("main.py", "@@ -1 +1 @@\n+x = 1", additions=1, deletions=0),
    ]

    with patch("app.services.github_client.GitHubClient.get_pull_request_commits", new=AsyncMock(return_value=rebased_commits)), \
         patch("app.services.github_client.GitHubClient.get_pull_request_files", new=AsyncMock(return_value=rebased_files)):
        resp = client.get(f"/api/pulls/{pr.id}/changes", headers=auth_headers)

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_commits"] == 1
    assert [c["sha"] for c in data["commits"]] == ["rebase_kept_1"]

    # Confirm offline subsequent fetch without sync preserves clean single commit
    offline = client.get(f"/api/pulls/{pr.id}/changes?auto_sync=false", headers=auth_headers)
    assert offline.status_code == 200
    assert [c["sha"] for c in offline.json()["commits"]] == ["rebase_kept_1"]


@pytest.mark.asyncio
async def test_rem07_partial_github_failure_atomic_and_blocks_incomplete_analysis(
    client, db_session, test_user, auth_headers
):
    repo, pr = _create_repo_and_pr(db_session, test_user.id, pr_number=104, github_pr_id=910104)

    # Pre-seed prior valid sync data
    db_session.add(
        Commit(
            repository_id=repo.id,
            pull_request_id=pr.id,
            sha="prior_good_sha",
            message="prior commit",
            author_name="dev",
            committed_at=datetime(2026, 1, 9, 12, 0, tzinfo=timezone.utc),
        )
    )
    db_session.add(
        CodeDiff(
            repository_id=repo.id,
            pull_request_id=pr.id,
            filename="prior.py",
            status="modified",
            additions=2,
            deletions=0,
            changes_count=2,
            diff_content="@@ -1 +1 @@\n+good = True",
        )
    )
    pr.diff_sync_status = "complete"
    pr.diffs_synced_at = datetime(2026, 1, 9, 12, 5, tzinfo=timezone.utc)
    db_session.commit()

    # 1. Explicit sync-diffs fails atomically when /files errors (commits must NOT overwrite prior rows)
    with patch(
        "app.services.github_client.GitHubClient.get_pull_request_commits",
        new=AsyncMock(return_value=[_gh_commit("transient_new_sha", "should rollback")]),
    ), patch(
        "app.services.github_client.GitHubClient.get_pull_request_files",
        new=AsyncMock(side_effect=GitHubRateLimitError("Rate limit exceeded")),
    ):
        err_resp = client.post(f"/api/pulls/{pr.id}/sync-diffs", headers=auth_headers)

    assert err_resp.status_code == 429
    db_session.expire_all()
    commits_after = db_session.query(Commit).filter(Commit.pull_request_id == pr.id).all()
    diffs_after = db_session.query(CodeDiff).filter(CodeDiff.pull_request_id == pr.id).all()
    assert [c.sha for c in commits_after] == ["prior_good_sha"]
    assert [d.filename for d in diffs_after] == ["prior.py"]

    # 2. Best-effort sync (raise_on_error=False) records partial status if one endpoint fails
    ing = IngestionService()
    ing.github_client.get_pull_request_commits = AsyncMock(
        side_effect=GitHubAPIError("upstream commits error", status_code=502)
    )
    ing.github_client.get_pull_request_files = AsyncMock(
        return_value=[_gh_file("partial_only.py", "@@ -1 +1 @@\n+part = 1", additions=1, deletions=0)]
    )
    c_count, d_count = await ing.ingest_pull_request_diffs(db_session, repo, pr, raise_on_error=False)
    assert (c_count, d_count) == (0, 1)

    db_session.refresh(pr)
    assert pr.diff_sync_status == "partial"
    assert pr.diff_sync_error is not None

    # /changes?auto_sync=false exposes partial state cleanly
    changes_resp = client.get(f"/api/pulls/{pr.id}/changes?auto_sync=false", headers=auth_headers)
    assert changes_resp.status_code == 200
    assert changes_resp.json()["diff_sync_status"] == "partial"

    # /analyze?auto_sync=false must refuse incomplete PR sync with 409 Conflict
    blocked_resp = client.post(f"/api/pulls/{pr.id}/analyze?auto_sync=false", headers=auth_headers)
    assert blocked_resp.status_code == 409

    # 3. Best-effort sync where BOTH endpoints fail marks 'failed'
    ing.github_client.get_pull_request_files = AsyncMock(
        side_effect=GitHubAPIError("upstream files error", status_code=502)
    )
    c_fail, d_fail = await ing.ingest_pull_request_diffs(db_session, repo, pr, raise_on_error=False)
    assert (c_fail, d_fail) == (0, 0)
    db_session.refresh(pr)
    assert pr.diff_sync_status == "failed"


def test_rem07_retry_after_interrupted_sync_converges_cleanly(client, db_session, test_user, auth_headers):
    repo, pr = _create_repo_and_pr(
        db_session,
        test_user.id,
        pr_number=105,
        github_pr_id=910105,
        diff_sync_status="failed",
        diff_sync_error="Previous timeout",
    )

    recovery_commits = [_gh_commit("sha_recovered", "fix: recovered commit")]
    recovery_files = [_gh_file("recovered.py", "@@ -1 +1 @@\n+ok = True", additions=1, deletions=0)]

    with patch("app.services.github_client.GitHubClient.get_pull_request_commits", new=AsyncMock(return_value=recovery_commits)), \
         patch("app.services.github_client.GitHubClient.get_pull_request_files", new=AsyncMock(return_value=recovery_files)):
        resp = client.get(f"/api/pulls/{pr.id}/changes", headers=auth_headers)

    assert resp.status_code == 200
    body = resp.json()
    assert body["diff_sync_status"] == "complete"
    assert body["diff_sync_error"] is None
    assert body["diffs_synced_at"] is not None
    assert [c["sha"] for c in body["commits"]] == ["sha_recovered"]
    assert [f["filename"] for f in body["files"]] == ["recovered.py"]


@pytest.mark.asyncio
async def test_rem07_ai_diff_analysis_uses_latest_synced_data_after_pr_update(
    client, db_session, test_user, auth_headers
):
    t1 = datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 10, 14, 0, tzinfo=timezone.utc)
    repo, pr = _create_repo_and_pr(
        db_session,
        test_user.id,
        pr_number=106,
        github_pr_id=910106,
        updated_at=t1,
        diff_sync_status="complete",
        diffs_synced_at=t1 + timedelta(minutes=1),
    )

    # Initial cached state: old commit + old file
    db_session.add(
        Commit(
            repository_id=repo.id,
            pull_request_id=pr.id,
            sha="old_stale_sha",
            message="old commit",
            author_name="dev",
            committed_at=t1,
        )
    )
    db_session.add(
        CodeDiff(
            repository_id=repo.id,
            pull_request_id=pr.id,
            filename="stale_only.py",
            status="modified",
            additions=1,
            deletions=0,
            changes_count=1,
            diff_content="@@ -1 +1 @@\n+stale = 1",
        )
    )
    db_session.commit()

    # Run a full repo sync that observes PR updated_at moved to T2 -> must mark PR 'stale'
    job = IngestionJob(
        user_id=test_user.id,
        repository_id=repo.id,
        repository_name=repo.full_name,
        status="pending",
    )
    db_session.add(job)
    db_session.commit()
    db_session.refresh(job)

    mock_gh = MagicMock()
    mock_gh.token = None
    mock_gh.get_repository = AsyncMock(
        return_value={
            "id": repo.github_repo_id,
            "full_name": repo.full_name,
            "name": repo.name,
            "owner": {"login": repo.owner},
            "description": "test",
            "html_url": repo.html_url,
            "language": "Python",
            "stargazers_count": 1,
            "forks_count": 0,
            "open_issues_count": 0,
            "default_branch": "main",
        }
    )
    mock_gh.get_issues = AsyncMock(return_value=[])
    mock_gh.get_pull_requests = AsyncMock(
        return_value=[
            {
                "id": pr.github_pr_id,
                "number": pr.pr_number,
                "title": pr.title,
                "body": pr.body,
                "state": "open",
                "user": {"login": "dev-octo"},
                "html_url": pr.html_url,
                "diff_url": f"{pr.html_url}.diff",
                "labels": [],
                "created_at": (t1 - timedelta(hours=2)).isoformat(),
                "updated_at": t2.isoformat(),
                "merged_at": None,
                "closed_at": None,
            }
        ]
    )
    # Fail enrichment gracefully so stale flag stays visible & is tested end-to-end by /analyze
    mock_gh.get_pull_request_commits = AsyncMock(side_effect=GitHubAPIError("defer", status_code=503))
    mock_gh.get_pull_request_files = AsyncMock(side_effect=GitHubAPIError("defer", status_code=503))
    mock_gh.aclose = AsyncMock()

    ing = IngestionService(github_client=mock_gh)
    rag_mock = MagicMock()
    rag_mock.index_repository_issues_and_prs = AsyncMock()

    mock_session_factory = MagicMock(return_value=db_session)
    with patch("app.services.ingestion_service.SessionLocal", mock_session_factory), \
         patch("app.services.rag_service.RAGService", return_value=rag_mock), \
         patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", new=AsyncMock()):
        # Prevent run_ingestion_job from closing the pytest db_session
        orig_close = db_session.close
        db_session.close = lambda: None
        try:
            await ing.run_ingestion_job(job.id, auto_index_code=False)
        finally:
            db_session.close = orig_close

    db_session.refresh(pr)
    assert pr.diff_sync_status in ("stale", "failed")

    # Now mock GitHub returning fresh force-pushed commit + diff and spy on LLM prompt
    fresh_commits = [_gh_commit("new_fresh_sha", "fix: security patch", ts=t2.isoformat())]
    fresh_files = [
        _gh_file(
            "fresh_security_fix.py",
            "@@ -1,2 +1,4 @@\n+def verify_token_safely():\n+    return True",
            additions=2,
            deletions=0,
        )
    ]

    llm_response_dict = {
        "summary": "Verified fresh security patch in fresh_security_fix.py.",
        "risk_level": "low",
        "risk_rationale": "Single focused fix verified.",
        "changed_components": ["fresh_security_fix.py"],
        "confirmed_findings": [
            {
                "severity": "low",
                "category": "security",
                "file_path": "fresh_security_fix.py",
                "line_start": 1,
                "line_end": 2,
                "side": "after",
                "code_quote": "def verify_token_safely():",
                "title": "Token check updated",
                "explanation": "Looked clean in latest diff.",
                "recommendation": "Keep coverage.",
            }
        ],
        "improvement_suggestions": [],
        "unknowns": [],
    }
    llm_response_payload = json.dumps(llm_response_dict)

    llm_mock = MagicMock()
    llm_mock.generate = AsyncMock(
        return_value=MagicMock(
            content=llm_response_payload,
            parsed_json=llm_response_dict,
            provider="gemini",
            model="gemini-2.5-flash",
            provider_failover=False,
            fallback_used=False,
        )
    )

    with patch("app.services.github_client.GitHubClient.get_pull_request_commits", new=AsyncMock(return_value=fresh_commits)), \
         patch("app.services.github_client.GitHubClient.get_pull_request_files", new=AsyncMock(return_value=fresh_files)), \
         patch("app.services.pr_analysis_service.LLMService", return_value=llm_mock):
        analyze_resp = client.post(f"/api/pulls/{pr.id}/analyze", headers=auth_headers)

    assert analyze_resp.status_code == 200
    analyzed = analyze_resp.json()
    assert analyzed["cached"] is False
    assert "fresh_security_fix.py" in analyzed["summary"]

    assert llm_mock.generate.await_count == 1
    sent_prompt = llm_mock.generate.await_args.kwargs.get("prompt") or llm_mock.generate.await_args.args[0]
    assert "fresh_security_fix.py" in sent_prompt
    assert "new_fre" in sent_prompt
    assert "stale_only.py" not in sent_prompt
    assert "old_sta" not in sent_prompt


def test_rem07_duplicate_prevention_and_scratch_migration(client, db_session, test_user, auth_headers, tmp_path):
    repo, pr = _create_repo_and_pr(db_session, test_user.id, pr_number=107, github_pr_id=910107)

    # Pre-seed duplicate Commit & CodeDiff rows
    now = datetime.now(timezone.utc)
    for _ in range(2):
        db_session.add(
            Commit(
                repository_id=repo.id,
                pull_request_id=pr.id,
                sha="dup_sha_1",
                message="dup commit",
                author_name="dev",
                committed_at=now,
            )
        )
        db_session.add(
            CodeDiff(
                repository_id=repo.id,
                pull_request_id=pr.id,
                filename="dup_file.py",
                status="modified",
                additions=1,
                deletions=0,
                changes_count=1,
                diff_content="@@ -1 +1 @@\n+a = 1",
            )
        )
    db_session.commit()

    # GitHub also includes repeated sha / filename items
    commits_with_dup = [
        _gh_commit("dup_sha_1", "latest commit msg"),
        _gh_commit("dup_sha_1", "duplicate item ignored"),
    ]
    files_with_dup = [
        _gh_file("dup_file.py", "@@ -1 +1 @@\n+a = 2"),
        _gh_file("dup_file.py", "@@ -1 +1 @@\n+a = 999"),
    ]

    with patch("app.services.github_client.GitHubClient.get_pull_request_commits", new=AsyncMock(return_value=commits_with_dup)), \
         patch("app.services.github_client.GitHubClient.get_pull_request_files", new=AsyncMock(return_value=files_with_dup)):
        resp = client.post(f"/api/pulls/{pr.id}/sync-diffs", headers=auth_headers)

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_commits"] == 1
    assert body["total_files_changed"] == 1
    assert db_session.query(Commit).filter(Commit.pull_request_id == pr.id).count() == 1
    assert db_session.query(CodeDiff).filter(CodeDiff.pull_request_id == pr.id).count() == 1
    assert body["commits"][0]["message"] == "latest commit msg"
    assert "+a = 2" in (body["files"][0]["diff_content"] or "")

    # Verify idempotent scratch SQLite migration for pre-REM-07 pull_requests schema
    scratch_db = tmp_path / "scratch_rem07.db"
    scratch_engine = create_engine(f"sqlite:///{scratch_db}", connect_args={"check_same_thread": False})
    try:
        with scratch_engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE users (
                        id INTEGER PRIMARY KEY,
                        email TEXT,
                        username TEXT
                    )
                    """
                )
            )
            conn.execute(
                text(
                    """
                    CREATE TABLE repositories (
                        id INTEGER PRIMARY KEY,
                        user_id INTEGER,
                        github_repo_id BIGINT,
                        full_name TEXT
                    )
                    """
                )
            )
            conn.execute(
                text(
                    """
                    CREATE TABLE pull_requests (
                        id INTEGER PRIMARY KEY,
                        repository_id INTEGER NOT NULL,
                        github_id BIGINT NOT NULL,
                        pr_number INTEGER NOT NULL,
                        title TEXT NOT NULL,
                        state TEXT NOT NULL
                    )
                    """
                )
            )
        migrate_user_ownership(scratch_engine)
        migrate_user_ownership(scratch_engine)

        cols = {c["name"] for c in inspect(scratch_engine).get_columns("pull_requests")}
        assert {"diff_sync_status", "diffs_synced_at", "diff_sync_error"}.issubset(cols)
        with scratch_engine.connect() as conn:
            assert conn.execute(text("PRAGMA integrity_check")).fetchall() == [("ok",)]
    finally:
        scratch_engine.dispose()
