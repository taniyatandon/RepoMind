from datetime import datetime, timedelta, timezone
import json
from unittest.mock import AsyncMock, patch
import pytest

from app.models.code_diff import CodeDiff
from app.models.code_index_status import CodeIndexStatus
from app.models.commit import Commit
from app.models.pull_request import PullRequest
from app.models.pull_request_analysis import PullRequestAnalysis
from app.models.repository import Repository
from app.models.user import User
from app.security import create_access_token, get_password_hash
from app.services.github_client import GitHubRateLimitError
from app.services.ingestion_service import recover_interrupted_jobs
from app.services.llm_service import LLMResponse
from app.services.pr_analysis_service import (
    MAX_LLM_REQUEST_CHARS,
    PRAnalysisConflictError,
    PRAnalysisService,
    parse_diff_hunks,
)


def _seed_pr_with_diffs(db_session, user_id: int, pr_number: int = 101):
    repo = Repository(
        user_id=user_id,
        github_repo_id=710000 + pr_number,
        full_name=f"acme/pr-review-{pr_number}",
        name=f"pr-review-{pr_number}",
        owner="acme",
        html_url=f"https://github.com/acme/pr-review-{pr_number}",
    )
    db_session.add(repo)
    db_session.flush()

    now = datetime.now(timezone.utc)
    pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=810000 + pr_number,
        pr_number=pr_number,
        title="Harden JWT token verification and remove legacy helper",
        body="Fixes #12 by rejecting blank tokens.",
        state="open",
        is_merged=False,
        author="alice",
        labels=[{"name": "security"}],
        html_url=f"https://github.com/acme/pr-review-{pr_number}/pull/{pr_number}",
        created_at=now,
        updated_at=now,
    )
    db_session.add(pr)
    db_session.flush()

    commit = Commit(
        repository_id=repo.id,
        pull_request_id=pr.id,
        sha="abc1234567890abcdef1234567890abcdef12345",
        message="Reject blank JWT tokens cleanly",
        author_name="alice",
        committed_at=now,
    )
    patch_auth = (
        "@@ -10,4 +10,5 @@ def verify_token(token: str):\n"
        " def verify_token(token: str):\n"
        "-    return decode_legacy(token)\n"
        "+    if not token or not token.strip():\n"
        "+        raise ValueError('Blank token')\n"
        "+    return decode_modern(token)\n"
    )
    diff_auth = CodeDiff(
        repository_id=repo.id,
        pull_request_id=pr.id,
        commit_sha=commit.sha,
        filename="app/auth.py",
        status="modified",
        additions=3,
        deletions=1,
        changes_count=4,
        diff_content=patch_auth,
    )
    db_session.add_all([commit, diff_auth])
    db_session.commit()
    return repo, pr, diff_auth


def test_parse_diff_hunks_tracks_before_and_after_lines():
    patch_text = (
        "@@ -10,4 +10,5 @@\n"
        " def verify_token(token: str):\n"
        "-    return decode_legacy(token)\n"
        "+    if not token or not token.strip():\n"
        "+        raise ValueError('Blank token')\n"
        "+    return decode_modern(token)\n"
    )
    parsed = parse_diff_hunks("app/auth.py", patch_text)
    assert parsed.before_lines[11] == "    return decode_legacy(token)"
    assert 11 in parsed.deleted_lines
    assert parsed.after_lines[11] == "    if not token or not token.strip():"
    assert parsed.after_lines[12] == "        raise ValueError('Blank token')"
    assert 11 in parsed.added_lines
    assert 12 in parsed.added_lines


def test_pr_analysis_auth_ownership_and_read_only_get(client, auth_headers, db_session, test_user):
    _, pr, _ = _seed_pr_with_diffs(db_session, test_user.id, pr_number=201)

    # Unauthenticated -> 401
    assert client.get(f"/api/pulls/{pr.id}/analysis").status_code == 401
    assert client.post(f"/api/pulls/{pr.id}/analyze").status_code == 401

    # Another user -> 404
    other = User(
        email="other-pr@example.com",
        username="otherpr",
        password_hash=get_password_hash("StrongPassword123!"),
        is_active=True,
    )
    db_session.add(other)
    db_session.commit()
    other_headers = {
        "Authorization": f"Bearer {create_access_token({'sub': other.email, 'user_id': other.id})}"
    }
    assert client.get(f"/api/pulls/{pr.id}/analysis", headers=other_headers).status_code == 404
    assert client.post(f"/api/pulls/{pr.id}/analyze", headers=other_headers).status_code == 404

    # Read-only GET when not analyzed returns 404 and NEVER calls LLM or GitHub
    with patch("app.services.llm_service.LLMService.generate", AsyncMock()) as mock_llm:
        get_res = client.get(f"/api/pulls/{pr.id}/analysis", headers=auth_headers)
    assert get_res.status_code == 404
    assert mock_llm.await_count == 0


def test_pr_analyze_grounds_lines_separates_findings_and_caches(
    client, auth_headers, db_session, test_user
):
    _, pr, diff_auth = _seed_pr_with_diffs(db_session, test_user.id, pr_number=202)

    llm_payload = {
        "summary": "Updates verify_token to reject blank tokens cleanly.",
        "risk_level": "high",
        "risk_rationale": "Auth token decoding changed from legacy to modern decoder.",
        "changed_components": ["app/auth.py"],
        "confirmed_findings": [
            {
                "severity": "high",
                "category": "bug",
                "file_path": "app/auth.py",
                "line_start": 12,
                "line_end": 12,
                "side": "after",
                "code_quote": "raise ValueError('Blank token')",
                "title": "ValueError instead of HTTP 401",
                "explanation": "Raising ValueError may trigger 500 instead of 401 unless caught.",
                "recommendation": "Raise HTTPException(status_code=401).",
            },
            {
                "severity": "medium",
                "category": "breaking_change",
                "file_path": "app/auth.py",
                "line_start": 999,
                "line_end": 999,
                "side": "before",
                "code_quote": "return decode_legacy(token)",
                "title": "Removed legacy decoder call",
                "explanation": "Legacy tokens previously decoded here are rejected.",
            },
            {
                "severity": "critical",
                "category": "security",
                "file_path": "nonexistent/hallucinated.py",
                "line_start": 5,
                "title": "Fabricated finding",
                "explanation": "Should be stripped by grounding validator.",
            },
            {
                "severity": "low",
                "category": "correctness",
                "file_path": "app/auth.py",
                "line_start": 500,
                "side": "after",
                "code_quote": "totally nonexistent code line",
                "title": "Out-of-range line without match clears line numbers",
                "explanation": "Line 500 is not in hunk.",
            },
        ],
        "improvement_suggestions": [
            {
                "severity": "low",
                "category": "testing",
                "file_path": "app/auth.py",
                "line_start": 11,
                "line_end": 11,
                "side": "after",
                "title": "Add whitespace token unit test",
                "explanation": "Add unit test verifying blank token handling.",
            }
        ],
        "unknowns": ["Caller error handler for ValueError was not shown in diff."],
    }

    mock_gen = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps(llm_payload),
            parsed_json=llm_payload,
            provider="gemini",
            model="gemini-3.5-flash-lite",
        )
    )

    with patch("app.services.llm_service.LLMService.generate", mock_gen):
        res1 = client.post(f"/api/pulls/{pr.id}/analyze", headers=auth_headers)
        assert res1.status_code == 200
        d1 = res1.json()
        assert d1["cached"] is False
        assert d1["risk_level"] == "high"
        assert d1["llm_provider"] == "gemini"

        # Fabricated file dropped; 3 real-file findings remain
        titles = [f["title"] for f in d1["findings"]]
        assert "Fabricated finding" not in titles
        assert len(d1["findings"]) == 3

        # Direct match preserved
        f_exact = d1["findings"][0]
        assert f_exact["line_start"] == 12
        assert f_exact["side"] == "after"
        assert f_exact["verified_anchor"] is True

        # Wrong line 999 snapped cleanly via exact code_quote on before side (L11)
        f_snapped = d1["findings"][1]
        assert f_snapped["line_start"] == 11
        assert f_snapped["side"] == "before"
        assert f_snapped["verified_anchor"] is True

        # Unmatched line 500 & fabricated quote cleared cleanly
        f_unmatched = d1["findings"][2]
        assert f_unmatched["line_start"] is None
        assert f_unmatched["code_quote"] is None
        assert f_unmatched["verified_anchor"] is False

        # Confirmed vs improvement suggestions separated
        assert len(d1["suggestions"]) == 1
        assert d1["suggestions"][0]["title"] == "Add whitespace token unit test"

        # 2nd POST with unchanged diff uses cache -> 0 extra LLM calls
        res2 = client.post(f"/api/pulls/{pr.id}/analyze", headers=auth_headers)
        assert res2.status_code == 200
        assert res2.json()["cached"] is True
        assert mock_gen.await_count == 1

        # Read-only GET returns persisted review -> still 0 extra LLM calls
        get_res = client.get(f"/api/pulls/{pr.id}/analysis", headers=auth_headers)
        assert get_res.status_code == 200
        assert get_res.json()["summary"] == d1["summary"]
        assert mock_gen.await_count == 1

        # ?force=true bypasses cache
        res_force = client.post(f"/api/pulls/{pr.id}/analyze?force=true", headers=auth_headers)
        assert res_force.status_code == 200
        assert res_force.json()["cached"] is False
        assert mock_gen.await_count == 2

        # Modifying diff_content invalidates digest cache automatically
        diff_auth.diff_content += "+    audit_log(token)\n"
        db_session.commit()
        res_invalid = client.post(f"/api/pulls/{pr.id}/analyze", headers=auth_headers)
        assert res_invalid.status_code == 200
        assert res_invalid.json()["cached"] is False
        assert mock_gen.await_count == 3


def test_large_pr_binary_deleted_lockfile_and_prompt_limit_enforcement(
    client, auth_headers, db_session, test_user
):
    repo, pr, _ = _seed_pr_with_diffs(db_session, test_user.id, pr_number=203)

    # Add binary, deleted, lockfile, and oversized multi-file diffs (>25k chars total)
    binary_diff = CodeDiff(
        repository_id=repo.id,
        pull_request_id=pr.id,
        filename="assets/logo.png",
        status="added",
        additions=0,
        deletions=0,
        diff_content=None,
    )
    deleted_diff = CodeDiff(
        repository_id=repo.id,
        pull_request_id=pr.id,
        filename="legacy/old_module.py",
        status="removed",
        additions=0,
        deletions=20,
        diff_content="@@ -1,3 +0,0 @@\n-def old_helper():\n-    return 1\n",
    )
    lock_diff = CodeDiff(
        repository_id=repo.id,
        pull_request_id=pr.id,
        filename="frontend/package-lock.json",
        status="modified",
        additions=500,
        deletions=200,
        diff_content="@@ -1,2 +1,2 @@\n-old\n+new\n" * 100,
    )
    huge_lines = "\n".join(f"+val_{i} = {i}  # padding line" for i in range(600))
    huge_diff = CodeDiff(
        repository_id=repo.id,
        pull_request_id=pr.id,
        filename="backend/large_service.py",
        status="modified",
        additions=600,
        deletions=0,
        diff_content=f"@@ -1,1 +1,601 @@\n def run():\n{huge_lines}\n",
    )
    db_session.add_all([binary_diff, deleted_diff, lock_diff, huge_diff])
    db_session.commit()

    captured_lengths: list[int] = []

    async def fake_generate(*, prompt: str, system_prompt: str | None = None, **kwargs):
        total = len(prompt or "") + len(system_prompt or "")
        captured_lengths.append(total)
        assert total <= MAX_LLM_REQUEST_CHARS
        payload = {
            "summary": "Reviewed partial PR changes.",
            "risk_level": "medium",
            "risk_rationale": "Large diff inspected within budget.",
            "confirmed_findings": [],
            "improvement_suggestions": [],
            "unknowns": [],
        }
        return LLMResponse(
            content=json.dumps(payload),
            parsed_json=payload,
            provider="gemini",
            model="gemini-3.5-flash-lite",
        )

    with patch("app.services.llm_service.LLMService.generate", side_effect=fake_generate):
        res = client.post(f"/api/pulls/{pr.id}/analyze", headers=auth_headers)

    assert res.status_code == 200
    assert len(captured_lengths) >= 1
    assert all(n <= MAX_LLM_REQUEST_CHARS for n in captured_lengths)

    cov = res.json()["coverage"]
    assert cov["is_partial_coverage"] is True
    assert "assets/logo.png" in cov["binary_or_unavailable_files"]
    assert "legacy/old_module.py" in cov["deleted_files"]
    assert "frontend/package-lock.json" in cov["skipped_files"]
    assert "backend/large_service.py" in cov["partial_files"]
    assert "partial" in res.json()["summary"].lower()
    assert any("partial diff coverage" in u.lower() for u in res.json()["unknowns"])


def test_db_backed_concurrency_lock_background_job_and_restart_recovery(
    client, auth_headers, db_session, test_user
):
    _, pr, _ = _seed_pr_with_diffs(db_session, test_user.id, pr_number=204)

    # DB-backed lock blocks concurrent trigger even without any in-memory set
    locked = PRAnalysisService.claim_analysis_lock(db_session, pr.id)
    assert locked.status == "running"

    with pytest.raises(PRAnalysisConflictError):
        PRAnalysisService.claim_analysis_lock(db_session, pr.id)

    conflict_res = client.post(f"/api/pulls/{pr.id}/analyze", headers=auth_headers)
    assert conflict_res.status_code == 409

    # Restart recovery resets interrupted 'running' PR analysis rows to 'failed' and unlocks
    rec = recover_interrupted_jobs(db_session)
    assert rec["pr_analyses_recovered"] == 1
    db_session.refresh(locked)
    assert locked.status == "failed"
    assert "restart" in (locked.error_message or "").lower()

    # Background analysis now returns 202 Accepted and completes asynchronously
    payload = {
        "summary": "Background review complete.",
        "risk_level": "low",
        "risk_rationale": "Clean error check.",
        "confirmed_findings": [],
        "improvement_suggestions": [],
        "unknowns": [],
    }
    mock_gen = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps(payload),
            parsed_json=payload,
            provider="gemini",
            model="gemini-3.5-flash-lite",
        )
    )
    from sqlalchemy.orm import sessionmaker
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    with (
        patch("app.routers.pull_requests.SessionLocal", TestSession),
        patch("app.services.llm_service.LLMService.generate", mock_gen),
    ):
        bg_res = client.post(f"/api/pulls/{pr.id}/analyze?background=true", headers=auth_headers)
        assert bg_res.status_code == 202
        assert bg_res.json()["status"] == "running"

        # Poll /analysis-status cleanly
        import time
        final_status = None
        for _ in range(40):
            db_session.expire_all()
            st = client.get(f"/api/pulls/{pr.id}/analysis-status", headers=auth_headers)
            assert st.status_code == 200
            final_status = st.json()
            if final_status["status"] == "completed":
                break
            time.sleep(0.05)

    assert final_status is not None
    assert final_status["status"] == "completed"
    read_after = client.get(f"/api/pulls/{pr.id}/analysis", headers=auth_headers)
    assert read_after.status_code == 200
    assert read_after.json()["summary"] == "Background review complete."


def test_pr_analyze_propagates_github_rate_limit_when_no_diffs_cached(
    client, auth_headers, db_session, test_user
):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=719999,
        full_name="acme/pr-ratelimit",
        name="pr-ratelimit",
        owner="acme",
        html_url="https://github.com/acme/pr-ratelimit",
    )
    db_session.add(repo)
    db_session.flush()
    pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=819999,
        pr_number=55,
        title="PR needing diff sync",
        state="open",
        is_merged=False,
        labels=[],
        html_url="https://github.com/acme/pr-ratelimit/pull/55",
    )
    db_session.add(pr)
    db_session.commit()

    with patch(
        "app.services.github_client.GitHubClient.get_pull_request_commits",
        AsyncMock(side_effect=GitHubRateLimitError("GitHub API rate limit exceeded", status_code=403)),
    ):
        res = client.post(f"/api/pulls/{pr.id}/analyze", headers=auth_headers)

    assert res.status_code == 429
    assert "rate limit" in res.json()["detail"].lower()
