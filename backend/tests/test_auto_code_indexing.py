import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.ingestion_job import IngestionJob
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.repository import Repository
from app.models.user import User
from app.security import create_access_token, get_password_hash
from app.services.code_indexing_service import (
    CodeIndexingConflictError,
    CodeIndexingService,
    schedule_background_indexing,
    wait_for_background_indexing,
)
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.github_client import GitHubClient, GitHubRateLimitError
from app.services.ingestion_service import IngestionService, recover_interrupted_jobs


def _build_mock_github_client(
    *,
    repo_id: int = 445566,
    full_name: str = "acme/shop-cart",
    files: dict[str, str] | None = None,
    tree_error: Exception | None = None,
) -> MagicMock:
    owner, repo = full_name.split("/", 1)
    file_map = files or {
        "src/cart.js": (
            "export function addToCart(state, item) {\n"
            "  const items = [...state.items, item];\n"
            "  return { ...state, items };\n"
            "}\n"
        ),
        "src/App.js": (
            "import { addToCart } from './cart';\n"
            "export function App() { return addToCart({ items: [] }, { id: 1 }); }\n"
        ),
    }

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.token = None
    mock_client.get_repository = AsyncMock(
        return_value={
            "id": repo_id,
            "full_name": full_name,
            "name": repo,
            "owner": {"login": owner},
            "description": "Shopping cart sample app",
            "html_url": f"https://github.com/{full_name}",
            "language": "JavaScript",
            "stargazers_count": 42,
            "forks_count": 7,
            "open_issues_count": 1,
        }
    )
    mock_client.get_issues = AsyncMock(
        return_value=[
            {
                "id": 9101,
                "number": 1,
                "title": "Cart state not persisting",
                "body": "Items disappear on reload",
                "state": "open",
                "user": {"login": "alice"},
                "labels": [{"name": "bug", "color": "d73a4a"}],
                "comments": 2,
                "html_url": f"https://github.com/{full_name}/issues/1",
                "created_at": "2026-01-10T10:00:00Z",
                "updated_at": "2026-01-11T10:00:00Z",
                "closed_at": None,
            }
        ]
    )
    mock_client.get_pull_requests = AsyncMock(
        return_value=[
            {
                "id": 9201,
                "number": 2,
                "title": "Add Redux cart reducer",
                "body": "Implements shopping cart state management",
                "state": "open",
                "user": {"login": "bob"},
                "labels": [],
                "html_url": f"https://github.com/{full_name}/pull/2",
                "diff_url": f"https://github.com/{full_name}/pull/2.diff",
                "created_at": "2026-01-12T10:00:00Z",
                "updated_at": "2026-01-13T10:00:00Z",
                "closed_at": None,
                "merged_at": None,
            }
        ]
    )
    mock_client.get_pull_request_commits = AsyncMock(return_value=[])
    mock_client.get_pull_request_files = AsyncMock(return_value=[])

    if tree_error is not None:
        mock_client.get_repository_tree_with_metadata = AsyncMock(side_effect=tree_error)
    else:
        mock_client.get_repository_tree_with_metadata = AsyncMock(
            return_value={
                "tree": [
                    {"path": path, "type": "blob", "size": len(content), "sha": f"sha-{idx}"}
                    for idx, (path, content) in enumerate(file_map.items(), 1)
                ],
                "truncated": False,
                "branch": "main",
            }
        )

    async def _get_file(_owner: str, _repo: str, path: str, **_kwargs):
        return file_map[path]

    mock_client.get_file_content = AsyncMock(side_effect=_get_file)
    return mock_client


def test_import_endpoint_returns_202_immediately_and_schedules_auto_indexing(client, auth_headers):
    """Importing a repository does not block on indexing and enqueues run_ingestion_job with auto_index_code=True."""
    mock_run = AsyncMock()
    with patch("app.routers.repositories.IngestionService.run_ingestion_job", mock_run):
        res = client.post(
            "/api/repositories",
            headers=auth_headers,
            json={"repo_url_or_name": "acme/shop-cart"},
        )

    assert res.status_code == 202
    body = res.json()
    assert body["status"] == "pending"
    assert body["repository_name"] == "acme/shop-cart"
    assert mock_run.await_count == 1
    assert mock_run.await_args.kwargs.get("auto_index_code") is True


def test_sync_endpoint_does_not_trigger_auto_code_indexing(client, auth_headers, db_session, test_user):
    """Ordinary issue/PR synchronization passes auto_index_code=False to avoid duplicate re-indexing."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=445567,
        full_name="acme/already-indexed",
        name="already-indexed",
        owner="acme",
        html_url="https://github.com/acme/already-indexed",
    )
    db_session.add(repo)
    db_session.flush()
    db_session.add(
        CodeIndexStatus(
            repository_id=repo.id,
            status="indexed",
            total_files=5,
            indexed_chunks=12,
        )
    )
    db_session.commit()

    mock_run = AsyncMock()
    with patch("app.routers.repositories.IngestionService.run_ingestion_job", mock_run):
        res = client.post(f"/api/repositories/{repo.id}/sync", headers=auth_headers)

    assert res.status_code == 202
    assert mock_run.await_count == 1
    assert mock_run.await_args.kwargs.get("auto_index_code") is False


@pytest.mark.asyncio
async def test_auto_indexing_transitions_pending_to_indexing_to_indexed_and_searches_code(db_session, test_user):
    """
    Verifies full import workflow:
    - IngestionJob ingests issues & PRs
    - CodeIndexStatus moves pending -> indexing -> indexed
    - source_type='code' chunks are persisted and searchable without manual Index Code click
    """
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="acme/shop-cart",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()

    observed_statuses: list[str] = []
    orig_enqueue = CodeIndexingService.enqueue_repository_indexing
    orig_index = CodeIndexingService.index_repository_code

    def _spy_enqueue(self, db, repository_id, *, allow_reindex=False):
        rec, ok = orig_enqueue(self, db, repository_id, allow_reindex=allow_reindex)
        observed_statuses.append(rec.status)
        return rec, ok

    async def _spy_index(self, db, repository, max_files=None, *, from_queued_pending=False):
        # Capture post-claim 'indexing' state
        with patch.object(self, "github_client", _build_mock_github_client()):
            res = await orig_index(self, db, repository, max_files=max_files, from_queued_pending=from_queued_pending)
            observed_statuses.append(res.status)
            return res

    mock_client = _build_mock_github_client()
    # Spy inside the real index_repository_code method right after claim commit
    status_transitions: list[str] = []
    real_commit_marker = CodeIndexingService.index_repository_code

    async def _wrapped_index(self, db, repository, max_files=None, *, from_queued_pending=False):
        # Record status right after atomic claim by intercepting get_repository_tree_with_metadata
        orig_tree = self.github_client.get_repository_tree_with_metadata

        async def _check_indexing_state(*args, **kwargs):
            rec = db.query(CodeIndexStatus).filter(CodeIndexStatus.repository_id == repository.id).first()
            if rec:
                status_transitions.append(rec.status)
            return await orig_tree(*args, **kwargs)

        self.github_client.get_repository_tree_with_metadata = AsyncMock(side_effect=_check_indexing_state)
        out = await real_commit_marker(self, db, repository, max_files=max_files, from_queued_pending=from_queued_pending)
        status_transitions.append(out.status)
        return out

    def _spy_enqueue_only(self, db, repository_id, *, allow_reindex=False):
        rec, ok = orig_enqueue(self, db, repository_id, allow_reindex=allow_reindex)
        status_transitions.append(rec.status)
        return rec, ok

    uid = test_user.id
    service = IngestionService(github_client=mock_client)
    with (
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch.object(CodeIndexingService, "enqueue_repository_indexing", _spy_enqueue_only),
        patch.object(CodeIndexingService, "index_repository_code", _wrapped_index),
    ):
        await service.run_ingestion_job(job.id, auto_index_code=True)
        repo = db_session.query(Repository).filter(Repository.full_name == "acme/shop-cart").one()
        await wait_for_background_indexing(repo.id)

    assert status_transitions == ["pending", "indexing", "indexed"]

    # Confirm issue & PR ingestion remained intact
    assert db_session.query(Issue).filter(Issue.repository_id == repo.id).count() == 1
    assert db_session.query(PullRequest).filter(PullRequest.repository_id == repo.id).count() == 1

    # Confirm source_type='code' chunks exist and are searchable immediately
    code_chunks = (
        db_session.query(CodeChunk)
        .filter(CodeChunk.repository_id == repo.id, CodeChunk.source_type == "code")
        .all()
    )
    assert len(code_chunks) >= 2
    assert {c.file_path for c in code_chunks} >= {"src/cart.js", "src/App.js"}

    intel = CodeIntelligenceService()
    hits = await intel.search_code(db_session, "addToCart shopping cart state", repository_id=repo.id, user_id=uid)
    assert len(hits) >= 1
    assert hits[0]["file_path"] in {"src/cart.js", "src/App.js"}


@pytest.mark.asyncio
async def test_duplicate_indexing_jobs_and_concurrent_requests_prevented(client, auth_headers, db_session, test_user):
    """Prevents duplicate queueing, duplicate asyncio tasks, and concurrent manual index-code calls."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=556677,
        full_name="acme/dup-guard",
        name="dup-guard",
        owner="acme",
        html_url="https://github.com/acme/dup-guard",
    )
    db_session.add(repo)
    db_session.commit()

    indexer = CodeIndexingService()
    rec1, queued1 = indexer.enqueue_repository_indexing(db_session, repo.id)
    rec2, queued2 = indexer.enqueue_repository_indexing(db_session, repo.id)
    assert queued1 is True
    assert rec1.status == "pending"
    assert queued2 is False
    assert rec2.status == "pending"

    # Manual /index-code while pending returns 409 Conflict
    res_sync = client.post(f"/api/repositories/{repo.id}/index-code", headers=auth_headers)
    assert res_sync.status_code == 409

    res_bg = client.post(f"/api/repositories/{repo.id}/index-code?background=true", headers=auth_headers)
    assert res_bg.status_code == 409

    # Calling index_repository_code without from_queued_pending while pending raises conflict
    with pytest.raises(CodeIndexingConflictError):
        await indexer.index_repository_code(db_session, repo)

    # schedule_background_indexing deduplicates active asyncio tasks for same repo
    gate = asyncio.Event()

    async def _slow_bg(*args, **kwargs):
        await gate.wait()
        return None

    with patch("app.services.code_indexing_service.run_background_indexing", side_effect=_slow_bg):
        t1 = schedule_background_indexing(repo.id, bind=db_session.get_bind())
        t2 = schedule_background_indexing(repo.id, bind=db_session.get_bind())
        assert t1 is not None
        assert t1 is t2
        gate.set()
        await t1


@pytest.mark.asyncio
async def test_failed_indexing_preserves_chunks_surfaces_error_and_allows_retry(client, auth_headers, db_session, test_user):
    """
    When auto-indexing hits a GitHub rate limit, status becomes 'failed' with a clear error message,
    existing chunks are preserved, and background retry completes cleanly to 'indexed'.
    """
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="acme/retry-repo",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()

    failing_client = _build_mock_github_client(
        repo_id=667788,
        full_name="acme/retry-repo",
        tree_error=GitHubRateLimitError("GitHub API rate limit exceeded. Configure GITHUB_TOKEN."),
    )
    service = IngestionService(github_client=failing_client)
    with patch("app.services.ingestion_service.SessionLocal", return_value=db_session):
        await service.run_ingestion_job(job.id, auto_index_code=True)
        repo = db_session.query(Repository).filter(Repository.full_name == "acme/retry-repo").one()
        await wait_for_background_indexing(repo.id)

    idx_rec = db_session.query(CodeIndexStatus).filter(CodeIndexStatus.repository_id == repo.id).one()
    assert idx_rec.status == "failed"
    assert "rate limit" in (idx_rec.error_message or "").lower()

    # Repository list API exposes failed status & error for UI retry banner
    repos_res = client.get("/api/repositories", headers=auth_headers)
    assert repos_res.status_code == 200
    repo_payload = next(r for r in repos_res.json() if r["id"] == repo.id)
    assert repo_payload["indexing_status"] == "failed"
    assert "rate limit" in (repo_payload["indexing_error"] or "").lower()

    # Retry indexing via background endpoint succeeds and indexes source code
    healthy_client = _build_mock_github_client(repo_id=667788, full_name="acme/retry-repo")
    with patch("app.services.code_indexing_service.GitHubClient", return_value=healthy_client):
        retry_res = client.post(
            f"/api/repositories/{repo.id}/index-code?background=true",
            headers=auth_headers,
        )
    assert retry_res.status_code == 202
    assert retry_res.json()["status"] in {"pending", "indexed"}

    db_session.expire_all()
    final_status = client.get(f"/api/repositories/{repo.id}/indexing-status", headers=auth_headers)
    assert final_status.status_code == 200
    assert final_status.json()["status"] == "indexed"
    assert final_status.json()["total_files"] == 2
    assert final_status.json()["indexed_chunks"] >= 2

    # Subsequent tree failure on re-index must preserve existing code chunks
    pre_fail_count = (
        db_session.query(CodeChunk)
        .filter(CodeChunk.repository_id == repo.id, CodeChunk.source_type == "code")
        .count()
    )
    assert pre_fail_count >= 2
    with patch(
        "app.services.code_indexing_service.GitHubClient",
        return_value=_build_mock_github_client(
            repo_id=667788,
            full_name="acme/retry-repo",
            tree_error=GitHubRateLimitError("Rate limit hit during retry"),
        ),
    ):
        fail_again = client.post(f"/api/repositories/{repo.id}/index-code?background=true", headers=auth_headers)
    assert fail_again.status_code == 202
    db_session.expire_all()
    after_fail = client.get(f"/api/repositories/{repo.id}/indexing-status", headers=auth_headers)
    assert after_fail.json()["status"] == "failed"
    assert after_fail.json()["indexed_chunks"] == pre_fail_count


def test_startup_recovery_resets_pending_and_indexing_statuses_and_enforces_ownership(client, db_session, test_user):
    """Startup recovery unlocks orphaned 'pending' and 'indexing' records; endpoints isolate users."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=778899,
        full_name="acme/owned-repo",
        name="owned-repo",
        owner="acme",
        html_url="https://github.com/acme/owned-repo",
    )
    db_session.add(repo)
    db_session.flush()
    db_session.add(CodeIndexStatus(repository_id=repo.id, status="pending"))

    other_user = User(
        email="intruder@repomind.io",
        username="intruder",
        password_hash=get_password_hash("password123"),
        is_active=True,
    )
    db_session.add(other_user)
    db_session.commit()

    recovered = recover_interrupted_jobs(db_session)
    assert recovered["index_jobs_recovered"] == 1
    status_rec = db_session.query(CodeIndexStatus).filter(CodeIndexStatus.repository_id == repo.id).one()
    assert status_rec.status == "failed"
    assert "server restart" in (status_rec.error_message or "").lower()

    other_headers = {
        "Authorization": "Bearer " + create_access_token(data={"sub": other_user.email, "user_id": other_user.id})
    }
    res = client.post(f"/api/repositories/{repo.id}/index-code?background=true", headers=other_headers)
    assert res.status_code == 404
