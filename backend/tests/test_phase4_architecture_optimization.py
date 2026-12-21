import asyncio
import hashlib
import threading
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from sqlalchemy import event

from app.config import settings
from app.models.architecture import (
    ArchitectureChange,
    ArchitectureEdge,
    ArchitectureNode,
    ArchitectureSnapshot,
)
from app.models.code_chunk import CodeChunk
from app.models.ingestion_job import IngestionJob
from app.models.repository import Repository
from app.services.architecture import diff_engine as diff_mod
from app.services.architecture import snapshot_service as ss_mod
from app.services.architecture.diff_engine import (
    compute_snapshot_diff,
    store_snapshot_diff,
    store_snapshot_diff_async,
)
from app.services.architecture.snapshot_service import (
    SNAPSHOT_DOWNLOAD_CONCURRENCY,
    ArchitectureAnalysisConflictError,
    _IN_PROGRESS_REPOS,
    _compute_normalized_file_hash,
    _load_cached_code_chunks_with_meta,
    analyze_repository_architecture,
    get_latest_completed_snapshot,
    refresh_after_sync_if_enabled,
)
from app.services.code_chunker import CodeChunker
from app.services.code_indexing_service import CodeIndexingService
from app.services.github_client import GitHubAuthError, GitHubClient, GitHubRateLimitError
from app.services.ingestion_service import IngestionService, recover_interrupted_jobs


def _make_repo(
    db_session,
    owner_id: int,
    *,
    full_name: str = "octocat/arch-opt",
    github_repo_id: int = 91001,
) -> Repository:
    owner, name = full_name.split("/", 1)
    repo = Repository(
        user_id=owner_id,
        github_repo_id=github_repo_id,
        owner=owner,
        name=name,
        full_name=full_name,
        html_url=f"https://github.com/{full_name}",
        description="Phase 4 test repo",
        language="Python",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)
    return repo


def _sample_repo_files(count: int) -> tuple[list[dict], dict[str, str]]:
    tree = []
    contents = {}
    for i in range(1, count + 1):
        path = f"src/services/module_{i:03d}.py"
        code = (
            f"class Service{i}:\n"
            f"    def compute(self, x: int) -> int:\n"
            f"        return x + {i}\n"
        )
        tree.append({"type": "blob", "path": path, "size": len(code), "sha": f"blob_{i:03d}"})
        contents[path] = code
    return tree, contents


@pytest.mark.asyncio
async def test_phase4a_bounded_concurrency_shared_http_client_and_request_ordering(
    db_session, test_user, monkeypatch
):
    """
    Phase 4A:
    - Real GitHubClient uses a single shared httpx.AsyncClient lifecycle (get_repository + tree + N files).
    - Concurrent file downloads stay strictly bounded by SNAPSHOT_DOWNLOAD_CONCURRENCY (6).
    - Downloaded files preserve priority order cleanly and client closes after completion.
    """
    repo = _make_repo(db_session, test_user.id, full_name="octocat/shared-pool", github_repo_id=91002)
    tree, contents = _sample_repo_files(18)

    created_clients: list[dict] = []
    in_flight = 0
    max_in_flight = 0
    requested_paths: list[str] = []

    orig_async_client = httpx.AsyncClient

    class SpyAsyncClient:
        def __init__(self, *args, **kwargs):
            self._inner_record = {"closed": False, "calls": 0}
            created_clients.append(self._inner_record)
            self.is_closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            await self.aclose()

        async def aclose(self):
            self.is_closed = True
            self._inner_record["closed"] = True

        async def get(self, url, **kwargs):
            nonlocal in_flight, max_in_flight
            self._inner_record["calls"] += 1
            if str(url).endswith("/repos/octocat/shared-pool"):
                return httpx.Response(
                    200,
                    json={"default_branch": "main"},
                    request=httpx.Request("GET", url),
                )
            if "/git/trees/main" in str(url):
                return httpx.Response(
                    200,
                    json={"sha": "sha_main_123", "truncated": False, "tree": tree},
                    request=httpx.Request("GET", url),
                )
            if "raw.githubusercontent.com/" in str(url):
                rel_path = str(url).split("/main/", 1)[1]
                requested_paths.append(rel_path)
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                try:
                    await asyncio.sleep(0.01)
                    return httpx.Response(
                        200,
                        text=contents[rel_path],
                        request=httpx.Request("GET", url),
                    )
                finally:
                    in_flight -= 1
            raise AssertionError(f"Unexpected HTTP URL: {url}")

    monkeypatch.setattr("app.services.github_client.httpx.AsyncClient", SpyAsyncClient)
    _ = orig_async_client  # keep explicit import clarity

    from app.schemas.architecture import ArchitectureSnapshotResponse

    snap = await analyze_repository_architecture(db=db_session, repository=repo)
    assert snap.status == "completed"
    assert snap.files_analyzed == 18
    assert snap.commit_sha == "sha_main_123"
    assert snap.coverage_summary["progress"]["stage"] == "completed"
    assert snap.coverage_summary["progress"]["files_total"] == 18
    snap_schema = ArchitectureSnapshotResponse.model_validate(snap)
    assert snap_schema.progress_stage == "completed"
    assert snap_schema.files_total == 18

    # Exactly 1 shared httpx.AsyncClient created for repo + tree + all 18 files, and closed cleanly
    assert len(created_clients) == 1
    assert created_clients[0]["closed"] is True
    assert created_clients[0]["calls"] == 20

    # Bounded concurrency respected (between 2 and SNAPSHOT_DOWNLOAD_CONCURRENCY)
    assert 2 <= max_in_flight <= SNAPSHOT_DOWNLOAD_CONCURRENCY

    # Priority ordering preserved across dispatched requests & final hashes
    expected_sorted_paths = sorted(contents.keys(), key=lambda p: ss_mod._architecture_file_priority(p, repo.name), reverse=True)
    assert list(snap.file_hashes.keys()) == expected_sorted_paths


@pytest.mark.asyncio
async def test_phase4a_fake_github_client_compatibility_and_partial_download_resilience(
    db_session, test_user, monkeypatch
):
    """
    - Ensures FakeGitHubClient (no .session(), 4-arg get_file_content) stays compatible.
    - Partial single-file failures (None / transient error) skip failed files without aborting snapshot.
    """
    repo = _make_repo(db_session, test_user.id, full_name="octocat/fake-compat", github_repo_id=91003)
    tree, contents = _sample_repo_files(6)
    closed_calls = 0

    class MinimalFakeGitHubClient:
        def __init__(self, token=None):
            self.token = token

        async def get_repository(self, owner, name):
            return {"default_branch": "main"}

        async def get_repository_tree_with_metadata(self, owner, name, default_branch="main"):
            return {"sha": "abc999", "truncated": False, "tree": tree}

        async def get_file_content(self, owner, name, path, ref="HEAD"):
            if path.endswith("module_003.py"):
                return None  # Simulated 404
            if path.endswith("module_005.py"):
                raise TimeoutError("Transient read timeout")
            return contents[path]

        async def aclose(self):
            nonlocal closed_calls
            closed_calls += 1

    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", MinimalFakeGitHubClient)

    snap = await analyze_repository_architecture(db=db_session, repository=repo)
    assert snap.status == "completed"
    assert snap.files_analyzed == 4
    assert closed_calls == 1
    assert snap.coverage_summary["download_stats"]["download_failures"] == 2
    assert snap.coverage_summary["download_stats"]["downloaded"] == 4


@pytest.mark.asyncio
async def test_phase4a_rate_limit_and_auth_cancellation_preserves_prior_snapshot_and_maps_http(
    client, auth_headers, db_session, test_user, monkeypatch
):
    """
    - Fatal GitHubRateLimitError / GitHubAuthError during file downloads cancels queued/pending tasks.
    - Returns previous completed snapshot intact when one exists, marking failed attempt cleanly.
    - Maps GitHubRateLimitError -> 429 on POST /analyze when no prior completed snapshot exists.
    """
    # 1. Repo without previous completed snapshot hits rate limit -> 429 & failed snapshot row recorded
    repo_no_prev = _make_repo(db_session, test_user.id, full_name="octocat/rate-limit-new", github_repo_id=91004)
    tree, contents = _sample_repo_files(20)
    download_attempts = 0
    closed_count = 0

    class RateLimitMidWaveClient:
        def __init__(self, token=None):
            pass

        async def get_repository(self, owner, name):
            return {"default_branch": "main"}

        async def get_repository_tree_with_metadata(self, owner, name, default_branch="main"):
            return {"sha": "rl_sha", "truncated": False, "tree": tree}

        async def get_file_content(self, owner, name, path, ref="HEAD"):
            nonlocal download_attempts
            download_attempts += 1
            if download_attempts == 2:
                raise GitHubRateLimitError("GitHub API rate limit exceeded.", status_code=429)
            await asyncio.sleep(0.05)
            return contents[path]

        async def aclose(self):
            nonlocal closed_count
            closed_count += 1

    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", RateLimitMidWaveClient)

    res = client.post(f"/api/architecture/repositories/{repo_no_prev.id}/analyze", headers=auth_headers)
    assert res.status_code == 429
    assert "rate limit" in res.json()["detail"].lower()
    # Remaining queue items beyond first bounded wave must not have been started
    assert download_attempts <= SNAPSHOT_DOWNLOAD_CONCURRENCY + 1
    assert closed_count == 1
    failed_row = (
        db_session.query(ArchitectureSnapshot)
        .filter(ArchitectureSnapshot.repository_id == repo_no_prev.id)
        .one()
    )
    assert failed_row.status == "failed"
    assert failed_row.completed_at is not None
    assert "rate limit" in (failed_row.error_message or "").lower()

    # 2. Repo with existing completed snapshot preserves prior completed snapshot when auth fails on v2
    repo_with_prev = _make_repo(db_session, test_user.id, full_name="octocat/auth-preserve", github_repo_id=91005)
    snap1 = await analyze_repository_architecture(
        db=db_session,
        repository=repo_with_prev,
        file_contents_override={
            "app/models.py": "class Item:\n    pass\n",
            "app/service.py": "class Svc:\n    pass\n",
        },
    )
    assert snap1.status == "completed"

    class AuthFailClient:
        def __init__(self, token=None):
            pass

        async def get_repository(self, owner, name):
            raise GitHubAuthError("GitHub authentication failed.", status_code=401)

    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", AuthFailClient)
    preserved = await analyze_repository_architecture(
        db=db_session,
        repository=repo_with_prev,
        force_refresh=True,
    )
    assert preserved.id == snap1.id
    assert get_latest_completed_snapshot(db_session, repo_with_prev.id).id == snap1.id
    snaps = (
        db_session.query(ArchitectureSnapshot)
        .filter(ArchitectureSnapshot.repository_id == repo_with_prev.id)
        .order_by(ArchitectureSnapshot.version.desc())
        .all()
    )
    assert snaps[0].status == "failed"
    assert snaps[0].version == 2
    assert "authentication failed" in (snaps[0].error_message or "").lower()


@pytest.mark.asyncio
async def test_phase4b_cache_reuse_auto_indexing_coordination_and_stale_or_corrupt_validation(
    db_session, test_user, monkeypatch
):
    """
    Phase 4B:
    - Repository import with auto_index_code=True releases ingestion DB session before coordination,
      waits safely for background CodeIndexingService, and reuses indexed code chunks (0 duplicate file fetches).
    - CRLF raw GitHub text vs LF stitched multi-chunk cache yields identical normalized file_hashes,
      skipping unnecessary rebuilds on second analyze run.
    - Truncated/corrupt multi-chunk cache entries fail hash validation and fall back to GitHub download.
    - Stale blob_sha (GitHub file changed since CodeChunk commit_sha) downloads only the changed file.
    """
    # Part 1: Full import coordination -> 0 duplicate file downloads for architecture snapshot
    uid = test_user.id
    job = IngestionJob(user_id=uid, repository_name="octocat/coordinated", status="pending")
    db_session.add(job)
    db_session.commit()

    code_files = {
        "src/app.py": (
            "from fastapi import FastAPI\r\n"
            "from src.service import WorkerService\r\n"
            "app = FastAPI()\r\n"
            "@app.get('/items')\r\n"
            "def list_items():\r\n"
            "    return WorkerService().run()\r\n"
        ),
        "src/service.py": (
            "class WorkerService:\r\n"
            "    def run(self) -> list[str]:\r\n"
            "        return ['ok']\r\n"
        ),
    }
    tree_entries = [
        {"type": "blob", "path": p, "size": len(c), "sha": f"sha_{idx}"}
        for idx, (p, c) in enumerate(code_files.items(), 1)
    ]

    mock_gh = MagicMock(spec=GitHubClient)
    mock_gh.token = None
    mock_gh.get_repository = AsyncMock(
        return_value={
            "id": 91010,
            "full_name": "octocat/coordinated",
            "name": "coordinated",
            "owner": {"login": "octocat"},
            "html_url": "https://github.com/octocat/coordinated",
            "open_issues_count": 0,
            "default_branch": "main",
        }
    )
    mock_gh.get_issues = AsyncMock(return_value=[])
    mock_gh.get_pull_requests = AsyncMock(return_value=[])
    mock_gh.get_repository_tree_with_metadata = AsyncMock(
        return_value={"sha": "commit_tree_1", "truncated": False, "tree": tree_entries, "branch": "main"}
    )

    arch_file_downloads = 0

    class ArchSpyClient:
        def __init__(self, token=None):
            self.token = token

        async def get_repository(self, owner, name):
            raise AssertionError("repo_meta_override should avoid duplicate get_repository call")

        async def get_repository_tree_with_metadata(self, owner, name, default_branch="main"):
            return {"sha": "commit_tree_1", "truncated": False, "tree": tree_entries, "branch": default_branch}

        async def get_file_content(self, owner, name, path, ref="HEAD"):
            nonlocal arch_file_downloads
            arch_file_downloads += 1
            return code_files.get(path)

        async def aclose(self):
            pass

    async def _slow_code_download(_owner, _repo, path, **_kw):
        await asyncio.sleep(0.03)
        return code_files[path]

    mock_gh.get_file_content = AsyncMock(side_effect=_slow_code_download)
    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", ArchSpyClient)

    service = IngestionService(github_client=mock_gh)
    with (
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
    ):
        await service.run_ingestion_job(job.id, auto_index_code=True)

    repo = db_session.query(Repository).filter(Repository.full_name == "octocat/coordinated").one()
    snap_v1 = get_latest_completed_snapshot(db_session, repo.id)
    assert snap_v1 is not None
    assert snap_v1.files_analyzed == 2
    # Architecture waited for auto code indexing cleanly and reused 100% of indexed files (0 downloads!)
    assert arch_file_downloads == 0
    assert snap_v1.coverage_summary["download_stats"]["cache_hits"] == 2
    assert snap_v1.coverage_summary["download_stats"]["downloaded"] == 0

    # Re-analyze without changes & CRLF source on remote: normalized hashes still match and reuse v1
    class CrlfDownloadClient(ArchSpyClient):
        async def get_repository(self, owner, name):
            return {"default_branch": "main"}

    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", CrlfDownloadClient)
    snap_reused = await analyze_repository_architecture(db=db_session, repository=repo, force_refresh=False)
    assert snap_reused.id == snap_v1.id
    assert arch_file_downloads == 0

    # Part 2: Multi-chunk reconstruction + corrupt-chunk rejection + stale blob refresh
    long_content = "\r\n".join(
        f"def func_{i}(value: int) -> int:\r\n    result = value + {i}\r\n    return result\r\n"
        for i in range(45)
    )
    chunker = CodeChunker(chunk_size=1000, overlap_lines=None, chunk_size_lines=None, chunk_overlap=150)
    chunks = chunker.chunk_file_content("src/long_mod.py", long_content)
    assert len(chunks) >= 2
    expected_long_hash = CodeIndexingService.compute_content_hash(long_content)

    # Seed valid multi-chunk rows (app/app.py incomplete corrupt, src/long_mod.py valid)
    repo2 = _make_repo(db_session, uid, full_name="octocat/validate-chunks", github_repo_id=91011)
    for ch in chunks:
        db_session.add(
            CodeChunk(
                repository_id=repo2.id,
                file_path="src/long_mod.py",
                language="python",
                source_type="code",
                start_line=ch.start_line,
                end_line=ch.end_line,
                chunk_hash=ch.chunk_hash,
                file_hash=expected_long_hash,
                commit_sha="blob_long_1",
                content=ch.content,
            )
        )
    # Seed incomplete/corrupted chunk whose content doesn't match recorded file_hash
    corrupt_full = "class IntactFromRemote:\n    def ok(self) -> bool:\n        return True\n"
    db_session.add(
        CodeChunk(
            repository_id=repo2.id,
            file_path="src/corrupt.py",
            language="python",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="bad_c_hash",
            file_hash=_compute_normalized_file_hash(corrupt_full),
            commit_sha="blob_corrupt_1",
            content="class PartialTruncatedOnly:",
        )
    )
    db_session.commit()

    cached_map, sha_map = _load_cached_code_chunks_with_meta(db_session, repo2.id)
    assert "src/long_mod.py" in cached_map
    assert sha_map["src/long_mod.py"] == "blob_long_1"
    assert "src/corrupt.py" not in cached_map  # Corrupt reconstruction safely rejected

    downloaded_paths: list[str] = []

    class SelectiveFetchClient:
        def __init__(self, token=None):
            pass

        async def get_repository(self, owner, name):
            return {"default_branch": "main"}

        async def get_repository_tree_with_metadata(self, owner, name, default_branch="main"):
            return {
                "sha": "tree_2",
                "truncated": False,
                "tree": [
                    # Matches commit_sha -> cache hit!
                    {"type": "blob", "path": "src/long_mod.py", "size": len(long_content), "sha": "blob_long_1"},
                    # Failed hash validation -> must download!
                    {"type": "blob", "path": "src/corrupt.py", "size": len(corrupt_full), "sha": "blob_corrupt_1"},
                ],
            }

        async def get_file_content(self, owner, name, path, ref="HEAD"):
            downloaded_paths.append(path)
            if path == "src/corrupt.py":
                return corrupt_full
            return long_content

        async def aclose(self):
            pass

    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", SelectiveFetchClient)
    snap2 = await analyze_repository_architecture(db=db_session, repository=repo2)
    assert snap2.status == "completed"
    assert snap2.files_analyzed == 2
    assert downloaded_paths == ["src/corrupt.py"]  # long_mod.py reused from multi-chunk cache!

    # Stale commit_sha on GitHub forces fresh download of updated src/long_mod.py
    downloaded_paths.clear()

    class StaleShaClient(SelectiveFetchClient):
        async def get_repository_tree_with_metadata(self, owner, name, default_branch="main"):
            return {
                "sha": "tree_3",
                "truncated": False,
                "tree": [
                    {"type": "blob", "path": "src/long_mod.py", "size": len(long_content), "sha": "blob_long_NEW"},
                ],
            }

    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", StaleShaClient)
    snap3 = await analyze_repository_architecture(db=db_session, repository=repo2, force_refresh=True)
    assert snap3.status == "completed"
    assert downloaded_paths == ["src/long_mod.py"]


@pytest.mark.asyncio
async def test_phase4b_bounded_wait_does_not_hang_or_cancel_slow_code_indexing(
    db_session, test_user, monkeypatch
):
    """If background code indexing stalls past timeout, snapshot still proceeds without cancelling indexing."""
    job = IngestionJob(user_id=test_user.id, repository_name="octocat/slow-idx", status="pending")
    db_session.add(job)
    db_session.commit()

    idx_started = asyncio.Event()
    idx_release = asyncio.Event()
    idx_finished = False
    arch_called = asyncio.Event()

    async def _slow_bg_index(self, db, repository, max_files=None, *, from_queued_pending=False):
        nonlocal idx_finished
        idx_started.set()
        await idx_release.wait()
        idx_finished = True
        status_rec = self.get_or_create_status(db, repository.id)
        status_rec.status = "indexed"
        db.commit()
        return status_rec

    async def _fast_arch(db, repository, **kwargs):
        arch_called.set()
        return None

    mock_gh = MagicMock(spec=GitHubClient)
    mock_gh.token = None
    mock_gh.get_repository = AsyncMock(
        return_value={
            "id": 91020,
            "full_name": "octocat/slow-idx",
            "name": "slow-idx",
            "owner": {"login": "octocat"},
            "html_url": "https://github.com/octocat/slow-idx",
            "open_issues_count": 0,
            "default_branch": "main",
        }
    )
    mock_gh.get_issues = AsyncMock(return_value=[])
    mock_gh.get_pull_requests = AsyncMock(return_value=[])

    service = IngestionService(github_client=mock_gh)
    monkeypatch.setattr("app.services.ingestion_service.ARCH_CODE_INDEX_WAIT_TIMEOUT_SECONDS", 0.05)

    with (
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch.object(CodeIndexingService, "index_repository_code", _slow_bg_index),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", side_effect=_fast_arch),
    ):
        run_task = asyncio.create_task(service.run_ingestion_job(job.id, auto_index_code=True))
        await asyncio.wait_for(idx_started.wait(), timeout=2.0)
        await asyncio.wait_for(arch_called.wait(), timeout=2.0)
        # Release background indexing afterwards: shield kept it alive!
        idx_release.set()
        await run_task

    from app.services.code_indexing_service import wait_for_background_indexing

    repo = db_session.query(Repository).filter(Repository.full_name == "octocat/slow-idx").one()
    await wait_for_background_indexing(repo.id)
    assert idx_finished is True


@pytest.mark.asyncio
async def test_phase4c_startup_snapshot_recovery_isolated_sessions_and_active_protection(
    client, auth_headers, db_session, test_user
):
    """
    Phase 4C:
    - Startup recovery marks orphaned pending/analyzing ArchitectureSnapshots as failed without touching completed rows.
    - Active in-process snapshots in _IN_PROGRESS_REPOS are never falsely marked failed.
    - Isolated-session refresh_after_sync_if_enabled(None, repo_id, bind=...) completes cleanly without holding an ingestion DB session.
    """
    repo_orphan = _make_repo(db_session, test_user.id, full_name="octocat/orphan-snap", github_repo_id=91030)
    repo_active = _make_repo(db_session, test_user.id, full_name="octocat/active-snap", github_repo_id=91031)

    done_snap = ArchitectureSnapshot(
        repository_id=repo_orphan.id,
        version=1,
        status="completed",
        files_analyzed=3,
        completed_at=datetime.now(timezone.utc),
    )
    orphaned_analyzing = ArchitectureSnapshot(
        repository_id=repo_orphan.id,
        version=2,
        status="analyzing",
    )
    live_analyzing = ArchitectureSnapshot(
        repository_id=repo_active.id,
        version=1,
        status="analyzing",
    )
    db_session.add_all([done_snap, orphaned_analyzing, live_analyzing])
    db_session.commit()

    _IN_PROGRESS_REPOS.add(repo_active.id)
    try:
        stats = recover_interrupted_jobs(db_session)
    finally:
        _IN_PROGRESS_REPOS.discard(repo_active.id)

    assert stats["architecture_snapshots_recovered"] == 1
    db_session.refresh(done_snap)
    db_session.refresh(orphaned_analyzing)
    db_session.refresh(live_analyzing)

    assert done_snap.status == "completed"
    assert orphaned_analyzing.status == "failed"
    assert orphaned_analyzing.completed_at is not None
    assert "server restart" in (orphaned_analyzing.error_message or "").lower()
    # Active repo snapshot must remain 'analyzing'
    assert live_analyzing.status == "analyzing"

    # Isolated-session refresh_after_sync_if_enabled works cleanly without holding caller session
    db_session.add(
        CodeChunk(
            repository_id=repo_orphan.id,
            file_path="src/main.py",
            language="python",
            source_type="code",
            start_line=1,
            end_line=3,
            chunk_hash="isolated_chunk_hash",
            content="from fastapi import FastAPI\napp = FastAPI()\n",
        )
    )
    repo_orphan.owner = ""  # Use offline cache path cleanly
    db_session.commit()

    with patch.object(settings, "ARCHITECTURE_INTELLIGENCE_ENABLED", True):
        snap_iso = await refresh_after_sync_if_enabled(
            None,
            repo_orphan.id,
            bind=db_session.get_bind(),
        )
    assert snap_iso is not None
    assert snap_iso.status == "completed"
    assert snap_iso.version == 3
    assert snap_iso.files_analyzed == 1

    # API exposes progress metadata & completed snapshot cleanly
    list_res = client.get(f"/api/architecture/repositories/{repo_orphan.id}/snapshots", headers=auth_headers)
    assert list_res.status_code == 200
    top = list_res.json()[0]
    assert top["version"] == 3
    assert top["progress_stage"] == "completed"
    assert top["files_total"] == 1


@pytest.mark.asyncio
async def test_phase4d_progress_visibility_while_analyzing(client, auth_headers, db_session, test_user, monkeypatch):
    """Phase 4D: Snapshot exposes live progress_stage, progress_message, files_total, and files_analyzed mid-run."""
    repo = _make_repo(db_session, test_user.id, full_name="octocat/progress-watch", github_repo_id=91040)
    tree, contents = _sample_repo_files(4)
    entered_download = asyncio.Event()
    allow_finish = asyncio.Event()
    mid_snapshot_payload: list[dict] = []

    class SlowDownloadClient:
        def __init__(self, token=None):
            pass

        async def get_repository(self, owner, name):
            return {"default_branch": "main"}

        async def get_repository_tree_with_metadata(self, owner, name, default_branch="main"):
            return {"sha": "prog_sha", "truncated": False, "tree": tree}

        async def get_file_content(self, owner, name, path, ref="HEAD"):
            if not entered_download.is_set():
                entered_download.set()
                await allow_finish.wait()
            return contents[path]

        async def aclose(self):
            pass

    monkeypatch.setattr("app.services.architecture.snapshot_service.GitHubClient", SlowDownloadClient)
    task = asyncio.create_task(analyze_repository_architecture(db=db_session, repository=repo))

    await asyncio.wait_for(entered_download.wait(), timeout=2.0)
    # Inspect GET /snapshots while snapshot is actively 'analyzing'
    res_mid = client.get(f"/api/architecture/repositories/{repo.id}/snapshots", headers=auth_headers)
    assert res_mid.status_code == 200
    mid_snapshot_payload = res_mid.json()
    assert len(mid_snapshot_payload) == 1
    assert mid_snapshot_payload[0]["status"] == "analyzing"
    assert mid_snapshot_payload[0]["progress_stage"] == "downloading_files"
    assert mid_snapshot_payload[0]["files_total"] == 4

    # Concurrent analyze call rejected with 409 Conflict
    res_dup = client.post(f"/api/architecture/repositories/{repo.id}/analyze", headers=auth_headers)
    assert res_dup.status_code == 409

    allow_finish.set()
    done_snap = await task
    assert done_snap.status == "completed"
    assert done_snap.files_analyzed == 4


@pytest.mark.asyncio
async def test_phase4e_diff_eliminates_n1_refresh_offloads_cpu_and_preserves_changes(db_session, test_user):
    """
    Phase 4E:
    - store_snapshot_diff & store_snapshot_diff_async execute 0 db.refresh() calls and O(1) SQL queries.
    - Pure CPU compute_snapshot_diff runs on worker thread via asyncio.to_thread, keeping event loop responsive.
    - Preserves identical architecture change detection semantics.
    """
    repo = _make_repo(db_session, test_user.id, full_name="octocat/diff-opt", github_repo_id=91050)
    snap1 = ArchitectureSnapshot(repository_id=repo.id, version=1, status="completed", files_analyzed=40)
    snap2 = ArchitectureSnapshot(repository_id=repo.id, version=2, status="completed", files_analyzed=40)
    db_session.add_all([snap1, snap2])
    db_session.commit()

    # Seed 80 nodes & 60 edges per snapshot with additions, removals, renames, and cycle changes
    from_nodes, to_nodes = [], []
    for i in range(80):
        common_kwargs = dict(
            repository_id=repo.id,
            node_type="class" if i % 2 == 0 else "function",
            name=f"Entity{i}",
            module="src.app",
            file_path=f"src/mod_{i % 10}.py",
            start_line=i + 1,
            end_line=i + 5,
            language="python",
            signature=f"def entity_{i}()",
            extraction_method="python_ast",
            verification_status="verified",
            confidence=1.0,
            attributes={"content_hash": f"h1_{i}"},
        )
        from_nodes.append(
            ArchitectureNode(snapshot_id=snap1.id, stable_id=f"class:old:{i}", mermaid_id=f"m1_{i}", **common_kwargs)
        )
        sig2 = f"def entity_{i}(v: int)" if i < 20 else f"def entity_{i}()"
        sid2 = f"class:new:{i}" if i >= 75 else f"class:old:{i}"
        fp2 = f"src/moved_{i % 10}.py" if i >= 75 else common_kwargs["file_path"]
        to_nodes.append(
            ArchitectureNode(
                snapshot_id=snap2.id,
                stable_id=sid2,
                mermaid_id=f"m2_{i}",
                repository_id=repo.id,
                node_type=common_kwargs["node_type"],
                name=f"EntityNew{i}" if i >= 78 else common_kwargs["name"],
                module="src.app",
                file_path=fp2,
                start_line=i + 1,
                end_line=i + 5,
                language="python",
                signature=sig2,
                extraction_method="python_ast",
                verification_status="verified",
                confidence=1.0,
                attributes={"content_hash": f"h2_{i}"},
            )
        )

    from_edges = [
        ArchitectureEdge(
            snapshot_id=snap1.id,
            repository_id=repo.id,
            stable_id=f"imports:e:{i}",
            source_node_id=f"class:old:{i}",
            target_node_id=f"class:old:{i + 1}",
            edge_type="imports",
            extraction_method="python_ast",
            verification_status="verified",
            confidence=1.0,
            edge_metadata={},
        )
        for i in range(40)
    ]
    to_edges = [
        ArchitectureEdge(
            snapshot_id=snap2.id,
            repository_id=repo.id,
            stable_id=f"imports:e:{i}",
            source_node_id=f"class:old:{i}",
            target_node_id=f"class:old:{i + 1}",
            edge_type="imports",
            extraction_method="python_ast",
            verification_status="verified",
            confidence=1.0,
            edge_metadata={},
        )
        for i in range(35)
    ] + [
        # New 2-node dependency cycle between class:old:1 and class:old:0
        ArchitectureEdge(
            snapshot_id=snap2.id,
            repository_id=repo.id,
            stable_id="imports:cycle:1_0",
            source_node_id="class:old:1",
            target_node_id="class:old:0",
            edge_type="imports",
            extraction_method="python_ast",
            verification_status="verified",
            confidence=1.0,
            edge_metadata={},
        )
    ]
    db_session.add_all(from_nodes + to_nodes + from_edges + to_edges)
    db_session.commit()

    expected_detected = compute_snapshot_diff(
        from_nodes=from_nodes,
        from_edges=from_edges,
        to_nodes=to_nodes,
        to_edges=to_edges,
    )
    assert len(expected_detected) >= 20

    select_count = 0
    refresh_calls = 0
    worker_tids: list[int] = []
    loop_tid = threading.get_ident()
    orig_compute = diff_mod.compute_snapshot_diff

    def _spy_compute(*args, **kwargs):
        worker_tids.append(threading.get_ident())
        return orig_compute(*args, **kwargs)

    def _count_selects(conn, cursor, statement, parameters, context, executemany):
        nonlocal select_count
        if statement.lstrip().upper().startswith("SELECT"):
            select_count += 1

    orig_refresh = db_session.refresh

    def _spy_refresh(*args, **kwargs):
        nonlocal refresh_calls
        refresh_calls += 1
        return orig_refresh(*args, **kwargs)

    bind = db_session.get_bind()
    repo_id_val, snap1_id_val, snap2_id_val = repo.id, snap1.id, snap2.id
    event.listen(bind, "before_cursor_execute", _count_selects)
    try:
        with (
            patch.object(diff_mod, "compute_snapshot_diff", side_effect=_spy_compute),
            patch.object(db_session, "refresh", side_effect=_spy_refresh),
        ):
            stored = await store_snapshot_diff_async(db_session, repo_id_val, snap1_id_val, snap2_id_val)
    finally:
        event.remove(bind, "before_cursor_execute", _count_selects)

    assert refresh_calls == 0
    assert select_count <= 4  # O(1): existing check + nodes + edges + bulk change reload
    assert any(tid != loop_tid for tid in worker_tids)
    assert len(stored) == len(expected_detected)
    assert [(c.change_type, c.category, c.entity_stable_id) for c in stored] == [
        (d.change_type, d.category, d.entity_stable_id[:160]) for d in expected_detected
    ]

    # Sync store_snapshot_diff also avoids N+1 db.refresh() on a second pair
    snap3 = ArchitectureSnapshot(repository_id=repo.id, version=3, status="completed", files_analyzed=40)
    db_session.add(snap3)
    db_session.commit()
    db_session.add_all(
        [
            ArchitectureNode(
                snapshot_id=snap3.id,
                repository_id=repo.id,
                stable_id="class:only3:0",
                mermaid_id="m3_0",
                node_type="class",
                name="OnlyInSnap3",
                module="src.app",
                file_path="src/snap3.py",
                extraction_method="python_ast",
                verification_status="verified",
                confidence=1.0,
                attributes={},
            )
        ]
    )
    db_session.commit()

    refresh_sync = 0
    with patch.object(db_session, "refresh", side_effect=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("db.refresh called"))):
        rows_sync = store_snapshot_diff(db_session, repo.id, snap1.id, snap3.id)
    assert refresh_sync == 0
    assert len(rows_sync) > 0


@pytest.mark.asyncio
async def test_phase4_event_loop_responsiveness_during_snapshot_and_diff(db_session, test_user):
    """
    Verifies the asyncio event loop keeps ticking smoothly without blocking while
    CPU-intensive AST extraction, graph/diagram generation, and snapshot diff run in worker threads.
    """
    repo = _make_repo(db_session, test_user.id, full_name="octocat/loop-resp", github_repo_id=91060)
    _, files_v1 = _sample_repo_files(45)
    files_v2 = dict(files_v1)
    for i in range(1, 20):
        p = f"src/services/module_{i:03d}.py"
        files_v2[p] = files_v2[p] + f"\n    def extra_{i}(self) -> int:\n        return {i}\n"

    heartbeat_ticks = 0
    stop_hb = asyncio.Event()

    async def _heartbeat():
        nonlocal heartbeat_ticks
        while not stop_hb.is_set():
            await asyncio.sleep(0.005)
            heartbeat_ticks += 1

    worker_tids: list[int] = []
    loop_tid = threading.get_ident()
    orig_cpu = ss_mod._compute_architecture_cpu

    def _spy_cpu(*args, **kwargs):
        worker_tids.append(threading.get_ident())
        return orig_cpu(*args, **kwargs)

    hb_task = asyncio.create_task(_heartbeat())
    try:
        with patch.object(ss_mod, "_compute_architecture_cpu", side_effect=_spy_cpu):
            snap1 = await analyze_repository_architecture(
                db=db_session,
                repository=repo,
                file_contents_override=files_v1,
            )
            snap2 = await analyze_repository_architecture(
                db=db_session,
                repository=repo,
                force_refresh=True,
                file_contents_override=files_v2,
            )
    finally:
        stop_hb.set()
        await hb_task

    assert snap1.status == "completed"
    assert snap2.status == "completed"
    assert any(tid != loop_tid for tid in worker_tids)
    assert heartbeat_ticks >= 3

