import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.models.code_diff import CodeDiff
from app.models.commit import Commit
from app.models.ingestion_job import IngestionJob
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.repository import Repository
from app.services.github_client import (
    GitHubAPIError,
    GitHubAuthError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from app.services.ingestion_service import IngestionService


def _make_response(url: str, data, *, status_code: int = 200, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=data,
        headers=headers or {},
        request=httpx.Request("GET", url),
    )


def _extract_page(url: str, params: dict | None) -> int:
    if params and "page" in params:
        return int(params["page"])
    if "page=" in url:
        return int(url.split("page=")[-1].split("&")[0])
    return 1


@pytest.mark.asyncio
async def test_concurrent_issue_and_pr_fetching_and_shared_http_client(db_session, test_user):
    """
    IngestionService fetches issues and PRs concurrently via asyncio.gather(),
    reuses a single httpx.AsyncClient across repo + issues + PRs + enrichment,
    and closes the client cleanly after ingestion completes.
    """
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="acme/concurrent-repo",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()
    job_id = job.id

    issues_started = asyncio.Event()
    prs_started = asyncio.Event()
    overlap_confirmed = False
    client_creations = 0
    closed_clients: list[bool] = []
    real_async_client = httpx.AsyncClient

    class TrackingAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            nonlocal client_creations
            client_creations += 1
            super().__init__(*args, **kwargs)

        async def aclose(self):
            closed_clients.append(True)
            await super().aclose()

    async def mocked_get(self_client, url: str, headers=None, params=None, **kwargs):
        nonlocal overlap_confirmed
        if url.endswith("/repos/acme/concurrent-repo"):
            return _make_response(
                url,
                {
                    "id": 1001,
                    "full_name": "acme/concurrent-repo",
                    "name": "concurrent-repo",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/concurrent-repo",
                    "open_issues_count": 1,
                },
            )
        if "/issues" in url:
            issues_started.set()
            await asyncio.wait_for(prs_started.wait(), timeout=2.0)
            overlap_confirmed = True
            return _make_response(
                url,
                [
                    {
                        "id": 5001,
                        "number": 1,
                        "title": "Concurrent issue",
                        "state": "open",
                        "labels": [],
                        "html_url": "https://github.com/acme/concurrent-repo/issues/1",
                    }
                ],
            )
        if url.endswith("/pulls"):
            prs_started.set()
            await asyncio.wait_for(issues_started.wait(), timeout=2.0)
            overlap_confirmed = True
            return _make_response(
                url,
                [
                    {
                        "id": 6001,
                        "number": 2,
                        "title": "Concurrent PR",
                        "state": "open",
                        "labels": [],
                        "html_url": "https://github.com/acme/concurrent-repo/pull/2",
                    }
                ],
            )
        if "/commits" in url or "/files" in url:
            return _make_response(url, [])
        raise AssertionError(f"Unexpected URL: {url}")

    service = IngestionService(github_client=GitHubClient(token="dummy"))
    with (
        patch("app.services.github_client.httpx.AsyncClient", TrackingAsyncClient),
        patch("httpx.AsyncClient.get", autospec=True, side_effect=mocked_get),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await service.run_ingestion_job(job_id)

    assert overlap_confirmed is True
    assert client_creations == 1
    assert len(closed_clients) == 1
    assert service.github_client._client is None


@pytest.mark.asyncio
async def test_pagination_with_rel_last_fetches_all_pages_in_order_and_respects_max_pages():
    """
    When Link rel='next' and rel='last' are provided (including GitHub numeric /repositories/<id>/ URLs),
    pages 2..last are fetched concurrently and reassembled in exact ascending page order.
    """
    client = GitHubClient(token="dummy")
    total_pages = 8
    canonical_base = f"{client.BASE_URL}/repositories/98765/issues?state=all&per_page=100&sort=created&direction=desc"

    async def mocked_get(url: str, **kwargs):
        page = _extract_page(url, kwargs.get("params"))
        items = [{"id": page * 1000 + i, "number": page * 1000 + i} for i in range(10)]
        headers = {}
        if page < total_pages:
            headers["Link"] = (
                f'<{canonical_base}&page={page + 1}>; rel="next", '
                f'<{canonical_base}&page={total_pages}>; rel="last"'
            )
        return _make_response(url, items, headers=headers)

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        all_items = await client.get_issues("owner", "repo")
        capped_items = await client.get_issues("owner", "repo", max_pages=3)

    assert len(all_items) == 80
    assert [item["id"] for item in all_items] == [
        page * 1000 + i for page in range(1, total_pages + 1) for i in range(10)
    ]
    assert len(capped_items) == 30
    assert [item["id"] for item in capped_items] == [
        page * 1000 + i for page in range(1, 4) for i in range(10)
    ]


@pytest.mark.asyncio
async def test_pagination_continues_if_tail_page_still_has_next_link():
    """If new items shift total pages beyond rel='last' during fetch, sequential rel='next' finishes the tail."""
    client = GitHubClient(token="dummy")
    base = f"{client.BASE_URL}/repos/owner/repo/pulls?state=all&per_page=100&sort=created&direction=desc"

    async def mocked_get(url: str, **kwargs):
        page = _extract_page(url, kwargs.get("params"))
        if page == 1:
            headers = {"Link": f'<{base}&page=2>; rel="next", <{base}&page=3>; rel="last"'}
            return _make_response(url, [{"id": 1}], headers=headers)
        if page == 2:
            headers = {"Link": f'<{base}&page=3>; rel="next", <{base}&page=3>; rel="last"'}
            return _make_response(url, [{"id": 2}], headers=headers)
        if page == 3:
            headers = {"Link": f'<{base}&page=4>; rel="next"'}
            return _make_response(url, [{"id": 3}], headers=headers)
        if page == 4:
            return _make_response(url, [{"id": 4}])
        raise AssertionError(f"Unexpected page {page}")

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        pulls = await client.get_pull_requests("owner", "repo")

    assert [p["id"] for p in pulls] == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_pagination_bounded_concurrency_and_client_wide_limit():
    """
    Pagination concurrency stays bounded (<= 4 per endpoint, <= 5 across concurrent endpoints)
    while still achieving real parallelism (> 1 concurrent request).
    """
    client = GitHubClient(token="dummy")
    total_pages = 16
    in_flight = 0
    max_in_flight = 0

    async def mocked_get(url: str, **kwargs):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.015)
            page = _extract_page(url, kwargs.get("params"))
            endpoint = "issues" if "/issues" in url else "pulls"
            base = f"{client.BASE_URL}/repos/owner/repo/{endpoint}?state=all&per_page=100&sort=created&direction=desc"
            headers = {}
            if page < total_pages:
                headers["Link"] = (
                    f'<{base}&page={page + 1}>; rel="next", '
                    f'<{base}&page={total_pages}>; rel="last"'
                )
            return _make_response(url, [{"id": page}], headers=headers)
        finally:
            in_flight -= 1

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        async with client.session():
            issues, pulls = await asyncio.gather(
                client.get_issues("owner", "repo"),
                client.get_pull_requests("owner", "repo"),
            )

    assert len(issues) == total_pages
    assert len(pulls) == total_pages
    assert 2 <= max_in_flight <= 5


@pytest.mark.asyncio
async def test_concurrent_pagination_propagates_rate_limit_and_cancels_remaining_pages():
    """
    A rate-limit error on an early concurrent page propagates GitHubRateLimitError immediately
    and stops queued later pages from hitting GitHub.
    """
    client = GitHubClient(token="dummy")
    total_pages = 20
    requested_pages: list[int] = []

    async def mocked_get(url: str, **kwargs):
        page = _extract_page(url, kwargs.get("params"))
        requested_pages.append(page)
        base = f"{client.BASE_URL}/repos/owner/repo/issues?state=all&per_page=100&sort=created&direction=desc"
        if page == 1:
            headers = {
                "Link": f'<{base}&page=2>; rel="next", <{base}&page={total_pages}>; rel="last"'
            }
            return _make_response(url, [{"id": 1}], headers=headers)
        await asyncio.sleep(0.01 * page)
        if page == 2:
            return _make_response(
                url,
                {"message": "You have exceeded a secondary rate limit"},
                status_code=403,
                headers={"x-ratelimit-remaining": "4990"},
            )
        return _make_response(url, [{"id": page}])

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        with pytest.raises(GitHubRateLimitError):
            await client.get_issues("owner", "repo")

    assert len(requested_pages) < total_pages


@pytest.mark.asyncio
async def test_partial_page_fetch_failure_preserves_existing_db_records(db_session, test_user):
    """
    If one paginated endpoint fails midway during concurrent fetching, existing Issue and
    PullRequest rows remain untouched and no partial import is committed.
    """
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=55001,
        full_name="acme/partial-fail",
        name="partial-fail",
        owner="acme",
        html_url="https://github.com/acme/partial-fail",
        open_issues_count=1,
    )
    db_session.add(repo)
    db_session.flush()

    existing_issue = Issue(
        repository_id=repo.id,
        github_issue_id=550101,
        issue_number=1,
        title="Existing preserved issue",
        state="open",
        labels=[],
        html_url="https://github.com/acme/partial-fail/issues/1",
    )
    existing_pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=550201,
        pr_number=2,
        title="Existing preserved PR",
        state="open",
        is_merged=False,
        labels=[],
        html_url="https://github.com/acme/partial-fail/pull/2",
    )
    job = IngestionJob(
        user_id=test_user.id,
        repository_id=repo.id,
        repository_name="acme/partial-fail",
        status="pending",
    )
    db_session.add_all([existing_issue, existing_pr, job])
    db_session.commit()
    job_id = job.id
    repo_id = repo.id

    async def mocked_get(url: str, **kwargs):
        if url.endswith("/repos/acme/partial-fail"):
            return _make_response(
                url,
                {
                    "id": 55001,
                    "full_name": "acme/partial-fail",
                    "name": "partial-fail",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/partial-fail",
                    "open_issues_count": 1,
                },
            )
        if "/issues" in url:
            page = _extract_page(url, kwargs.get("params"))
            base = f"{GitHubClient.BASE_URL}/repos/acme/partial-fail/issues?state=all&per_page=100&sort=created&direction=desc"
            if page == 1:
                return _make_response(
                    url,
                    [{"id": 550999, "number": 99, "title": "New partial issue", "state": "open", "labels": []}],
                    headers={"Link": f'<{base}&page=2>; rel="next", <{base}&page=2>; rel="last"'},
                )
            return _make_response(
                url,
                [{"id": 550998, "number": 98, "title": "New partial issue 2", "state": "open", "labels": []}],
            )
        if "/pulls" in url:
            page = _extract_page(url, kwargs.get("params"))
            base = f"{GitHubClient.BASE_URL}/repos/acme/partial-fail/pulls?state=all&per_page=100&sort=created&direction=desc"
            if page == 1:
                return _make_response(
                    url,
                    [{"id": 550201, "number": 2, "title": "Existing preserved PR", "state": "open", "labels": []}],
                    headers={"Link": f'<{base}&page=2>; rel="next", <{base}&page=3>; rel="last"'},
                )
            if page == 3:
                return _make_response(url, {"message": "Bad JSON"}, status_code=200)
            return _make_response(url, [])
        raise AssertionError(f"Unexpected URL: {url}")

    service = IngestionService(github_client=GitHubClient(token="dummy"))
    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_get),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
    ):
        await service.run_ingestion_job(job_id)

    saved_job = db_session.query(IngestionJob).filter(IngestionJob.id == job_id).one()
    assert saved_job.status == "failed"
    assert db_session.query(Issue).filter(Issue.repository_id == repo_id).count() == 1
    assert db_session.query(Issue).filter(Issue.repository_id == repo_id).one().title == "Existing preserved issue"
    assert db_session.query(PullRequest).filter(PullRequest.repository_id == repo_id).count() == 1


@pytest.mark.asyncio
async def test_concurrent_ingestion_prevents_duplicates_and_computes_accurate_counts(client, auth_headers, db_session, test_user):
    """
    Concurrent rel='last' pagination deduplicates boundary-shift duplicates, excludes PR items
    from issues, preserves separate open/closed/merged PR counts, and remains idempotent across resyncs.
    """
    job1 = IngestionJob(user_id=test_user.id, repository_name="acme/counts-repo", status="pending")
    db_session.add(job1)
    db_session.commit()
    job1_id = job1.id
    user_id = test_user.id

    async def mocked_get(url: str, **kwargs):
        if url.endswith("/repos/acme/counts-repo"):
            return _make_response(
                url,
                {
                    "id": 77002,
                    "full_name": "acme/counts-repo",
                    "name": "counts-repo",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/counts-repo",
                    "open_issues_count": 4,
                },
            )
        if "/issues" in url:
            page = _extract_page(url, kwargs.get("params"))
            base = f"{GitHubClient.BASE_URL}/repos/acme/counts-repo/issues?state=all&per_page=100&sort=created&direction=desc"
            if page == 1:
                return _make_response(
                    url,
                    [
                        {"id": 1001, "number": 1, "title": "Open 1", "state": "open", "labels": []},
                        {"id": 1002, "number": 2, "title": "Closed 1", "state": "closed", "labels": []},
                        {"id": 9999, "number": 10, "title": "PR in issues", "state": "open", "pull_request": {}, "labels": []},
                    ],
                    headers={"Link": f'<{base}&page=2>; rel="next", <{base}&page=2>; rel="last"'},
                )
            return _make_response(
                url,
                [
                    # Boundary duplicate of id=1002 + new open issue id=1003
                    {"id": 1002, "number": 2, "title": "Closed 1", "state": "closed", "labels": []},
                    {"id": 1003, "number": 3, "title": "Open 2", "state": "open", "labels": []},
                ],
            )
        if url.endswith("/pulls") or ("/pulls?" in url and "/commits" not in url and "/files" not in url):
            page = _extract_page(url, kwargs.get("params"))
            base = f"{GitHubClient.BASE_URL}/repos/acme/counts-repo/pulls?state=all&per_page=100&sort=created&direction=desc"
            if page == 1:
                return _make_response(
                    url,
                    [
                        {"id": 2001, "number": 10, "title": "Open PR", "state": "open", "merged_at": None, "labels": []},
                        {"id": 2002, "number": 11, "title": "Merged PR", "state": "closed", "merged_at": "2026-01-05T00:00:00Z", "labels": []},
                    ],
                    headers={"Link": f'<{base}&page=2>; rel="next", <{base}&page=2>; rel="last"'},
                )
            return _make_response(
                url,
                [
                    # Boundary duplicate of id=2002 + unmerged closed PR id=2003
                    {"id": 2002, "number": 11, "title": "Merged PR", "state": "closed", "merged_at": "2026-01-05T00:00:00Z", "labels": []},
                    {"id": 2003, "number": 12, "title": "Closed PR", "state": "closed", "merged_at": None, "labels": []},
                ],
            )
        if "/commits" in url or "/files" in url:
            return _make_response(url, [])
        raise AssertionError(f"Unexpected URL: {url}")

    service = IngestionService(github_client=GitHubClient(token="dummy"))
    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_get),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await service.run_ingestion_job(job1_id)
        repo_row = db_session.query(Repository).filter(Repository.full_name == "acme/counts-repo").one()
        job2 = IngestionJob(
            user_id=user_id,
            repository_id=repo_row.id,
            repository_name="acme/counts-repo",
            status="pending",
        )
        db_session.add(job2)
        db_session.commit()
        await service.run_ingestion_job(job2.id)

    res = client.get("/api/repositories", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()[0]
    assert data["stored_issues_count"] == 3
    assert data["stored_open_issues_count"] == 2
    assert data["stored_closed_issues_count"] == 1
    assert data["open_issues_count"] == 2
    assert data["stored_prs_count"] == 3
    assert data["stored_open_prs_count"] == 1
    assert data["stored_merged_prs_count"] == 1
    assert data["stored_closed_prs_count"] == 1


@pytest.mark.asyncio
async def test_concurrent_pr_commits_and_files_and_bounded_pre_enrichment(db_session, test_user):
    """
    PR commits and changed files are fetched concurrently (both inside ingest_pull_request_diffs
    and across the up-to-3 pre-enriched PRs during run_ingestion_job), while DB writes remain serialized.
    """
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=88001,
        full_name="acme/pr-enrich",
        name="pr-enrich",
        owner="acme",
        html_url="https://github.com/acme/pr-enrich",
    )
    db_session.add(repo)
    db_session.flush()
    pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=88010,
        pr_number=10,
        title="PR 10",
        state="open",
        is_merged=False,
        labels=[],
        html_url="https://github.com/acme/pr-enrich/pull/10",
    )
    db_session.add(pr)
    db_session.commit()

    commits_started = asyncio.Event()
    files_started = asyncio.Event()
    single_pr_overlap = False

    async def mocked_single_pr_get(url: str, **kwargs):
        nonlocal single_pr_overlap
        if "/commits" in url:
            commits_started.set()
            await asyncio.wait_for(files_started.wait(), timeout=2.0)
            single_pr_overlap = True
            return _make_response(
                url,
                [
                    {
                        "sha": "abc123",
                        "commit": {"message": "feat: add", "author": {"name": "dev", "email": "d@x.com", "date": "2026-01-01T00:00:00Z"}},
                        "html_url": "https://github.com/acme/pr-enrich/commit/abc123",
                    }
                ],
            )
        if "/files" in url:
            files_started.set()
            await asyncio.wait_for(commits_started.wait(), timeout=2.0)
            single_pr_overlap = True
            return _make_response(
                url,
                [
                    {
                        "filename": "app.py",
                        "status": "modified",
                        "additions": 3,
                        "deletions": 1,
                        "changes": 4,
                        "patch": "@@ -1 +1 @@\n-x\n+y",
                        "sha": "f1",
                    }
                ],
            )
        raise AssertionError(f"Unexpected URL: {url}")

    ing = IngestionService(github_client=GitHubClient(token="dummy"))
    with patch("httpx.AsyncClient.get", side_effect=mocked_single_pr_get):
        c_cnt, d_cnt = await ing.ingest_pull_request_diffs(db_session, repo, pr, raise_on_error=True)

    assert single_pr_overlap is True
    assert (c_cnt, d_cnt) == (1, 1)
    assert db_session.query(Commit).filter(Commit.pull_request_id == pr.id).count() == 1
    assert db_session.query(CodeDiff).filter(CodeDiff.pull_request_id == pr.id).count() == 1

    # Now test bounded concurrent pre-enrichment across 3 recent PRs in run_ingestion_job
    job = IngestionJob(user_id=test_user.id, repository_name="acme/pr-multi", status="pending")
    db_session.add(job)
    db_session.commit()

    in_flight_enrich = 0
    max_in_flight_enrich = 0

    async def mocked_multi_pr_get(url: str, **kwargs):
        nonlocal in_flight_enrich, max_in_flight_enrich
        if url.endswith("/repos/acme/pr-multi"):
            return _make_response(
                url,
                {
                    "id": 88002,
                    "full_name": "acme/pr-multi",
                    "name": "pr-multi",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/pr-multi",
                    "open_issues_count": 0,
                },
            )
        if "/issues" in url:
            return _make_response(url, [])
        if url.endswith("/pulls"):
            return _make_response(
                url,
                [
                    {
                        "id": 900 + n,
                        "number": n,
                        "title": f"PR {n}",
                        "state": "open",
                        "labels": [],
                        "created_at": f"2026-01-0{n}T00:00:00Z",
                        "updated_at": f"2026-01-0{n}T00:00:00Z",
                        "html_url": f"https://github.com/acme/pr-multi/pull/{n}",
                    }
                    for n in range(1, 5)
                ],
            )
        if "/commits" in url or "/files" in url:
            in_flight_enrich += 1
            max_in_flight_enrich = max(max_in_flight_enrich, in_flight_enrich)
            try:
                await asyncio.sleep(0.02)
                pr_num = url.split("/")[-2]
                if "/commits" in url:
                    return _make_response(
                        url,
                        [
                            {
                                "sha": f"sha-{pr_num}",
                                "commit": {"message": f"msg {pr_num}", "author": {"name": "dev", "date": "2026-01-01T00:00:00Z"}},
                            }
                        ],
                    )
                return _make_response(
                    url,
                    [
                        {
                            "filename": f"file_{pr_num}.py",
                            "status": "added",
                            "additions": 1,
                            "deletions": 0,
                            "changes": 1,
                            "patch": "@@ -0,0 +1 @@\n+pass",
                        }
                    ],
                )
            finally:
                in_flight_enrich -= 1
        raise AssertionError(f"Unexpected URL: {url}")

    multi_service = IngestionService(github_client=GitHubClient(token="dummy"))
    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_multi_pr_get),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await multi_service.run_ingestion_job(job.id)

    multi_repo = db_session.query(Repository).filter(Repository.full_name == "acme/pr-multi").one()
    assert 2 <= max_in_flight_enrich <= 5
    # Only the 3 most recent PRs (#4, #3, #2) are pre-enriched
    assert db_session.query(Commit).filter(Commit.repository_id == multi_repo.id).count() == 3
    assert db_session.query(CodeDiff).filter(CodeDiff.repository_id == multi_repo.id).count() == 3


@pytest.mark.asyncio
async def test_existing_github_client_retries_and_security_validations_preserved():
    """Transient 503 retries, 401/404 mappings, unsafe pagination rejection, and async context cleanup work."""
    attempts = 0

    async def mocked_retry_get(url: str, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _make_response(url, {"message": "Service Unavailable"}, status_code=503)
        return _make_response(url, {"id": 1, "full_name": "o/r"})

    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_retry_get),
        patch("app.services.github_client.asyncio.sleep", AsyncMock()),
    ):
        async with GitHubClient(token="dummy") as client:
            repo = await client.get_repository("o", "r")
            assert repo["full_name"] == "o/r"
    assert attempts == 2
    assert client._client is None

    # 401 and 404 still raise specific exceptions
    client2 = GitHubClient(token="bad")
    with patch(
        "httpx.AsyncClient.get",
        AsyncMock(return_value=_make_response("https://api.github.com/repos/o/r", {"message": "Bad creds"}, status_code=401)),
    ):
        with pytest.raises(GitHubAuthError):
            await client2.get_repository("o", "r")

    with patch(
        "httpx.AsyncClient.get",
        AsyncMock(return_value=_make_response("https://api.github.com/repos/o/r", {"message": "Not Found"}, status_code=404)),
    ):
        with pytest.raises(GitHubNotFoundError):
            await client2.get_repository("o", "r")

    # Unsafe rel='last' or rel='next' host must be rejected
    evil_url = "https://evil.example.com/repos/o/r/issues?page=2"
    with patch(
        "httpx.AsyncClient.get",
        AsyncMock(
            return_value=_make_response(
                "https://api.github.com/repos/o/r/issues",
                [{"id": 1}],
                headers={"Link": f'<{evil_url}>; rel="next", <{evil_url}>; rel="last"'},
            )
        ),
    ):
        with pytest.raises(GitHubAPIError):
            await client2.get_issues("o", "r")


@pytest.mark.asyncio
async def test_ambiguous_rel_last_falls_back_to_sequential_pagination():
    """When rel='last' uses incompatible/cursor query params, GitHubClient does not guess page counts."""
    client = GitHubClient(token="dummy")
    base = f"{client.BASE_URL}/repos/owner/repo/issues"
    seen_urls: list[str] = []

    async def mocked_get(url: str, **kwargs):
        seen_urls.append(url)
        if len(seen_urls) == 1:
            return _make_response(
                url,
                [{"id": 1}],
                headers={
                    "Link": (
                        f'<{base}?after=cursor_abc>; rel="next", '
                        f'<{base}?page=5>; rel="last"'
                    )
                },
            )
        return _make_response(url, [{"id": 2}])

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        items = await client.get_issues("owner", "repo")

    assert [i["id"] for i in items] == [1, 2]
    assert len(seen_urls) == 2
    assert seen_urls[1] == f"{base}?after=cursor_abc"


@pytest.mark.asyncio
async def test_pr_diff_enrichment_partial_failure_tolerance_and_raise_on_error(db_session, test_user):
    """
    When raise_on_error=False, a commits error still persists concurrently fetched files.
    When raise_on_error=True, errors roll back and propagate cleanly.
    """
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=88009,
        full_name="acme/pr-partial",
        name="pr-partial",
        owner="acme",
        html_url="https://github.com/acme/pr-partial",
    )
    db_session.add(repo)
    db_session.flush()
    pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=88019,
        pr_number=19,
        title="PR 19",
        state="open",
        is_merged=False,
        labels=[],
        html_url="https://github.com/acme/pr-partial/pull/19",
    )
    db_session.add(pr)
    db_session.commit()

    async def mocked_partial_get(url: str, **kwargs):
        if "/commits" in url:
            return _make_response(
                url,
                {"message": "API rate limit exceeded"},
                status_code=403,
                headers={"x-ratelimit-remaining": "0"},
            )
        if "/files" in url:
            return _make_response(
                url,
                [
                    {
                        "filename": "kept.py",
                        "status": "added",
                        "additions": 2,
                        "deletions": 0,
                        "changes": 2,
                        "patch": "@@ -0,0 +1,2 @@\n+a=1\n+b=2",
                    }
                ],
            )
        raise AssertionError(f"Unexpected URL: {url}")

    ing = IngestionService(github_client=GitHubClient(token="dummy"))
    with patch("httpx.AsyncClient.get", side_effect=mocked_partial_get):
        c_cnt, d_cnt = await ing.ingest_pull_request_diffs(db_session, repo, pr, raise_on_error=False)
        assert (c_cnt, d_cnt) == (0, 1)
        assert db_session.query(CodeDiff).filter(CodeDiff.pull_request_id == pr.id).count() == 1

        with pytest.raises(GitHubRateLimitError):
            await ing.ingest_pull_request_diffs(db_session, repo, pr, raise_on_error=True)


@pytest.mark.asyncio
async def test_issues_missing_rel_last_uses_bounded_concurrent_numeric_waves_final_partial_page():
    """
    When /issues omits rel='last' (cursor-based Link header with page= and after=),
    GitHubClient validates page 2->3 progression and fetches remaining pages in bounded
    concurrent waves of 4 until the final partial page, preserving exact order.
    """
    client = GitHubClient(token="dummy")
    total_pages = 8
    per_page = 100
    in_flight = 0
    max_in_flight = 0
    requested_urls: list[str] = []
    base = f"{client.BASE_URL}/repositories/637282984/issues?state=all&per_page={per_page}&sort=created&direction=desc"

    async def mocked_get(url: str, **kwargs):
        nonlocal in_flight, max_in_flight
        requested_urls.append(url)
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.015)
            page = _extract_page(url, kwargs.get("params"))
            if page > total_pages:
                return _make_response(url, [])
            count = 37 if page == total_pages else per_page
            items = [{"id": page * 1000 + i, "number": page * 1000 + i} for i in range(count)]
            headers = {}
            if page < total_pages:
                headers["Link"] = f'<{base}&page={page + 1}&after=cur_{page + 1}>; rel="next"'
            return _make_response(url, items, headers=headers)
        finally:
            in_flight -= 1

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        issues = await client.get_issues("kunjgit", "GameZone", per_page=per_page)

    expected_ids = [
        page * 1000 + i
        for page in range(1, total_pages + 1)
        for i in range(37 if page == total_pages else per_page)
    ]
    assert [item["id"] for item in issues] == expected_ids
    assert 2 <= max_in_flight <= 4
    # Pages 4..8 are numeric probes without cursor params
    page4_urls = [u for u in requested_urls if "page=4" in u]
    assert page4_urls and "after=" not in page4_urls[0]


@pytest.mark.asyncio
async def test_issues_wave_stops_cleanly_on_empty_terminal_page():
    """When the last non-empty page is full (100 items), wave probing detects the empty terminal page and stops."""
    client = GitHubClient(token="dummy")
    total_pages = 4
    per_page = 100
    base = f"{client.BASE_URL}/repositories/12345/issues?state=all&per_page={per_page}&sort=created&direction=desc"
    requested_pages: list[int] = []

    async def mocked_get(url: str, **kwargs):
        page = _extract_page(url, kwargs.get("params"))
        requested_pages.append(page)
        if page > total_pages:
            return _make_response(url, [])
        items = [{"id": page * 1000 + i, "number": page * 1000 + i} for i in range(per_page)]
        headers = {}
        if page < total_pages:
            headers["Link"] = f'<{base}&page={page + 1}&after=cur_{page + 1}>; rel="next"'
        return _make_response(url, items, headers=headers)

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        issues = await client.get_issues("owner", "repo", per_page=per_page)

    assert len(issues) == 400
    assert [item["id"] for item in issues] == [
        page * 1000 + i for page in range(1, 5) for i in range(per_page)
    ]
    # Stopped after wave 1 ([3, 4, 5, 6]); did not probe wave 2 ([7, 8, 9, 10])
    assert max(requested_pages) <= 6


@pytest.mark.asyncio
async def test_issues_wave_api_failure_cancels_tasks_and_does_not_return_partial():
    """An API error inside a wave raises GitHubAPIError without returning partial issues and stops subsequent waves."""
    client = GitHubClient(token="dummy")
    per_page = 100
    base = f"{client.BASE_URL}/repositories/12345/issues?state=all&per_page={per_page}&sort=created&direction=desc"
    requested_pages: list[int] = []

    async def mocked_get(url: str, **kwargs):
        page = _extract_page(url, kwargs.get("params"))
        requested_pages.append(page)
        if page == 5:
            return _make_response(url, {"message": "Internal Server Error"}, status_code=500)
        items = [{"id": page * 1000 + i} for i in range(per_page)]
        headers = {"Link": f'<{base}&page={page + 1}&after=cur_{page + 1}>; rel="next"'}
        return _make_response(url, items, headers=headers)

    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_get),
        patch("app.services.github_client.asyncio.sleep", AsyncMock()),
    ):
        with pytest.raises(GitHubAPIError):
            await client.get_issues("owner", "repo", per_page=per_page)

    assert max(requested_pages) <= 6


@pytest.mark.asyncio
async def test_issues_wave_rate_limit_propagates_and_cancels():
    """A 403/429 secondary rate limit mid-wave propagates GitHubRateLimitError and cancels later waves."""
    client = GitHubClient(token="dummy")
    per_page = 100
    base = f"{client.BASE_URL}/repositories/12345/issues?state=all&per_page={per_page}&sort=created&direction=desc"
    requested_pages: list[int] = []

    async def mocked_get(url: str, **kwargs):
        page = _extract_page(url, kwargs.get("params"))
        requested_pages.append(page)
        if page == 4:
            return _make_response(
                url,
                {"message": "You have exceeded a secondary rate limit"},
                status_code=403,
                headers={"x-ratelimit-remaining": "4995"},
            )
        items = [{"id": page * 1000 + i} for i in range(per_page)]
        headers = {"Link": f'<{base}&page={page + 1}&after=cur_{page + 1}>; rel="next"'}
        return _make_response(url, items, headers=headers)

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        with pytest.raises(GitHubRateLimitError):
            await client.get_issues("owner", "repo", per_page=per_page)

    assert max(requested_pages) <= 6


@pytest.mark.asyncio
async def test_issues_wave_deduplicates_and_preserves_exact_issue_and_pr_counts(client, auth_headers, db_session, test_user):
    """
    End-to-end IngestionService sync with multi-page /issues (no rel='last'), mixed PR items,
    duplicate issue records across pages, and separate /pulls results produces exact counts and no duplicates.
    """
    job = IngestionJob(user_id=test_user.id, repository_name="acme/wave-counts", status="pending")
    db_session.add(job)
    db_session.commit()
    job_id = job.id

    per_page = 10
    issue_base = f"{GitHubClient.BASE_URL}/repositories/99001/issues?state=all&per_page={per_page}&sort=created&direction=desc"
    # Note: get_issues uses per_page=100 in run_ingestion_job, so build 4 pages with 100 items on 1..3
    real_per_page = 100
    issue_base = f"{GitHubClient.BASE_URL}/repositories/99001/issues?state=all&per_page={real_per_page}&sort=created&direction=desc"

    def _issue(iid: int, state: str = "open"):
        return {
            "id": 10000 + iid,
            "number": iid,
            "title": f"Issue {iid}",
            "state": state,
            "labels": [],
            "html_url": f"https://github.com/acme/wave-counts/issues/{iid}",
        }

    def _pr_stub(pid: int):
        return {
            "id": 90000 + pid,
            "number": 1000 + pid,
            "title": f"PR stub {pid}",
            "state": "open",
            "pull_request": {"url": f"https://api.github.com/repos/acme/wave-counts/pulls/{1000 + pid}"},
            "labels": [],
        }

    # 210 unique real issues (130 open, 80 closed) + PR stubs + 2 duplicate issue records across waves
    p1 = [_issue(i, "open") for i in range(1, 81)] + [_pr_stub(i) for i in range(1, 21)]
    p2 = [_issue(i, "open" if i <= 130 else "closed") for i in range(81, 161)] + [_pr_stub(i) for i in range(21, 41)]
    # Boundary duplicate of issue 160 + issues 161..210 (closed) + PR stubs
    p3 = [_issue(160, "closed")] + [_issue(i, "closed") for i in range(161, 211)] + [_pr_stub(i) for i in range(41, 90)]
    # Duplicate of issue 210 on page 4 (final partial page)
    p4 = [_issue(210, "closed")]

    pr_payload = [
        {"id": 8001, "number": 1001, "title": "Open PR", "state": "open", "merged_at": None, "labels": []},
        {"id": 8002, "number": 1002, "title": "Merged PR", "state": "closed", "merged_at": "2026-01-03T00:00:00Z", "labels": []},
        {"id": 8003, "number": 1003, "title": "Closed PR", "state": "closed", "merged_at": None, "labels": []},
    ]

    async def mocked_get(url: str, **kwargs):
        if url.endswith("/repos/acme/wave-counts"):
            return _make_response(
                url,
                {
                    "id": 99001,
                    "full_name": "acme/wave-counts",
                    "name": "wave-counts",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/wave-counts",
                    "open_issues_count": 131,
                },
            )
        if "/issues" in url:
            page = _extract_page(url, kwargs.get("params"))
            pages = {1: p1, 2: p2, 3: p3, 4: p4}
            data = pages.get(page, [])
            headers = {}
            if page < 4:
                headers["Link"] = f'<{issue_base}&page={page + 1}&after=c_{page + 1}>; rel="next"'
            return _make_response(url, data, headers=headers)
        if url.endswith("/pulls"):
            return _make_response(url, pr_payload)
        if "/commits" in url or "/files" in url:
            return _make_response(url, [])
        raise AssertionError(f"Unexpected URL: {url}")

    service = IngestionService(github_client=GitHubClient(token="dummy"))
    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_get),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await service.run_ingestion_job(job_id)

    res = client.get("/api/repositories", headers=auth_headers)
    assert res.status_code == 200
    repo_json = res.json()[0]
    assert repo_json["stored_issues_count"] == 210
    assert repo_json["stored_open_issues_count"] == 130
    assert repo_json["stored_closed_issues_count"] == 80
    assert repo_json["open_issues_count"] == 130
    assert repo_json["stored_prs_count"] == 3
    assert repo_json["stored_open_prs_count"] == 1
    assert repo_json["stored_merged_prs_count"] == 1
    assert repo_json["stored_closed_prs_count"] == 1


@pytest.mark.asyncio
async def test_repository_with_no_issues_and_repository_with_only_prs(client, auth_headers, db_session, test_user):
    """Repositories with 0 issues or only PRs across multiple /issues pages persist 0 issues and accurate PR counts."""
    user_id = test_user.id
    # Case A: Empty repo (0 issues, 0 PRs)
    job_empty = IngestionJob(user_id=user_id, repository_name="acme/empty-repo", status="pending")
    db_session.add(job_empty)
    db_session.commit()

    async def mocked_empty(url: str, **kwargs):
        if url.endswith("/repos/acme/empty-repo"):
            return _make_response(
                url,
                {
                    "id": 77101,
                    "full_name": "acme/empty-repo",
                    "name": "empty-repo",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/empty-repo",
                    "open_issues_count": 0,
                },
            )
        if "/issues" in url or "/pulls" in url:
            return _make_response(url, [])
        raise AssertionError(f"Unexpected URL: {url}")

    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_empty),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await IngestionService(github_client=GitHubClient(token="dummy")).run_ingestion_job(job_empty.id)

    # Case B: Repository with ONLY PRs (250 PRs across 3 /issues pages without rel='last', 0 real issues)
    job_prs_only = IngestionJob(user_id=user_id, repository_name="acme/prs-only", status="pending")
    db_session.add(job_prs_only)
    db_session.commit()

    base_issues = f"{GitHubClient.BASE_URL}/repositories/77102/issues?state=all&per_page=100&sort=created&direction=desc"
    base_pulls = f"{GitHubClient.BASE_URL}/repositories/77102/pulls?state=all&per_page=100&sort=created&direction=desc"

    async def mocked_prs_only(url: str, **kwargs):
        if url.endswith("/repos/acme/prs-only"):
            return _make_response(
                url,
                {
                    "id": 77102,
                    "full_name": "acme/prs-only",
                    "name": "prs-only",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/prs-only",
                    "open_issues_count": 250,
                },
            )
        if "/issues" in url:
            page = _extract_page(url, kwargs.get("params"))
            if page > 3:
                return _make_response(url, [])
            count = 50 if page == 3 else 100
            items = [
                {
                    "id": 900000 + (page - 1) * 100 + i,
                    "number": (page - 1) * 100 + i + 1,
                    "title": f"PR {i}",
                    "state": "open",
                    "pull_request": {"url": "https://api.github.com/repos/acme/prs-only/pulls/1"},
                    "labels": [],
                }
                for i in range(count)
            ]
            headers = {"Link": f'<{base_issues}&page={page + 1}&after=c_{page + 1}>; rel="next"'} if page < 3 else {}
            return _make_response(url, items, headers=headers)
        if "/pulls" in url and "/commits" not in url and "/files" not in url:
            page = _extract_page(url, kwargs.get("params"))
            count = 50 if page == 3 else 100
            items = [
                {
                    "id": 800000 + (page - 1) * 100 + i,
                    "number": (page - 1) * 100 + i + 1,
                    "title": f"PR {i}",
                    "state": "open",
                    "merged_at": None,
                    "labels": [],
                }
                for i in range(count)
            ]
            headers = (
                {"Link": f'<{base_pulls}&page={page + 1}>; rel="next", <{base_pulls}&page=3>; rel="last"'}
                if page < 3
                else {}
            )
            return _make_response(url, items, headers=headers)
        if "/commits" in url or "/files" in url:
            return _make_response(url, [])
        raise AssertionError(f"Unexpected URL: {url}")

    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_prs_only),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await IngestionService(github_client=GitHubClient(token="dummy")).run_ingestion_job(job_prs_only.id)

    res = client.get("/api/repositories", headers=auth_headers)
    assert res.status_code == 200
    by_name = {r["full_name"]: r for r in res.json()}
    assert by_name["acme/empty-repo"]["stored_issues_count"] == 0
    assert by_name["acme/empty-repo"]["stored_prs_count"] == 0
    assert by_name["acme/prs-only"]["stored_issues_count"] == 0
    assert by_name["acme/prs-only"]["open_issues_count"] == 0
    assert by_name["acme/prs-only"]["stored_prs_count"] == 250
    assert by_name["acme/prs-only"]["stored_open_prs_count"] == 250


@pytest.mark.asyncio
async def test_issues_wave_probing_skipped_when_pagination_pattern_invalid():
    """If page 2 rel='next' does not increment numeric page (2->3), falls back safely to sequential rel='next'."""
    client = GitHubClient(token="dummy")
    base = f"{client.BASE_URL}/repos/owner/repo/issues"
    seen_urls: list[str] = []

    async def mocked_get(url: str, **kwargs):
        seen_urls.append(url)
        idx = len(seen_urls)
        if idx == 1:
            return _make_response(
                url,
                [{"id": i} for i in range(100)],
                headers={"Link": f'<{base}?state=all&per_page=100&page=2&sort=created&direction=desc>; rel="next"'},
            )
        if idx == 2:
            # Non-sequential page jump / custom token -> pattern validation must reject numeric probing
            return _make_response(
                url,
                [{"id": i} for i in range(100, 200)],
                headers={"Link": f'<{base}?state=all&per_page=100&page=99&sort=created&direction=desc>; rel="next"'},
            )
        return _make_response(url, [{"id": 200}])

    with patch("httpx.AsyncClient.get", side_effect=mocked_get):
        items = await client.get_issues("owner", "repo")

    assert len(items) == 201
    assert len(seen_urls) == 3
    assert "page=99" in seen_urls[2]
