from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from app.models.ingestion_job import IngestionJob
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.repository import Repository
from app.services.github_client import (
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from app.services.ingestion_service import IngestionService

def test_get_ingestion_job_status(client, auth_headers, db_session, test_user):
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="psf/black",
        status="running",
    )
    db_session.add(job)
    db_session.commit()
    job_id = job.id

    res = client.get(f"/api/jobs/{job.id}", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["id"] == job.id
    assert data["status"] == "running"
    assert data["repository_name"] == "psf/black"

def test_get_ingestion_job_not_found(client, auth_headers):
    res = client.get("/api/jobs/99999", headers=auth_headers)
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()

def test_github_client_headers_and_url():
    client_default = GitHubClient()
    assert "User-Agent" in client_default.headers
    assert "application/vnd.github.v3+json" in client_default.headers["Accept"]

    client_with_token = GitHubClient(token="ghp_testtoken123")
    assert client_with_token.headers["Authorization"] == "Bearer ghp_testtoken123"

@pytest.mark.asyncio
async def test_github_client_handles_rate_limit_error():
    client = GitHubClient()
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 403
    mock_response.headers = {"x-ratelimit-remaining": "0"}
    mock_response.text = "API rate limit exceeded for user"
    mock_response.is_error = True

    with patch("httpx.AsyncClient.get", AsyncMock(return_value=mock_response)):
        with pytest.raises(GitHubRateLimitError) as exc_info:
            await client.get_repository("owner", "repo")
        assert "rate limit exceeded" in str(exc_info.value).lower()

@pytest.mark.asyncio
async def test_github_client_handles_not_found_error():
    client = GitHubClient()
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 404
    mock_response.headers = {}
    mock_response.text = '{"message": "Not Found"}'
    mock_response.is_error = True

    with patch("httpx.AsyncClient.get", AsyncMock(return_value=mock_response)):
        with pytest.raises(GitHubNotFoundError) as exc_info:
            await client.get_repository("nonexistent", "repo")
        assert "not found" in str(exc_info.value).lower()

@pytest.mark.asyncio
async def test_github_client_filters_pull_requests():
    client = GitHubClient()
    # GitHub issues API returns items where PRs have 'pull_request' key
    api_items = [
        {"id": 1, "number": 10, "title": "Actual Issue", "body": "Issue text", "labels": []},
        {"id": 2, "number": 11, "title": "Pull Request Title", "body": "PR text", "pull_request": {}, "labels": []},
        {"id": 3, "number": 12, "title": "Second Issue", "body": "Second issue text", "labels": []},
    ]

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.is_error = False
    mock_response.json.return_value = api_items

    with patch("httpx.AsyncClient.get", AsyncMock(return_value=mock_response)):
        issues = await client.get_issues("owner", "repo", max_pages=1, per_page=100)
        assert len(issues) == 2
        assert issues[0]["title"] == "Actual Issue"
        assert issues[1]["title"] == "Second Issue"

@pytest.mark.asyncio
async def test_github_client_fetches_pull_requests_across_three_linked_pages(caplog):
    caplog.set_level("INFO", logger="app.services.github_client")
    client = GitHubClient()
    first_url = f"{client.BASE_URL}/repos/owner/repo/pulls"
    second_url = f"{first_url}?state=all&per_page=100&page=2"
    third_url = f"{first_url}?state=all&per_page=100&page=3"
    first_page = httpx.Response(
        200,
        json=[{"id": item_id} for item_id in range(100)],
        headers={"Link": f'<{second_url}>; rel="next"'},
        request=httpx.Request("GET", first_url),
    )
    second_page = httpx.Response(
        200,
        json=[{"id": item_id} for item_id in range(100, 200)],
        headers={"Link": f'<{third_url}>; rel="next"'},
        request=httpx.Request("GET", second_url),
    )
    third_page = httpx.Response(
        200,
        json=[{"id": item_id} for item_id in range(200, 209)],
        request=httpx.Request("GET", third_url),
    )
    mocked_get = AsyncMock(side_effect=[first_page, second_page, third_page])

    with patch("httpx.AsyncClient.get", mocked_get):
        pulls = await client.get_pull_requests("owner", "repo")

    assert len(pulls) == 209
    assert pulls[0]["id"] == 0
    assert pulls[-1]["id"] == 208
    assert mocked_get.await_count == 3
    assert mocked_get.await_args_list[1].args[0] == second_url
    assert mocked_get.await_args_list[2].args[0] == third_url
    assert "page=1 records=100 has_next_page=True" in caplog.text
    assert "page=2 records=100 has_next_page=True" in caplog.text
    assert "page=3 records=9 has_next_page=False" in caplog.text
    assert "pages_fetched=3 total_records_fetched=209" in caplog.text

@pytest.mark.asyncio
async def test_github_client_follows_next_link_after_empty_pull_request_page():
    client = GitHubClient()
    first_url = f"{client.BASE_URL}/repos/owner/repo/pulls"
    second_url = f"{first_url}?state=all&per_page=100&page=2"
    first_page = httpx.Response(
        200,
        json=[],
        headers={"Link": f'<{second_url}>; rel="next"'},
        request=httpx.Request("GET", first_url),
    )
    second_page = httpx.Response(
        200,
        json=[{"id": 1}],
        request=httpx.Request("GET", second_url),
    )
    mocked_get = AsyncMock(side_effect=[first_page, second_page])

    with patch("httpx.AsyncClient.get", mocked_get):
        pulls = await client.get_pull_requests("owner", "repo")

    assert pulls == [{"id": 1}]
    assert mocked_get.await_count == 2

@pytest.mark.asyncio
async def test_github_client_stops_when_pagination_has_no_next_link():
    client = GitHubClient()
    url = f"{client.BASE_URL}/repos/owner/repo/pulls"
    response = httpx.Response(
        200,
        json=[{"id": 1}],
        request=httpx.Request("GET", url),
    )
    mocked_get = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient.get", mocked_get):
        pulls = await client.get_pull_requests("owner", "repo")

    assert pulls == [{"id": 1}]
    assert mocked_get.await_count == 1

@pytest.mark.asyncio
async def test_github_client_checks_next_page_when_full_page_has_no_link_header():
    client = GitHubClient()
    url = f"{client.BASE_URL}/repos/owner/repo/pulls"
    full_page = httpx.Response(
        200,
        json=[{"id": item_id} for item_id in range(100)],
        request=httpx.Request("GET", url),
    )
    empty_page = httpx.Response(
        200,
        json=[],
        request=httpx.Request("GET", f"{url}?state=all&per_page=100&page=2&sort=created&direction=desc"),
    )
    mocked_get = AsyncMock(side_effect=[full_page, empty_page])

    with patch("httpx.AsyncClient.get", mocked_get):
        pulls = await client.get_pull_requests("owner", "repo")

    assert len(pulls) == 100
    assert mocked_get.await_count == 2

@pytest.mark.asyncio
async def test_github_client_rejects_failed_later_pull_request_page():
    client = GitHubClient()
    first_url = f"{client.BASE_URL}/repos/owner/repo/pulls"
    second_url = f"{first_url}?state=all&per_page=100&page=2"
    first_page = httpx.Response(
        200,
        json=[{"id": item_id} for item_id in range(100)],
        headers={"Link": f'<{second_url}>; rel="next"'},
        request=httpx.Request("GET", first_url),
    )
    failed_page = httpx.Response(
        403,
        json={"message": "API rate limit exceeded"},
        headers={"x-ratelimit-remaining": "0"},
        request=httpx.Request("GET", second_url),
    )

    with patch("httpx.AsyncClient.get", AsyncMock(side_effect=[first_page, failed_page])):
        with pytest.raises(GitHubRateLimitError):
            await client.get_pull_requests("owner", "repo")

@pytest.mark.asyncio
async def test_ingestion_service_e2e_workflow(db_session):
    # Setup test job in the database
    job = IngestionJob(
        repository_name="testowner/testrepo",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()
    job_id = job.id

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_repository = AsyncMock(return_value={
        "id": 998877,
        "full_name": "testowner/testrepo",
        "name": "testrepo",
        "owner": {"login": "testowner"},
        "description": "Mocked Repo for E2E Test",
        "html_url": "https://github.com/testowner/testrepo",
        "language": "Python",
        "stargazers_count": 120,
        "forks_count": 30,
        "open_issues_count": 1,
    })
    mock_client.get_issues = AsyncMock(return_value=[
        {
            "id": 771122,
            "number": 1,
            "title": "Bug in user profile",
            "body": "Profile image does not load",
            "state": "open",
            "user": {"login": "tester"},
            "labels": [{"name": "bug", "color": "red"}],
            "comments": 3,
            "html_url": "https://github.com/testowner/testrepo/issues/1",
            "created_at": "2026-01-01T12:00:00Z",
            "updated_at": "2026-01-02T12:00:00Z",
            "closed_at": None,
        }
    ])
    mock_client.get_pull_requests = AsyncMock(return_value=[])

    service = IngestionService(github_client=mock_client)

    # Patch SessionLocal inside ingestion_service to use our db_session
    with patch("app.services.ingestion_service.SessionLocal", return_value=db_session):
        await service.run_ingestion_job(job_id)

    # Verify job completed
    refreshed_job = db_session.query(IngestionJob).filter(IngestionJob.id == job_id).first()
    assert refreshed_job.status == "completed"
    assert refreshed_job.total_issues_ingested == 1

    # Verify repository saved
    saved_repo = db_session.query(Repository).filter(Repository.full_name == "testowner/testrepo").first()
    assert saved_repo is not None
    assert saved_repo.stargazers_count == 120

    # Verify issue saved
    saved_issue = db_session.query(Issue).filter(Issue.repository_id == saved_repo.id).first()
    assert saved_issue is not None
    assert saved_issue.title == "Bug in user profile"
    assert saved_issue.comments_count == 3

@pytest.mark.asyncio
async def test_ingestion_persists_pull_requests_from_every_page(db_session, test_user):
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="testowner/multipage",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()
    job_id = job.id

    page_size = 100
    page_count = 3
    page_items = [
        {
            "id": 800000 + number,
            "number": number,
            "title": f"Pull request {number}",
            "body": None,
            "state": "open" if number % 2 else "closed",
            "user": {"login": "contributor"},
            "labels": [],
            "created_at": "2026-01-01T12:00:00Z",
            "updated_at": "2026-01-02T12:00:00Z",
            "closed_at": None,
            "merged_at": None,
            "html_url": f"https://github.com/testowner/multipage/pull/{number}",
            "diff_url": f"https://github.com/testowner/multipage/pull/{number}.diff",
        }
        for number in range(1, page_size * 2 + 9)
    ]

    def response(url, data, headers=None):
        return httpx.Response(
            200,
            json=data,
            headers=headers,
            request=httpx.Request("GET", url),
        )

    async def mocked_get(url, **kwargs):
        if url.endswith("/repos/testowner/multipage"):
            return response(url, {
                "id": 880001,
                "full_name": "testowner/multipage",
                "name": "multipage",
                "owner": {"login": "testowner"},
                "html_url": "https://github.com/testowner/multipage",
                "open_issues_count": 0,
            })
        if url.endswith("/issues"):
            return response(url, [])
        if url.endswith("/pulls"):
            page = 1
        elif "/pulls?" in url:
            page = int(url.split("page=")[-1].split("&")[0])
        else:
            raise AssertionError(f"Unexpected GitHub API request: {url}")

        start = (page - 1) * page_size
        items = page_items[start : start + page_size]
        headers = {}
        if page < page_count:
            next_url = (
                f"{GitHubClient.BASE_URL}/repos/testowner/multipage/pulls"
                f"?state=all&per_page={page_size}&page={page + 1}"
            )
            headers["Link"] = f'<{next_url}>; rel="next"'
        return response(url, items, headers)

    service = IngestionService(github_client=GitHubClient())
    service.ingest_pull_request_diffs = AsyncMock(return_value=(0, 0))
    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_get),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
    ):
        await service.run_ingestion_job(job_id)

    saved_repo = db_session.query(Repository).filter(
        Repository.full_name == "testowner/multipage"
    ).one()
    assert db_session.query(PullRequest).filter(
        PullRequest.repository_id == saved_repo.id
    ).count() == len(page_items)
    assert db_session.query(PullRequest.github_pr_id).filter(
        PullRequest.repository_id == saved_repo.id
    ).distinct().count() == len(page_items)

@pytest.mark.asyncio
async def test_repeated_ingestion_updates_pull_request_without_duplicates(db_session, test_user):
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="testowner/testrepo",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()
    job_id = job.id

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_repository = AsyncMock(return_value={
        "id": 998877,
        "full_name": "testowner/testrepo",
        "name": "testrepo",
        "owner": {"login": "testowner"},
        "html_url": "https://github.com/testowner/testrepo",
        "open_issues_count": 1,
    })
    mock_client.get_issues = AsyncMock(return_value=[])
    initial_pr = {
        "id": 998001,
        "number": 17,
        "title": "Initial title",
        "body": "Initial body",
        "state": "open",
        "user": {"login": "contributor"},
        "labels": [],
        "created_at": "2026-01-01T12:00:00Z",
        "updated_at": "2026-01-02T12:00:00Z",
        "closed_at": None,
        "merged_at": None,
        "html_url": "https://github.com/testowner/testrepo/pull/17",
        "diff_url": "https://github.com/testowner/testrepo/pull/17.diff",
    }
    updated_pr = {
        **initial_pr,
        "title": "Updated title",
        "body": "Updated body",
        "state": "closed",
        "updated_at": "2026-02-02T12:00:00Z",
        "closed_at": "2026-02-02T12:00:00Z",
        "merged_at": "2026-02-02T12:00:00Z",
    }
    mock_client.get_pull_requests = AsyncMock(side_effect=[[initial_pr], [updated_pr]])
    service = IngestionService(github_client=mock_client)
    service.ingest_pull_request_diffs = AsyncMock(return_value=(0, 0))

    with patch("app.services.ingestion_service.SessionLocal", return_value=db_session):
        await service.run_ingestion_job(job_id)
        await service.run_ingestion_job(job_id)

    saved_repo = db_session.query(Repository).filter(
        Repository.full_name == "testowner/testrepo"
    ).one()
    stored_prs = db_session.query(PullRequest).filter(
        PullRequest.repository_id == saved_repo.id
    ).all()
    assert len(stored_prs) == 1
    assert stored_prs[0].github_pr_id == 998001
    assert stored_prs[0].title == "Updated title"
    assert stored_prs[0].body == "Updated body"
    assert stored_prs[0].state == "merged"
    assert stored_prs[0].is_merged is True
    assert stored_prs[0].merged_at.isoformat().startswith("2026-02-02")

@pytest.mark.asyncio
async def test_failed_pull_request_sync_preserves_existing_records_and_fails_job(db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=998877,
        full_name="testowner/testrepo",
        name="testrepo",
        owner="testowner",
        html_url="https://github.com/testowner/testrepo",
    )
    db_session.add(repo)
    db_session.flush()
    existing_pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=998001,
        pr_number=17,
        title="Previously stored PR",
        state="open",
        is_merged=False,
        labels=[],
        html_url="https://github.com/testowner/testrepo/pull/17",
    )
    job = IngestionJob(
        user_id=test_user.id,
        repository_id=repo.id,
        repository_name="testowner/testrepo",
        status="pending",
    )
    db_session.add_all([existing_pr, job])
    db_session.commit()
    job_id = job.id
    repo_id = repo.id

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.get_repository = AsyncMock(return_value={
        "id": 998877,
        "full_name": "testowner/testrepo",
        "name": "testrepo",
        "owner": {"login": "testowner"},
        "html_url": "https://github.com/testowner/testrepo",
        "open_issues_count": 1,
    })
    mock_client.get_issues = AsyncMock(return_value=[{
        "id": 998002,
        "number": 18,
        "title": "Issue must not be partially imported",
        "state": "open",
        "labels": [],
        "html_url": "https://github.com/testowner/testrepo/issues/18",
    }])
    mock_client.get_pull_requests = AsyncMock(
        side_effect=GitHubRateLimitError("rate limit exceeded", status_code=403)
    )

    with patch("app.services.ingestion_service.SessionLocal", return_value=db_session):
        await IngestionService(github_client=mock_client).run_ingestion_job(job_id)

    saved_job = db_session.query(IngestionJob).filter(IngestionJob.id == job_id).one()
    assert saved_job.status == "failed"
    assert "rate limit" in saved_job.error_message.lower()
    assert db_session.query(PullRequest).filter(PullRequest.repository_id == repo_id).count() == 1
    assert db_session.query(PullRequest).filter(
        PullRequest.github_pr_id == 998001
    ).one().title == "Previously stored PR"
    assert db_session.query(Issue).filter(
        Issue.repository_id == repo_id
    ).count() == 0


@pytest.mark.asyncio
async def test_ingestion_fetches_all_issue_pages_excludes_prs_and_sets_accurate_counts(
    client, auth_headers, db_session, test_user
):
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="testowner/paginated-repo",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()
    job_id = job.id

    page_size = 100
    # 125 real issues across 2 pages (75 open, 50 closed) + 2 PR items injected in /issues payload + 1 boundary duplicate
    real_issues = [
        {
            "id": 700000 + n,
            "number": n,
            "title": f"Issue #{n}",
            "body": f"Body for issue {n}",
            "state": "open" if n <= 75 else "closed",
            "user": {"login": "reporter"},
            "labels": [{"name": "bug", "color": "d73a4a"}] if n % 2 else [],
            "comments": 1,
            "created_at": "2026-01-01T12:00:00Z",
            "updated_at": "2026-01-02T12:00:00Z",
            "closed_at": None if n <= 75 else "2026-01-03T12:00:00Z",
            "html_url": f"https://github.com/testowner/paginated-repo/issues/{n}",
        }
        for n in range(1, 126)
    ]
    pr_mixed_into_issues = [
        {
            "id": 790001,
            "number": 201,
            "title": "PR returned by GitHub issues endpoint",
            "state": "open",
            "pull_request": {"url": "https://api.github.com/repos/testowner/paginated-repo/pulls/201"},
            "labels": [],
            "html_url": "https://github.com/testowner/paginated-repo/pull/201",
        }
    ]
    page1_payload = real_issues[:99] + pr_mixed_into_issues
    # Page 2 includes a boundary shift duplicate of real_issues[98] plus items 100..125
    page2_payload = [real_issues[98]] + real_issues[99:]

    pr_payload = [
        {
            "id": 890001,
            "number": 201,
            "title": "PR #201 open",
            "state": "open",
            "merged_at": None,
            "labels": [],
            "created_at": "2026-01-05T12:00:00Z",
            "updated_at": "2026-01-05T12:00:00Z",
            "html_url": "https://github.com/testowner/paginated-repo/pull/201",
        },
        {
            "id": 890002,
            "number": 202,
            "title": "PR #202 merged",
            "state": "closed",
            "merged_at": "2026-01-06T12:00:00Z",
            "closed_at": "2026-01-06T12:00:00Z",
            "labels": [],
            "created_at": "2026-01-05T12:00:00Z",
            "updated_at": "2026-01-06T12:00:00Z",
            "html_url": "https://github.com/testowner/paginated-repo/pull/202",
        },
    ]

    def response(url, data, headers=None):
        return httpx.Response(200, json=data, headers=headers, request=httpx.Request("GET", url))

    async def mocked_get(url, **kwargs):
        if url.endswith("/repos/testowner/paginated-repo"):
            # GitHub raw open_issues_count combines open issues (75) + open PRs (1) = 76
            return response(url, {
                "id": 770001,
                "full_name": "testowner/paginated-repo",
                "name": "paginated-repo",
                "owner": {"login": "testowner"},
                "html_url": "https://github.com/testowner/paginated-repo",
                "open_issues_count": 76,
            })
        if url.endswith("/issues"):
            next_url = f"{GitHubClient.BASE_URL}/repos/testowner/paginated-repo/issues?state=all&per_page={page_size}&page=2"
            return response(url, page1_payload, {"Link": f'<{next_url}>; rel="next"'})
        if "/issues?" in url and "page=2" in url:
            return response(url, page2_payload)
        if url.endswith("/pulls"):
            return response(url, pr_payload)
        raise AssertionError(f"Unexpected URL: {url}")

    service = IngestionService(github_client=GitHubClient())
    service.ingest_pull_request_diffs = AsyncMock(return_value=(0, 0))
    arch_mock = AsyncMock(return_value=None)

    with (
        patch("httpx.AsyncClient.get", side_effect=mocked_get),
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", arch_mock),
    ):
        await service.run_ingestion_job(job_id)

    saved_job = db_session.query(IngestionJob).filter(IngestionJob.id == job_id).one()
    assert saved_job.status == "completed"
    # Deduplicated count across 125 unique issues (excluding PR and page-shift duplicate)
    assert saved_job.total_issues_ingested == 125
    assert arch_mock.await_count == 1  # Confirms no settings NameError prevented hook execution

    repos_res = client.get("/api/repositories", headers=auth_headers)
    assert repos_res.status_code == 200
    repo_json = repos_res.json()[0]
    assert repo_json["open_issues_count"] == 75
    assert repo_json["stored_issues_count"] == 125
    assert repo_json["stored_open_issues_count"] == 75
    assert repo_json["stored_closed_issues_count"] == 50
    assert repo_json["stored_prs_count"] == 2
    assert repo_json["stored_open_prs_count"] == 1
    assert repo_json["stored_merged_prs_count"] == 1
    assert repo_json["stored_closed_prs_count"] == 0
    assert repo_json["indexing_status"] == "not_indexed"


@pytest.mark.asyncio
async def test_repeated_sync_updates_counts_without_duplicates_and_completes_before_embeddings(
    client, auth_headers, db_session, test_user
):
    job1 = IngestionJob(
        user_id=test_user.id,
        repository_name="testowner/repeat-repo",
        status="pending",
    )
    db_session.add(job1)
    db_session.commit()
    job1_id = job1.id
    user_id = test_user.id

    repo_meta = {
        "id": 660001,
        "full_name": "testowner/repeat-repo",
        "name": "repeat-repo",
        "owner": {"login": "testowner"},
        "html_url": "https://github.com/testowner/repeat-repo",
        "open_issues_count": 3,
    }
    sync1_issues = [
        {"id": 661001, "number": 1, "title": "First", "state": "open", "labels": [], "html_url": "https://github.com/testowner/repeat-repo/issues/1"},
        {"id": 661002, "number": 2, "title": "Second", "state": "open", "labels": [], "html_url": "https://github.com/testowner/repeat-repo/issues/2"},
        # Defensive check: even if a mocked get_issues returns a PR dict, IngestionService filters it
        {"id": 669999, "number": 9, "title": "Sneaky PR", "state": "open", "pull_request": {}, "labels": [], "html_url": "https://github.com/testowner/repeat-repo/pull/9"},
    ]
    sync2_issues = [
        {"id": 661001, "number": 1, "title": "First closed", "state": "closed", "closed_at": "2026-02-01T00:00:00Z", "labels": [], "html_url": "https://github.com/testowner/repeat-repo/issues/1"},
        {"id": 661002, "number": 2, "title": "Second", "state": "open", "labels": [], "html_url": "https://github.com/testowner/repeat-repo/issues/2"},
        {"id": 661003, "number": 3, "title": "Third", "state": "open", "labels": [], "html_url": "https://github.com/testowner/repeat-repo/issues/3"},
    ]

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.token = None
    mock_client.get_repository = AsyncMock(return_value=repo_meta)
    mock_client.get_issues = AsyncMock(side_effect=[sync1_issues, sync2_issues])
    mock_client.get_pull_requests = AsyncMock(side_effect=[[], []])

    order_log: list[tuple[str, str, int]] = []

    async def rag_check(db, repository):
        job_row = db.query(IngestionJob).filter(IngestionJob.id == repository.ingestion_jobs[-1].id).one()
        iss_cnt = db.query(Issue).filter(Issue.repository_id == repository.id).count()
        order_log.append(("rag_start", job_row.status, iss_cnt))
        if len(order_log) == 2:
            raise RuntimeError("Simulated embedding provider failure")

    arch_mock = AsyncMock(return_value=None)
    service = IngestionService(github_client=mock_client)

    with (
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", side_effect=rag_check),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", arch_mock),
    ):
        await service.run_ingestion_job(job1_id)

        repo_row = db_session.query(Repository).filter(Repository.full_name == "testowner/repeat-repo").one()
        job2 = IngestionJob(
            user_id=user_id,
            repository_id=repo_row.id,
            repository_name="testowner/repeat-repo",
            status="pending",
        )
        db_session.add(job2)
        db_session.commit()
        await service.run_ingestion_job(job2.id)

    # Verify job completed and issues were saved BEFORE RAG embeddings ran
    assert order_log[0] == ("rag_start", "completed", 2)
    assert order_log[1] == ("rag_start", "completed", 3)
    # Architecture hook still ran safely after RAG raised & rolled back
    assert arch_mock.await_count == 2

    repos_res = client.get("/api/repositories", headers=auth_headers)
    assert repos_res.status_code == 200
    data = repos_res.json()[0]
    assert data["stored_issues_count"] == 3
    assert data["stored_open_issues_count"] == 2
    assert data["stored_closed_issues_count"] == 1
    assert data["open_issues_count"] == 2
    assert data["stored_prs_count"] == 0


def test_recover_interrupted_jobs_clears_stuck_ingestion_and_indexing_on_restart(
    client, auth_headers, db_session, test_user
):
    from datetime import datetime, timedelta, timezone
    from app.models.code_index_status import CodeIndexStatus
    from app.services.ingestion_service import recover_interrupted_jobs

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=445566,
        full_name="recover/repo",
        name="repo",
        owner="recover",
        html_url="https://github.com/recover/repo",
    )
    db_session.add(repo)
    db_session.flush()

    running_job = IngestionJob(
        user_id=test_user.id,
        repository_id=repo.id,
        repository_name="recover/repo",
        status="running",
    )
    pending_job = IngestionJob(
        user_id=test_user.id,
        repository_name="recover/pending",
        status="pending",
    )
    completed_job = IngestionJob(
        user_id=test_user.id,
        repository_id=repo.id,
        repository_name="recover/repo",
        status="completed",
    )
    stuck_index = CodeIndexStatus(
        repository_id=repo.id,
        status="indexing",
    )
    db_session.add_all([running_job, pending_job, completed_job, stuck_index])
    db_session.commit()

    stats = recover_interrupted_jobs(db_session)
    assert stats["ingestion_jobs_recovered"] == 2
    assert stats["index_jobs_recovered"] == 1

    db_session.refresh(running_job)
    db_session.refresh(pending_job)
    db_session.refresh(completed_job)
    db_session.refresh(stuck_index)
    assert running_job.status == "failed"
    assert "restart" in (running_job.error_message or "").lower()
    assert pending_job.status == "failed"
    assert completed_job.status == "completed"
    assert stuck_index.status == "failed"

    # Sync is unlocked immediately after recovery
    with patch("app.routers.repositories.IngestionService.run_ingestion_job", new_callable=AsyncMock):
        sync_res = client.post(f"/api/repositories/{repo.id}/sync", headers=auth_headers)
    assert sync_res.status_code == 202

    # Stale job (>15m) also self-recovers without blocking new sync
    latest_job_id = sync_res.json()["job_id"]
    stale_job = db_session.query(IngestionJob).filter(IngestionJob.id == latest_job_id).one()
    stale_job.started_at = datetime.now(timezone.utc) - timedelta(minutes=25)
    db_session.commit()

    with patch("app.routers.repositories.IngestionService.run_ingestion_job", new_callable=AsyncMock):
        sync_res2 = client.post(f"/api/repositories/{repo.id}/sync", headers=auth_headers)
    assert sync_res2.status_code == 202
    db_session.refresh(stale_job)
    assert stale_job.status == "failed"


def test_manual_sync_pr_diffs_propagates_github_errors(client, auth_headers, db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=889900,
        full_name="acme/pr-fail",
        name="pr-fail",
        owner="acme",
        html_url="https://github.com/acme/pr-fail",
    )
    db_session.add(repo)
    db_session.flush()
    pr = PullRequest(
        repository_id=repo.id,
        github_pr_id=889901,
        pr_number=42,
        title="Failing PR sync",
        state="open",
        is_merged=False,
        labels=[],
        html_url="https://github.com/acme/pr-fail/pull/42",
    )
    db_session.add(pr)
    db_session.commit()

    with patch(
        "app.services.github_client.GitHubClient.get_pull_request_commits",
        AsyncMock(side_effect=GitHubRateLimitError("GitHub API rate limit exceeded", status_code=403)),
    ):
        res = client.post(f"/api/pulls/{pr.id}/sync-diffs", headers=auth_headers)

    assert res.status_code == 429
    assert "rate limit" in res.json()["detail"].lower()


@pytest.mark.asyncio
async def test_app_lifespan_executes_startup_job_recovery_cleanly(db_session, test_user):
    """Ensure FastAPI lifespan invokes recover_interrupted_jobs without local-scope shadowing."""
    import app.main as app_main
    from app.models.code_index_status import CodeIndexStatus

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=776660,
        full_name="acme/lifespan-recovery",
        name="lifespan-recovery",
        owner="acme",
        html_url="https://github.com/acme/lifespan-recovery",
    )
    db_session.add(repo)
    db_session.flush()
    stuck_job = IngestionJob(
        repository_id=repo.id,
        repository_name=repo.full_name,
        user_id=test_user.id,
        status="running",
    )
    stuck_index = CodeIndexStatus(
        repository_id=repo.id,
        status="indexing",
    )
    db_session.add_all([stuck_job, stuck_index])
    db_session.commit()

    def _session_factory():
        return db_session

    # Keep session open after lifespan closes it so we can refresh assertions
    original_close = db_session.close
    with (
        patch.object(app_main, "SessionLocal", _session_factory),
        patch.object(app_main.Base.metadata, "create_all", return_value=None),
        patch.object(app_main, "migrate_user_ownership", return_value={"fts_ready": True}),
        patch.object(app_main.settings, "QDRANT_ENABLED", False),
        patch.object(db_session, "close", side_effect=lambda: None),
    ):
        async with app_main.lifespan(app_main.app):
            pass

    db_session.close = original_close
    db_session.refresh(stuck_job)
    db_session.refresh(stuck_index)
    assert stuck_job.status == "failed"
    assert stuck_index.status == "failed"
