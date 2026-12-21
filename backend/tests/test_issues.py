from datetime import datetime, timezone
import pytest
from app.models.issue import Issue
from app.models.repository import Repository

@pytest.fixture
def repo_with_issues(db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=555,
        full_name="org/project",
        name="project",
        owner="org",
        html_url="https://github.com/org/project",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    now = datetime.now(timezone.utc)
    issues_data = [
        {
            "github_issue_id": 1001,
            "issue_number": 1,
            "title": "Fix critical authentication bug",
            "body": "User login crashes when token is expired",
            "state": "open",
            "author": "dev1",
            "labels": [{"name": "bug", "color": "d73a4a"}, {"name": "security", "color": "b60205"}],
        },
        {
            "github_issue_id": 1002,
            "issue_number": 2,
            "title": "Add dark mode toggle to UI",
            "body": "Users requested dark theme support",
            "state": "open",
            "author": "designer",
            "labels": [{"name": "enhancement", "color": "a2eeef"}],
        },
        {
            "github_issue_id": 1003,
            "issue_number": 3,
            "title": "Update installation documentation",
            "body": "Readme steps are outdated for Python 3.13",
            "state": "closed",
            "author": "writer",
            "labels": [{"name": "documentation", "color": "0075ca"}],
        },
        {
            "github_issue_id": 1004,
            "issue_number": 4,
            "title": "Fix memory leak in background worker",
            "body": "Worker does not release session",
            "state": "closed",
            "author": "dev1",
            "labels": [{"name": "bug", "color": "d73a4a"}],
        },
    ]

    for item in issues_data:
        issue = Issue(
            repository_id=repo.id,
            github_issue_id=item["github_issue_id"],
            issue_number=item["issue_number"],
            title=item["title"],
            body=item["body"],
            state=item["state"],
            author=item["author"],
            labels=item["labels"],
            comments_count=2,
            html_url=f"https://github.com/org/project/issues/{item['issue_number']}",
            created_at=now,
            updated_at=now,
        )
        db_session.add(issue)
    db_session.commit()
    return repo

def test_get_issues_empty(client, auth_headers, db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=999,
        full_name="empty/repo",
        name="repo",
        owner="empty",
        html_url="https://github.com/empty/repo",
    )
    db_session.add(repo)
    db_session.commit()

    res = client.get(f"/api/repositories/{repo.id}/issues", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 0
    assert data["items"] == []
    assert data["total_pages"] == 1

def test_get_issues_pagination(client, auth_headers, repo_with_issues):
    # Page 1, limit 2
    res = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues?page=1&per_page=2",
        headers=auth_headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 4
    assert len(data["items"]) == 2
    assert data["page"] == 1
    assert data["per_page"] == 2
    assert data["total_pages"] == 2

    # Page 2
    res2 = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues?page=2&per_page=2",
        headers=auth_headers,
    )
    assert res2.status_code == 200
    data2 = res2.json()
    assert len(data2["items"]) == 2

def test_get_issues_filter_by_status_open(client, auth_headers, repo_with_issues):
    res = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues?status=open",
        headers=auth_headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 2
    for item in data["items"]:
        assert item["state"] == "open"

def test_get_issues_filter_by_status_closed(client, auth_headers, repo_with_issues):
    res = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues?status=closed",
        headers=auth_headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 2
    for item in data["items"]:
        assert item["state"] == "closed"

def test_get_issues_filter_by_title_search(client, auth_headers, repo_with_issues):
    # Search for "memory leak"
    res = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues?title=memory%20leak",
        headers=auth_headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 1
    assert "memory leak" in data["items"][0]["title"].lower()

def test_get_issues_filter_by_label(client, auth_headers, repo_with_issues):
    res = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues?label=bug",
        headers=auth_headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 2
    for item in data["items"]:
        label_names = [l["name"] for l in item["labels"]]
        assert "bug" in label_names

def test_get_repository_labels_distinct_list(client, auth_headers, repo_with_issues):
    res = client.get(
        f"/api/repositories/{repo_with_issues.id}/labels",
        headers=auth_headers,
    )
    assert res.status_code == 200
    labels = res.json()
    assert set(labels) == {"bug", "enhancement", "documentation", "security"}

def test_get_single_issue_details_success_and_not_found(client, auth_headers, repo_with_issues, db_session):
    first_issue = db_session.query(Issue).filter(Issue.repository_id == repo_with_issues.id).first()
    res = client.get(f"/api/issues/{first_issue.id}", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["id"] == first_issue.id
    assert data["title"] == first_issue.title

    # Nonexistent issue
    res_404 = client.get("/api/issues/99999", headers=auth_headers)
    assert res_404.status_code == 404

def test_get_issue_by_number(client, auth_headers, repo_with_issues, db_session):
    first_issue = db_session.query(Issue).filter(Issue.repository_id == repo_with_issues.id).first()
    res = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues/by-number/{first_issue.issue_number}",
        headers=auth_headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["id"] == first_issue.id
    assert data["issue_number"] == first_issue.issue_number

    # 404 for unknown number
    res_404 = client.get(
        f"/api/repositories/{repo_with_issues.id}/issues/by-number/999999",
        headers=auth_headers,
    )
    assert res_404.status_code == 404


def test_label_filter_exact_match_escapes_sql_wildcards_and_pagination(
    client, auth_headers, db_session, test_user
):
    from app.models.repository import Repository

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=667788,
        full_name="acme/label-filter",
        name="label-filter",
        owner="acme",
        html_url="https://github.com/acme/label-filter",
    )
    db_session.add(repo)
    db_session.flush()

    samples = [
        (1, "Percent literal issue", [{"name": "100%", "color": "ededed"}]),
        (2, "Percent non-matching", [{"name": "100x", "color": "ededed"}]),
        (3, "Underscore exact", [{"name": "bug_v2", "color": "d73a4a"}]),
        (4, "Underscore wildcard trap", [{"name": "bugXv2", "color": "d73a4a"}]),
        (5, "Substring label trap", [{"name": "bug-ui", "description": 'related to "bug"', "color": "d73a4a"}]),
        (6, "Exact bug label", [{"name": "bug", "color": "d73a4a"}]),
    ]
    for num, title, labels in samples:
        db_session.add(
            Issue(
                repository_id=repo.id,
                github_issue_id=91000 + num,
                issue_number=num,
                title=title,
                body="",
                state="open",
                author="tester",
                labels=labels,
                comments_count=0,
                html_url=f"https://github.com/acme/label-filter/issues/{num}",
            )
        )
    db_session.commit()

    # Exact "bug" must exclude "bug-ui" even when "bug" appears in JSON description
    res_bug = client.get(f"/api/repositories/{repo.id}/issues?label=bug", headers=auth_headers)
    assert res_bug.status_code == 200
    assert res_bug.json()["total"] == 1
    assert [it["issue_number"] for it in res_bug.json()["items"]] == [6]

    # Exact "bug_v2" must NOT match "bugXv2" via SQL '_' wildcard
    res_under = client.get(f"/api/repositories/{repo.id}/issues?label=bug_v2", headers=auth_headers)
    assert res_under.status_code == 200
    assert res_under.json()["total"] == 1
    assert [it["issue_number"] for it in res_under.json()["items"]] == [3]

    # Exact "100%" must NOT match "100x" via SQL '%' wildcard
    res_pct = client.get(f"/api/repositories/{repo.id}/issues?label=100%25", headers=auth_headers)
    assert res_pct.status_code == 200
    assert res_pct.json()["total"] == 1
    assert res_pct.json()["total_pages"] == 1
    assert [it["issue_number"] for it in res_pct.json()["items"]] == [1]


def test_duplicate_detection_caches_complete_llm_and_skips_incomplete_or_failed(
    client, auth_headers, db_session, test_user
):
    from unittest.mock import AsyncMock, patch
    from app.models.repository import Repository
    from app.routers import issues as issues_router
    from app.services import rag_service as rag_mod
    from app.services.llm_service import LLMResponse

    issues_router._ISSUE_EMBEDDING_CACHE.clear()
    rag_mod._DUPLICATE_COMPARISON_CACHE.clear()

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=667799,
        full_name="acme/dup-cache",
        name="dup-cache",
        owner="acme",
        html_url="https://github.com/acme/dup-cache",
    )
    db_session.add(repo)
    db_session.flush()

    i1 = Issue(
        repository_id=repo.id,
        github_issue_id=92001,
        issue_number=1,
        title="OAuth callback fails with invalid token state",
        body="When verifying OAuth token state in login callback it raises KeyError.",
        state="open",
        author="u1",
        labels=[],
        html_url="https://github.com/acme/dup-cache/issues/1",
    )
    i2 = Issue(
        repository_id=repo.id,
        github_issue_id=92002,
        issue_number=2,
        title="Login callback raises KeyError on OAuth token state",
        body="Verifying OAuth token state during login fails with KeyError.",
        state="open",
        author="u2",
        labels=[],
        html_url="https://github.com/acme/dup-cache/issues/2",
    )
    db_session.add_all([i1, i2])
    db_session.commit()

    # 1. Failed LLM call must NOT be cached
    with patch(
        "app.services.llm_service.LLMService.generate",
        AsyncMock(side_effect=RuntimeError("transient error")),
    ):
        fail_res = client.get(f"/api/issues/{i1.id}/duplicates", headers=auth_headers)
    assert fail_res.status_code == 200
    assert len(rag_mod._DUPLICATE_COMPARISON_CACHE) == 0

    # 2. Incomplete LLM response (missing explanation) must NOT be cached
    incomplete_mock = AsyncMock(
        return_value=LLMResponse(
            content="{}",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            parsed_json={"comparisons": [{"candidate_issue_number": 2, "is_duplicate": True, "explanation": ""}]},
        )
    )
    with patch("app.services.llm_service.LLMService.generate", incomplete_mock):
        inc_res = client.get(f"/api/issues/{i1.id}/duplicates", headers=auth_headers)
    assert inc_res.status_code == 200
    assert len(rag_mod._DUPLICATE_COMPARISON_CACHE) == 0

    # 3. Complete valid response IS cached and reused on repeated call without extra LLM call
    valid_mock = AsyncMock(
        return_value=LLMResponse(
            content="{}",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            parsed_json={
                "comparisons": [
                    {
                        "candidate_issue_number": 2,
                        "is_duplicate": True,
                        "explanation": "Both report KeyError in OAuth token state validation.",
                        "similarity_confidence": 0.94,
                    }
                ]
            },
        )
    )
    with patch("app.services.llm_service.LLMService.generate", valid_mock):
        ok1 = client.get(f"/api/issues/{i1.id}/duplicates", headers=auth_headers)
        ok2 = client.get(f"/api/issues/{i1.id}/duplicates", headers=auth_headers)
    assert ok1.status_code == ok2.status_code == 200
    assert ok1.json()["candidates"][0]["is_duplicate"] is True
    assert ok2.json()["candidates"][0]["is_duplicate"] is True
    assert valid_mock.await_count == 1

    # 4. Updating target issue content invalidates cache
    i1.body = (i1.body or "") + " Updated stack trace info."
    db_session.commit()
    with patch("app.services.llm_service.LLMService.generate", valid_mock):
        ok3 = client.get(f"/api/issues/{i1.id}/duplicates", headers=auth_headers)
    assert ok3.status_code == 200
    assert valid_mock.await_count == 2
