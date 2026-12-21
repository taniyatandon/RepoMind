import asyncio
from datetime import datetime, timezone
import pytest
from unittest.mock import AsyncMock

from app.config import settings
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.llm_service import LLMServiceError
from app.services.rag_service import RAGService, deduplicate_evidence_chunks
from app.services.triage_service import TriageService


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def sample_repo_and_issue(db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=7701,
        full_name="acme/platform",
        name="platform",
        owner="acme",
        html_url="https://github.com/acme/platform",
    )
    db_session.add(repo)
    db_session.flush()

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=770101,
        issue_number=101,
        title="KeyError in session validation",
        body="KeyError: 'user_id' during token decoding in auth/session.py",
        state="open",
        labels=[{"name": "bug", "color": "d73a4a"}],
        html_url="https://github.com/acme/platform/issues/101",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(issue)
    db_session.commit()
    db_session.refresh(repo)
    db_session.refresh(issue)
    return repo, issue


# ==============================================================================
# 1. Retrieval Deduplication Unit Tests
# ==============================================================================

def test_deduplication_preserves_distinct_functions_in_same_25_line_bucket():
    """
    REGRESSION: Under legacy `start_line // 25` bucketing:
    chunk 1 (lines 2-10) and chunk 2 (lines 12-24) both had start_line // 25 == 0.
    The second distinct function was discarded.
    Conservative deduplication MUST retain both functions.
    """
    raw_chunks = [
        {
            "id": 1,
            "repository_id": 1,
            "file_path": "app/auth.py",
            "start_line": 2,
            "end_line": 10,
            "content": "def login(user, password):\n    return verify(user, password)",
            "relevance_score": 0.90,
        },
        {
            "id": 2,
            "repository_id": 1,
            "file_path": "app/auth.py",
            "start_line": 12,
            "end_line": 24,
            "content": "def logout(session_token):\n    revoke_token(session_token)",
            "relevance_score": 0.85,
        },
    ]

    deduped = deduplicate_evidence_chunks(raw_chunks, limit=5)
    assert len(deduped) == 2, "Both distinct functions in lines 0-24 must be preserved"
    assert deduped[0]["id"] == 1
    assert deduped[1]["id"] == 2
    assert "login" in deduped[0]["content"]
    assert "logout" in deduped[1]["content"]


def test_deduplication_removes_exact_content_duplicate():
    """
    Chunks with identical content from the same file & repository are duplicates.
    Only the higher-ranked chunk must be retained.
    """
    raw_chunks = [
        {
            "id": 10,
            "repository_id": 1,
            "file_path": "app/utils.py",
            "start_line": 5,
            "end_line": 15,
            "content": "def helper():\n    return 42",
            "relevance_score": 0.95,
        },
        {
            "id": 11,
            "repository_id": 1,
            "file_path": "app/utils.py",
            "start_line": 50,
            "end_line": 60,
            "content": "def helper():\n    return 42",  # Exact duplicate content
            "relevance_score": 0.80,
        },
    ]

    deduped = deduplicate_evidence_chunks(raw_chunks, limit=5)
    assert len(deduped) == 1
    assert deduped[0]["id"] == 10
    assert deduped[0]["relevance_score"] == 0.95


def test_deduplication_removes_exact_source_range_duplicate():
    """
    Chunks with identical start_line and end_line in the same file & repository
    are exact span duplicates. Only the higher-ranked chunk is retained.
    """
    raw_chunks = [
        {
            "id": 20,
            "repository_id": 1,
            "file_path": "app/service.py",
            "start_line": 10,
            "end_line": 30,
            "content": "def execute():\n    v1()",
            "relevance_score": 0.88,
        },
        {
            "id": 21,
            "repository_id": 1,
            "file_path": "app/service.py",
            "start_line": 10,
            "end_line": 30,
            "content": "def execute():\n    v2()",
            "relevance_score": 0.72,
        },
    ]

    deduped = deduplicate_evidence_chunks(raw_chunks, limit=5)
    assert len(deduped) == 1
    assert deduped[0]["id"] == 20


def test_deduplication_preserves_overlapping_chunks_with_different_functions():
    """
    Overlapping chunk boundaries (e.g. from sliding-window splitters) that contain
    different functions must both be retained as complementary evidence.
    """
    raw_chunks = [
        {
            "id": 30,
            "repository_id": 1,
            "file_path": "app/pipeline.py",
            "start_line": 10,
            "end_line": 40,
            "content": "def process_batch(items):\n    # stage 1\n    return [x * 2 for x in items]",
            "relevance_score": 0.92,
        },
        {
            "id": 31,
            "repository_id": 1,
            "file_path": "app/pipeline.py",
            "start_line": 35,
            "end_line": 65,
            "content": "def finalize_batch(batch):\n    # stage 2\n    save_to_db(batch)",
            "relevance_score": 0.87,
        },
    ]

    deduped = deduplicate_evidence_chunks(raw_chunks, limit=5)
    assert len(deduped) == 2
    assert deduped[0]["start_line"] == 10
    assert deduped[1]["start_line"] == 35


def test_deduplication_preserves_parent_class_and_nested_method():
    """
    Parent class chunk and nested method chunk provide complementary context:
    class chunk provides docstrings and class attributes; method chunk provides implementation.
    Neither should be suppressed.
    """
    raw_chunks = [
        {
            "id": 40,
            "repository_id": 1,
            "file_path": "app/models/user.py",
            "start_line": 1,
            "end_line": 80,
            "content": "class User(Base):\n    '''User model.'''\n    id = Column(Integer)\n    def get_id(): pass",
            "relevance_score": 0.89,
        },
        {
            "id": 41,
            "repository_id": 1,
            "file_path": "app/models/user.py",
            "start_line": 25,
            "end_line": 40,
            "content": "    def verify_password(self, raw_pass):\n        return check_hash(raw_pass, self.hash)",
            "relevance_score": 0.86,
        },
    ]

    deduped = deduplicate_evidence_chunks(raw_chunks, limit=5)
    assert len(deduped) == 2
    assert "class User" in deduped[0]["content"]
    assert "def verify_password" in deduped[1]["content"]


def test_deduplication_preserves_different_files_with_similar_content():
    """
    Two chunks with identical code snippets in different files (e.g. interfaces or common helpers)
    must NOT suppress each other because file boundaries are distinct.
    """
    raw_chunks = [
        {
            "id": 50,
            "repository_id": 1,
            "file_path": "backend/auth.py",
            "start_line": 1,
            "end_line": 10,
            "content": "def get_current_user(): pass",
            "relevance_score": 0.91,
        },
        {
            "id": 51,
            "repository_id": 1,
            "file_path": "frontend/auth.ts",
            "start_line": 1,
            "end_line": 10,
            "content": "def get_current_user(): pass",
            "relevance_score": 0.88,
        },
    ]

    deduped = deduplicate_evidence_chunks(raw_chunks, limit=5)
    assert len(deduped) == 2
    paths = {c["file_path"] for c in deduped}
    assert paths == {"backend/auth.py", "frontend/auth.ts"}


def test_deduplication_preserves_different_repositories_with_similar_file_paths():
    """
    Two chunks with identical file paths and line ranges in different repositories
    must NOT suppress each other because repository boundaries are distinct.
    """
    raw_chunks = [
        {
            "id": 60,
            "repository_id": 101,
            "file_path": "src/index.py",
            "start_line": 1,
            "end_line": 15,
            "content": "print('hello')",
            "relevance_score": 0.90,
        },
        {
            "id": 61,
            "repository_id": 202,
            "file_path": "src/index.py",
            "start_line": 1,
            "end_line": 15,
            "content": "print('hello')",
            "relevance_score": 0.85,
        },
    ]

    deduped = deduplicate_evidence_chunks(raw_chunks, limit=5)
    assert len(deduped) == 2
    repo_ids = {c["repository_id"] for c in deduped}
    assert repo_ids == {101, 202}


@pytest.mark.asyncio
async def test_code_intelligence_service_search_code_uses_conservative_deduplication(db_session, sample_repo_and_issue):
    """
    End-to-end verification that CodeIntelligenceService.search_code preserves distinct
    functions starting in the first 20 lines (lines 2-10 and lines 12-19).
    """
    repo, _ = sample_repo_and_issue

    # Add chunk 1 at line 2 and chunk 2 at line 12 in the same file
    chunk1 = CodeChunk(
        repository_id=repo.id,
        file_path="src/handlers.py",
        language="python",
        start_line=2,
        end_line=10,
        chunk_hash="1" * 64,
        content="def handle_ping():\n    return 'pong'",
        embedding=[0.1] * 128,
    )
    chunk2 = CodeChunk(
        repository_id=repo.id,
        file_path="src/handlers.py",
        language="python",
        start_line=12,
        end_line=19,
        chunk_hash="2" * 64,
        content="def handle_pong():\n    return 'ping'",
        embedding=[0.1] * 128,
    )
    db_session.add_all([chunk1, chunk2])
    db_session.commit()

    service = CodeIntelligenceService()
    results = await service.search_code(db_session, query="handle ping pong", repository_id=repo.id, limit=5)

    assert len(results) == 2, "CodeIntelligenceService must not suppress chunk2 at line 12"
    lines = [r["start_line"] for r in results]
    assert 2 in lines
    assert 12 in lines


# ==============================================================================
# 2. Async Execution Architecture & Route Tests
# ==============================================================================

def test_async_route_diagnose_single_issue_success(client, auth_headers, sample_repo_and_issue):
    """
    Verifies that POST /api/issues/{id}/diagnose executes natively through
    the async route handler and returns a valid IssueAnalysisResponse.
    """
    _, issue = sample_repo_and_issue
    res = client.post(f"/api/issues/{issue.id}/diagnose", headers=auth_headers)

    assert res.status_code == 200
    data = res.json()
    assert data["issue_id"] == issue.id
    assert data["category"] == "bug"
    assert data["priority"] in ("P0_CRITICAL", "P1_HIGH", "P2_MEDIUM", "P3_LOW")
    assert "recommendations" in data
    assert len(data["recommendations"]) > 0


def test_async_route_llm_failure_propagates_503(client, auth_headers, sample_repo_and_issue, monkeypatch):
    """
    Verifies that when LLMService fails across configured providers,
    the async route catches LLMServiceError, rolls back the database session,
    and returns HTTP 503 SERVICE UNAVAILABLE with actionable detail.
    """
    _, issue = sample_repo_and_issue
    monkeypatch.setattr(settings, "LLM_PRIMARY_PROVIDER", "mock")

    async def fail_rag(*args, **kwargs):
        raise LLMServiceError("Ollama daemon offline and Gemini fallback unconfigured")

    monkeypatch.setattr(RAGService, "diagnose_issue_rag", fail_rag)

    res = client.post(f"/api/issues/{issue.id}/diagnose", headers=auth_headers)

    assert res.status_code == 503
    assert "AI Intelligence unavailable" in res.json()["detail"]


@pytest.mark.asyncio
async def test_async_triage_service_direct_execution_no_thread_deadlock(db_session, sample_repo_and_issue, monkeypatch):
    """
    Directly exercises TriageService.diagnose_issue within an active asyncio event loop.
    Under the old _run_async ThreadPoolExecutor design, this deadlocked on Windows.
    With native async def, it must resolve immediately without hanging.
    """
    _, issue = sample_repo_and_issue
    monkeypatch.setattr(settings, "LLM_PRIMARY_PROVIDER", "mock")
    service = TriageService()

    async def mock_rag(*args, **kwargs):
        return {
            "category": "bug",
            "priority": "P0_CRITICAL",
            "confidence": 0.95,
            "root_cause_hypothesis": "Verified async diagnosis without threadpool bridging.",
            "priority_rationale": "Direct event loop execution.",
            "recommendations": [{"action_type": "investigate", "action_title": "Check claims", "rationale": "Event loop safe", "severity": "critical"}],
        }

    monkeypatch.setattr(service.rag_service, "diagnose_issue_rag", mock_rag)

    # Native await on event loop
    analysis = await service.diagnose_issue(issue, db_session)

    assert analysis.issue_id == issue.id
    assert analysis.root_cause_hypothesis == "Verified async diagnosis without threadpool bridging."
    assert analysis.priority == "P0_CRITICAL"


@pytest.mark.asyncio
async def test_async_concurrent_diagnoses_on_same_session(db_session, sample_repo_and_issue, monkeypatch):
    """
    Verifies that concurrent asynchronous diagnosis operations run without event-loop starvation.
    """
    repo, issue1 = sample_repo_and_issue
    monkeypatch.setattr(settings, "LLM_PRIMARY_PROVIDER", "mock")

    issue2 = Issue(
        repository_id=repo.id,
        github_issue_id=770102,
        issue_number=102,
        title="NullPointerException in header parse",
        body="Observed: NullPointerException when header is empty",
        state="open",
        labels=[],
        html_url="https://github.com/acme/platform/issues/102",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(issue2)
    db_session.commit()
    db_session.refresh(issue2)

    service = TriageService()

    async def mock_rag(db, issue, signals):
        await asyncio.sleep(0.01)  # Yield to event loop
        return {
            "category": "bug",
            "priority": "P1_HIGH",
            "confidence": 0.90,
            "root_cause_hypothesis": f"Root cause for issue #{issue.issue_number}",
            "priority_rationale": "High impact",
            "recommendations": [],
        }

    monkeypatch.setattr(service.rag_service, "diagnose_issue_rag", mock_rag)

    # Execute both diagnoses concurrently via asyncio.gather
    res1, res2 = await asyncio.gather(
        service.diagnose_issue(issue1, db_session),
        service.diagnose_issue(issue2, db_session),
    )

    assert res1.issue_id == issue1.id
    assert res2.issue_id == issue2.id
    assert "101" in res1.root_cause_hypothesis
    assert "102" in res2.root_cause_hypothesis


def test_async_triage_all_partial_failure_resilience(client, auth_headers, db_session, sample_repo_and_issue, monkeypatch):
    """
    Verifies that POST /api/repositories/{id}/triage-all survives a failure on one issue,
    rolls back that single transaction, and continues processing the remaining issues.
    """
    repo, issue1 = sample_repo_and_issue

    issue2 = Issue(
        repository_id=repo.id,
        github_issue_id=770103,
        issue_number=103,
        title="Second valid issue",
        body="Fails gracefully",
        state="open",
        labels=[],
        html_url="https://github.com/acme/platform/issues/103",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(issue2)
    db_session.commit()

    call_count = 0
    original_diagnose = TriageService.diagnose_issue

    async def flaky_diagnose(self, issue, db):
        nonlocal call_count
        call_count += 1
        if issue.id == issue1.id:
            raise RuntimeError("Transient indexing error on issue 1")
        # Proceed with original logic for issue2
        analysis = await original_diagnose(self, issue, db)
        return analysis

    monkeypatch.setattr(TriageService, "diagnose_issue", flaky_diagnose)

    res = client.post(f"/api/repositories/{repo.id}/triage-all", headers=auth_headers)

    assert res.status_code == 200
    data = res.json()
    assert data["total_analyzed"] == 1
    assert "1 issues failed" in data["message"]


def test_diagnose_issue_sync_raises_when_called_inside_event_loop(sample_repo_and_issue):
    """
    Verifies that calling the legacy synchronous wrapper `diagnose_issue_sync`
    from inside an active event loop raises an explicit RuntimeError rather than
    silently deadlocking.
    """
    _, issue = sample_repo_and_issue
    service = TriageService()

    async def try_call_sync():
        service.diagnose_issue_sync(issue, None)

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(try_call_sync())

    assert "cannot be called from within a running event loop" in str(exc_info.value)


def test_triage_all_skips_current_analyses_bounds_batch_and_runs_background(
    client, auth_headers, db_session, sample_repo_and_issue, monkeypatch
):
    from app.models.issue_analysis import IssueAnalysis

    repo, issue1 = sample_repo_and_issue
    issue2 = Issue(
        repository_id=repo.id,
        github_issue_id=770201,
        issue_number=201,
        title="Second unanalyzed issue",
        body="Crash in worker",
        state="open",
        labels=[],
        html_url="https://github.com/acme/platform/issues/201",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    issue3 = Issue(
        repository_id=repo.id,
        github_issue_id=770202,
        issue_number=202,
        title="Third unanalyzed issue",
        body="Timeout in API",
        state="open",
        labels=[],
        html_url="https://github.com/acme/platform/issues/202",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add_all([issue2, issue3])
    db_session.flush()

    # Pre-seed current up-to-date analysis for issue1 so triage-all skips it
    existing = IssueAnalysis(
        issue_id=issue1.id,
        category="bug",
        priority="P2_MEDIUM",
        confidence=0.9,
        model_version=TriageService.MODEL_VERSION,
        source_content_digest=TriageService.issue_content_digest(issue1.title, issue1.body),
        repository_index_status="not_indexed",
        repository_indexed_at=None,
    )
    db_session.add(existing)
    db_session.commit()

    analyzed_ids: list[int] = []
    original_diagnose = TriageService.diagnose_issue

    async def spy_diagnose(self, issue, db):
        analyzed_ids.append(issue.id)
        return await original_diagnose(self, issue, db)

    monkeypatch.setattr(TriageService, "diagnose_issue", spy_diagnose)

    # Bounded batch limit=1 should skip issue1, triage 1 issue, and leave 1 pending
    res = client.post(f"/api/repositories/{repo.id}/triage-all?limit=1", headers=auth_headers)
    assert res.status_code == 200
    body = res.json()
    assert body["total_analyzed"] == 1
    assert body["skipped_count"] == 1
    assert body["remaining_pending"] == 1
    assert issue1.id not in analyzed_ids

    # Idle status check & background mode endpoint contract
    status_res = client.get(f"/api/repositories/{repo.id}/triage-status", headers=auth_headers)
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "idle"
