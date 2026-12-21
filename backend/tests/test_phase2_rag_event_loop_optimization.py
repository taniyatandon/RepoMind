import asyncio
from datetime import datetime, timezone
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import text

from app.database import init_fts_index
from app.models.code_chunk import CodeChunk
from app.models.ingestion_job import IngestionJob
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.repository import Repository
from app.services.code_indexing_service import CodeIndexingService, wait_for_background_indexing
from app.services.embedding_service import (
    EMBEDDING_DIM,
    HASH_EMBEDDING_MODEL,
    EmbeddingService,
    HybridEmbeddingProvider,
    split_code_identifiers,
)
from app.services.github_client import GitHubClient
from app.services.ingestion_service import IngestionService
from app.services.rag_service import RAG_DOC_BATCH_SIZE, RAGService


def _seed_repo_with_issues_and_prs(db_session, test_user, *, num_issues: int, num_prs: int, suffix: str = "1"):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=91000 + int(suffix),
        full_name=f"acme/rag-opt-{suffix}",
        name=f"rag-opt-{suffix}",
        owner="acme",
        html_url=f"https://github.com/acme/rag-opt-{suffix}",
    )
    db_session.add(repo)
    db_session.flush()

    now_utc = datetime.now(timezone.utc)
    body = (
        "When authenticating via OAuth callback, session cookies fail to persist on Safari.\n\n"
        "Steps to reproduce:\n1. Sign in via /api/auth/login\n2. Inspect JWT cookie attributes.\n"
    ) * 4

    for i in range(1, num_issues + 1):
        db_session.add(
            Issue(
                repository_id=repo.id,
                github_issue_id=int(suffix) * 100000 + i,
                issue_number=i,
                title=f"Auth cookie failure #{i}",
                body=body,
                state="open" if i % 2 else "closed",
                labels=[{"name": "bug", "color": "d73a4a"}],
                author="alice",
                html_url=f"https://github.com/acme/rag-opt-{suffix}/issues/{i}",
                created_at=now_utc,
                updated_at=now_utc,
            )
        )

    for i in range(1, num_prs + 1):
        db_session.add(
            PullRequest(
                repository_id=repo.id,
                github_pr_id=int(suffix) * 200000 + i,
                pr_number=i,
                title=f"Fix SameSite cookie flags #{i}",
                body=body,
                state="merged",
                is_merged=True,
                author="bob",
                labels=[],
                html_url=f"https://github.com/acme/rag-opt-{suffix}/pull/{i}",
                created_at=now_utc,
                updated_at=now_utc,
            )
        )
    db_session.commit()
    return repo


@pytest.mark.asyncio
async def test_rag_batched_indexing_preserves_counts_dimensions_fts_and_no_duplicates(db_session, test_user):
    """
    Verifies batched RAG indexing across multiple batches (> RAG_DOC_BATCH_SIZE):
    - Exact issue and PR chunk counts
    - Zero duplicate chunks (including on immediate re-run)
    - Unchanged 128D embedding dimensions and metadata
    - SQLite FTS5 triggers and retrieve_evidence() work seamlessly
    """
    init_fts_index(db_session, rebuild=False)
    num_issues = RAG_DOC_BATCH_SIZE + 25
    num_prs = 40
    repo = _seed_repo_with_issues_and_prs(db_session, test_user, num_issues=num_issues, num_prs=num_prs, suffix="1")

    rag = RAGService(embedding_service=EmbeddingService(provider="local"))
    total_indexed = await rag.index_repository_issues_and_prs(db_session, repo)

    issue_chunks = (
        db_session.query(CodeChunk)
        .filter(CodeChunk.repository_id == repo.id, CodeChunk.source_type == "issue")
        .all()
    )
    pr_chunks = (
        db_session.query(CodeChunk)
        .filter(CodeChunk.repository_id == repo.id, CodeChunk.source_type == "pull_request")
        .all()
    )
    assert total_indexed == len(issue_chunks) + len(pr_chunks)
    assert len(issue_chunks) >= num_issues
    assert len(pr_chunks) >= num_prs

    # No duplicate chunk_hash values
    all_hashes = [c.chunk_hash for c in issue_chunks + pr_chunks]
    assert len(all_hashes) == len(set(all_hashes))

    # Embedding dimensions and metadata unchanged
    sample = issue_chunks[0]
    assert sample.embedding_provider == "local"
    assert sample.embedding_model == HASH_EMBEDDING_MODEL
    assert sample.embedding_dim == EMBEDDING_DIM
    assert len(sample.embedding) == EMBEDDING_DIM
    assert sample.embedding_version == "1.0"

    # FTS5 table stays in sync via triggers and retrieval returns matches
    fts_cnt = db_session.execute(text("SELECT COUNT(*) FROM code_chunks_fts")).scalar()
    assert fts_cnt == total_indexed

    hits = await rag.retrieve_evidence(
        db=db_session,
        query="OAuth callback JWT cookie Safari",
        repository_id=repo.id,
        top_k=5,
        threshold=0.05,
        source_types=["issue", "pull_request"],
    )
    assert len(hits) >= 1
    assert all(h["repository_id"] == repo.id for h in hits)

    # Idempotent re-run produces identical counts and zero duplicates
    rerun_count = await rag.index_repository_issues_and_prs(db_session, repo)
    assert rerun_count == total_indexed
    db_total = db_session.query(CodeChunk).filter(CodeChunk.repository_id == repo.id).count()
    assert db_total == total_indexed


@pytest.mark.asyncio
async def test_rag_offloads_cpu_work_to_worker_thread_and_keeps_event_loop_responsive(db_session, test_user):
    """
    Verifies CPU chunking/embedding runs on a worker thread (not the event loop thread)
    and concurrent async heartbeat tasks continue ticking during RAG indexing.
    """
    repo = _seed_repo_with_issues_and_prs(db_session, test_user, num_issues=260, num_prs=60, suffix="2")
    rag = RAGService(embedding_service=EmbeddingService(provider="local"))

    loop_thread_id = threading.get_ident()
    worker_thread_ids: list[int] = []
    orig_prepare = rag._prepare_rag_batch_cpu

    def _spy_prepare(**kwargs):
        worker_thread_ids.append(threading.get_ident())
        return orig_prepare(**kwargs)

    heartbeat_ticks = 0
    stop_hb = asyncio.Event()

    async def _heartbeat():
        nonlocal heartbeat_ticks
        while not stop_hb.is_set():
            await asyncio.sleep(0.005)
            heartbeat_ticks += 1

    hb_task = asyncio.create_task(_heartbeat())
    try:
        with patch.object(rag, "_prepare_rag_batch_cpu", side_effect=_spy_prepare):
            count = await rag.index_repository_issues_and_prs(db_session, repo)
    finally:
        stop_hb.set()
        await hb_task

    assert count > 0
    assert len(worker_thread_ids) >= 2
    assert all(tid != loop_thread_id for tid in worker_thread_ids)
    assert heartbeat_ticks >= 3


@pytest.mark.asyncio
async def test_rag_failure_recovery_and_retry_creates_no_duplicates(db_session, test_user):
    """
    If RAG indexing fails mid-way (e.g. on batch 2 after batch 1 commits), rolling back
    and retrying completes all remaining chunks cleanly without duplicating batch 1 chunks.
    """
    repo = _seed_repo_with_issues_and_prs(db_session, test_user, num_issues=RAG_DOC_BATCH_SIZE + 30, num_prs=20, suffix="3")
    rag = RAGService(embedding_service=EmbeddingService(provider="local"))

    orig_prepare = rag._prepare_rag_batch_cpu
    call_count = 0

    def _fail_second_batch(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Simulated batch 2 failure")
        return orig_prepare(**kwargs)

    with patch.object(rag, "_prepare_rag_batch_cpu", side_effect=_fail_second_batch):
        with pytest.raises(RuntimeError, match="Simulated batch 2 failure"):
            await rag.index_repository_issues_and_prs(db_session, repo)

    partial_chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == repo.id).all()
    assert len(partial_chunks) > 0

    # Retry cleanly completes remaining chunks and preserves batch 1 without duplicates
    full_count = await rag.index_repository_issues_and_prs(db_session, repo)
    final_chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == repo.id).all()
    assert len(final_chunks) == full_count
    assert len(final_chunks) > len(partial_chunks)
    hashes = [c.chunk_hash for c in final_chunks]
    assert len(hashes) == len(set(hashes))


@pytest.mark.asyncio
async def test_background_code_indexing_starts_before_rag_finishes(db_session, test_user):
    """
    Automatic source-code indexing starts promptly upon IngestionJob completion
    without waiting for all RAG issue/PR processing to finish.
    """
    job = IngestionJob(
        user_id=test_user.id,
        repository_name="acme/nonblocking-rag",
        status="pending",
    )
    db_session.add(job)
    db_session.commit()

    timeline: list[str] = []
    code_started = asyncio.Event()
    allow_rag_finish = asyncio.Event()

    mock_client = MagicMock(spec=GitHubClient)
    mock_client.token = None
    mock_client.get_repository = AsyncMock(
        return_value={
            "id": 92001,
            "full_name": "acme/nonblocking-rag",
            "name": "nonblocking-rag",
            "owner": {"login": "acme"},
            "html_url": "https://github.com/acme/nonblocking-rag",
            "open_issues_count": 1,
        }
    )
    mock_client.get_issues = AsyncMock(
        return_value=[
            {
                "id": 92101,
                "number": 1,
                "title": "Sample issue",
                "body": "Issue details",
                "state": "open",
                "labels": [],
                "html_url": "https://github.com/acme/nonblocking-rag/issues/1",
            }
        ]
    )
    mock_client.get_pull_requests = AsyncMock(return_value=[])
    mock_client.get_repository_tree_with_metadata = AsyncMock(
        return_value={
            "tree": [{"path": "src/main.py", "type": "blob", "size": 50, "sha": "s1"}],
            "truncated": False,
            "branch": "main",
        }
    )
    mock_client.get_file_content = AsyncMock(return_value="def main():\n    return 'ok'\n")

    orig_index_code = CodeIndexingService.index_repository_code

    async def _tracked_code_index(self, db, repository, max_files=None, *, from_queued_pending=False):
        timeline.append("code_indexing_started")
        code_started.set()
        res = await orig_index_code(self, db, repository, max_files=max_files, from_queued_pending=from_queued_pending)
        timeline.append("code_indexing_finished")
        return res

    async def _slow_rag(self, db, repository):
        timeline.append("rag_started")
        await asyncio.wait_for(code_started.wait(), timeout=2.0)
        allow_rag_finish.set()
        timeline.append("rag_finished")
        return 1

    service = IngestionService(github_client=mock_client)
    with (
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch.object(CodeIndexingService, "index_repository_code", _tracked_code_index),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", _slow_rag),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await service.run_ingestion_job(job.id, auto_index_code=True)
        repo = db_session.query(Repository).filter(Repository.full_name == "acme/nonblocking-rag").one()
        await wait_for_background_indexing(repo.id)

    assert allow_rag_finish.is_set()
    assert timeline.index("code_indexing_started") < timeline.index("rag_finished")


def test_hybrid_embedding_cached_contribution_matches_reference_bitwise():
    """LRU-cached token hashing produces exact bit-for-bit identical 128D normalized vectors."""
    import hashlib
    import math

    text_input = "Issue #77: Fix async SQLite FTS5 indexing race in rag_service.py during getUserProfile()"
    provider = HybridEmbeddingProvider()
    actual = provider.embed_text(text_input)

    expected = [0.0] * 128
    for tok in split_code_identifiers(text_input):
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % 128
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        w = 2.2 if tok.startswith("__concept_") else 0.8 if tok.startswith("__sub_") else 1.3 if len(tok) >= 3 else 0.5
        expected[idx] += sign * w
    norm = math.sqrt(sum(x * x for x in expected))
    expected = [x / norm for x in expected]

    assert actual == expected


@pytest.mark.asyncio
async def test_rag_batched_indexing_handles_async_provider_and_stale_chunk_cleanup(db_session, test_user):
    """
    Verifies bounded async embedding generation (e.g. Ollama) and clean removal of stale
    chunks when issue/PR content shrinks or changes across re-syncs.
    """
    repo = _seed_repo_with_issues_and_prs(db_session, test_user, num_issues=6, num_prs=4, suffix="4")
    # Ensure issue #1 starts with multi-chunk body (> CHUNK_SIZE=1000) so shrinking removes stale chunks
    iss1_init = (
        db_session.query(Issue)
        .filter(Issue.repository_id == repo.id, Issue.issue_number == 1)
        .one()
    )
    iss1_init.body = ("Detailed reproduction trace for OAuth callback failure.\n\n" * 40)
    db_session.commit()

    ollama_svc = EmbeddingService(provider="ollama", model="nomic-embed-text")
    fake_vec = [0.1] * 768

    with patch.object(ollama_svc, "_get_ollama_embedding", AsyncMock(return_value=fake_vec)):
        rag = RAGService(embedding_service=ollama_svc)
        initial_count = await rag.index_repository_issues_and_prs(db_session, repo)

        assert initial_count >= 12
        stored = db_session.query(CodeChunk).filter(CodeChunk.repository_id == repo.id).all()
        assert len(stored) == initial_count
        assert all(c.embedding_dim == 768 and c.embedding_provider == "ollama" for c in stored)

        # Shrink issue #1 body so it goes from multi-chunk to single-chunk; stale chunks must be deleted
        iss1 = (
            db_session.query(Issue)
            .filter(Issue.repository_id == repo.id, Issue.issue_number == 1)
            .one()
        )
        iss1.body = "Short updated body."
        db_session.commit()

        updated_count = await rag.index_repository_issues_and_prs(db_session, repo)
        assert updated_count < initial_count
        after = db_session.query(CodeChunk).filter(CodeChunk.repository_id == repo.id).all()
        assert len(after) == updated_count
        iss1_chunks = [c for c in after if c.document_id == "issue_1"]
        assert len(iss1_chunks) == 1
        assert "Short updated body." in iss1_chunks[0].content
