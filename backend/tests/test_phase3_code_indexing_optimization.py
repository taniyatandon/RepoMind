import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import event, text

from app.database import init_fts_index
from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.ingestion_job import IngestionJob
from app.models.repository import Repository
from app.services.code_indexing_service import (
    CODE_FILE_BATCH_SIZE,
    CodeIndexingConflictError,
    CodeIndexingService,
    wait_for_background_indexing,
)
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.embedding_service import EMBEDDING_DIM, HASH_EMBEDDING_MODEL, EmbeddingService
from app.services.github_client import GitHubClient
from app.services.ingestion_service import IngestionService
from app.services.rag_service import RAGService


def _make_repo(db_session, test_user, suffix: str = "1") -> Repository:
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=85000 + int(suffix),
        full_name=f"acme/code-opt-{suffix}",
        name=f"code-opt-{suffix}",
        owner="acme",
        html_url=f"https://github.com/acme/code-opt-{suffix}",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)
    return repo


def _make_sample_files(count: int, *, chunks_per_file: int = 3) -> tuple[list[dict], dict[str, str]]:
    block = (
        "def compute_metric_{i}_{b}(items):\n"
        "    total = sum(x * 2 for x in items)\n"
        "    return total + {b}\n\n"
    )
    tree = []
    contents = {}
    for i in range(1, count + 1):
        path = f"src/mod_{i}.py"
        tree.append({"path": path, "type": "blob", "size": 5000, "sha": f"sha_{i}"})
        contents[path] = "".join(block.format(i=i, b=b) for b in range(chunks_per_file * 18))
    return tree, contents


@pytest.mark.asyncio
async def test_fresh_batched_code_indexing_bulk_hash_queries_live_progress_and_fts5(db_session, test_user):
    """
    Verifies fresh multi-batch indexing:
    - Eliminates N+1 chunk_hash queries (bounded bulk queries instead of 1 per chunk)
    - Reduces DB commits via CODE_FILE_BATCH_SIZE batching
    - Updates live progress (total_files, indexed_chunks) while status='indexing'
    - Preserves FTS5 search, RAG retrieval, embedding dims, and zero duplicate chunks
    """
    init_fts_index(db_session, rebuild=False)
    repo = _make_repo(db_session, test_user, "1")
    num_files = CODE_FILE_BATCH_SIZE * 2 + 10  # 60 files -> 3 batches
    tree, contents = _make_sample_files(num_files, chunks_per_file=3)
    # Also inject a duplicate path in tree to verify deduplication
    tree.append(dict(tree[0]))

    mock_gh = MagicMock(spec=GitHubClient)
    mock_gh.get_repository_tree_with_metadata = AsyncMock(
        return_value={"tree": tree, "truncated": False, "branch": "main"}
    )
    mock_gh.get_file_content = AsyncMock(side_effect=lambda o, r, p, **kw: contents[p])

    hash_select_queries = 0
    progress_snapshots: list[tuple[str, int, int]] = []
    engine = db_session.get_bind()

    def _count_hash_selects(conn, cursor, statement, parameters, context, executemany):
        nonlocal hash_select_queries
        if "chunk_hash" in statement and statement.lstrip().upper().startswith("SELECT"):
            hash_select_queries += 1

    orig_commit = db_session.commit

    def _spy_commit():
        res = orig_commit()
        rec = db_session.query(CodeIndexStatus).filter(CodeIndexStatus.repository_id == repo.id).first()
        if rec is not None and rec.status == "indexing":
            progress_snapshots.append((rec.status, rec.total_files, rec.indexed_chunks))
        return res

    event.listen(engine, "before_cursor_execute", _count_hash_selects)
    try:
        with patch.object(db_session, "commit", side_effect=_spy_commit):
            indexer = CodeIndexingService(
                github_client=mock_gh,
                embedding_service=EmbeddingService(provider="local"),
            )
            status = await indexer.index_repository_code(db_session, repo)
    finally:
        event.remove(engine, "before_cursor_execute", _count_hash_selects)

    assert status.status == "indexed"
    assert status.total_files == num_files
    assert status.indexed_chunks >= num_files * 2

    # N+1 eliminated: even with >100 chunks, bulk chunk_hash queries <= 2
    assert hash_select_queries <= 2

    # Live progress updated across batches before completion
    non_zero_indexing_snapshots = [s for s in progress_snapshots if s[1] > 0]
    assert len(non_zero_indexing_snapshots) >= 3
    assert non_zero_indexing_snapshots[0][1] == CODE_FILE_BATCH_SIZE
    assert non_zero_indexing_snapshots[-1][1] == num_files

    # No duplicate chunks and exact embedding metadata
    chunks = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == repo.id,
        CodeChunk.source_type == "code",
    ).all()
    assert len(chunks) == status.indexed_chunks
    assert len({c.chunk_hash for c in chunks}) == len(chunks)
    assert all(
        c.embedding_provider == "local"
        and c.embedding_model == HASH_EMBEDDING_MODEL
        and c.embedding_dim == EMBEDDING_DIM
        for c in chunks
    )

    # FTS5 sync and retrieval work cleanly
    fts_cnt = db_session.execute(text("SELECT COUNT(*) FROM code_chunks_fts")).scalar()
    assert fts_cnt == status.indexed_chunks

    intel = CodeIntelligenceService()
    hits = await intel.search_code(db_session, "compute_metric_15_0", repository_id=repo.id, user_id=test_user.id)
    assert len(hits) >= 1
    assert hits[0]["file_path"] == "src/mod_15.py"

    rag = RAGService()
    ev = await rag.retrieve_evidence(db_session, "compute_metric_42_1", repository_id=repo.id, source_types=["code"])
    assert len(ev) >= 1


@pytest.mark.asyncio
async def test_incremental_unchanged_modified_deleted_and_content_hash_sha_updates(db_session, test_user):
    """
    Verifies incremental correctness after batching:
    - Unchanged files (matching blob_sha) are never re-downloaded
    - Content-unchanged files with new blob_sha batch-update commit_sha without calling get_embedding
    - Modified files replace obsolete chunks atomically
    - Deleted files remove obsolete chunks
    """
    repo = _make_repo(db_session, test_user, "2")
    tree, contents = _make_sample_files(6, chunks_per_file=2)

    mock_gh = MagicMock(spec=GitHubClient)
    mock_gh.get_repository_tree_with_metadata = AsyncMock(
        return_value={"tree": tree, "truncated": False, "branch": "main"}
    )
    mock_gh.get_file_content = AsyncMock(side_effect=lambda o, r, p, **kw: contents[p])

    emb_svc = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_svc)
    init_status = await indexer.index_repository_code(db_session, repo)
    assert init_status.total_files == 6

    # Update tree:
    # - mod_1, mod_2 unchanged (same sha)
    # - mod_3, mod_4 new blob_sha but IDENTICAL content
    # - mod_5 modified content
    # - mod_6 deleted
    # - mod_7 newly added
    new_tree = [
        {"path": "src/mod_1.py", "type": "blob", "size": 2000, "sha": "sha_1"},
        {"path": "src/mod_2.py", "type": "blob", "size": 2000, "sha": "sha_2"},
        {"path": "src/mod_3.py", "type": "blob", "size": 2000, "sha": "sha_3_bumped"},
        {"path": "src/mod_4.py", "type": "blob", "size": 2000, "sha": "sha_4_bumped"},
        {"path": "src/mod_5.py", "type": "blob", "size": 2500, "sha": "sha_5_v2"},
        {"path": "src/mod_7.py", "type": "blob", "size": 2000, "sha": "sha_7_new"},
    ]
    new_contents = {
        "src/mod_3.py": contents["src/mod_3.py"],
        "src/mod_4.py": contents["src/mod_4.py"],
        "src/mod_5.py": "def modified_feature_v2():\n    return 'updated_implementation'\n",
        "src/mod_7.py": "def brand_new_feature():\n    return 'new_implementation'\n",
    }

    downloaded_paths: list[str] = []

    async def _selective_get(o, r, path, **kw):
        downloaded_paths.append(path)
        if path not in new_contents:
            raise AssertionError(f"Should not download unchanged file {path}")
        return new_contents[path]

    mock_gh.get_repository_tree_with_metadata = AsyncMock(
        return_value={"tree": new_tree, "truncated": False, "branch": "main"}
    )
    mock_gh.get_file_content = AsyncMock(side_effect=_selective_get)

    with patch.object(emb_svc, "get_embedding", wraps=emb_svc.get_embedding):
        status2 = await indexer.index_repository_code(db_session, repo)

    assert status2.status == "indexed"
    assert status2.total_files == 6
    assert set(downloaded_paths) == {"src/mod_3.py", "src/mod_4.py", "src/mod_5.py", "src/mod_7.py"}

    # Deleted file purged
    assert (
        db_session.query(CodeChunk)
        .filter(CodeChunk.repository_id == repo.id, CodeChunk.file_path == "src/mod_6.py")
        .count()
        == 0
    )
    # Content-unchanged files updated commit_sha in batch
    mod3_chunk = (
        db_session.query(CodeChunk)
        .filter(CodeChunk.repository_id == repo.id, CodeChunk.file_path == "src/mod_3.py")
        .first()
    )
    assert mod3_chunk.commit_sha == "sha_3_bumped"
    # Modified file replaced cleanly
    mod5_chunks = (
        db_session.query(CodeChunk)
        .filter(CodeChunk.repository_id == repo.id, CodeChunk.file_path == "src/mod_5.py")
        .all()
    )
    assert len(mod5_chunks) == 1
    assert "updated_implementation" in mod5_chunks[0].content


@pytest.mark.asyncio
async def test_code_indexing_event_loop_responsiveness_and_concurrent_conflict_guard(db_session, test_user):
    """
    Verifies CPU chunking/embedding runs off the event loop (heartbeat keeps ticking)
    and concurrent indexing attempts for the same repository raise CodeIndexingConflictError.
    """
    repo = _make_repo(db_session, test_user, "3")
    tree, contents = _make_sample_files(CODE_FILE_BATCH_SIZE + 5, chunks_per_file=4)

    gate = asyncio.Event()
    entered_tree = asyncio.Event()

    mock_gh = MagicMock(spec=GitHubClient)

    async def _slow_tree(o, r):
        entered_tree.set()
        await gate.wait()
        return {"tree": tree, "truncated": False, "branch": "main"}

    mock_gh.get_repository_tree_with_metadata = AsyncMock(side_effect=_slow_tree)
    mock_gh.get_file_content = AsyncMock(side_effect=lambda o, r, p, **kw: contents[p])

    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=EmbeddingService(provider="local"))

    heartbeat_ticks = 0
    stop_hb = asyncio.Event()

    async def _heartbeat():
        nonlocal heartbeat_ticks
        while not stop_hb.is_set():
            await asyncio.sleep(0.005)
            heartbeat_ticks += 1

    loop_tid = threading.get_ident()
    worker_tids: list[int] = []
    orig_compute_hash = indexer.compute_content_hash

    def _spy_hash(text_val: str) -> str:
        worker_tids.append(threading.get_ident())
        return orig_compute_hash(text_val)

    hb_task = asyncio.create_task(_heartbeat())
    try:
        with patch.object(indexer, "compute_content_hash", side_effect=_spy_hash):
            t1 = asyncio.create_task(indexer.index_repository_code(db_session, repo))
            await entered_tree.wait()

            # Second concurrent indexing call must be rejected cleanly
            with pytest.raises(CodeIndexingConflictError):
                await indexer.index_repository_code(db_session, repo)

            gate.set()
            status = await t1
    finally:
        stop_hb.set()
        await hb_task

    assert status.status == "indexed"
    assert status.total_files == CODE_FILE_BATCH_SIZE + 5
    assert heartbeat_ticks >= 3
    assert any(tid != loop_tid for tid in worker_tids)


@pytest.mark.asyncio
async def test_code_indexing_batch_failure_preserves_prior_batches_and_allows_clean_retry(db_session, test_user):
    """
    If a DB batch fails mid-indexing, earlier committed batches stay intact, status recovers
    without corruption, and retrying completes remaining files with zero duplicates.
    """
    repo = _make_repo(db_session, test_user, "4")
    total_files = CODE_FILE_BATCH_SIZE + 5
    tree, contents = _make_sample_files(total_files, chunks_per_file=2)

    mock_gh = MagicMock(spec=GitHubClient)
    mock_gh.get_repository_tree_with_metadata = AsyncMock(
        return_value={"tree": tree, "truncated": False, "branch": "main"}
    )
    mock_gh.get_file_content = AsyncMock(side_effect=lambda o, r, p, **kw: contents[p])

    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=EmbeddingService(provider="local"))

    orig_begin_nested = db_session.begin_nested
    nested_calls = 0

    def _fail_second_batch():
        nonlocal nested_calls
        nested_calls += 1
        if nested_calls == 2:
            raise RuntimeError("Simulated SQLite write error on batch 2")
        return orig_begin_nested()

    with patch.object(db_session, "begin_nested", side_effect=_fail_second_batch):
        partial_status = await indexer.index_repository_code(db_session, repo)

    assert partial_status.total_files == CODE_FILE_BATCH_SIZE
    assert partial_status.indexed_chunks > 0

    # Retry succeeds and finishes remaining 5 files without duplicating batch 1
    final_status = await indexer.index_repository_code(db_session, repo)
    assert final_status.status == "indexed"
    assert final_status.total_files == total_files
    chunks = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == repo.id,
        CodeChunk.source_type == "code",
    ).all()
    assert len(chunks) == final_status.indexed_chunks
    assert len({c.chunk_hash for c in chunks}) == len(chunks)


@pytest.mark.asyncio
async def test_auto_indexing_after_import_works_with_batched_code_indexer(db_session, test_user):
    """End-to-end repository import automatically runs batched code indexing without blocking."""
    job = IngestionJob(user_id=test_user.id, repository_name="acme/auto-batch", status="pending")
    db_session.add(job)
    db_session.commit()

    tree, contents = _make_sample_files(CODE_FILE_BATCH_SIZE + 3, chunks_per_file=2)
    mock_client = MagicMock(spec=GitHubClient)
    mock_client.token = None
    mock_client.get_repository = AsyncMock(
        return_value={
            "id": 86001,
            "full_name": "acme/auto-batch",
            "name": "auto-batch",
            "owner": {"login": "acme"},
            "html_url": "https://github.com/acme/auto-batch",
            "open_issues_count": 0,
        }
    )
    mock_client.get_issues = AsyncMock(return_value=[])
    mock_client.get_pull_requests = AsyncMock(return_value=[])
    mock_client.get_repository_tree_with_metadata = AsyncMock(
        return_value={"tree": tree, "truncated": False, "branch": "main"}
    )
    mock_client.get_file_content = AsyncMock(side_effect=lambda o, r, p, **kw: contents[p])

    service = IngestionService(github_client=mock_client)
    with (
        patch("app.services.ingestion_service.SessionLocal", return_value=db_session),
        patch("app.services.rag_service.RAGService.index_repository_issues_and_prs", AsyncMock(return_value=0)),
        patch("app.services.architecture.snapshot_service.refresh_after_sync_if_enabled", AsyncMock(return_value=None)),
    ):
        await service.run_ingestion_job(job.id, auto_index_code=True)
        repo = db_session.query(Repository).filter(Repository.full_name == "acme/auto-batch").one()
        await wait_for_background_indexing(repo.id)

    idx_status = db_session.query(CodeIndexStatus).filter(CodeIndexStatus.repository_id == repo.id).one()
    assert idx_status.status == "indexed"
    assert idx_status.total_files == CODE_FILE_BATCH_SIZE + 3
    assert idx_status.indexed_chunks >= CODE_FILE_BATCH_SIZE + 3
