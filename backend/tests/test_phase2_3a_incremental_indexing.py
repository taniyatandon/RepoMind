from datetime import datetime, timezone
import hashlib
from unittest.mock import AsyncMock, patch
import pytest
from sqlalchemy import create_engine, inspect, or_
from sqlalchemy.orm import sessionmaker

from app.database import Base, _ensure_code_chunk_embedding_columns, _ensure_code_chunk_rag_columns
from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.repository import Repository
from app.models.user import User
from app.services.code_chunker import CodeChunker
from app.services.code_indexing_service import CodeIndexingService
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.embedding_service import EmbeddingService
from app.services.github_client import GitHubClient
from app.services.rag_service import RAGService, fetch_candidate_chunks


@pytest.fixture
def test_repo_fixture(db_session, test_user):
    """Creates a clean test repository for indexing tests."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=99901,
        full_name="test-org/incremental-demo",
        name="incremental-demo",
        owner="test-org",
        description="Demo repo for incremental indexing verification",
        html_url="https://github.com/test-org/incremental-demo",
        language="Python",
        stargazers_count=100,
        forks_count=10,
        open_issues_count=5,
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)
    return repo


async def seed_indexed_repo(db_session, repo):
    """Seeds an initial indexed state with 2 files for incremental tests."""
    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/utils.py", "type": "blob", "size": 120, "sha": "blob_sha_utils_v1"},
    ]

    async def fake_content(owner, repo, path):
        if path == "app/main.py":
            return "from fastapi import FastAPI\napp = FastAPI()\n\n@app.get('/')\ndef root():\n    return {'status': 'ok'}\n"
        if path == "app/utils.py":
            return "def calculate_tax(amount: float) -> float:\n    return amount * 0.15\n"
        return ""

    mock_gh.get_file_content.side_effect = fake_content
    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)
    await indexer.index_repository_code(db_session, repo)


@pytest.mark.asyncio
async def test_01_first_time_indexing_repository(db_session, test_repo_fixture):
    """Case 1: First-time indexing of a repository persists chunks, hashes, and embeddings."""
    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/utils.py", "type": "blob", "size": 120, "sha": "blob_sha_utils_v1"},
    ]

    async def fake_content(owner, repo, path):
        if path == "app/main.py":
            return "from fastapi import FastAPI\napp = FastAPI()\n\n@app.get('/')\ndef root():\n    return {'status': 'ok'}\n"
        if path == "app/utils.py":
            return "def calculate_tax(amount: float) -> float:\n    return amount * 0.15\n"
        return ""

    mock_gh.get_file_content.side_effect = fake_content
    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    status = await indexer.index_repository_code(db_session, test_repo_fixture)
    assert status.status == "indexed"
    assert status.total_files == 2
    assert status.indexed_chunks >= 2

    # Verify database persistence
    chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).all()
    assert len(chunks) == status.indexed_chunks
    for chunk in chunks:
        assert chunk.file_hash is not None
        assert len(chunk.file_hash) == 64
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 128
        assert chunk.embedding_provider == "local"
        assert chunk.embedding_dim == 128
        assert chunk.embedding_version == "1.0"


@pytest.mark.asyncio
async def test_02_reindexing_unchanged_repository(db_session, test_repo_fixture):
    """Case 2: Re-indexing an unchanged repository reuses chunks and makes zero content API calls."""
    await seed_indexed_repo(db_session, test_repo_fixture)

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/utils.py", "type": "blob", "size": 120, "sha": "blob_sha_utils_v1"},
    ]

    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    # Re-index
    status = await indexer.index_repository_code(db_session, test_repo_fixture)
    assert status.status == "indexed"
    assert status.total_files == 2

    # CRITICAL: get_file_content must NOT be called for unchanged files
    assert mock_gh.get_file_content.call_count == 0


@pytest.mark.asyncio
async def test_03_adding_new_file(db_session, test_repo_fixture):
    """Case 3: Adding a new file indexes only the new file without re-embedding existing files."""
    await seed_indexed_repo(db_session, test_repo_fixture)
    initial_chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/utils.py", "type": "blob", "size": 120, "sha": "blob_sha_utils_v1"},
        {"path": "app/auth.py", "type": "blob", "size": 180, "sha": "blob_sha_auth_v1"},
    ]

    async def fake_content(owner, repo, path):
        if path == "app/auth.py":
            return "def authenticate(user: str, token: str) -> bool:\n    return token == 'valid_token'\n"
        raise AssertionError(f"Unexpected get_file_content call for unchanged file: {path}")

    mock_gh.get_file_content.side_effect = fake_content
    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    status = await indexer.index_repository_code(db_session, test_repo_fixture)
    assert status.status == "indexed"
    assert status.total_files == 3

    # Only app/auth.py was fetched
    assert mock_gh.get_file_content.call_count == 1
    new_chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()
    assert new_chunks > initial_chunks


@pytest.mark.asyncio
async def test_04_modifying_existing_file(db_session, test_repo_fixture):
    """Case 4: Modifying an existing file replaces its chunks atomically without duplicating or corrupting."""
    await seed_indexed_repo(db_session, test_repo_fixture)

    old_utils_chunks = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == test_repo_fixture.id,
        CodeChunk.file_path == "app/utils.py",
    ).all()
    old_hashes = {c.chunk_hash for c in old_utils_chunks}

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/utils.py", "type": "blob", "size": 220, "sha": "blob_sha_utils_v2_MODIFIED"},
    ]

    async def fake_content(owner, repo, path):
        if path == "app/utils.py":
            return "def calculate_tax(amount: float) -> float:\n    # Updated tax logic\n    return amount * 0.18\n\ndef calculate_discount(amount: float) -> float:\n    return amount * 0.05\n"
        raise AssertionError(f"Unexpected get_file_content call for unchanged file: {path}")

    mock_gh.get_file_content.side_effect = fake_content
    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    status = await indexer.index_repository_code(db_session, test_repo_fixture)
    assert status.status == "indexed"
    assert status.total_files == 2

    # Verify old utils chunks are gone and replaced with new ones
    current_utils_chunks = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == test_repo_fixture.id,
        CodeChunk.file_path == "app/utils.py",
    ).all()
    assert len(current_utils_chunks) >= 1
    new_hashes = {c.chunk_hash for c in current_utils_chunks}
    # No duplicate stale chunks
    assert not old_hashes.intersection(new_hashes)
    assert any("calculate_discount" in c.content for c in current_utils_chunks)


@pytest.mark.asyncio
async def test_05_deleting_file(db_session, test_repo_fixture):
    """Case 5: Deleting a file removes its obsolete chunks and embeddings."""
    await seed_indexed_repo(db_session, test_repo_fixture)

    # Delete app/utils.py from tree entries, keeping only app/main.py
    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
    ]

    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    status = await indexer.index_repository_code(db_session, test_repo_fixture)
    assert status.status == "indexed"
    assert status.total_files == 1

    # app/utils.py chunks must be purged
    utils_chunks = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == test_repo_fixture.id,
        CodeChunk.file_path == "app/utils.py",
    ).count()
    assert utils_chunks == 0


@pytest.mark.asyncio
async def test_06_repeated_ingestion_no_duplicates(db_session, test_repo_fixture):
    """Case 6: Repeated ingestion produces zero duplicate chunks."""
    await seed_indexed_repo(db_session, test_repo_fixture)
    initial_count = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/utils.py", "type": "blob", "size": 120, "sha": "blob_sha_utils_v1"},
    ]

    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    # Ingest 3 times
    for _ in range(3):
        await indexer.index_repository_code(db_session, test_repo_fixture)

    final_count = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()
    assert final_count == initial_count


@pytest.mark.asyncio
async def test_07_reusing_stored_embeddings_without_regeneration(db_session, test_repo_fixture):
    """Case 7: Chunks with identical content hashes reuse stored embeddings."""
    await seed_indexed_repo(db_session, test_repo_fixture)

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "new_blob_sha_with_same_content"},
        {"path": "app/utils.py", "type": "blob", "size": 120, "sha": "blob_sha_utils_v1"},
    ]

    # Content of app/main.py is identical to previous version, but blob_sha changed
    async def fake_content(owner, repo, path):
        if path == "app/main.py":
            return "from fastapi import FastAPI\napp = FastAPI()\n\n@app.get('/')\ndef root():\n    return {'status': 'ok'}\n"
        return ""

    mock_gh.get_file_content.side_effect = fake_content
    emb_service = EmbeddingService(provider="local")
    with patch.object(emb_service, "get_embedding", wraps=emb_service.get_embedding) as spy_emb:
        indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)
        status = await indexer.index_repository_code(db_session, test_repo_fixture)
        assert status.status == "indexed"
        # Since content hash matched, get_embedding was NOT called
        assert spy_emb.call_count == 0


@pytest.mark.asyncio
async def test_08_handling_embedding_dimension_mismatch(db_session, test_repo_fixture):
    """Case 8: Dimension or provider mismatch triggers embedding regeneration."""
    await seed_indexed_repo(db_session, test_repo_fixture)

    # Intentionally corrupt dimension on an existing chunk
    chunk = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).first()
    assert chunk is not None
    target_path = chunk.file_path
    chunk.embedding_dim = 999
    chunk.embedding = [0.1, 0.2]
    db_session.commit()

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/utils.py", "type": "blob", "size": 120, "sha": "blob_sha_utils_v1"},
    ]

    async def fake_content(owner, repo, path):
        if path == "app/main.py":
            return "from fastapi import FastAPI\napp = FastAPI()\n\n@app.get('/')\ndef root():\n    return {'status': 'ok'}\n"
        if path == "app/utils.py":
            return "def calculate_tax(amount: float) -> float:\n    return amount * 0.15\n"
        return ""

    mock_gh.get_file_content.side_effect = fake_content
    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    status = await indexer.index_repository_code(db_session, test_repo_fixture)
    assert status.status == "indexed"

    # Verify chunks for target_path were regenerated with valid 128-dim embedding
    refreshed_chunks = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == test_repo_fixture.id,
        CodeChunk.file_path == target_path,
    ).all()
    assert len(refreshed_chunks) >= 1
    for c in refreshed_chunks:
        assert c.embedding_dim == 128
        assert len(c.embedding) == 128


@pytest.mark.asyncio
async def test_09_recovery_after_indexing_failure(db_session, test_repo_fixture):
    """Case 9: Individual file failure does not corrupt other indexed files."""
    await seed_indexed_repo(db_session, test_repo_fixture)
    initial_chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"},
        {"path": "app/failing_file.py", "type": "blob", "size": 300, "sha": "blob_sha_fail"},
    ]

    async def fake_content(owner, repo, path):
        if path == "app/failing_file.py":
            raise RuntimeError("GitHub transient network timeout")
        return ""

    mock_gh.get_file_content.side_effect = fake_content
    emb_service = EmbeddingService(provider="local")
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_service)

    status = await indexer.index_repository_code(db_session, test_repo_fixture)
    # Pipeline gracefully handles error and keeps previously indexed data
    chunks_after = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()
    assert chunks_after > 0


@pytest.mark.asyncio
async def test_10_retrieval_across_more_than_250_chunks(db_session, test_repo_fixture):
    """Case 10: Retrieval evaluates complete repository, accessing chunks beyond 250 without blind spot."""
    # Seed 300 dummy chunks in test_repo_fixture
    emb_svc = EmbeddingService(provider="local")
    dummy_chunks: list[CodeChunk] = []

    for i in range(1, 301):
        content = f"def dummy_function_{i}():\n    return {i} * 10\n"
        emb = emb_svc.local_provider.embed_text(content)
        dummy_chunks.append(
            CodeChunk(
                repository_id=test_repo_fixture.id,
                file_path=f"dummy/module_{i // 10}.py",
                language="python",
                start_line=1,
                end_line=2,
                chunk_hash=f"dummy_hash_{i}_{i*7}",
                content=content,
                embedding=emb,
                source_type="code",
                document_id=f"dummy/module_{i // 10}.py",
                embedding_provider="local",
                embedding_dim=128,
            )
        )

    # Place a unique target at chunk position #295 (previously unreachable by limit(250)!)
    target_content = "def CRITICAL_SECURITY_TOKEN_VALIDATOR(secret_key: str):\n    return verify_secret_hash(secret_key)\n"
    target_emb = emb_svc.local_provider.embed_text(target_content)
    dummy_chunks.append(
        CodeChunk(
            repository_id=test_repo_fixture.id,
            file_path="security/token_validator.py",
            language="python",
            start_line=10,
            end_line=25,
            chunk_hash="security_unique_hash_9999",
            content=target_content,
            embedding=target_emb,
            source_type="code",
            document_id="security/token_validator.py",
            embedding_provider="local",
            embedding_dim=128,
        )
    )

    db_session.add_all(dummy_chunks)
    db_session.commit()

    total_chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()
    assert total_chunks > 300

    # Search for the target chunk placed far past row 250
    code_intel = CodeIntelligenceService(embedding_service=emb_svc)
    results = await code_intel.search_code(
        db=db_session,
        query="CRITICAL_SECURITY_TOKEN_VALIDATOR",
        repository_id=test_repo_fixture.id,
        limit=5,
    )

    assert len(results) >= 1
    top_result = results[0]
    assert top_result["file_path"] == "security/token_validator.py"
    assert "CRITICAL_SECURITY_TOKEN_VALIDATOR" in top_result["content"]
    assert top_result["start_line"] == 10
    assert top_result["end_line"] == 25


@pytest.mark.asyncio
async def test_11_correct_file_paths_and_line_citations_after_incremental_updates(db_session, test_repo_fixture):
    """Case 11: Correct file paths and line citations returned after incremental updates."""
    # Seed token validator chunk
    emb_svc = EmbeddingService(provider="local")
    target_content = "def verify_token_credentials(token: str):\n    return check_jwt(token)\n"
    chunk = CodeChunk(
        repository_id=test_repo_fixture.id,
        file_path="security/token_validator.py",
        language="python",
        start_line=10,
        end_line=25,
        chunk_hash="security_unique_hash_token_11",
        content=target_content,
        embedding=emb_svc.local_provider.embed_text(target_content),
        source_type="code",
        document_id="security/token_validator.py",
        embedding_provider="local",
        embedding_dim=128,
    )
    db_session.add(chunk)
    db_session.commit()

    rag = RAGService(embedding_service=emb_svc)
    evidence = await rag.retrieve_evidence(
        db=db_session,
        query="verify_token_credentials",
        repository_id=test_repo_fixture.id,
        top_k=2,
    )
    assert len(evidence) >= 1
    assert evidence[0]["file_path"] == "security/token_validator.py"
    assert evidence[0]["start_line"] == 10
    assert evidence[0]["end_line"] == 25


def test_12_postgresql_and_sqlite_schema_compatibility():
    """Case 12: Verifies schema migration helpers execute safely on in-memory SQLite and PostgreSQL dialects."""
    # Test on SQLite in-memory engine
    test_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(test_engine)

    with test_engine.begin() as conn:
        _ensure_code_chunk_rag_columns(conn)
        _ensure_code_chunk_embedding_columns(conn)

        inspector = inspect(conn)
        columns = {c["name"] for c in inspector.get_columns("code_chunks")}
        assert "file_hash" in columns
        assert "embedding_provider" in columns
        assert "embedding_dim" in columns
        assert "embedding_version" in columns
        assert "source_type" in columns


@pytest.mark.asyncio
async def test_13_tree_fetch_failure_preserves_existing_chunks_and_reports_failed(
    db_session, test_repo_fixture
):
    await seed_indexed_repo(db_session, test_repo_fixture)
    initial_count = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()
    assert initial_count >= 2

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree_with_metadata.side_effect = RuntimeError("GitHub API rate limit exceeded")
    mock_gh.get_repository_tree.side_effect = RuntimeError("GitHub API rate limit exceeded")

    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=EmbeddingService(provider="local"))
    status = await indexer.index_repository_code(db_session, test_repo_fixture)

    assert status.status == "failed"
    assert "rate limit" in (status.error_message or "").lower()
    remaining_count = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()
    assert remaining_count == initial_count


@pytest.mark.asyncio
async def test_14_truncated_tree_preserves_omitted_chunks_and_marks_partial(
    db_session, test_repo_fixture
):
    await seed_indexed_repo(db_session, test_repo_fixture)
    initial_count = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).count()

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree_with_metadata.return_value = {
        "tree": [{"path": "app/main.py", "type": "blob", "size": 150, "sha": "blob_sha_main_v1"}],
        "truncated": True,
        "branch": "main",
    }

    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=EmbeddingService(provider="local"))
    status = await indexer.index_repository_code(db_session, test_repo_fixture)

    assert status.status == "partially_indexed"
    assert "truncated" in (status.error_message or "").lower()
    # app/utils.py must NOT be wiped when GitHub truncates the tree
    utils_cnt = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == test_repo_fixture.id,
        CodeChunk.file_path == "app/utils.py",
    ).count()
    assert utils_cnt >= 1
    assert status.indexed_chunks == initial_count


@pytest.mark.asyncio
async def test_15_resolves_non_main_master_default_branch_and_expanded_extensions(
    db_session, test_repo_fixture
):
    import httpx
    from unittest.mock import MagicMock

    gh = GitHubClient()
    develop_tree = [
        {"path": "pyproject.toml", "type": "blob", "size": 120, "sha": "s_toml"},
        {"path": "flake.nix", "type": "blob", "size": 120, "sha": "s_nix"},
        {"path": "lua/plugin.lua", "type": "blob", "size": 120, "sha": "s_lua"},
        {"path": "src/App.vue", "type": "blob", "size": 120, "sha": "s_vue"},
        {"path": "src/Widget.svelte", "type": "blob", "size": 120, "sha": "s_svelte"},
        {"path": "lib/main.dart", "type": "blob", "size": 120, "sha": "s_dart"},
        {"path": "Dockerfile", "type": "blob", "size": 120, "sha": "s_docker"},
    ]

    async def fake_http_get(url, **kwargs):
        if "/git/trees/main" in url or "/git/trees/master" in url:
            return httpx.Response(404, json={"message": "Not Found"}, request=httpx.Request("GET", url))
        if url.endswith("/repos/test-org/incremental-demo"):
            return httpx.Response(200, json={"default_branch": "develop"}, request=httpx.Request("GET", url))
        if "/git/trees/develop" in url:
            return httpx.Response(200, json={"tree": develop_tree, "truncated": False, "sha": "dev_sha"}, request=httpx.Request("GET", url))
        raise AssertionError(f"Unexpected URL: {url}")

    sample_contents = {
        "pyproject.toml": "[project]\nname = 'demo'\nversion = '0.1.0'\n",
        "flake.nix": "{ description = \"demo\"; outputs = { self }: { }; }\n",
        "lua/plugin.lua": "local M = {}\nfunction M.setup(opts) return opts end\nreturn M\n",
        "src/App.vue": "<template><div>Hello RepoMind</div></template>\n",
        "src/Widget.svelte": "<script>export let title = 'RepoMind';</script>\n",
        "lib/main.dart": "void main() { print('hello dart'); }\n",
        "Dockerfile": "FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\n",
    }

    with (
        patch("httpx.AsyncClient.get", side_effect=fake_http_get),
        patch.object(gh, "get_file_content", AsyncMock(side_effect=lambda o, r, p: sample_contents[p])),
    ):
        indexer = CodeIndexingService(github_client=gh, embedding_service=EmbeddingService(provider="local"))
        status = await indexer.index_repository_code(db_session, test_repo_fixture)

    assert status.status == "indexed"
    assert status.total_files == len(develop_tree)
    chunks = db_session.query(CodeChunk).filter(CodeChunk.repository_id == test_repo_fixture.id).all()
    indexed_langs = {c.file_path: c.language for c in chunks}
    assert indexed_langs["pyproject.toml"] == "toml"
    assert indexed_langs["flake.nix"] == "nix"
    assert indexed_langs["lua/plugin.lua"] == "lua"
    assert indexed_langs["src/App.vue"] == "vue"
    assert indexed_langs["src/Widget.svelte"] == "svelte"
    assert indexed_langs["lib/main.dart"] == "dart"
    assert indexed_langs["Dockerfile"] == "dockerfile"
    assert all("/blob/develop/" in (c.source_url or "") for c in chunks)


@pytest.mark.asyncio
async def test_16_concurrent_bounded_file_downloads_share_single_http_client(
    db_session, test_repo_fixture
):
    import httpx

    tree_entries = [
        {"path": "src/a.py", "type": "blob", "size": 100, "sha": "s1"},
        {"path": "src/b.py", "type": "blob", "size": 100, "sha": "s2"},
        {"path": "src/file with spaces#1.py", "type": "blob", "size": 100, "sha": "s3"},
    ]
    gh = GitHubClient()
    seen_urls: list[str] = []
    client_creations = 0
    real_async_client = httpx.AsyncClient

    class CountingAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            nonlocal client_creations
            client_creations += 1
            super().__init__(*args, **kwargs)

    async def fake_get(url, **kwargs):
        seen_urls.append(url)
        if "/git/trees/" in url:
            return httpx.Response(200, json={"tree": tree_entries, "truncated": False, "sha": "t1"}, request=httpx.Request("GET", url))
        return httpx.Response(200, content=b"def example_fn():\n    return 42\n", request=httpx.Request("GET", url))

    with (
        patch("app.services.code_indexing_service.httpx.AsyncClient", CountingAsyncClient),
        patch("httpx.AsyncClient.get", side_effect=fake_get),
    ):
        indexer = CodeIndexingService(github_client=gh, embedding_service=EmbeddingService(provider="local"))
        status = await indexer.index_repository_code(db_session, test_repo_fixture)

    assert status.status == "indexed"
    assert status.total_files == 3
    # 1 AsyncClient for tree metadata + 1 shared AsyncClient across all 3 file downloads (not 1 per file)
    assert client_creations == 2
    assert any("src/file%20with%20spaces%231.py" in u for u in seen_urls)

    # Verify stored CodeChunk source_url values also properly percent-encode special characters
    special_chunk = (
        db_session.query(CodeChunk)
        .filter(
            CodeChunk.repository_id == test_repo_fixture.id,
            CodeChunk.file_path == "src/file with spaces#1.py",
        )
        .first()
    )
    assert special_chunk is not None
    assert special_chunk.source_url is not None
    assert special_chunk.source_url.endswith("/blob/main/src/file%20with%20spaces%231.py")
