"""
Targeted tests for SQL-assisted candidate chunk retrieval ordering and repository-wide sampling.

Validates:
1. Relevant chunks beyond the first 300 rows are prioritized into candidate pool.
2. Abstract queries without keyword matches sample evenly across repository file/ID space without database-order bias.
3. Multi-repository scoping and source_type isolation are strictly enforced.
4. Large candidate sets are bounded and ordered deterministically.
5. End-to-end evidence retrieval in RAGService preserves exact file paths, line ranges, and scores.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService, fetch_candidate_chunks


@pytest.fixture
def isolated_db():
    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def test_setup(isolated_db):
    user = User(
        username="test_architect",
        email="architect@repomind.local",
        password_hash="fakehash123",
    )
    isolated_db.add(user)
    isolated_db.commit()
    isolated_db.refresh(user)

    repo_a = Repository(
        user_id=user.id,
        github_repo_id=1001,
        full_name="org/primary-repo",
        name="primary-repo",
        owner="org",
        html_url="https://github.com/org/primary-repo",
    )
    repo_b = Repository(
        user_id=user.id,
        github_repo_id=1002,
        full_name="org/foreign-repo",
        name="foreign-repo",
        owner="org",
        html_url="https://github.com/org/foreign-repo",
    )
    isolated_db.add_all([repo_a, repo_b])
    isolated_db.commit()
    isolated_db.refresh(repo_a)
    isolated_db.refresh(repo_b)
    return {"user": user, "repo_a": repo_a, "repo_b": repo_b}


def _get_chunk(cand):
    return cand[0] if hasattr(cand, "__getitem__") else cand


def test_01_relevant_chunks_beyond_first_300_rows(isolated_db, test_setup):
    """
    Test 1: Relevant chunks beyond row 300 are ranked and retrieved ahead of
    earlier, less-relevant chunks.
    """
    repo = test_setup["repo_a"]
    chunks = []

    # Insert 400 boilerplate chunks (IDs 1..400)
    for i in range(1, 401):
        chunks.append(
            CodeChunk(
                repository_id=repo.id,
                file_path=f"src/module_{i:03d}.py",
                content=f"# Generic helper routine {i}\ndef generic_func_{i}():\n    return {i}\n",
                source_type="code",
                start_line=1,
                end_line=5,
                chunk_hash=f"hash_{i}",
                embedding=[0.05] * 128,
            )
        )
    isolated_db.add_all(chunks)
    isolated_db.commit()

    # Insert high-relevance chunks deep in the repository (IDs 401 and 450)
    deep_chunk_1 = CodeChunk(
        repository_id=repo.id,
        file_path="src/security/auth_service.py",
        content="def authenticate_bearer_token(token: str):\n    # Core authentication logic\n    return verify(token)\n",
        source_type="code",
        start_line=10,
        end_line=25,
        chunk_hash="hash_deep_1",
        embedding=[0.8] * 128,
    )
    deep_chunk_2 = CodeChunk(
        repository_id=repo.id,
        file_path="src/api/auth_controller.py",
        content="class AuthController:\n    def login(self, bearer):\n        return authenticate_bearer_token(bearer)\n",
        source_type="code",
        start_line=50,
        end_line=75,
        chunk_hash="hash_deep_2",
        embedding=[0.75] * 128,
    )
    isolated_db.add_all([deep_chunk_1, deep_chunk_2])
    isolated_db.commit()

    chunk_query = isolated_db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo.id)

    candidates = fetch_candidate_chunks(
        chunk_query=chunk_query,
        query="authenticate bearer token auth_service",
        max_candidates=100,
    )

    candidate_ids = [_get_chunk(c).id for c in candidates]

    # Both deep chunks (ID > 400) MUST be present in candidates
    assert deep_chunk_1.id in candidate_ids
    assert deep_chunk_2.id in candidate_ids

    # Deep chunk 1 has multiple matching terms in both path and content; it must be in the top candidates
    top_candidate = _get_chunk(candidates[0])
    assert top_candidate.id == deep_chunk_1.id
    assert "auth_service.py" in top_candidate.file_path


def test_02_abstract_queries_sample_repository_wide(isolated_db, test_setup):
    """
    Test 2: Abstract queries without keyword matches sample across the entire
    repository ID space instead of taking only the first N rows.
    """
    repo = test_setup["repo_a"]
    chunks = []

    # Insert 500 chunks across 10 distinct files
    for i in range(1, 501):
        file_num = ((i - 1) // 50) + 1
        chunks.append(
            CodeChunk(
                repository_id=repo.id,
                file_path=f"pkg_component/service_{file_num:02d}.py",
                content=f"class ServiceComponent{i}:\n    def execute(self):\n        pass\n",
                source_type="code",
                start_line=1,
                end_line=10,
                chunk_hash=f"abs_hash_{i}",
                embedding=[0.1] * 128,
            )
        )
    isolated_db.add_all(chunks)
    isolated_db.commit()

    chunk_query = isolated_db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo.id)

    # Conceptual query containing zero literal tokens matching the chunk texts
    candidates = fetch_candidate_chunks(
        chunk_query=chunk_query,
        query="distributed consensus quorum fault tolerance algorithm",
        max_candidates=50,
    )

    assert len(candidates) == 50

    candidate_ids = [_get_chunk(c).id for c in candidates]
    candidate_files = {
        _get_chunk(c).file_path for c in candidates
    }

    # Verify ID range spans deep into the repository
    assert min(candidate_ids) <= 10
    assert max(candidate_ids) >= 450

    # Verify coverage spans across multiple distinct files throughout the repository
    assert len(candidate_files) >= 8


def test_03_multiple_repositories_and_source_type_isolation(isolated_db, test_setup):
    """
    Test 3: Confirms repository scoping and source_type filtering are strictly preserved.
    """
    repo_a = test_setup["repo_a"]
    repo_b = test_setup["repo_b"]

    # Chunks in Repo A (code and issues)
    c_a_code = CodeChunk(
        repository_id=repo_a.id,
        file_path="src/database.py",
        content="def connect_db(): return True",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="ca_code",
    )
    c_a_issue = CodeChunk(
        repository_id=repo_a.id,
        file_path="issues/42.md",
        content="Issue 42: connect_db failure in database engine",
        source_type="issue",
        start_line=1,
        end_line=5,
        chunk_hash="ca_issue",
    )

    # Chunk in foreign Repo B containing the exact keyword
    c_b_code = CodeChunk(
        repository_id=repo_b.id,
        file_path="src/database.py",
        content="def connect_db(): return 'foreign'",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="cb_code",
    )
    isolated_db.add_all([c_a_code, c_a_issue, c_b_code])
    isolated_db.commit()

    # Query scoped strictly to Repo A and source_type="code"
    chunk_query = isolated_db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(
        CodeChunk.repository_id == repo_a.id,
        CodeChunk.source_type == "code",
    )

    candidates = fetch_candidate_chunks(
        chunk_query=chunk_query,
        query="connect_db database",
        max_candidates=10,
    )

    candidate_ids = [_get_chunk(c).id for c in candidates]

    # Only Repo A's code chunk should be returned
    assert c_a_code.id in candidate_ids
    assert c_a_issue.id not in candidate_ids
    assert c_b_code.id not in candidate_ids


def test_04_large_candidate_sets_bounded_and_deterministic(isolated_db, test_setup):
    """
    Test 4: Candidate sets are strictly capped at max_candidates and ordered deterministically.
    """
    repo = test_setup["repo_a"]
    chunks = []

    # Insert 600 chunks matching the term "handler"
    for i in range(1, 601):
        score_mod = 3 if i % 10 == 0 else (2 if i % 5 == 0 else 1)
        path = "src/handler_core.py" if score_mod == 3 else f"src/other_{i}.py"
        content = f"handler implementation {score_mod}"
        chunks.append(
            CodeChunk(
                repository_id=repo.id,
                file_path=path,
                content=content,
                source_type="code",
                start_line=1,
                end_line=10,
                chunk_hash=f"chunk_h_{i}",
            )
        )
    isolated_db.add_all(chunks)
    isolated_db.commit()

    chunk_query = isolated_db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo.id)

    candidates_1 = fetch_candidate_chunks(chunk_query, "handler", max_candidates=150)
    candidates_2 = fetch_candidate_chunks(chunk_query, "handler", max_candidates=150)

    assert len(candidates_1) == 150
    assert len(candidates_2) == 150

    ids_1 = [_get_chunk(c).id for c in candidates_1]
    ids_2 = [_get_chunk(c).id for c in candidates_2]

    # Determinism: identical queries produce identical candidate ordering
    assert ids_1 == ids_2

    # Chunks with matching file_path (score_mod == 3) must appear first
    first_candidate = _get_chunk(candidates_1[0])
    assert first_candidate.file_path == "src/handler_core.py"


@pytest.mark.asyncio
async def test_05_rag_service_evidence_retrieval_preserves_citations(isolated_db, test_setup):
    """
    Test 5: Full integration with RAGService.retrieve_evidence() verifying
    exact file paths, line citations, and repository metadata are preserved.
    """
    repo = test_setup["repo_a"]
    emb_service = EmbeddingService(provider="local")
    rag_service = RAGService(embedding_service=emb_service)

    # Seed target chunk
    target_content = "def calculate_portfolio_risk(weights: list[float]) -> float:\n    return sum(w * w for w in weights)\n"
    target_emb = await emb_service.get_embedding(target_content)

    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/analytics/risk_engine.py",
        content=target_content,
        source_type="code",
        start_line=105,
        end_line=115,
        chunk_hash="risk_engine_hash",
        embedding=target_emb,
    )
    isolated_db.add(chunk)
    isolated_db.commit()

    evidence = await rag_service.retrieve_evidence(
        db=isolated_db,
        query="portfolio risk calculation weights",
        repository_id=repo.id,
        top_k=3,
        threshold=0.1,
    )

    assert len(evidence) >= 1
    top_hit = evidence[0]
    assert top_hit["file_path"] == "src/analytics/risk_engine.py"
    assert top_hit["start_line"] == 105
    assert top_hit["end_line"] == 115
    assert top_hit["repository_name"] == repo.full_name
    assert top_hit["relevance_score"] > 0.3
    assert "calculate_portfolio_risk" in top_hit["content"]
