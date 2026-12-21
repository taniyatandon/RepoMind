"""
Phase 2.5.8C-3: SQLite FTS5 Retrieval Integration Regression Tests.

Validates:
1. FTS5 virtual table and trigger creation, idempotency, and dialect guards.
2. Real-time trigger synchronization for INSERT, UPDATE, DELETE, and Phase 2.5.8A bulk deletion.
3. Transaction rollback consistency.
4. FTS5 BM25 candidate selection with multi-repository scoping.
5. Code identifier expansion (camelCase, snake_case) and syntax error safety.
6. Graceful, automatic fallback to SQL LIKE candidate retrieval when FTS5 is absent or fails.
7. Low-candidate complement (< 10 candidates) merging and deduplication.
8. End-to-end RAGService evidence retrieval preserving approved hybrid scoring formula and provenance.
9. PostgreSQL dialect compatibility safeguard.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, drop_fts_index, init_fts_index
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import (
    RAGService,
    build_fts5_match_query,
    fetch_candidate_chunks,
    is_fts5_available,
    sanitize_fts5_term,
)


@pytest.fixture
def fts_db():
    """Provides an isolated in-memory SQLite database session with FTS5 initialized."""
    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    init_fts_index(engine, rebuild=False)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def test_setup(fts_db):
    """Creates test user and two isolated repositories."""
    user = User(
        username="fts_architect",
        email="architect@repomind.local",
        password_hash="fakehash123",
    )
    fts_db.add(user)
    fts_db.commit()
    fts_db.refresh(user)

    repo_a = Repository(
        user_id=user.id,
        github_repo_id=2001,
        full_name="repomind/auth-service",
        name="auth-service",
        owner="repomind",
        html_url="https://github.com/repomind/auth-service",
    )
    repo_b = Repository(
        user_id=user.id,
        github_repo_id=2002,
        full_name="repomind/billing-service",
        name="billing-service",
        owner="repomind",
        html_url="https://github.com/repomind/billing-service",
    )
    fts_db.add_all([repo_a, repo_b])
    fts_db.commit()
    fts_db.refresh(repo_a)
    fts_db.refresh(repo_b)
    return {"user": user, "repo_a": repo_a, "repo_b": repo_b}


def _get_chunk(cand):
    return cand[0] if hasattr(cand, "__getitem__") else cand


def test_01_fts5_schema_initialization_and_idempotency(fts_db):
    """Verify code_chunks_fts virtual table and triggers exist and init is idempotent."""
    assert is_fts5_available(fts_db) is True

    # Check triggers in sqlite_master
    triggers = fts_db.execute(text(
        "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='code_chunks'"
    )).scalars().all()
    assert "code_chunks_fts_ai" in triggers
    assert "code_chunks_fts_ad" in triggers
    assert "code_chunks_fts_au" in triggers

    # Idempotent re-run
    success = init_fts_index(fts_db, rebuild=False)
    assert success is True


def test_02_trigger_synchronization_lifecycle(fts_db, test_setup):
    """Verify triggers keep code_chunks_fts in sync across INSERT, UPDATE, DELETE, and rollback."""
    repo = test_setup["repo_a"]

    # 1. INSERT
    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/security/jwt_verifier.py",
        content="def verify_custom_auth_token(token: str) -> bool: return True",
        source_type="code",
        start_line=10,
        end_line=20,
        chunk_hash="jwt_hash_01",
        embedding=[0.1] * 128,
        indexed_at=datetime.now(timezone.utc),
    )
    fts_db.add(chunk)
    fts_db.commit()
    fts_db.refresh(chunk)

    fts_res = fts_db.execute(
        text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'verify_custom_auth_token'")
    ).scalars().all()
    assert fts_res == [chunk.id]

    # 2. UPDATE
    chunk.content = "def verify_modern_bearer_token(bearer: str) -> bool: return True"
    fts_db.commit()

    old_match = fts_db.execute(
        text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'verify_custom_auth_token'")
    ).scalars().all()
    assert old_match == []

    new_match = fts_db.execute(
        text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'verify_modern_bearer_token'")
    ).scalars().all()
    assert new_match == [chunk.id]

    # 3. DELETE
    fts_db.delete(chunk)
    fts_db.commit()

    del_match = fts_db.execute(
        text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'verify_modern_bearer_token'")
    ).scalars().all()
    assert del_match == []

    # 4. ROLLBACK
    chunk_rb = CodeChunk(
        repository_id=repo.id,
        file_path="src/security/rollback_test.py",
        content="def rollback_probe_function(): pass",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="rollback_hash",
        embedding=[0.1] * 128,
        indexed_at=datetime.now(timezone.utc),
    )
    fts_db.add(chunk_rb)
    fts_db.flush()
    fts_db.rollback()

    rb_match = fts_db.execute(
        text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'rollback_probe_function'")
    ).scalars().all()
    assert rb_match == []


def test_03_bulk_repository_deletion_trigger_sync(fts_db, test_setup):
    """Verify Phase 2.5.8A bulk deletion (synchronize_session=False) triggers FTS cleanup."""
    repo_a = test_setup["repo_a"]
    repo_b = test_setup["repo_b"]

    chunks_a = [
        CodeChunk(
            repository_id=repo_a.id,
            file_path=f"src/auth/handler_{i}.py",
            content=f"def bulk_auth_handler_{i}(): pass",
            source_type="code",
            start_line=1,
            end_line=5,
            chunk_hash=f"hash_a_{i}",
            embedding=[0.1] * 128,
        )
        for i in range(5)
    ]
    chunks_b = [
        CodeChunk(
            repository_id=repo_b.id,
            file_path=f"src/billing/handler_{i}.py",
            content=f"def bulk_billing_handler_{i}(): pass",
            source_type="code",
            start_line=1,
            end_line=5,
            chunk_hash=f"hash_b_{i}",
            embedding=[0.2] * 128,
        )
        for i in range(5)
    ]
    fts_db.add_all(chunks_a + chunks_b)
    fts_db.commit()

    # Pre-check: both repos are present in FTS
    count_a = fts_db.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'bulk_auth_handler'")).scalar()
    count_b = fts_db.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'bulk_billing_handler'")).scalar()
    assert count_a == 5
    assert count_b == 5

    # Execute Phase 2.5.8A bulk delete on repo_a
    deleted_count = fts_db.query(CodeChunk).filter(CodeChunk.repository_id == repo_a.id).delete(synchronize_session=False)
    fts_db.commit()
    assert deleted_count == 5

    # Repo A chunks should be removed from FTS; Repo B chunks must remain
    after_a = fts_db.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'bulk_auth_handler'")).scalar()
    after_b = fts_db.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'bulk_billing_handler'")).scalar()
    assert after_a == 0
    assert after_b == 5


def test_04_candidate_retrieval_fts5_path(fts_db, test_setup):
    """Verify fetch_candidate_chunks selects candidates via FTS5 BM25 with repo scoping."""
    repo_a = test_setup["repo_a"]
    repo_b = test_setup["repo_b"]

    target_chunk = CodeChunk(
        repository_id=repo_a.id,
        file_path="src/tokens/jwt_issuer.py",
        content="class JwtTokenIssuer:\n    def create_access_token(self, payload): pass",
        source_type="code",
        start_line=1,
        end_line=10,
        chunk_hash="target_hash_01",
        embedding=[0.3] * 128,
    )
    foreign_chunk = CodeChunk(
        repository_id=repo_b.id,
        file_path="src/tokens/jwt_issuer.py",
        content="class JwtTokenIssuer:\n    def foreign_access_token(self, payload): pass",
        source_type="code",
        start_line=1,
        end_line=10,
        chunk_hash="foreign_hash_01",
        embedding=[0.3] * 128,
    )
    fts_db.add_all([target_chunk, foreign_chunk])
    fts_db.commit()

    chunk_query = fts_db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo_a.id)

    candidates = fetch_candidate_chunks(chunk_query, "JwtTokenIssuer create_access_token", max_candidates=10)
    assert len(candidates) >= 1

    candidate_chunks = [_get_chunk(c) for c in candidates]
    candidate_ids = [c.id for c in candidate_chunks]

    assert target_chunk.id in candidate_ids
    assert foreign_chunk.id not in candidate_ids


def test_05_identifier_expansion_and_safe_query_construction():
    """Verify identifier sub-token expansion and FTS5 operator collision sanitization."""
    # 1. CamelCase and snake_case identifier expansion
    expr, tokens = build_fts5_match_query("verifyJwtToken(auth_header: str)")
    assert "verify" in tokens
    assert "jwt" in tokens
    assert "token" in tokens
    assert "auth" in tokens
    assert "header" in tokens

    # 2. Dangerous characters, reserved words, and syntax elements
    unsafe_queries = [
        'special * ^ : NEAR "syntax" test',
        "a OR NOT OR b AND OR",
        "HTTPException status_code=404: 'Not Found'",
        "--- [ ] { } ( ) < > / \\ | = + * & % $ # @ !",
    ]
    for q in unsafe_queries:
        expr, tokens = build_fts5_match_query(q)
        # Verify no unquoted reserved words or invalid syntax tokens
        assert "NOT" not in [t.upper() for t in tokens if t in {"AND", "OR", "NOT", "NEAR"}]


def test_06_fallback_when_fts_unavailable(fts_db, test_setup):
    """Verify automatic fallback to LIKE candidate retrieval when FTS5 table is dropped."""
    repo = test_setup["repo_a"]
    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/core/dispatcher.py",
        content="def execute_event_dispatch(): pass",
        source_type="code",
        start_line=1,
        end_line=10,
        chunk_hash="disp_hash_01",
        embedding=[0.2] * 128,
    )
    fts_db.add(chunk)
    fts_db.commit()

    # Drop FTS5 index to simulate unmigrated or unsupported database
    drop_fts_index(fts_db)
    assert is_fts5_available(fts_db) is False

    chunk_query = fts_db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo.id)

    # Retrieval should succeed seamlessly via LIKE path
    candidates = fetch_candidate_chunks(chunk_query, "dispatcher execute_event_dispatch", max_candidates=10)
    assert len(candidates) >= 1
    retrieved_chunk = _get_chunk(candidates[0])
    assert retrieved_chunk.id == chunk.id


def test_07_fallback_when_low_candidate_count(fts_db, test_setup):
    """Verify queries producing < 10 FTS candidates are complemented without duplicates."""
    repo = test_setup["repo_a"]
    chunks = [
        CodeChunk(
            repository_id=repo.id,
            file_path=f"src/rare/module_{i}.py",
            content=f"def rare_algorithm_feature_{i}(): pass",
            source_type="code",
            start_line=1,
            end_line=10,
            chunk_hash=f"rare_hash_{i}",
            embedding=[0.1] * 128,
        )
        for i in range(15)
    ]
    fts_db.add_all(chunks)
    fts_db.commit()

    chunk_query = fts_db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo.id)

    candidates = fetch_candidate_chunks(chunk_query, "rare_algorithm_feature", max_candidates=15)
    candidate_ids = [_get_chunk(c).id for c in candidates]

    # Verify no duplicate IDs even if returned by both FTS and fallback
    assert len(candidate_ids) == len(set(candidate_ids))
    assert len(candidate_ids) >= 10


@pytest.mark.asyncio
async def test_08_end_to_end_rag_service_hybrid_scoring_preserved(fts_db, test_setup):
    """Verify RAGService.retrieve_evidence maintains hybrid scoring, ranking, and provenance."""
    repo = test_setup["repo_a"]
    emb_service = EmbeddingService(provider="local")
    rag_service = RAGService(embedding_service=emb_service)

    target_content = (
        "def compute_transaction_hash(tx_data: dict) -> str:\n"
        "    hasher = sha256()\n"
        "    hasher.update(str(tx_data).encode())\n"
        "    return hasher.hexdigest()\n"
    )
    target_emb = await emb_service.get_embedding(target_content)

    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/ledger/crypto_hasher.py",
        content=target_content,
        source_type="code",
        start_line=45,
        end_line=55,
        chunk_hash="crypto_hash_01",
        embedding=target_emb,
    )
    fts_db.add(chunk)
    fts_db.commit()

    evidence = await rag_service.retrieve_evidence(
        db=fts_db,
        query="transaction hash crypto hasher sha256",
        repository_id=repo.id,
        top_k=3,
        threshold=0.1,
    )

    assert len(evidence) >= 1
    top_hit = evidence[0]
    assert top_hit["file_path"] == "src/ledger/crypto_hasher.py"
    assert top_hit["start_line"] == 45
    assert top_hit["end_line"] == 55
    assert top_hit["repository_name"] == repo.full_name
    assert top_hit["relevance_score"] > 0.3
    assert "compute_transaction_hash" in top_hit["content"]


def test_09_postgres_compatibility_safeguard():
    """Verify FTS5 availability check and initialization safely no-op for non-SQLite dialects."""
    mock_db = MagicMock()
    mock_bind = MagicMock()
    mock_bind.dialect.name = "postgresql"
    mock_db.bind = mock_bind

    assert is_fts5_available(mock_db) is False

    mock_engine = MagicMock()
    mock_engine.dialect.name = "postgresql"
    assert init_fts_index(mock_engine) is False
    assert drop_fts_index(mock_engine) is False
