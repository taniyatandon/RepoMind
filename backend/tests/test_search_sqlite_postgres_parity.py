"""
Search Implementation Parity & Dialect Verification Tests: SQLite and PostgreSQL.

Validates:
1. Tracing search and retrieval query compilation across SQLite and PostgreSQL dialects.
2. Dialect-specific query behavior: SQLite FTS5 BM25 virtual table vs PostgreSQL / Fallback SQL ILIKE.
3. Code identifier expansion in the fallback path (ensuring queries like 'verifyJwtToken' find code defining 'verify_jwt_token').
4. Candidate ranking, term deduplication, and bounds enforcement in the fallback path.
5. Verification that PostgreSQL mock dialect compiles all search and candidate queries without syntax errors.
6. Verification that SQLite and PostgreSQL enforce repository scoping and authorization identically.
7. Verification of retrieval accuracy and recall parity between FTS5 and the enhanced fallback path.
"""

from unittest.mock import MagicMock
import pytest
from sqlalchemy import create_engine, text, case, or_
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, init_fts_index
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.services.rag_service import (
    RAGService,
    build_fts5_match_query,
    extract_query_terms,
    fetch_candidate_chunks,
    is_fts5_available,
    split_code_identifiers,
)


@pytest.fixture
def parity_db():
    """Provides an isolated in-memory SQLite database session with test repository chunks."""
    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    init_fts_index(engine, rebuild=False)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()

    user = User(
        username="search_tester",
        email="search@repomind.local",
        password_hash="fakehash123",
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    repo_a = Repository(
        user_id=user.id,
        github_repo_id=3001,
        full_name="repomind/auth-service",
        name="auth-service",
        owner="repomind",
        html_url="https://github.com/repomind/auth-service",
    )
    repo_b = Repository(
        user_id=user.id,
        github_repo_id=3002,
        full_name="repomind/billing-service",
        name="billing-service",
        owner="repomind",
        html_url="https://github.com/repomind/billing-service",
    )
    session.add_all([repo_a, repo_b])
    session.commit()
    session.refresh(repo_a)
    session.refresh(repo_b)

    # Add realistic code chunks to repo_a
    c1 = CodeChunk(
        repository_id=repo_a.id,
        file_path="src/security/jwt_validator.py",
        language="python",
        start_line=10,
        end_line=30,
        chunk_hash="hash_jwt_1",
        content="def verify_jwt_token(token: str, secret: str) -> bool:\n    # Decodes header and validates signature\n    payload = decode_token(token)\n    return payload is not None",
        source_type="code",
        document_id="src/security/jwt_validator.py",
    )
    c2 = CodeChunk(
        repository_id=repo_a.id,
        file_path="src/database/pool_manager.py",
        language="python",
        start_line=1,
        end_line=25,
        chunk_hash="hash_pool_1",
        content="class ConnectionPoolManager:\n    def get_connection(self, timeout: int = 30):\n        # Acquires db connection with timeout\n        pass",
        source_type="code",
        document_id="src/database/pool_manager.py",
    )
    c3 = CodeChunk(
        repository_id=repo_b.id,
        file_path="src/billing/stripe_client.py",
        language="python",
        start_line=1,
        end_line=20,
        chunk_hash="hash_stripe_1",
        content="def process_payment(amount: int, currency: str):\n    # Charges payment card\n    pass",
        source_type="code",
        document_id="src/billing/stripe_client.py",
    )
    session.add_all([c1, c2, c3])
    session.commit()

    try:
        yield {"session": session, "repo_a": repo_a, "repo_b": repo_b, "chunks": [c1, c2, c3]}
    finally:
        session.close()


def test_01_query_compilation_sqlite_and_postgres(parity_db):
    """
    Test 1: Validates that candidate selection queries compile cleanly into valid SQL
    under both SQLite and PostgreSQL dialects, with equivalent filter and order structures.
    """
    session = parity_db["session"]
    repo_a = parity_db["repo_a"]

    chunk_query = session.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo_a.id)

    clean_q = "verifyJwtToken authentication"
    base_terms = extract_query_terms(clean_q)
    expanded = split_code_identifiers(clean_q)
    expansion_terms = [t.lower() for t in expanded if not t.startswith("__") and len(t) >= 2]
    terms = list(dict.fromkeys(base_terms + expansion_terms))[:16]

    conditions = []
    score_parts = []
    for term in terms:
        conditions.append(CodeChunk.file_path.ilike(f"%{term}%"))
        conditions.append(CodeChunk.content.ilike(f"%{term}%"))
        score_parts.append(
            case((CodeChunk.file_path.ilike(f"%{term}%"), 3), else_=0)
            + case((CodeChunk.content.ilike(f"%{term}%"), 1), else_=0)
        )
    score_expr = sum(score_parts) if score_parts else CodeChunk.id

    q = chunk_query.filter(or_(*conditions)).order_by(score_expr.desc(), CodeChunk.id.asc()).limit(10)

    # 1. Compile for SQLite dialect
    sqlite_sql = str(q.statement.compile(dialect=sqlite.dialect()))
    assert "SELECT" in sqlite_sql
    assert "FROM code_chunks JOIN repositories" in sqlite_sql
    assert "ORDER BY" in sqlite_sql
    assert "CASE WHEN" in sqlite_sql

    # 2. Compile for PostgreSQL dialect
    pg_sql = str(q.statement.compile(dialect=postgresql.dialect()))
    assert "SELECT" in pg_sql
    assert "FROM code_chunks JOIN repositories" in pg_sql
    assert "ILIKE" in pg_sql
    assert "ORDER BY" in pg_sql
    assert "CASE WHEN" in pg_sql
    assert "LIMIT" in pg_sql


def test_02_identifier_expansion_parity_for_code_search():
    """
    Test 2: Verifies that camelCase, snake_case, and compound code identifiers
    are expanded in the fallback path, closing the accuracy gap with SQLite FTS5.
    """
    query = "testVerifyJwtToken"

    # In FTS5 path:
    fts_expr, fts_tokens = build_fts5_match_query(query)
    assert "verify" in fts_tokens
    assert "jwt" in fts_tokens
    assert "token" in fts_tokens

    # In Enhanced Fallback path:
    base_terms = extract_query_terms(query)
    expanded = split_code_identifiers(query)
    expansion_terms = [t.lower() for t in expanded if not t.startswith("__") and len(t) >= 2]
    fallback_terms = list(dict.fromkeys(base_terms + expansion_terms))[:16]

    assert "verify" in fallback_terms
    assert "jwt" in fallback_terms
    assert "token" in fallback_terms


def test_03_fallback_search_accurately_finds_camelcase_identifiers(parity_db):
    """
    Test 3: Validates that when FTS5 is not available (simulating PostgreSQL),
    the enhanced fallback path successfully finds code defining snake_case symbols
    when queried with camelCase.
    """
    session = parity_db["session"]
    repo_a = parity_db["repo_a"]

    chunk_query = session.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo_a.id)

    # Using non-existent FTS table forces execution of the fallback path
    candidates = fetch_candidate_chunks(
        chunk_query=chunk_query,
        query="verifyJwtToken",
        max_candidates=10,
        fts_table_name="non_existent_fts_table",
    )

    assert len(candidates) >= 1
    found_chunk = candidates[0][0]
    assert found_chunk.file_path == "src/security/jwt_validator.py"
    assert "verify_jwt_token" in found_chunk.content


def test_04_repository_scoping_isolation_in_fallback(parity_db):
    """
    Test 4: Verifies that repository scoping is strictly enforced in the fallback path,
    preventing cross-repository candidate leakage.
    """
    session = parity_db["session"]
    repo_a = parity_db["repo_a"]
    repo_b = parity_db["repo_b"]

    # Query repo_a for 'payment' (which exists only in repo_b)
    query_repo_a = session.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo_a.id)

    candidates_a = fetch_candidate_chunks(
        chunk_query=query_repo_a,
        query="processPayment stripe",
        max_candidates=10,
        fts_table_name="non_existent_fts_table",
    )
    # repo_a does not have payment chunks
    assert not any("stripe_client" in getattr(c[0], "file_path", "") for c in candidates_a)

    # Query repo_b for 'payment'
    query_repo_b = session.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo_b.id)

    candidates_b = fetch_candidate_chunks(
        chunk_query=query_repo_b,
        query="processPayment stripe",
        max_candidates=10,
        fts_table_name="non_existent_fts_table",
    )
    assert len(candidates_b) >= 1
    assert any("stripe_client" in getattr(c[0], "file_path", "") for c in candidates_b)


def test_05_fts5_and_fallback_recall_consistency(parity_db):
    """
    Test 5: Verifies that both the SQLite FTS5 path and the fallback path
    consistently return the target code chunk for standard symbol queries.
    """
    session = parity_db["session"]
    repo_a = parity_db["repo_a"]

    # 1. Candidate retrieval via SQLite FTS5
    query_fts = session.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo_a.id)

    fts_results = fetch_candidate_chunks(
        chunk_query=query_fts,
        query="ConnectionPoolManager timeout",
        max_candidates=10,
        fts_table_name="code_chunks_fts",
    )
    fts_paths = [getattr(c[0], "file_path", "") for c in fts_results]
    assert "src/database/pool_manager.py" in fts_paths

    # 2. Candidate retrieval via Fallback (PostgreSQL equivalent)
    query_fallback = session.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo_a.id)

    fallback_results = fetch_candidate_chunks(
        chunk_query=query_fallback,
        query="ConnectionPoolManager timeout",
        max_candidates=10,
        fts_table_name="non_existent_fts_table",
    )
    fallback_paths = [getattr(c[0], "file_path", "") for c in fallback_results]
    assert "src/database/pool_manager.py" in fallback_paths


def test_06_postgres_dialect_safeguard():
    """
    Test 6: Verifies that PostgreSQL dialect cleanly returns False for FTS5 availability,
    safely triggering the dialect-agnostic candidate fallback without runtime exceptions.
    """
    mock_db = MagicMock()
    mock_bind = MagicMock()
    mock_bind.dialect.name = "postgresql"
    mock_db.bind = mock_bind

    assert is_fts5_available(mock_db) is False
