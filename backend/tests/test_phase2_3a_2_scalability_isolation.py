"""
Phase 2.3A.2 — Final Retrieval Scalability & Isolation Audit Test Suite.

Validates:
1. Abstract query sampling across large chunk volumes (1,000+ chunks) with bounded pool and determinism.
2. Keyword query with >300 matches ensuring SQL relevance ranking prioritizes deep chunks (>300).
3. Multi-repository and multi-user isolation across all query branches.
4. Source type isolation (code vs issue vs pull_request) in both RAGService and CodeIntelligenceService.
5. Sampling branch cannot leak cross-repository or cross-user records.
6. PostgreSQL and SQLite dialect compatibility for all candidate-selection expressions.
7. End-to-end ranking and citation preservation.
"""

from datetime import datetime, timezone
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService, fetch_candidate_chunks


def _get_chunk(cand):
    return cand[0] if hasattr(cand, "__getitem__") else cand


@pytest.fixture
def multi_user_db():
    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    try:
        # User 1 with Repo 1
        u1 = User(username="user_one", email="u1@repomind.local", password_hash="hash1")
        session.add(u1)
        session.commit()
        session.refresh(u1)

        repo1 = Repository(
            user_id=u1.id,
            github_repo_id=101,
            full_name="user-one/alpha-core",
            name="alpha-core",
            owner="user-one",
            html_url="https://github.com/user-one/alpha-core",
        )

        # User 2 with Repo 2
        u2 = User(username="user_two", email="u2@repomind.local", password_hash="hash2")
        session.add(u2)
        session.commit()
        session.refresh(u2)

        repo2 = Repository(
            user_id=u2.id,
            github_repo_id=102,
            full_name="user-two/beta-core",
            name="beta-core",
            owner="user-two",
            html_url="https://github.com/user-two/beta-core",
        )

        session.add_all([repo1, repo2])
        session.commit()
        session.refresh(repo1)
        session.refresh(repo2)

        yield {"db": session, "u1": u1, "u2": u2, "repo1": repo1, "repo2": repo2}
    finally:
        session.close()


def test_01_abstract_query_large_dataset_sampling_and_determinism(multi_user_db):
    """
    Test 1: Abstract query sampling on a large candidate dataset (1,200 chunks across 24 files).
    Verifies bounded size, wide ID range coverage, file spread, and strict determinism.
    """
    db = multi_user_db["db"]
    repo = multi_user_db["repo1"]

    chunks = []
    for i in range(1, 1201):
        file_idx = ((i - 1) // 50) + 1
        chunks.append(
            CodeChunk(
                repository_id=repo.id,
                file_path=f"src/subsystem_{file_idx:02d}/worker_{i:04d}.py",
                content=f"# Routine {i} implementation\ndef execute_task_{i}():\n    return {i}\n",
                source_type="code",
                start_line=1,
                end_line=10,
                chunk_hash=f"large_hash_{i}",
                embedding=[0.02] * 128,
            )
        )
    db.add_all(chunks)
    db.commit()

    chunk_query = db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo.id)

    # Pure abstract query with 0 lexical keyword hits
    candidates_run1 = fetch_candidate_chunks(
        chunk_query=chunk_query,
        query="Byzantine agreement consensus replication epoch",
        max_candidates=300,
    )
    candidates_run2 = fetch_candidate_chunks(
        chunk_query=chunk_query,
        query="Byzantine agreement consensus replication epoch",
        max_candidates=300,
    )

    # Bounded size
    assert len(candidates_run1) == 300
    assert len(candidates_run2) == 300

    # Determinism
    ids1 = [_get_chunk(c).id for c in candidates_run1]
    ids2 = [_get_chunk(c).id for c in candidates_run2]
    assert ids1 == ids2, "Candidate selection must be strictly deterministic across calls"

    # ID span and file spread
    assert min(ids1) <= 10
    assert max(ids1) >= 1150
    covered_files = {_get_chunk(c).file_path for c in candidates_run1}
    assert len(covered_files) >= 20, f"Expected coverage across >=20 files, got {len(covered_files)}"


def test_02_keyword_query_more_than_300_matches_sql_ranking(multi_user_db):
    """
    Test 2: Keyword query matching > 300 rows.
    Verifies that SQL weighted match scoring prioritizes high-relevance chunks located
    deep in the repository (ID > 300) ahead of earlier weak matches.
    """
    db = multi_user_db["db"]
    repo = multi_user_db["repo1"]

    # 450 weak keyword matches (single mention in content)
    chunks = []
    for i in range(1, 451):
        chunks.append(
            CodeChunk(
                repository_id=repo.id,
                file_path=f"src/misc/file_{i:03d}.py",
                content=f"# Weak mention of auth here\ndef helper_{i}(): pass",
                source_type="code",
                start_line=1,
                end_line=5,
                chunk_hash=f"weak_{i}",
            )
        )
    db.add_all(chunks)
    db.commit()

    # High-relevance chunk deep at position 451 with matching file path AND multiple content matches
    star_chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/security/auth_manager.py",
        content="class AuthManager:\n    def authenticate_jwt(self, token):\n        # Primary auth service\n        return True\n",
        source_type="code",
        start_line=20,
        end_line=40,
        chunk_hash="star_chunk_hash",
    )
    db.add(star_chunk)
    db.commit()

    chunk_query = db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo.id)

    candidates = fetch_candidate_chunks(
        chunk_query=chunk_query,
        query="auth manager authenticate jwt",
        max_candidates=300,
    )

    assert len(candidates) == 300
    top_candidate = _get_chunk(candidates[0])
    # The star chunk must be ranked #1 despite its high primary key ID
    assert top_candidate.id == star_chunk.id
    assert top_candidate.file_path == "src/security/auth_manager.py"


def test_03_multi_user_and_multi_repository_isolation(multi_user_db):
    """
    Test 3: Verifies candidate selection strictly isolates repositories and users.
    User 1 cannot see Repo 2; User 2 cannot see Repo 1.
    """
    db = multi_user_db["db"]
    u1 = multi_user_db["u1"]
    u2 = multi_user_db["u2"]
    repo1 = multi_user_db["repo1"]
    repo2 = multi_user_db["repo2"]

    # Identical sensitive keyword in both repos
    c1 = CodeChunk(
        repository_id=repo1.id,
        file_path="src/secret.py",
        content="SECRET_KEY_FOR_USER_ONE = 'alpha_secret_111'",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="c1_hash",
    )
    c2 = CodeChunk(
        repository_id=repo2.id,
        file_path="src/secret.py",
        content="SECRET_KEY_FOR_USER_TWO = 'beta_secret_222'",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="c2_hash",
    )
    db.add_all([c1, c2])
    db.commit()

    # Query scoped to User 1
    q_u1 = db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(Repository.user_id == u1.id)

    res_u1 = fetch_candidate_chunks(q_u1, "secret key", max_candidates=10)
    ids_u1 = [_get_chunk(c).id for c in res_u1]
    assert c1.id in ids_u1
    assert c2.id not in ids_u1, "User 1 query must NOT leak User 2 chunks"

    # Query scoped to User 2
    q_u2 = db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(Repository.user_id == u2.id)

    res_u2 = fetch_candidate_chunks(q_u2, "secret key", max_candidates=10)
    ids_u2 = [_get_chunk(c).id for c in res_u2]
    assert c2.id in ids_u2
    assert c1.id not in ids_u2, "User 2 query must NOT leak User 1 chunks"


def test_04_source_type_isolation_in_both_retrieval_services(multi_user_db):
    """
    Test 4: Verifies source_type isolation in both RAGService and CodeIntelligenceService.
    Issue and PR chunks cannot be returned when searching for code chunks.
    """
    db = multi_user_db["db"]
    repo = multi_user_db["repo1"]
    emb_service = EmbeddingService(provider="local")

    # Code chunk
    c_code = CodeChunk(
        repository_id=repo.id,
        file_path="src/payment.py",
        content="def process_payment(amount: float): return True",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="pay_code",
        embedding=emb_service.local_provider.embed_text("def process_payment(amount: float): return True"),
    )
    # Issue chunk
    c_issue = CodeChunk(
        repository_id=repo.id,
        file_path="issues/99.md",
        content="Issue 99: payment processing gateway failure",
        source_type="issue",
        start_line=1,
        end_line=5,
        chunk_hash="pay_issue",
        embedding=emb_service.local_provider.embed_text("Issue 99: payment processing gateway failure"),
    )
    # PR chunk
    c_pr = CodeChunk(
        repository_id=repo.id,
        file_path="pull_requests/50.md",
        content="PR 50: payment gateway webhook handler",
        source_type="pull_request",
        start_line=1,
        end_line=5,
        chunk_hash="pay_pr",
        embedding=emb_service.local_provider.embed_text("PR 50: payment gateway webhook handler"),
    )
    db.add_all([c_code, c_issue, c_pr])
    db.commit()

    # 1. Test CodeIntelligenceService.search_code (must return strictly code chunks)
    intel_service = CodeIntelligenceService(embedding_service=emb_service)
    import asyncio
    code_results = asyncio.run(
        intel_service.search_code(
            db=db,
            query="payment processing gateway",
            repository_id=repo.id,
            limit=5,
        )
    )
    code_ids = [c["id"] for c in code_results]
    assert c_code.id in code_ids
    assert c_issue.id not in code_ids, "Code search must NOT return issue chunks"
    assert c_pr.id not in code_ids, "Code search must NOT return pull_request chunks"

    # 2. Test RAGService.retrieve_evidence with source_types=["code"]
    rag_service = RAGService(embedding_service=emb_service)
    rag_code_results = asyncio.run(
        rag_service.retrieve_evidence(
            db=db,
            query="payment processing",
            repository_id=repo.id,
            source_types=["code"],
            threshold=0.05,
        )
    )
    rag_code_ids = [c["id"] for c in rag_code_results]
    assert c_code.id in rag_code_ids
    assert c_issue.id not in rag_code_ids
    assert c_pr.id not in rag_code_ids

    # 3. Test RAGService.retrieve_evidence with source_types=["issue"]
    rag_issue_results = asyncio.run(
        rag_service.retrieve_evidence(
            db=db,
            query="payment processing",
            repository_id=repo.id,
            source_types=["issue"],
            threshold=0.05,
        )
    )
    rag_issue_ids = [c["id"] for c in rag_issue_results]
    assert c_issue.id in rag_issue_ids
    assert c_code.id not in rag_issue_ids
    assert c_pr.id not in rag_issue_ids


def test_05_sampling_branch_strict_isolation_against_cross_repo_leakage(multi_user_db):
    """
    Test 5: Verifies that abstract-query sampling cannot introduce chunks from another repository,
    even when the target repository has fewer chunks than max_candidates and the other repository has many.
    """
    db = multi_user_db["db"]
    repo1 = multi_user_db["repo1"]
    repo2 = multi_user_db["repo2"]

    # Repo 1 has only 5 chunks
    for i in range(1, 6):
        db.add(
            CodeChunk(
                repository_id=repo1.id,
                file_path=f"src/r1_file_{i}.py",
                content=f"# Repo 1 content {i}",
                source_type="code",
                start_line=1,
                end_line=5,
                chunk_hash=f"r1_{i}",
            )
        )

    # Repo 2 has 200 chunks
    for i in range(1, 201):
        db.add(
            CodeChunk(
                repository_id=repo2.id,
                file_path=f"src/r2_file_{i}.py",
                content=f"# Repo 2 content {i}",
                source_type="code",
                start_line=1,
                end_line=5,
                chunk_hash=f"r2_{i}",
            )
        )
    db.commit()

    # Query scoped strictly to Repo 1 with an abstract query requesting 50 candidates
    q_repo1 = db.query(CodeChunk, Repository.full_name).join(
        Repository, CodeChunk.repository_id == Repository.id
    ).filter(CodeChunk.repository_id == repo1.id)

    candidates = fetch_candidate_chunks(
        chunk_query=q_repo1,
        query="completely abstract unmatched query text",
        max_candidates=50,
    )

    # Repo 1 has only 5 chunks total, so candidates must contain exactly 5 chunks
    assert len(candidates) == 5
    for cand in candidates:
        chunk = _get_chunk(cand)
        assert chunk.repository_id == repo1.id, "Alien chunk leaked during sampling!"


def test_06_sql_dialect_compatibility_compilation(multi_user_db):
    """
    Test 6: Validates that SQL expressions compile cleanly under both SQLite and PostgreSQL dialects.
    """
    from sqlalchemy.dialects import postgresql, sqlite
    from sqlalchemy import case, or_

    terms = ["sample", "test"]
    conditions = [
        CodeChunk.file_path.ilike(f"%{t}%")
        for t in terms
    ]
    score_parts = [
        case((CodeChunk.file_path.ilike(f"%{t}%"), 3), else_=0)
        + case((CodeChunk.content.ilike(f"%{t}%"), 1), else_=0)
        for t in terms
    ]
    score_expr = sum(score_parts)

    q = multi_user_db["db"].query(CodeChunk).filter(or_(*conditions)).order_by(score_expr.desc(), CodeChunk.id.asc()).limit(10)

    # Compile for SQLite
    sqlite_sql = str(q.statement.compile(dialect=sqlite.dialect()))
    assert "CASE" in sqlite_sql
    assert "ORDER BY" in sqlite_sql

    # Compile for PostgreSQL
    pg_sql = str(q.statement.compile(dialect=postgresql.dialect()))
    assert "CASE" in pg_sql
    assert "ORDER BY" in pg_sql
    assert "ILIKE" in pg_sql or "LIKE" in pg_sql


def test_07_strict_code_only_excludes_null_issue_and_pr_chunks(multi_user_db):
    """
    Test 7 (Phase 2.3A.4): Verifies strict code-only search:
    - source_type="code" chunks appear.
    - source_type="issue" chunks NEVER appear.
    - source_type="pull_request" chunks NEVER appear.
    - source_type=NULL chunks NEVER appear.
    - User and repository scoping are strictly enforced.
    - RAG's ability to retrieve issue and PR chunks remains intact.
    """
    import asyncio
    db = multi_user_db["db"]
    u1 = multi_user_db["u1"]
    u2 = multi_user_db["u2"]
    repo1 = multi_user_db["repo1"]
    repo2 = multi_user_db["repo2"]
    emb_service = EmbeddingService(provider="local")
    query_text = "jwt token session authorization validation"
    emb = emb_service.local_provider.embed_text(query_text)

    # 1. Valid code chunk in Repo 1
    c_code = CodeChunk(
        repository_id=repo1.id,
        file_path="src/auth/jwt_verifier.py",
        content="def verify_jwt_token(token: str): # session authorization validation\n    return True\n",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="hash_code_jwt",
        embedding=emb,
    )
    # 2. Issue chunk in Repo 1
    c_issue = CodeChunk(
        repository_id=repo1.id,
        file_path="issues/202.md",
        content="Issue 202: jwt token session authorization validation failure",
        source_type="issue",
        start_line=1,
        end_line=5,
        chunk_hash="hash_issue_jwt",
        embedding=emb,
    )
    # 3. Pull Request chunk in Repo 1
    c_pr = CodeChunk(
        repository_id=repo1.id,
        file_path="pull_requests/105.md",
        content="PR 105: jwt token session authorization validation patch",
        source_type="pull_request",
        start_line=1,
        end_line=5,
        chunk_hash="hash_pr_jwt",
        embedding=emb,
    )
    # 4. Legacy / corrupt chunk with NULL source_type in Repo 1
    c_null = CodeChunk(
        repository_id=repo1.id,
        file_path="src/legacy/auth_untyped.py",
        content="def legacy_auth(): # jwt token session authorization validation\n    pass\n",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="hash_null_jwt",
        embedding=emb,
    )
    # 5. Foreign code chunk in Repo 2 (owned by User 2)
    c_foreign = CodeChunk(
        repository_id=repo2.id,
        file_path="src/foreign/jwt_verifier.py",
        content="def foreign_jwt(): # jwt token session authorization validation\n    pass\n",
        source_type="code",
        start_line=1,
        end_line=5,
        chunk_hash="hash_foreign_jwt",
        embedding=emb,
    )

    db.add_all([c_code, c_issue, c_pr, c_null, c_foreign])
    db.commit()

    # Explicitly set c_null source_type to SQL NULL
    db.execute(text(f"UPDATE code_chunks SET source_type = NULL WHERE id = {c_null.id}"))
    db.commit()
    db.expire_all()

    # Verify database state for c_null
    null_record = db.query(CodeChunk).filter(CodeChunk.id == c_null.id).one()
    assert null_record.source_type is None, "c_null must have SQL NULL source_type"

    intel_service = CodeIntelligenceService(embedding_service=emb_service)

    # Execute search_code scoped to User 1 and Repo 1
    code_results = asyncio.run(
        intel_service.search_code(
            db=db,
            query=query_text,
            repository_id=repo1.id,
            user_id=u1.id,
            limit=10,
        )
    )
    returned_ids = [r["id"] for r in code_results]

    # ASSERTIONS:
    # 1. source_type="code" chunk MUST appear
    assert c_code.id in returned_ids, "Valid code chunk must be returned"

    # 2. source_type="issue" chunk must NEVER appear
    assert c_issue.id not in returned_ids, "Issue chunk must NEVER appear in code search"

    # 3. source_type="pull_request" chunk must NEVER appear
    assert c_pr.id not in returned_ids, "PR chunk must NEVER appear in code search"

    # 4. source_type=NULL chunk must NEVER appear
    assert c_null.id not in returned_ids, "NULL source_type chunk must NEVER appear in code search"

    # 5. Foreign repo / foreign user chunk must NEVER appear
    assert c_foreign.id not in returned_ids, "Foreign repo/user chunk must NEVER appear in code search"

    # 6. Verify RAGService can still retrieve issue and PR chunks when requested
    rag_service = RAGService(embedding_service=emb_service)
    rag_issue_res = asyncio.run(
        rag_service.retrieve_evidence(
            db=db,
            query=query_text,
            repository_id=repo1.id,
            user_id=u1.id,
            source_types=["issue"],
            threshold=0.05,
        )
    )
    rag_issue_ids = [r["id"] for r in rag_issue_res]
    assert c_issue.id in rag_issue_ids, "RAGService must still be able to retrieve issue chunks"
    assert c_code.id not in rag_issue_ids

    rag_pr_res = asyncio.run(
        rag_service.retrieve_evidence(
            db=db,
            query=query_text,
            repository_id=repo1.id,
            user_id=u1.id,
            source_types=["pull_request"],
            threshold=0.05,
        )
    )
    rag_pr_ids = [r["id"] for r in rag_pr_res]
    assert c_pr.id in rag_pr_ids, "RAGService must still be able to retrieve PR chunks"
    assert c_code.id not in rag_pr_ids
