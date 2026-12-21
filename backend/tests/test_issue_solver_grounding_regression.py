"""
Regression tests for Issue Solver Grounding and Retrieval Improvements.

Covers:
1. Issue #5516 retrieval failure resolution (open_url in http.py).
2. Exact function-name retrieval (functions in backticks or technical terms).
3. Exact file-path retrieval (mentioned paths and dotted modules).
4. Markdown issue documents not crowding out code evidence (source_types=['code']).
5. On-demand target-file retrieval when initial retrieval missed target file.
6. Repository isolation: preventing cross-repository chunk leakage.
7. Rejection of patches targeting ungrounded files.
8. Successful unified diff and AST validation when valid evidence is available.
9. Safe fallback response when evidence is unavailable without fabricating code.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.services.llm_service import LLMService, LLMResponse
from app.services.rag_service import RAGService
from app.agents.issue_solver.nodes import (
    extract_targeted_search_targets,
    initial_code_retrieval_node,
    multi_hop_retrieval_node,
    generate_patch_node,
    validate_patch_node,
    finalize_output_node,
    verify_hunk_grounding_in_chunks,
)
from app.agents.issue_solver.patch_validator import validate_unified_diff
from app.agents.issue_solver.state import IssueSolverState


@pytest.fixture
def test_db():
    """In-memory SQLite database populated with isolated test repositories and chunks."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    # Create Repository 1 (Target repo)
    repo1 = Repository(
        id=101,
        github_repo_id=101,
        name="spec-kit",
        owner="test-org",
        html_url="https://github.com/test-org/spec-kit",
        full_name="test-org/spec-kit",
        language="Python",
    )
    # Create Repository 2 (Other repo for isolation test)
    repo2 = Repository(
        id=102,
        github_repo_id=102,
        name="other-repo",
        owner="test-org",
        html_url="https://github.com/test-org/other-repo",
        full_name="test-org/other-repo",
        language="Python",
    )
    db.add_all([repo1, repo2])
    db.commit()

    # Add code chunks to repo 1
    chunk_http = CodeChunk(
        id=1001,
        repository_id=101,
        file_path="src/specify_cli/authentication/http.py",
        start_line=201,
        end_line=276,
        chunk_hash="hash_http_201_276",
        language="python",
        source_type="code",
        content="""def open_url(url: str, timeout: int = 10):
    for entry in entries:
        try:
            return opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                exc.close()
                continue
            raise
    return opener.open(req, timeout=timeout)
""",
    )
    # Add an issue markdown chunk to repo 1 (should NOT be retrieved as code)
    chunk_issue_md = CodeChunk(
        id=1002,
        repository_id=101,
        file_path="issues/5516.md",
        start_line=1,
        end_line=25,
        chunk_hash="hash_issue_5516",
        language="markdown",
        source_type="issue",
        content="# open_url re-raises non-401/403 HTTP errors without closing the response body",
    )
    # Add adapter chunk with generic error terms
    chunk_adapter = CodeChunk(
        id=1003,
        repository_id=101,
        file_path="src/specify_cli/bundles/adapters.py",
        start_line=250,
        end_line=300,
        chunk_hash="hash_adapter_250_300",
        language="python",
        source_type="code",
        content="""except urllib.error.HTTPError as exc:
    exc.close()
    raise
""",
    )

    # Add identical relative path to Repo 2 to test repository isolation
    chunk_repo2 = CodeChunk(
        id=2001,
        repository_id=102,
        file_path="src/specify_cli/authentication/http.py",
        start_line=201,
        end_line=276,
        chunk_hash="hash_repo2_201_276",
        language="python",
        source_type="code",
        content="# Repo 2 private code that must never leak to Repo 1",
    )

    db.add_all([chunk_http, chunk_issue_md, chunk_adapter, chunk_repo2])
    db.commit()

    yield db
    db.close()


class MockLLM(LLMService):
    def __init__(self, response_text: str = ""):
        super().__init__()
        self.response_text = response_text

    async def generate(self, prompt: str, system_prompt: str = "", **kwargs) -> LLMResponse:
        return LLMResponse(
            content=self.response_text,
            model_name="mock-llm",
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
        )


def test_extract_targeted_search_targets():
    """Verifies that symbol names, file paths, and dotted modules are accurately extracted."""
    title = "`open_url` re-raises non-401/403 HTTP errors without closing the response body"
    body = """Repro:
from specify_cli.authentication import http as h
h.open_url("http://127.0.0.1:8080/x")
File: src/specify_cli/authentication/http.py
"""
    paths, symbols = extract_targeted_search_targets(
        title=title,
        body=body,
        technical_terms=["open_url", "HTTPError", "response"],
        suspected_components=["src/specify_cli/authentication/http.py", "specify_cli.authentication.http"],
    )

    assert "src/specify_cli/authentication/http.py" in paths
    assert "specify_cli/authentication/http.py" in paths
    assert "open_url" in symbols
    assert "HTTPError" in symbols


@pytest.mark.asyncio
async def test_regression_issue_5516_retrieval(test_db):
    """
    1. Tests that open_url in http.py is successfully retrieved for Issue #5516
    and that markdown issue files (issues/5516.md) are strictly excluded.
    """
    state: IssueSolverState = {
        "issue_id": 1,
        "repository_id": 101,
        "issue_number": 5516,
        "title": "`open_url` re-raises non-401/403 HTTP errors without closing the response body",
        "body": "from specify_cli.authentication import http as h\nh.open_url('http://127.0.0.1/test')",
        "labels": [],
        "author": "soarkit",
        "html_url": "https://github.com/test-org/spec-kit/issues/5516",
        "repository_full_name": "test-org/spec-kit",
        "index_status": "indexed",
        "retrieval_history": [],
        "retrieval_hop_count": 0,
        "patch_retry_count": 0,
        "errors": [],
        "node_provenance": {},
        "provider_info": {},
        "understanding": {
            "problem_description": "`open_url` re-raises non-401/403 HTTP errors without closing the response body",
            "technical_terms": ["open_url", "HTTPError"],
            "suspected_components": ["src/specify_cli/authentication/http.py"],
            "error_type": "HTTPError",
        },
    }

    rag_svc = RAGService(llm_service=MockLLM())
    result = await initial_code_retrieval_node(state, test_db, rag_svc)
    evidence = result["evidence"]

    assert len(evidence) > 0
    file_paths = [e["file_path"] for e in evidence]
    assert "src/specify_cli/authentication/http.py" in file_paths
    # Ensure markdown issue chunks are NOT in code evidence
    assert "issues/5516.md" not in file_paths
    for e in evidence:
        assert e["metadata"]["source_type"] == "code"


@pytest.mark.asyncio
async def test_exact_function_name_and_path_retrieval(test_db):
    """
    2 & 3. Verifies targeted retrieval for exact function name (def open_url)
    and exact file path.
    """
    state: IssueSolverState = {
        "issue_id": 2,
        "repository_id": 101,
        "issue_number": 5516,
        "title": "Bug in `open_url`",
        "body": "Defined in src/specify_cli/authentication/http.py",
        "labels": [],
        "author": "tester",
        "html_url": "",
        "repository_full_name": "test-org/spec-kit",
        "index_status": "indexed",
        "retrieval_history": [],
        "retrieval_hop_count": 0,
        "patch_retry_count": 0,
        "errors": [],
        "node_provenance": {},
        "provider_info": {},
        "understanding": {
            "problem_description": "Bug in `open_url`",
            "technical_terms": ["open_url"],
            "suspected_components": ["src/specify_cli/authentication/http.py"],
        },
    }

    rag_svc = RAGService(llm_service=MockLLM())
    result = await initial_code_retrieval_node(state, test_db, rag_svc)
    evidence = result["evidence"]

    # Target chunk with def open_url must be present
    matching_chunk = next(
        (c for c in evidence if c["file_path"] == "src/specify_cli/authentication/http.py"),
        None,
    )
    assert matching_chunk is not None
    assert "def open_url" in matching_chunk["content"]


@pytest.mark.asyncio
async def test_markdown_issue_documents_not_crowding_out_code(test_db):
    """
    4. Verifies that source_types=['code'] strictly prevents issue/PR chunks from crowding out code.
    """
    state: IssueSolverState = {
        "issue_id": 3,
        "repository_id": 101,
        "issue_number": 5516,
        "title": "Issue title identical to issues/5516.md",
        "body": "No code mentioned here",
        "labels": [],
        "author": "tester",
        "html_url": "",
        "repository_full_name": "test-org/spec-kit",
        "index_status": "indexed",
        "retrieval_history": [],
        "retrieval_hop_count": 0,
        "patch_retry_count": 0,
        "errors": [],
        "node_provenance": {},
        "provider_info": {},
        "understanding": {
            "problem_description": "General search",
            "technical_terms": ["open_url"],
            "suspected_components": [],
        },
    }

    rag_svc = RAGService(llm_service=MockLLM())
    result = await initial_code_retrieval_node(state, test_db, rag_svc)
    for c in result["evidence"]:
        assert c["metadata"]["source_type"] == "code"
        assert not c["file_path"].endswith(".md")


@pytest.mark.asyncio
async def test_on_demand_target_file_retrieval(test_db):
    """
    5. Verifies on-demand target file retrieval when initial evidence missed target file.
    """
    state: IssueSolverState = {
        "issue_id": 4,
        "repository_id": 101,
        "issue_number": 5516,
        "title": "Fix HTTP error leak",
        "body": "",
        "labels": [],
        "author": "tester",
        "html_url": "",
        "repository_full_name": "test-org/spec-kit",
        "index_status": "indexed",
        "retrieval_history": [],
        "retrieval_hop_count": 1,
        "patch_retry_count": 0,
        "errors": [],
        "node_provenance": {},
        "provider_info": {},
        "evidence": [],  # Intentionally empty initial evidence
        "solution": {
            "recommended_solution": "Close failed HTTP response",
            "rationale": "Prevent socket leak",
            "target_files": ["src/specify_cli/authentication/http.py"],
            "implementation_steps": ["1. Close response body"],
        },
        "precomputed_patch": {
            "can_safely_patch": True,
            "target_file": "src/specify_cli/authentication/http.py",
            "target_files": ["src/specify_cli/authentication/http.py"],
            "unified_diff": """--- a/src/specify_cli/authentication/http.py
+++ b/src/specify_cli/authentication/http.py
@@ -201,8 +201,10 @@
         except urllib.error.HTTPError as exc:
             if exc.code in (401, 403):
                 exc.close()
                 continue
+            exc.close()
             raise
""",
            "patch_explanation": "Close HTTP response for all non-401/403 errors.",
        },
    }

    # Run generate_patch_node with test_db passed
    mock_llm = MockLLM()
    patch_result = await generate_patch_node(state, mock_llm, db=test_db)
    patch = patch_result["patch"]

    # Target file should have been retrieved on-demand into state['evidence']
    assert len(state["evidence"]) > 0
    assert any(c["file_path"] == "src/specify_cli/authentication/http.py" for c in state["evidence"])
    # And precomputed patch verified successfully
    assert patch["can_safely_patch"] is True
    assert patch["unified_diff"] is not None


@pytest.mark.asyncio
async def test_correct_repository_isolation(test_db):
    """
    6. Verifies that on-demand retrieval strictly filters by repository_id and never
    leaks chunks from another repository.
    """
    state: IssueSolverState = {
        "issue_id": 5,
        "repository_id": 101,  # Target is Repo 101
        "repository_full_name": "test-org/spec-kit",
        "evidence": [],
        "solution": {
            "target_files": ["src/specify_cli/authentication/http.py"],
            "implementation_steps": [],
        },
    }

    mock_llm = MockLLM()
    await generate_patch_node(state, mock_llm, db=test_db)

    # Every retrieved chunk MUST belong to repository 101, never 102
    for c in state["evidence"]:
        assert c["repository_id"] == 101
        assert "Repo 2 private code" not in c["content"]


@pytest.mark.asyncio
async def test_rejection_of_ungrounded_target_files(test_db):
    """
    7. Verifies rejection of patches targeting files that do not exist in repository.
    """
    state: IssueSolverState = {
        "issue_id": 6,
        "repository_id": 101,
        "repository_full_name": "test-org/spec-kit",
        "evidence": [],
        "solution": {
            "target_files": ["src/nonexistent/fake_file.py"],
            "implementation_steps": ["1. Change fake file"],
        },
        "precomputed_patch": {
            "can_safely_patch": True,
            "target_file": "src/nonexistent/fake_file.py",
            "unified_diff": """--- a/src/nonexistent/fake_file.py
+++ b/src/nonexistent/fake_file.py
@@ -1,3 +1,3 @@
-old
+new
""",
        },
    }

    mock_llm = MockLLM()
    patch_result = await generate_patch_node(state, mock_llm, db=test_db)
    patch = patch_result["patch"]

    assert patch["can_safely_patch"] is False
    assert patch["unified_diff"] is None
    assert "No verified patch was generated" in patch["patch_explanation"]


def test_verify_hunk_grounding_rejects_hallucinated_diff_on_matching_filename():
    """
    8a. Verifies requirement 5: A filename match alone is not sufficient grounding.
    If the diff specifies removed lines that do not exist in the chunk content,
    grounding verification must reject the diff.
    """
    evidence = [{
        "file_path": "src/specify_cli/authentication/http.py",
        "content": "def open_url():\n    pass\n",
    }]
    # Diff removes lines that DO NOT exist in the evidence chunk
    fake_diff = """--- a/src/specify_cli/authentication/http.py
+++ b/src/specify_cli/authentication/http.py
@@ -10,3 +10,3 @@
-def completely_hallucinated_function():
+def modified_function():
"""
    is_grounded = verify_hunk_grounding_in_chunks(
        p_file="src/specify_cli/authentication/http.py",
        diff_text=fake_diff,
        evidence=evidence,
    )
    assert is_grounded is False


def test_successful_unified_diff_and_ast_validation():
    """
    8b. Verifies that valid unified diff applying to real chunk lines passes
    both in-memory application and Python AST validation.
    """
    baseline = """def open_url(url: str):
    try:
        return opener.open(req)
    except urllib.error.HTTPError as exc:
        raise
"""
    valid_diff = """--- a/src/specify_cli/authentication/http.py
+++ b/src/specify_cli/authentication/http.py
@@ -1,5 +1,7 @@
 def open_url(url: str):
     try:
         return opener.open(req)
     except urllib.error.HTTPError as exc:
+        exc.close()
         raise
"""
    evidence = [{
        "file_path": "src/specify_cli/authentication/http.py",
        "content": baseline,
    }]

    val = validate_unified_diff(
        patch_str=valid_diff,
        target_file="src/specify_cli/authentication/http.py",
        evidence=evidence,
    )

    assert val.is_valid is True
    assert val.syntax_valid is True
    assert val.in_memory_applied is True
    assert val.error_message is None


@pytest.mark.asyncio
async def test_safe_fallback_when_evidence_unavailable(test_db):
    """
    9. Verifies that when evidence is unavailable, the fallback response is retained
    and implementation steps are preserved without fabricating code.
    """
    state: IssueSolverState = {
        "issue_id": 7,
        "repository_id": 101,
        "issue_number": 9999,
        "title": "Unresolvable defect",
        "body": "No source available",
        "labels": [],
        "author": "tester",
        "html_url": "",
        "repository_full_name": "test-org/spec-kit",
        "index_status": "indexed",
        "retrieval_history": [],
        "retrieval_hop_count": 0,
        "patch_retry_count": 0,
        "errors": [],
        "node_provenance": {},
        "provider_info": {},
        "evidence": [],
        "solution": {
            "recommended_solution": "Investigate further",
            "rationale": "No code chunk found",
            "target_files": [],
            "implementation_steps": ["1. Review logs", "2. Obtain reproduction"],
        },
        "patch": {
            "can_safely_patch": False,
            "target_file": None,
            "unified_diff": None,
            "patch_explanation": "No verified patch was generated. A safe change requires confirming the failing code path against repository source and the issue's environment; the report does not contain verified patch context.",
        },
        "patch_validation": {
            "is_valid": True,
            "syntax_valid": True,
            "in_memory_applied": False,
        },
        "test_plan": {
            "suggested_test_code": None,
        },
    }

    # Finalize output and save to test_db
    issue = Issue(
        id=7,
        repository_id=101,
        github_issue_id=7777,
        issue_number=9999,
        title="Unresolvable defect",
        state="open",
        html_url="https://github.com/test-org/spec-kit/issues/9999",
    )
    test_db.add(issue)
    test_db.commit()

    await finalize_output_node(state, test_db)

    record = test_db.query(IssueAnalysis).filter(IssueAnalysis.issue_id == 7).first()
    assert record is not None
    assert record.proposed_code_patch is None
    assert record.fix_target_file is None
    assert "### Implementation Steps:" in record.patch_explanation
    assert "1. Review logs" in record.patch_explanation
    assert "No verified patch was generated" in record.patch_explanation
