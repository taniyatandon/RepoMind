import asyncio
from datetime import datetime, timezone
import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.agents.issue_solver.graph import (
    OfficialStateGraph,
    build_issue_solver_graph,
    route_after_evidence_analysis,
    route_after_patch_validation,
    solve_issue_graph,
)
from app.agents.issue_solver.nodes import (
    analyze_evidence_node,
    finalize_output_node,
    generate_patch_node,
    generate_solution_node,
    generate_tests_node,
    initial_code_retrieval_node,
    multi_hop_retrieval_node,
    root_cause_investigation_node,
    understand_issue_node,
    validate_evidence_node,
    validate_patch_node,
)
from app.agents.issue_solver.patch_validator import validate_unified_diff
from app.agents.issue_solver.schemas import (
    GraphInvestigationResult,
    IssueUnderstanding,
    PatchValidationResult,
    RootCauseAnalysis,
    SolutionPlan,
    VerificationTestPlan,
)
from app.agents.issue_solver.state import IssueSolverState
from app.config import settings
from app.models.action_recommendation import ActionRecommendation
from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.services.llm_service import LLMResponse, LLMService, LLMServiceError
from app.services.rag_service import RAGService
from app.services.triage_service import TriageService


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def sample_issue_and_repo(db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=9876,
        full_name="acme/identity-service",
        name="identity-service",
        owner="acme",
        html_url="https://github.com/acme/identity-service",
    )
    db_session.add(repo)
    db_session.flush()

    status = CodeIndexStatus(
        repository_id=repo.id,
        status="indexed",
        total_files=2,
        indexed_chunks=2,
        last_indexed_at=datetime.now(timezone.utc),
    )
    db_session.add(status)

    # Add 2 code chunks: a caller and a callee dependency
    chunk_caller = CodeChunk(
        repository_id=repo.id,
        file_path="app/auth/session.py",
        language="python",
        start_line=30,
        end_line=50,
        content="""def validate_session(token: str):
    payload = decode_jwt(token)
    user_id = payload["user_id"]
    return user_id""",
        chunk_hash="a" * 64,
        source_type="code",
    )
    chunk_callee = CodeChunk(
        repository_id=repo.id,
        file_path="app/auth/jwt_utils.py",
        language="python",
        start_line=10,
        end_line=30,
        content="""def decode_jwt(raw_token: str):
    # Returns claims dictionary with 'sub' key for user id
    return {"sub": "user_42", "scope": "read"}""",
        chunk_hash="b" * 64,
        source_type="code",
    )
    db_session.add_all([chunk_caller, chunk_callee])
    db_session.commit()

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=987601,
        issue_number=101,
        title="KeyError in validate_session when legacy token is decoded",
        body="""Traceback (most recent call last):
  File "app/auth/session.py", line 32, in validate_session
    user_id = payload["user_id"]
KeyError: 'user_id'

Steps to reproduce:
1. Call /api/session/verify with legacy payload
2. App raises unhandled KeyError: 'user_id'
Environment: Python 3.11, Ubuntu 22.04""",
        state="open",
        labels=[{"name": "bug"}],
        html_url="https://github.com/acme/identity-service/issues/101",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(issue)
    db_session.commit()
    db_session.refresh(repo)
    db_session.refresh(issue)
    return repo, issue


# ==============================================================================
# 1. Patch Validator Unit Tests
# ==============================================================================

def test_patch_validator_valid_unified_diff():
    """Verifies that a well-formed unified diff applies cleanly in-memory and passes syntax check."""
    diff = """--- a/app/auth/session.py
+++ b/app/auth/session.py
@@ -31,3 +31,3 @@
-    user_id = payload["user_id"]
+    user_id = payload.get("user_id") or payload.get("sub")"""

    baseline = """def validate_session(token: str):
    payload = decode_jwt(token)
    user_id = payload["user_id"]
    return user_id"""

    res = validate_unified_diff(diff, target_file="app/auth/session.py", baseline_source=baseline)
    assert res.is_valid is True
    assert res.hunk_structure_valid is True
    assert res.file_path_valid is True
    assert res.syntax_valid is True
    assert res.in_memory_applied is True


def test_patch_validator_catches_python_syntax_error():
    """Verifies that candidate patches with Python syntax errors are caught."""
    broken_diff = """--- a/app/auth/session.py
+++ b/app/auth/session.py
@@ -31,3 +31,3 @@
-    user_id = payload["user_id"]
+    user_id = if payload:"""

    baseline = """def validate_session(token: str):
    payload = decode_jwt(token)
    user_id = payload["user_id"]
    return user_id"""

    res = validate_unified_diff(broken_diff, target_file="app/auth/session.py", baseline_source=baseline)
    assert res.syntax_valid is False
    assert "SyntaxError" in (res.error_message or "")


def test_patch_validator_rejects_missing_headers_and_wrong_file():
    """Verifies rejection of raw code or wrong file names without unified diff headers."""
    no_header = "def fix(): pass"
    res1 = validate_unified_diff(no_header, target_file="app/auth/session.py")
    assert res1.is_valid is False
    assert "Missing standard unified diff header" in (res1.error_message or "")

    wrong_file = """--- a/unrelated/other.py
+++ b/unrelated/other.py
@@ -1,2 +1,2 @@
-pass
+return 1"""
    res2 = validate_unified_diff(wrong_file, target_file="app/auth/session.py")
    assert res2.file_path_valid is False


# ==============================================================================
# 2. Node Execution Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_understand_issue_node_extracts_full_context():
    """Verifies understanding node extracts problem, stack trace, error type, and repro without 600-char truncation."""
    long_body = "Error description: " + ("x" * 1200) + "\nKeyError: 'user_id'\nSteps to reproduce: 1. Run server"
    state: IssueSolverState = {
        "title": "Token auth failure",
        "body": long_body,
        "labels": ["bug"],
        "author": "tester",
    }

    mock_llm = MagicMock(spec=LLMService)
    mock_payload = {
        "problem_description": "Token auth failure under long description",
        "error_type": "KeyError",
        "has_stack_trace": False,
        "reproduction_steps": ["1. Run server"],
        "technical_terms": ["user_id", "token"],
        "suspected_components": ["app/auth/session.py"],
        "is_ambiguous": False,
    }
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content=json.dumps(mock_payload),
        parsed_json=mock_payload,
        provider="mock",
        model="mock",
    ))

    result = await understand_issue_node(state, mock_llm)
    und = result["understanding"]
    assert und["problem_description"] == "Token auth failure under long description"
    assert und["error_type"] == "KeyError"
    assert "app/auth/session.py" in und["suspected_components"]


@pytest.mark.asyncio
async def test_multi_hop_retrieval_bounds_and_merges(db_session, sample_issue_and_repo):
    """Verifies multi-hop retrieval executes bounded queries and deduplicates newly fetched chunks."""
    repo, _ = sample_issue_and_repo
    rag = RAGService()

    state: IssueSolverState = {
        "repository_id": repo.id,
        "evidence": [{"file_path": "app/auth/session.py", "start_line": 30, "end_line": 50, "content": "caller code"}],
        "retrieval_history": ["KeyError validate_session"],
        "retrieval_hop_count": 1,
        "evidence_analysis": {
            "is_sufficient": False,
            "recommended_next_queries": ["decode_jwt app/auth/jwt_utils.py"],
            "suspected_callees_or_dependencies": ["decode_jwt"],
        },
    }

    hop_result = await multi_hop_retrieval_node(state, db_session, rag)
    assert hop_result["retrieval_hop_count"] == 2
    assert "decode_jwt app/auth/jwt_utils.py" in hop_result["retrieval_history"]
    # Evidence should now include chunks from both caller and callee
    paths = [e["file_path"] for e in hop_result["evidence"]]
    assert any("jwt_utils.py" in p for p in paths)


def test_routing_decisions_respect_bounds():
    """Verifies conditional routing decisions: multi-hop bounded to 3 hops, patch correction bounded to 2 retries."""
    # Hop count 1 with missing queries -> multi_hop_retrieval
    s1: IssueSolverState = {
        "retrieval_hop_count": 1,
        "retrieval_history": ["q1"],
        "evidence_analysis": {"is_sufficient": False, "recommended_next_queries": ["q2"]},
    }
    assert route_after_evidence_analysis(s1) == "multi_hop_retrieval"

    # Hop count 3 (max reached) -> investigate_root_cause
    s2: IssueSolverState = {
        "retrieval_hop_count": 3,
        "retrieval_history": ["q1", "q2", "q3"],
        "evidence_analysis": {"is_sufficient": False, "recommended_next_queries": ["q4"]},
    }
    assert route_after_evidence_analysis(s2) == "investigate_root_cause"

    # Invalid patch with retries < 2 -> correct_patch
    s3: IssueSolverState = {
        "patch": {"can_safely_patch": True},
        "patch_validation": {"is_valid": False, "error_message": "Missing header"},
        "patch_retry_count": 0,
    }
    assert route_after_patch_validation(s3) == "correct_patch"

    # Invalid patch with retries >= 2 -> generate_tests (give up self-correction)
    s4: IssueSolverState = {
        "patch": {"can_safely_patch": True},
        "patch_validation": {"is_valid": False, "error_message": "SyntaxError"},
        "patch_retry_count": 2,
    }
    assert route_after_patch_validation(s4) == "generate_tests"


@pytest.mark.asyncio
async def test_evidence_validation_flags_hallucinated_citations():
    """Verifies that citations for files not present in retrieved context are flagged as ungrounded."""
    state: IssueSolverState = {
        "evidence": [{"file_path": "app/auth/session.py", "start_line": 30, "end_line": 50}],
        "root_cause": {
            "supporting_citations": [
                {"file_path": "app/auth/session.py", "start_line": 32, "end_line": 33},
                {"file_path": "completely/fabricated/module.py", "start_line": 1, "end_line": 10},
            ]
        },
    }

    res = await validate_evidence_node(state)
    val = res["evidence_validation"]
    assert len(val["confirmed_citations"]) == 1
    assert len(val["ungrounded_citations"]) == 1
    assert val["has_hallucinations"] is True
    assert val["ungrounded_citations"][0]["file_path"] == "completely/fabricated/module.py"


@pytest.mark.asyncio
async def test_insufficient_evidence_safely_suppresses_patch():
    """When context is missing, patch generator must set can_safely_patch=False without inventing code."""
    state: IssueSolverState = {
        "evidence": [],  # No evidence
        "solution": {"target_files": ["nonexistent.py"]},
    }
    mock_llm = MagicMock(spec=LLMService)

    res = await generate_patch_node(state, mock_llm)
    patch = res["patch"]
    assert patch["can_safely_patch"] is False
    assert patch["unified_diff"] is None
    assert "No verified patch was generated" in patch["patch_explanation"]


# ==============================================================================
# 3. End-to-End LangGraph Solver Flow
# ==============================================================================

@pytest.mark.asyncio
async def test_solve_issue_graph_end_to_end_success(db_session, sample_issue_and_repo, monkeypatch):
    """
    Executes the entire LangGraph issue-solver state machine from understanding to final persistence.
    Verifies that IssueAnalysis is properly populated, validated, and backward-compatible.
    """
    _, issue = sample_issue_and_repo

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.primary_provider = "mock"
    mock_llm.fallback_provider = "gemini"

    # Responses for sequential nodes
    responses = {
        "understand": {
            "problem_description": "KeyError in token validation",
            "error_type": "KeyError",
            "has_stack_trace": True,
            "reproduction_steps": ["1. Login with legacy token"],
            "technical_terms": ["user_id", "decode_jwt"],
            "suspected_components": ["app/auth/session.py"],
            "is_ambiguous": False,
        },
        "evidence_analysis": {
            "is_sufficient": True,
            "confirmed_facts": ["session.py expects user_id key"],
            "suspected_callees_or_dependencies": [],
            "recommended_next_queries": [],
        },
        "root_cause": {
            "category": "bug",
            "priority": "P0_CRITICAL",
            "priority_rationale": "Authentication crash impacts login flow",
            "confidence": 0.95,
            "failure_mechanism": "Direct dictionary indexing of payload['user_id'] fails when legacy token encodes claims under 'sub'.",
            "code_path": "app/auth/session.py:validate_session",
            "supporting_citations": [{"file_path": "app/auth/session.py", "start_line": 30, "end_line": 35}],
            "is_confirmed": True,
        },
        "solution": {
            "recommended_solution": "Use defensive .get() with fallback to 'sub'",
            "rationale": "Prevents KeyError while retaining backwards compatibility with legacy tokens",
            "target_files": ["app/auth/session.py"],
            "implementation_steps": [
                "1. Open app/auth/session.py",
                "2. Change payload['user_id'] to payload.get('user_id') or payload.get('sub')",
                "3. Verify unit tests pass",
            ],
        },
        "patch": {
            "target_file": "app/auth/session.py",
            "can_safely_patch": True,
            "unified_diff": """--- a/app/auth/session.py
+++ b/app/auth/session.py
@@ -31,3 +31,3 @@
-    user_id = payload["user_id"]
+    user_id = payload.get("user_id") or payload.get("sub")""",
            "patch_explanation": "Defensive lookup of user_id claim with fallback.",
        },
        "tests": {
            "test_framework": "pytest",
            "test_scenarios": ["Validate session with 'sub' claim succeeds"],
            "suggested_test_code": "def test_legacy_token(): assert True",
            "was_executed": False,
        },
    }

    call_index = 0

    async def dynamic_generate(prompt, **kwargs):
        nonlocal call_index
        call_index += 1
        if "Extract the technical context" in prompt:
            val = responses["understand"]
        elif "Determine if this evidence is sufficient" in prompt:
            val = responses["evidence_analysis"]
        elif "Investigate the issue based strictly" in prompt or "Investigate the root cause" in prompt:
            val = responses["root_cause"]
        elif "Formulate an implementation plan" in prompt:
            val = responses["solution"]
        elif "Source Code Context for Target File" in prompt:
            val = responses["patch"]
        else:
            val = responses["tests"]

        return LLMResponse(
            content=json.dumps(val),
            parsed_json=val,
            provider="mock",
            model="mock-llama3.2",
        )

    mock_llm.generate = dynamic_generate

    rag = RAGService(llm_service=mock_llm)

    # Execute complete graph
    analysis = await solve_issue_graph(issue, db_session, rag, mock_llm)

    assert analysis.issue_id == issue.id
    assert analysis.category == "bug"
    assert analysis.priority == "P0_CRITICAL"
    assert "Direct dictionary indexing" in analysis.root_cause_hypothesis
    assert analysis.fix_target_file == "app/auth/session.py"
    assert "payload.get" in (analysis.proposed_code_patch or "")
    assert "test_legacy_token" in (analysis.verification_test_code or "")
    assert len(analysis.implementation_steps) == 3
    assert "app/auth/session.py" in analysis.affected_components

    # Verify action recommendations persisted
    recs = db_session.query(ActionRecommendation).filter(ActionRecommendation.issue_id == issue.id).all()
    assert len(recs) >= 1
    titles = [r.action_title for r in recs]
    assert any("patch" in t.lower() for t in titles)


@pytest.mark.asyncio
async def test_triage_service_integrates_langgraph_solver(db_session, sample_issue_and_repo, monkeypatch):
    """
    Verifies that TriageService.diagnose_issue seamlessly delegates to the LangGraph solver
    when running with live or mock LLM provider.
    """
    _, issue = sample_issue_and_repo
    monkeypatch.setattr(settings, "LLM_PRIMARY_PROVIDER", "mock")

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.primary_provider = "mock"
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"problem_description": "test", "is_sufficient": true, "category": "bug", "priority": "P1_HIGH", "failure_mechanism": "Grounded LangGraph diagnosis", "can_safely_patch": false, "implementation_steps": ["step 1"]}',
        parsed_json={"problem_description": "test", "is_sufficient": True, "category": "bug", "priority": "P1_HIGH", "failure_mechanism": "Grounded LangGraph diagnosis", "can_safely_patch": False, "implementation_steps": ["step 1"]},
        provider="mock",
        model="mock",
    ))

    service = TriageService(llm_service=mock_llm)
    analysis = await service.diagnose_issue(issue, db_session)

    assert analysis.issue_id == issue.id
    assert analysis.model_version == "repomind-langgraph-v2.1.2"
    assert "Grounded LangGraph diagnosis" in analysis.root_cause_hypothesis


@pytest.mark.asyncio
async def test_langgraph_node_registration_returns_dict_not_coroutine(db_session, sample_issue_and_repo):
    """
    Regression Test for Phase 2.1.2.3:
    Verifies that all registered LangGraph nodes are defined as coroutine functions (async def)
    and that invoking them resolves to dictionary state updates rather than unawaited coroutine objects,
    preventing langgraph.errors.InvalidUpdateError.
    """
    import inspect
    from app.agents.issue_solver.graph import (
        LANGGRAPH_PACKAGE_INSTALLED,
        build_issue_solver_graph,
    )

    _, issue = sample_issue_and_repo

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.primary_provider = "mock"
    mock_llm.fallback_provider = "gemini"
    mock_payload = {
        "problem_description": "Regression test issue",
        "error_type": "KeyError",
        "has_stack_trace": False,
        "reproduction_steps": [],
        "technical_terms": [],
        "suspected_components": [],
        "is_ambiguous": False,
        "is_sufficient": True,
        "category": "bug",
        "priority": "P2_MEDIUM",
        "failure_mechanism": "Defensive check",
        "can_safely_patch": False,
        "implementation_steps": ["step 1"],
    }
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content=json.dumps(mock_payload),
        parsed_json=mock_payload,
        provider="mock",
        model="mock",
    ))

    rag = RAGService(llm_service=mock_llm)
    graph = build_issue_solver_graph(db=db_session, rag_service=rag, llm_service=mock_llm)

    # 1. Verify graph has nodes
    assert hasattr(graph, "nodes")
    assert len(graph.nodes) >= 12

    # 2. Verify all nodes in official LangGraph are properly registered
    if LANGGRAPH_PACKAGE_INSTALLED:
        for node_name, node_spec in graph.nodes.items():
            # In official LangGraph, node_spec is a PregelNode / Runnable
            assert node_spec is not None

    # 3. Test ainvoke does NOT raise InvalidUpdateError (Expected dict, got <coroutine object>)
    initial_state = {
        "issue_id": issue.id,
        "repository_id": issue.repository_id,
        "issue_number": issue.issue_number,
        "title": issue.title,
        "body": issue.body,
        "labels": issue.labels,
        "author": "tester",
        "html_url": issue.html_url or "",
        "repository_full_name": "acme/identity-service",
        "index_status": "indexed",
        "retrieval_history": [],
        "retrieval_hop_count": 0,
        "patch_retry_count": 0,
        "errors": [],
        "provider_info": {"primary": "mock", "fallback": "gemini", "langgraph_native": LANGGRAPH_PACKAGE_INSTALLED},
    }

    final_state = await graph.ainvoke(initial_state)
    assert isinstance(final_state, dict)
    assert "understanding" in final_state
    # Ensure no node update was an unawaited coroutine object
    for k, v in final_state.items():
        assert not inspect.iscoroutine(v), f"State key {k} contains an unawaited coroutine object!"


# ==============================================================================
# Phase 2.5.8D-2A: Regression Tests for Redundant Precomputation Bypass
# ==============================================================================

@pytest.mark.asyncio
async def test_diagnose_issue_bypasses_redundant_repository_evidence(db_session, sample_issue_and_repo, monkeypatch):
    """
    Phase 2.5.8D-2A: Verifies that TriageService.diagnose_issue bypasses the redundant
    synchronous precomputations (_repository_evidence SQL ILIKE scan, classify_category,
    estimate_priority, _recommendations) when delegating to solve_issue_graph.
    """
    from app.schemas.issue_analysis import IssueAnalysisResponse

    _, issue = sample_issue_and_repo
    monkeypatch.setattr(settings, "LLM_PRIMARY_PROVIDER", "mock")

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.primary_provider = "mock"
    mock_payload = {
        "problem_description": "Session validation crash",
        "error_type": "KeyError",
        "has_stack_trace": True,
        "stack_trace": "File app/auth/session.py, line 40 in validate_session\nKeyError: 'user_id'",
        "reproduction_steps": ["Call validate_session with expired token"],
        "technical_terms": ["validate_session", "user_id"],
        "suspected_components": ["app/auth/session.py"],
        "is_sufficient": True,
        "category": "bug",
        "priority": "P0_CRITICAL",
        "failure_mechanism": "Direct dictionary lookup without checking token payload format",
        "can_safely_patch": False,
        "implementation_steps": ["Use .get() with fallback or validate JWT claims schema"],
    }
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content=json.dumps(mock_payload),
        parsed_json=mock_payload,
        provider="mock",
        model="mock",
    ))

    service = TriageService(llm_service=mock_llm)

    # Wrap _repository_evidence with a spy
    spy_repo_evidence = MagicMock(wraps=service._repository_evidence)
    monkeypatch.setattr(service, "_repository_evidence", spy_repo_evidence)

    # Execute diagnosis
    analysis = await service.diagnose_issue(issue, db_session)

    # 1. Confirm _repository_evidence was NEVER called (bypassed)
    assert spy_repo_evidence.call_count == 0, (
        f"Expected _repository_evidence to be bypassed, but was called {spy_repo_evidence.call_count} time(s)!"
    )

    # 2. Confirm analysis returned is valid and populated
    assert analysis.issue_id == issue.id
    assert analysis.category == "bug"
    assert analysis.priority == "P0_CRITICAL"
    assert analysis.model_version == "repomind-langgraph-v2.1.2"

    # 3. Confirm API response schema compatibility
    api_resp = IssueAnalysisResponse.model_validate(analysis)
    assert api_resp.issue_id == issue.id
    assert api_resp.category == "bug"
    assert api_resp.priority == "P0_CRITICAL"


@pytest.mark.asyncio
async def test_diagnose_issue_passes_required_inputs_to_solve_issue_graph(db_session, sample_issue_and_repo, monkeypatch):
    """
    Phase 2.5.8D-2A: Verifies that TriageService.diagnose_issue provides all required inputs
    (issue, db, rag_service, llm_service) to solve_issue_graph.
    """
    import app.agents.issue_solver.graph as graph_module

    _, issue = sample_issue_and_repo
    service = TriageService()

    passed_kwargs = {}
    async def mock_solve(iss, db, rag_svc=None, llm_svc=None):
        passed_kwargs["issue"] = iss
        passed_kwargs["db"] = db
        passed_kwargs["rag_service"] = rag_svc
        passed_kwargs["llm_service"] = llm_svc
        return IssueAnalysis(
            issue_id=iss.id,
            category="bug",
            priority="P1_HIGH",
            model_version="repomind-langgraph-v2.1.2",
            confidence=0.9,
            triage_source="ai_langgraph",
        )

    monkeypatch.setattr(graph_module, "solve_issue_graph", mock_solve)

    analysis = await service.diagnose_issue(issue, db_session)

    assert passed_kwargs["issue"] == issue
    assert passed_kwargs["db"] == db_session
    assert passed_kwargs["rag_service"] is service.rag_service
    assert passed_kwargs["llm_service"] is service.llm_service
    assert analysis.issue_id == issue.id


@pytest.mark.asyncio
async def test_diagnose_issue_error_handling(db_session, sample_issue_and_repo, monkeypatch):
    """
    Phase 2.5.8D-2A: Verifies that exceptions during solve_issue_graph are logged and re-raised,
    preserving standard HTTP 503 / exception handling at the router level.
    """
    import app.agents.issue_solver.graph as graph_module

    _, issue = sample_issue_and_repo
    service = TriageService()

    async def broken_solve(*args, **kwargs):
        raise LLMServiceError("Ollama daemon unreachable")

    monkeypatch.setattr(graph_module, "solve_issue_graph", broken_solve)

    with pytest.raises(LLMServiceError, match="Ollama daemon unreachable"):
        await service.diagnose_issue(issue, db_session)


@pytest.mark.asyncio
async def test_diagnose_issue_missing_evidence_safe_behavior(db_session, test_user, monkeypatch):
    """
    Phase 2.5.8D-2A: Verifies that when a repository has NO indexed chunks or evidence,
    investigation completes safely without raising errors, setting safe fallback flags.
    """
    from app.schemas.issue_analysis import IssueAnalysisResponse

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=12345,
        full_name="empty/empty-repo",
        name="empty-repo",
        owner="empty",
        html_url="https://github.com/empty/empty-repo",
    )
    db_session.add(repo)
    db_session.flush()

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=12345,
        issue_number=1,
        title="Crash on empty repo",
        body="IndexError: list index out of range",
        state="open",
        labels=[],
        html_url="https://github.com/empty/empty-repo/issues/1",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(issue)
    db_session.commit()

    monkeypatch.setattr(settings, "LLM_PRIMARY_PROVIDER", "mock")
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.primary_provider = "mock"
    mock_payload = {
        "problem_description": "Crash on empty repo",
        "error_type": "IndexError",
        "has_stack_trace": False,
        "reproduction_steps": [],
        "technical_terms": [],
        "suspected_components": [],
        "is_sufficient": False,
        "category": "bug",
        "priority": "P3_LOW",
        "failure_mechanism": "Index out of range with zero evidence chunks",
        "can_safely_patch": False,
        "implementation_steps": [],
    }
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content=json.dumps(mock_payload),
        parsed_json=mock_payload,
        provider="mock",
        model="mock",
    ))

    service = TriageService(llm_service=mock_llm)
    analysis = await service.diagnose_issue(issue, db_session)

    assert analysis.issue_id == issue.id
    assert analysis.fix_target_file is None
    assert analysis.proposed_code_patch is None
    assert analysis.repository_evidence == []

    # API response validates cleanly
    api_resp = IssueAnalysisResponse.model_validate(analysis)
    assert api_resp.fix_target_file is None
    assert api_resp.proposed_code_patch is None

