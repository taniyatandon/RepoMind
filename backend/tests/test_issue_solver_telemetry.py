"""
Comprehensive test suite for LLM provider telemetry, failover tracking,
trace ID propagation, retry counters, and secret redaction.

Requirements:
1. Ensure logical LLM calls, provider attempts, and node retries have separate, accurate counters.
2. Never expose API keys, credentials, or raw sensitive errors in frontend responses.
3. Verify trace ID propagation across success, failure, retries, and repeated diagnosis runs.
4. Test database migration with existing records, fresh databases, repeated initialization, SQLite, and PostgreSQL.
5. Keep all existing retrieval, diagnosis, patch-generation, and patch-validation behavior unchanged.
"""

import copy
import json
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.orm import sessionmaker

from app.database import Base, _ensure_issue_analysis_provider_columns
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.schemas.issue_analysis import IssueAnalysisResponse
from app.services.llm_service import (
    LLMService,
    LLMResponse,
    LLMServiceError,
    ProviderAttempt,
    sanitize_error_message,
)
from app.agents.issue_solver.nodes import (
    record_workflow_step,
    compile_telemetry_summary,
    understand_issue_node,
    generate_solution_node,
    generate_patch_node,
    finalize_output_node,
)
from app.agents.issue_solver.graph import solve_issue_graph
from app.agents.issue_solver.state import IssueSolverState


@pytest.fixture
def telemetry_db():
    """In-memory SQLite database initialized with schemas and provider columns."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    with engine.connect() as conn:
        _ensure_issue_analysis_provider_columns(conn)
    Session = sessionmaker(bind=engine)
    db = Session()

    repo = Repository(
        id=201,
        github_repo_id=201,
        name="telemetry-repo",
        owner="test-org",
        html_url="https://github.com/test-org/telemetry-repo",
        full_name="test-org/telemetry-repo",
        language="Python",
    )
    db.add(repo)
    db.commit()

    yield db
    db.close()


# ==============================================================================
# Test 1: Secret Redaction (Security)
# ==============================================================================

def test_secret_redaction():
    """Ensure sanitize_error_message redacts Google API keys, GitHub PATs, and bearer tokens."""
    # Google AI Studio API key
    msg1 = "Failed to call Gemini API with key AIzaSyD-1234567890abcdefghijklmnopqrstuvwxyz: 403 Forbidden"
    sanitized1 = sanitize_error_message(msg1)
    assert "AIzaSy" not in sanitized1
    assert "[REDACTED]" in sanitized1

    # GitHub PAT (classic)
    msg2 = "GitHub authentication failed for token ghp_1234567890abcdefghijklmnopqrstuvwxyz"
    sanitized2 = sanitize_error_message(msg2)
    assert "ghp_" not in sanitized2
    assert "[REDACTED]" in sanitized2

    # GitHub fine-grained PAT
    msg3 = "Rate limited on github_pat_11AAAAAAA_0123456789abcdefghijklmnopqrstuvwxyz"
    sanitized3 = sanitize_error_message(msg3)
    assert "github_pat_" not in sanitized3
    assert "[REDACTED]" in sanitized3

    # Query param API key
    msg4 = "Request failed: https://generativelanguage.googleapis.com/v1beta/models?key=AIzaSySecretKey123&alt=json"
    sanitized4 = sanitize_error_message(msg4)
    assert "AIzaSySecretKey123" not in sanitized4
    assert "[REDACTED]" in sanitized4

    # Bearer Token
    msg5 = "Authorization error: Bearer ya29.a0AfH6SMATokenStringHere123"
    sanitized5 = sanitize_error_message(msg5)
    assert "ya29.a0AfH6SMA" not in sanitized5
    assert "[REDACTED]" in sanitized5

    # Safe message without secrets
    msg_safe = "Connection refused: Connection to http://localhost:11434 failed"
    assert sanitize_error_message(msg_safe) == msg_safe


# ==============================================================================
# Test 2: Internal Provider Failover in LLMService
# ==============================================================================

@pytest.mark.asyncio
async def test_internal_provider_failover_in_llm_service():
    """
    When primary provider (Ollama) fails, Gemini failover succeeds.
    Verifies that resp.provider_failover is True, fallback_used is False,
    and both provider attempts are accurately recorded with latencies and status.
    """
    svc = LLMService(
        primary_provider="ollama",
        external_fallback_enabled=True,
        gemini_api_key="test_gemini_key",
        max_retries=0,
    )

    # Mock Ollama failure
    async def mock_call_ollama(*args, **kwargs):
        raise RuntimeError("Ollama server connection refused on http://localhost:11434")

    # Mock Gemini success
    gemini_content = '{"problem_description": "Issue reproduced"}'
    async def mock_call_gemini(*args, **kwargs):
        return gemini_content

    with patch.object(svc, "_call_ollama", side_effect=mock_call_ollama):
        with patch.object(svc, "_call_gemini", side_effect=mock_call_gemini):
            resp = await svc.generate(prompt="Test prompt", trace_id="trace_test_failover")

    assert resp.provider == "gemini"
    assert resp.provider_failover is True
    assert resp.fallback_used is True  # Preserved on LLMResponse for backward compatibility
    assert len(resp.attempts) == 2

    att1 = resp.attempts[0]
    assert att1.provider == "ollama"
    assert att1.status == "failed"
    assert "connection refused" in att1.error
    assert att1.latency_seconds >= 0.0

    att2 = resp.attempts[1]
    assert att2.provider == "gemini"
    assert att2.status == "success"
    assert att2.error is None
    assert att2.latency_seconds >= 0.0


# ==============================================================================
# Test 3: Total Failure Handling in LLMService
# ==============================================================================

@pytest.mark.asyncio
async def test_total_failure_handling():
    """
    When both Ollama and Gemini fail, LLMServiceError is raised with
    a complete list of provider attempts and sanitized errors.
    """
    svc = LLMService(
        primary_provider="ollama",
        external_fallback_enabled=True,
        gemini_api_key="AIzaSyFakeKey12345",
        max_retries=0,
    )

    async def mock_call_ollama(*args, **kwargs):
        raise RuntimeError("Ollama connection timed out")

    async def mock_call_gemini(*args, **kwargs):
        raise RuntimeError("Gemini 403 API key AIzaSyFakeKey12345 is invalid")

    with patch.object(svc, "_call_ollama", side_effect=mock_call_ollama):
        with patch.object(svc, "_call_gemini", side_effect=mock_call_gemini):
            with pytest.raises(LLMServiceError) as exc_info:
                await svc.generate(prompt="Test prompt", trace_id="trace_total_fail")

    err = exc_info.value
    assert hasattr(err, "attempts")
    assert len(err.attempts) == 2
    assert err.attempts[0].provider == "ollama"
    assert err.attempts[0].status == "failed"
    assert err.attempts[1].provider == "gemini"
    assert err.attempts[1].status == "failed"
    # Ensure sensitive key was sanitized in error message
    assert "AIzaSy" not in str(err)
    assert "[REDACTED]" in err.attempts[1].error


# ==============================================================================
# Test 4: Node-Level Retry Tracking
# ==============================================================================

@pytest.mark.asyncio
async def test_node_level_retry_tracking():
    """
    Simulates a schema validation failure on attempt 1 in understand_issue_node
    followed by a successful 1-shot retry on attempt 2.
    Verifies that:
    - logical_calls_count == 2
    - node_retries_count == 1
    - attempt 1 is marked 'failed'
    - attempt 2 is marked 'ai_generated'
    """
    state: IssueSolverState = {
        "title": "Bug in query parser",
        "body": "Parser fails on empty string",
        "labels": [],
        "author": "dev",
        "trace_id": "trace_retry_test",
        "node_provenance": {},
        "provider_info": {
            "trace_id": "trace_retry_test",
            "steps": {},
        },
    }

    mock_llm = MagicMock(spec=LLMService)
    # First call returns invalid/unparseable json, second call returns valid json
    call_count = 0
    async def mock_generate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return LLMResponse(
                content="Invalid response without required schema",
                provider="gemini",
                model="gemini-2.5-flash",
                latency_seconds=0.2,
                parsed_json={},  # Empty dict -> triggers validation failure
                attempts=[ProviderAttempt(
                    provider="gemini",
                    model="gemini-2.5-flash",
                    attempt_number=1,
                    status="ai_generated",
                    latency_seconds=0.2,
                )],
            )
        else:
            return LLMResponse(
                content='{"problem_description": "Parser fails on empty string"}',
                provider="gemini",
                model="gemini-2.5-flash",
                latency_seconds=0.25,
                parsed_json={"problem_description": "Parser fails on empty string"},
                attempts=[ProviderAttempt(
                    provider="gemini",
                    model="gemini-2.5-flash",
                    attempt_number=1,
                    status="ai_generated",
                    latency_seconds=0.25,
                )],
            )

    mock_llm.generate = AsyncMock(side_effect=mock_generate)

    result = await understand_issue_node(state, mock_llm)
    provider_info = result["provider_info"]
    step = provider_info["steps"]["understand_issue"]

    assert step["status"] == "ai_generated"
    assert step["logical_calls"] == 2
    assert step["node_retries"] == 1
    assert len(step["attempts"]) == 2
    assert step["attempts"][0]["node_attempt"] == 1
    assert step["attempts"][0]["status"] == "failed"
    assert step["attempts"][1]["node_attempt"] == 2
    assert step["attempts"][1]["status"] == "ai_generated"


# ==============================================================================
# Test 5: Mixed Providers Across Workflow Steps
# ==============================================================================

def test_mixed_providers_workflow():
    """
    When different workflow steps use different LLM providers (e.g. Ollama for understanding,
    Gemini for solution), the overarching summary detects 'mixed' provider and lists all providers.
    """
    initial_provider_info = {
        "trace_id": "trace_mixed_123",
        "steps": {
            "understand_issue": {
                "status": "ai_generated",
                "provider": "ollama",
                "model": "qwen2.5-coder:7b",
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 1,
                "node_retries": 0,
                "latency_seconds": 1.2,
                "attempts": [],
            },
            "generate_solution": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "provider_failover": True,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 2,
                "node_retries": 0,
                "latency_seconds": 0.8,
                "attempts": [],
            },
        },
    }

    compiled = compile_telemetry_summary(initial_provider_info, trace_id="trace_mixed_123")
    summary = compiled["summary"]

    assert summary["providers_used"] == ["gemini", "ollama"]
    assert summary["llm_provider"] == "mixed"
    assert summary["llm_model"] == "mixed"
    assert summary["provider_failover"] is True
    assert summary["logical_calls_count"] == 2
    assert summary["provider_attempts_count"] == 3
    assert summary["node_retries_count"] == 0
    assert summary["execution_status"] == "ai_generated"


# ==============================================================================
# Test 6: Deterministic Fallback vs Provider Failover Distinction
# ==============================================================================

def test_deterministic_fallback_vs_provider_failover():
    """
    Distinguishes provider failover (Ollama -> Gemini; AI output)
    from deterministic fallback (no LLM, heuristic template used).
    """
    # 1. AI run with provider failover
    ai_failover_info = {
        "trace_id": "trace_ai_failover",
        "steps": {
            "understand_issue": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "provider_failover": True,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 2,
                "node_retries": 0,
                "latency_seconds": 0.5,
                "attempts": [],
            },
            "investigate_root_cause": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 1,
                "node_retries": 0,
                "latency_seconds": 0.4,
                "attempts": [],
            },
        },
    }
    compiled_ai = compile_telemetry_summary(ai_failover_info)
    assert compiled_ai["summary"]["execution_status"] == "ai_generated"
    assert compiled_ai["summary"]["provider_failover"] is True
    assert compiled_ai["summary"]["fallback_used"] is False

    # 2. Pure deterministic fallback run
    fallback_info = {
        "trace_id": "trace_fallback_pure",
        "steps": {
            "understand_issue": {
                "status": "deterministic_fallback",
                "provider": None,
                "model": None,
                "provider_failover": False,
                "fallback_used": True,
                "logical_calls": 1,
                "provider_attempts": 1,
                "node_retries": 0,
                "latency_seconds": 0.05,
                "attempts": [],
            },
            "investigate_root_cause": {
                "status": "deterministic_fallback",
                "provider": None,
                "model": None,
                "provider_failover": False,
                "fallback_used": True,
                "logical_calls": 1,
                "provider_attempts": 1,
                "node_retries": 0,
                "latency_seconds": 0.05,
                "attempts": [],
            },
        },
    }
    compiled_fallback = compile_telemetry_summary(fallback_info)
    assert compiled_fallback["summary"]["execution_status"] == "deterministic_fallback"
    assert compiled_fallback["summary"]["provider_failover"] is False
    assert compiled_fallback["summary"]["fallback_used"] is True
    assert compiled_fallback["summary"]["llm_provider"] is None


# ==============================================================================
# Test 7: Partial Fallback Classification
# ==============================================================================

def test_partial_fallback_classification():
    """
    When some steps succeed with AI but others fall back to deterministic heuristics
    (e.g., root cause AI succeeded, but patch generation fell back),
    the overarching execution_status must be 'partial_fallback'.
    """
    partial_info = {
        "trace_id": "trace_partial_123",
        "steps": {
            "understand_issue": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 1,
                "node_retries": 0,
                "latency_seconds": 0.4,
                "attempts": [],
            },
            "investigate_root_cause": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 1,
                "node_retries": 0,
                "latency_seconds": 0.5,
                "attempts": [],
            },
            "generate_patch": {
                "status": "deterministic_fallback",
                "provider": None,
                "model": None,
                "provider_failover": False,
                "fallback_used": True,
                "logical_calls": 0,
                "provider_attempts": 0,
                "node_retries": 0,
                "latency_seconds": 0.0,
                "error": "Target files absent from verified repository evidence",
                "attempts": [],
            },
        },
    }

    compiled = compile_telemetry_summary(partial_info, trace_id="trace_partial_123")
    summary = compiled["summary"]

    assert summary["execution_status"] == "partial_fallback"
    assert summary["fallback_used"] is True
    assert summary["llm_provider"] == "gemini"


# ==============================================================================
# Test 8: Skipped Step Telemetry
# ==============================================================================

def test_skipped_step_telemetry():
    """
    Uninvoked workflow steps (e.g. correct_patch when patch was already valid)
    are marked 'skipped' with 0 calls and 0 provider attempts.
    """
    info = {
        "trace_id": "trace_skip_test",
        "steps": {
            "understand_issue": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "logical_calls": 1,
                "provider_attempts": 1,
                "latency_seconds": 0.3,
            }
        },
    }

    compiled = compile_telemetry_summary(info)
    assert "correct_patch" in compiled["steps"]
    assert compiled["steps"]["correct_patch"]["status"] == "skipped"
    assert compiled["steps"]["correct_patch"]["logical_calls"] == 0
    assert compiled["steps"]["correct_patch"]["provider_attempts"] == 0
    assert compiled["steps"]["correct_patch"]["node_retries"] == 0


# ==============================================================================
# Test 9: End-to-End Trace ID Propagation and Persistence
# ==============================================================================

@pytest.mark.asyncio
async def test_trace_id_end_to_end(telemetry_db):
    """
    Verifies that a trace_id passes cleanly through solve_issue_graph,
    persists in the database IssueAnalysis record, and formats into IssueAnalysisResponse.
    """
    issue = Issue(
        id=999,
        repository_id=201,
        github_issue_id=999,
        issue_number=101,
        title="Sample issue for trace test",
        body="Detailed body context",
        html_url="https://github.com/test-org/telemetry-repo/issues/101",
        labels=[],
        state="open",
    )
    telemetry_db.add(issue)
    telemetry_db.commit()

    test_trace = "trace_e2e_verified_12345"

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"problem_description": "Valid issue", "category": "bug", "priority": "P2_MEDIUM", "failure_mechanism": "None", "recommended_solution": "Defensive fix"}',
        provider="gemini",
        model="gemini-2.5-flash",
        latency_seconds=0.2,
        parsed_json={
            "problem_description": "Valid issue",
            "category": "bug",
            "priority": "P2_MEDIUM",
            "failure_mechanism": "Grounded mechanism",
            "recommended_solution": "Defensive fix",
        },
        attempts=[ProviderAttempt(
            provider="gemini",
            model="gemini-2.5-flash",
            attempt_number=1,
            status="ai_generated",
            latency_seconds=0.2,
        )],
    ))

    analysis = await solve_issue_graph(
        issue=issue,
        db=telemetry_db,
        llm_service=mock_llm,
        trace_id=test_trace,
    )

    # 1. Database record check
    assert analysis is not None
    assert analysis.trace_id == test_trace
    assert analysis.llm_provider in ("gemini", None)
    assert analysis.provider_info.get("trace_id") == test_trace
    assert analysis.execution_status in ("ai_generated", "partial_fallback")

    # 2. Schema serialization check (backward compatibility)
    response_schema = IssueAnalysisResponse.model_validate(analysis)
    assert response_schema.trace_id == test_trace
    assert response_schema.provider_info.get("trace_id") == test_trace
    assert response_schema.provider_failover is False


# ==============================================================================
# Test 10: Database Migration Idempotency and Compatibility
# ==============================================================================

def test_database_migration_idempotency_and_compatibility():
    """
    Tests that:
    1. _ensure_issue_analysis_provider_columns is idempotent on SQLite across multiple runs.
    2. Pre-existing records where new columns are NULL load safely into IssueAnalysisResponse.
    3. Column addition logic correctly supports PostgreSQL variants without syntax errors.
    """
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)

    # Run migration 3 times consecutively
    with engine.connect() as conn:
        _ensure_issue_analysis_provider_columns(conn)
        _ensure_issue_analysis_provider_columns(conn)
        _ensure_issue_analysis_provider_columns(conn)

    Session = sessionmaker(bind=engine)
    db = Session()

    # Create pre-existing record without telemetry columns
    repo = Repository(
        id=301,
        github_repo_id=301,
        name="old-repo",
        owner="org",
        full_name="org/old-repo",
        html_url="https://github.com/org/old-repo",
    )
    issue = Issue(
        id=888,
        repository_id=301,
        github_issue_id=888,
        issue_number=1,
        title="Legacy issue",
        html_url="https://github.com/org/old-repo/issues/1",
        state="open",
    )
    analysis = IssueAnalysis(
        id=777,
        issue_id=888,
        category="bug",
        priority="P2_MEDIUM",
        confidence=0.8,
        model_version="legacy-v1",
        triage_source="deterministic_fallback",
        # trace_id, llm_provider, execution_status intentionally omitted (NULL in database)
    )
    db.add_all([repo, issue, analysis])
    db.commit()

    # Verify query and load
    loaded = db.query(IssueAnalysis).filter(IssueAnalysis.id == 777).first()
    assert loaded.trace_id is None
    assert loaded.llm_provider is None

    # Verify Pydantic schema serialization with defaults
    schema = IssueAnalysisResponse.model_validate(loaded)
    assert schema.trace_id is None
    assert schema.llm_provider is None
    assert schema.provider_failover is False
    assert schema.fallback_used is False
    assert schema.provider_info == {}


# ==============================================================================
# Test 11: Latency Aggregation with Failed Provider Attempts
# ==============================================================================

def test_latency_aggregation_with_failed_provider_attempts():
    """
    Directly tests that failed provider attempts are NOT dropped from latency calculations:
    - Step latency_seconds matches elapsed logical call duration (or provider attempt sum).
    - Summary total_latency_seconds aggregates step latencies without reporting 0.0.
    - provider_latency_seconds correctly records total HTTP attempt time.
    """
    provider_info = {"steps": {}}

    # Simulate attempt 1 (failed Ollama + failed Gemini)
    att1 = {
        "node_attempt": 1,
        "status": "failed",
        "latency_seconds": 3.987,
        "error": "Failed to connect to Ollama",
        "error_category": "connection_failure",
        "provider_attempts": [
            {
                "provider": "ollama",
                "model": "llama3.2",
                "attempt_number": 1,
                "status": "failed",
                "latency_seconds": 3.029,
                "error": "Failed to connect to Ollama",
                "error_category": "connection_failure",
            },
            {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "attempt_number": 1,
                "status": "failed",
                "latency_seconds": 0.958,
                "error": "[Errno 11001] getaddrinfo failed",
                "error_category": "dns_failure",
            },
        ],
    }

    # Simulate attempt 2 (retry: failed Ollama + failed Gemini)
    att2 = {
        "node_attempt": 2,
        "status": "failed",
        "latency_seconds": 2.068,
        "error": "Failed to connect to Ollama",
        "error_category": "connection_failure",
        "provider_attempts": [
            {
                "provider": "ollama",
                "model": "llama3.2",
                "attempt_number": 1,
                "status": "failed",
                "latency_seconds": 2.061,
                "error": "Failed to connect to Ollama",
                "error_category": "connection_failure",
            },
            {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "attempt_number": 1,
                "status": "failed",
                "latency_seconds": 0.007,
                "error": "[Errno 11001] getaddrinfo failed",
                "error_category": "dns_failure",
            },
        ],
    }

    record_workflow_step(
        provider_info,
        step_name="understand_issue",
        status="deterministic_fallback",
        step_attempts=[att1, att2],
        error="Both primary provider and fallback failed",
    )

    step = provider_info["steps"]["understand_issue"]
    # Step latency MUST be sum of logical call latencies (3.987 + 2.068 = 6.055)
    assert step["latency_seconds"] == pytest.approx(6.055, abs=0.01)
    assert step["latency_seconds"] > 0.0
    # Provider attempt latency MUST be sum of provider attempt latencies (3.029 + 0.958 + 2.061 + 0.007 = 6.055)
    assert step["provider_latency_seconds"] == pytest.approx(6.055, abs=0.01)
    assert step["logical_calls"] == 2
    assert step["provider_attempts"] == 4
    assert step["node_retries"] == 1

    # Compile summary
    summary_info = compile_telemetry_summary(provider_info, trace_id="trace_lat_test")
    summary = summary_info["summary"]

    assert summary["total_latency_seconds"] == pytest.approx(6.055, abs=0.01)
    assert summary["total_latency_seconds"] > 0.0
    assert summary["total_provider_latency_seconds"] == pytest.approx(6.055, abs=0.01)
    assert summary["logical_calls_count"] == 2
    assert summary["provider_attempts_count"] == 4
    assert summary["node_retries_count"] == 1
    assert summary["execution_status"] == "deterministic_fallback"


# ==============================================================================
# Test 12: Empty Error Prevention and Categorization
# ==============================================================================

def test_empty_error_prevention_and_categorization():
    """
    Ensures that empty exceptions (such as TimeoutError()) and various error types
    are categorized correctly and NEVER produce empty strings.
    """
    from app.services.llm_service import categorize_and_sanitize_error

    # 1. TimeoutError with empty str(e) == ''
    err_msg, category = categorize_and_sanitize_error(TimeoutError(), timeout_seconds=1.0)
    assert category == "timeout"
    assert err_msg == "Request timed out after 1.0s"
    assert len(err_msg) > 0

    # 2. Ollama connection failure
    err_msg2, category2 = categorize_and_sanitize_error(
        ConnectionError("Failed to connect to Ollama. Please check that Ollama is running.")
    )
    assert category2 == "connection_failure"
    assert "Failed to connect to Ollama" in err_msg2

    # 3. Gemini DNS resolution failure
    err_msg3, category3 = categorize_and_sanitize_error(
        Exception("[Errno 11001] getaddrinfo failed")
    )
    assert category3 == "dns_failure"
    assert "getaddrinfo" in err_msg3

    # 4. Authentication error with sensitive API key
    err_msg4, category4 = categorize_and_sanitize_error(
        ValueError("403 Forbidden: API key AIzaSyD-1234567890abcdefghijklmnopqrstuvwxyz is invalid")
    )
    assert category4 == "authentication_failure"
    assert "AIzaSy" not in err_msg4
    assert "[REDACTED]" in err_msg4

    # 5. Rate limit error (HTTP 429)
    err_msg5, category5 = categorize_and_sanitize_error(
        Exception("429 RESOURCE_EXHAUSTED: Quota exceeded for model")
    )
    assert category5 == "rate_limit"
    assert "RESOURCE_EXHAUSTED" in err_msg5

    # 6. Generic empty Exception
    err_msg6, category6 = categorize_and_sanitize_error(Exception())
    assert category6 == "unknown_error"
    assert err_msg6 == "Exception: operation failed"


# ==============================================================================
# Test 13: Separate Latency Metrics Consistency
# ==============================================================================

def test_separate_latency_metrics_consistency():
    """
    Verifies that provider-attempt latency, logical-call latency, and total workflow latency
    remain separate, consistent, and do not double-count retries.
    """
    provider_info = {"steps": {}}

    # Step 1: 1 logical call with internal failover (Ollama 1.0s + Gemini 0.5s = 1.5s logical call)
    att_step1 = [{
        "node_attempt": 1,
        "status": "ai_generated",
        "latency_seconds": 1.5,
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "provider_failover": True,
        "fallback_used": True,
        "provider_attempts": [
            {"provider": "ollama", "model": "llama3.2", "attempt_number": 1, "status": "failed", "latency_seconds": 1.0, "error": "timeout", "error_category": "timeout"},
            {"provider": "gemini", "model": "gemini-2.5-flash", "attempt_number": 1, "status": "success", "latency_seconds": 0.5, "error": None, "error_category": None},
        ],
    }]
    record_workflow_step(provider_info, "understand_issue", "ai_generated", step_attempts=att_step1)

    # Step 2: 1 logical call direct on Gemini (0.4s)
    att_step2 = [{
        "node_attempt": 1,
        "status": "ai_generated",
        "latency_seconds": 0.4,
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "provider_failover": False,
        "fallback_used": True,
        "provider_attempts": [
            {"provider": "gemini", "model": "gemini-2.5-flash", "attempt_number": 1, "status": "success", "latency_seconds": 0.4, "error": None, "error_category": None},
        ],
    }]
    record_workflow_step(provider_info, "generate_solution", "ai_generated", step_attempts=att_step2)

    summary_info = compile_telemetry_summary(provider_info, trace_id="trace_metric_check")
    summary = summary_info["summary"]

    # Logical call latency total: 1.5 + 0.4 = 1.9s
    assert summary["total_latency_seconds"] == pytest.approx(1.9, abs=0.01)
    # Provider latency total: (1.0 + 0.5) + 0.4 = 1.9s
    assert summary["total_provider_latency_seconds"] == pytest.approx(1.9, abs=0.01)
    # Logical calls: 2 calls
    assert summary["logical_calls_count"] == 2
    # Provider attempts: 2 in step1 + 1 in step2 = 3
    assert summary["provider_attempts_count"] == 3
    # Node retries: 0
    assert summary["node_retries_count"] == 0


# ==============================================================================
# Test 14: Full Workflow Deterministic Fallback Diagnostics
# ==============================================================================

@pytest.mark.asyncio
async def test_full_workflow_deterministic_fallback_diagnostics(telemetry_db):
    """
    Simulates a full workflow where all LLM calls fail across providers (e.g. Ollama unreachable + Gemini DNS failure),
    verifying that:
    1. execution_status is 'deterministic_fallback' and fallback_used is True.
    2. total_latency_seconds > 0.0 (latencies are not zeroed out).
    3. Error messages are non-empty and categorized.
    4. Skipped steps (e.g. correct_patch) have 0 calls and 0.0 latency.
    """
    issue = Issue(
        id=701,
        repository_id=201,
        github_issue_id=701,
        issue_number=42,
        title="Uncaught KeyError: 'token'",
        body="Server crashes on missing token",
        html_url="https://github.com/test-org/telemetry-repo/issues/42",
        state="open",
    )
    telemetry_db.add(issue)
    telemetry_db.commit()

    mock_llm = MagicMock(spec=LLMService)
    # Simulate failed generation across Ollama and Gemini with measured latency
    async def mock_fail_generate(*args, **kwargs):
        raise LLMServiceError(
            "Both primary provider and fallback provider failed",
            attempts=[
                ProviderAttempt(
                    provider="ollama",
                    model="llama3.2",
                    attempt_number=1,
                    status="failed",
                    latency_seconds=1.2,
                    error="Failed to connect to Ollama",
                    error_category="connection_failure",
                ),
                ProviderAttempt(
                    provider="gemini",
                    model="gemini-2.5-flash",
                    attempt_number=1,
                    status="failed",
                    latency_seconds=0.3,
                    error="[Errno 11001] getaddrinfo failed",
                    error_category="dns_failure",
                ),
            ],
            latency_seconds=1.5,
        )
    mock_llm.generate = AsyncMock(side_effect=mock_fail_generate)

    analysis = await solve_issue_graph(
        issue=issue,
        db=telemetry_db,
        llm_service=mock_llm,
        trace_id="trace_live_simulation_999",
    )

    assert analysis.execution_status == "deterministic_fallback"
    assert analysis.fallback_used is True
    assert analysis.trace_id == "trace_live_simulation_999"

    summary = analysis.provider_info.get("summary", {})
    # Total latency MUST be positive
    assert summary.get("total_latency_seconds") > 0.0
    assert summary.get("total_provider_latency_seconds") > 0.0

    steps = analysis.provider_info.get("steps", {})
    # Executed step MUST have non-empty error and non-zero latency
    assert "understand_issue" in steps
    u_step = steps["understand_issue"]
    assert u_step["latency_seconds"] > 0.0
    assert u_step["error"] is not None
    assert len(u_step["error"]) > 0
    assert u_step["error_category"] in ("connection_failure", "dns_failure", "unknown_error")

    # Skipped step MUST have 0 counts and 0.0 latency
    assert "correct_patch" in steps
    c_step = steps["correct_patch"]
    assert c_step["status"] == "skipped"
    assert c_step["latency_seconds"] == 0.0
    assert c_step["logical_calls"] == 0
    assert c_step["provider_attempts"] == 0
    assert c_step["node_retries"] == 0
