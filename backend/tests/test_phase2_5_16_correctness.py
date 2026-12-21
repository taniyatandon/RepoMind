import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.agents.issue_solver.graph import route_after_evidence_analysis
from app.agents.issue_solver.nodes import (
    EFFECTIVE_MAX_REQUEST_CHARS,
    _format_evidence_context,
    analyze_evidence_node,
    correct_patch_node,
    finalize_output_node,
    generate_patch_node,
    generate_solution_node,
    initial_code_retrieval_node,
    multi_hop_retrieval_node,
    root_cause_investigation_node,
    understand_issue_node,
    validate_patch_node,
)
from app.services.github_client import compute_git_blob_sha
from app.services.llm_service import LLMResponse, LLMService, LLMServiceError, ProviderAttempt


@pytest.fixture
def isolated_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)


class RecordingLLMService:
    """Fake LLMService that records every prompt+system size and can force one retry."""

    def __init__(self, fail_first: bool = False):
        self.primary_provider = "mock"
        self.fail_first = fail_first
        self.calls: list[dict] = []

    async def generate(self, prompt: str, system_prompt: str | None = None, **kwargs) -> LLMResponse:
        total_chars = len(system_prompt or "") + len(prompt or "")
        self.calls.append({"total_chars": total_chars, "prompt": prompt, "system_prompt": system_prompt})

        if self.fail_first and len(self.calls) == 1:
            # Return invalid JSON to trigger bounded 1-shot retry path
            return LLMResponse(
                content="not json at all",
                provider="ollama",
                model="llama3.2",
                latency_seconds=0.01,
                parsed_json=None,
                attempts=[ProviderAttempt(provider="ollama", model="llama3.2", attempt_number=1, status="ai_generated")],
            )

        payload = {
            "problem_description": "Bounded prompt test issue",
            "is_sufficient": True,
            "confirmed_facts": ["Verified"],
            "unverified_hypotheses": [],
            "missing_evidence_details": [],
            "suspected_callees_or_dependencies": [],
            "recommended_next_queries": [],
            "category": "bug",
            "priority": "P2_MEDIUM",
            "priority_rationale": "Bug in core path",
            "failure_mechanism": "Target function skips check",
            "supporting_citations": [],
            "recommended_solution": "Add explicit guard",
            "target_files": ["pkg/mod.py"],
            "implementation_steps": ["1. Guard boundary"],
            "can_safely_patch": True,
            "target_file": "pkg/mod.py",
            "unified_diff": "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,3 +1,3 @@\n-def f():\n-    return 1\n+def f():\n+    return 2\n",
            "patch_explanation": "Return 2",
        }
        return LLMResponse(
            content=json.dumps(payload),
            provider="ollama",
            model="llama3.2",
            latency_seconds=0.01,
            parsed_json=payload,
            attempts=[ProviderAttempt(provider="ollama", model="llama3.2", attempt_number=1, status="ai_generated")],
        )


def test_format_evidence_context_never_exceeds_max_total_chars_with_notices():
    huge_chunks = [
        {
            "file_path": f"pkg/file_{i}.py",
            "start_line": 1,
            "end_line": 200,
            "content": "\n".join(f"line_{j} = {j}  # {'x' * 80}" for j in range(120)),
        }
        for i in range(25)
    ]
    formatted = _format_evidence_context(huge_chunks, max_total_chars=4000, hop_reservation_ratio=0.35)
    # 4000 * (1 - 0.35) = 2600 strict cap including separators and omission notices
    assert len(formatted) <= 2600


@pytest.mark.asyncio
async def test_prompt_budget_enforced_across_all_nodes_and_retries():
    huge_body = "Traceback line\n" * 3000
    huge_evidence = [
        {
            "file_path": f"pkg/mod{i}.py" if i > 0 else "pkg/mod.py",
            "start_line": 1,
            "end_line": 200,
            "content": "def f():\n    return 1\n" + ("\n".join(f"v{j} = '{'a' * 120}'" for j in range(90))),
            "relevance_score": 0.9,
        }
        for i in range(14)
    ]
    base_state = {
        "issue_id": 1,
        "issue_number": 99,
        "title": "Fix core bug " + ("X" * 1000),
        "body": huge_body,
        "labels": ["bug"],
        "author": "alice",
        "retrieval_hop_count": 1,
        "evidence": huge_evidence,
        "understanding": {
            "problem_description": "Long description " * 400,
            "error_type": "ValueError",
            "error_message": "Bad value " * 300,
            "actual_behavior": "Fails " * 400,
            "expected_behavior": "Succeeds " * 400,
        },
        "root_cause": {
            "failure_mechanism": "Mechanism " * 500,
            "supporting_citations": [{"file_path": "pkg/mod.py", "line_start": 1, "line_end": 5}],
        },
        "solution": {
            "recommended_solution": "Fix",
            "target_files": ["pkg/mod.py"],
            "implementation_steps": ["Step " + ("Z" * 1000) for _ in range(6)],
        },
        "patch": {
            "target_file": "pkg/mod.py",
            "target_files": ["pkg/mod.py"],
            "unified_diff": "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,2 +1,2 @@\n-def f():\n+def f():\n" + ("# diff\n" * 1000),
        },
        "patch_validation": {"is_valid": False, "error_message": "Err " * 600},
        "node_provenance": {},
        "provider_info": {},
        "execution_mode": "mock",
    }

    for fail_first in (False, True):
        llm = RecordingLLMService(fail_first=fail_first)
        await understand_issue_node(dict(base_state), llm)
        await analyze_evidence_node(dict(base_state), llm)
        await root_cause_investigation_node(dict(base_state), llm)
        await generate_solution_node(dict(base_state), llm)
        await generate_patch_node(dict(base_state), llm)
        await correct_patch_node(dict(base_state), llm)

        assert len(llm.calls) >= 6
        for call in llm.calls:
            assert call["total_chars"] <= EFFECTIVE_MAX_REQUEST_CHARS
            assert call["total_chars"] < 20000


@pytest.mark.asyncio
async def test_llm_service_request_size_exceeded_short_circuits_immediately():
    svc = LLMService()
    svc.primary_provider = "ollama"
    svc.fallback_provider = "gemini"
    svc.ollama_enabled = True
    svc.gemini_api_key = "fake-key-for-unit-test"
    svc.max_retries = 2
    svc._call_ollama = AsyncMock()
    svc._call_gemini = AsyncMock()

    with pytest.raises(LLMServiceError) as exc_info:
        await svc.generate(prompt="x" * 19500, system_prompt="s" * 600)

    assert "request_size_exceeded" in str(exc_info.value) or "exceeds" in str(exc_info.value).lower()
    assert svc._call_ollama.await_count == 0
    assert svc._call_gemini.await_count == 0


@pytest.mark.asyncio
async def test_initial_code_retrieval_ranks_semantic_bug_chunk_above_import_header(isolated_db):
    repo = Repository(
        id=1,
        github_repo_id=1001,
        full_name="encode/httpx",
        name="httpx",
        owner="encode",
        html_url="https://github.com/encode/httpx",
    )
    isolated_db.add(repo)
    isolated_db.commit()

    # Chunk 1: L1-60 pure imports (would previously starve later chunks)
    isolated_db.add(CodeChunk(
        repository_id=1,
        source_type="code",
        file_path="httpx/_client.py",
        start_line=1,
        end_line=60,
        chunk_hash="hash_1",
        language="python",
        content="from __future__ import annotations\nimport typing\nfrom ._models import URL\nfrom ._types import TimeoutTypes\n",
    ))
    # Chunks 2-5: intermediate helpers without the bug symbol
    for idx in range(2, 6):
        isolated_db.add(CodeChunk(
            repository_id=1,
            source_type="code",
            file_path="httpx/_client.py",
            start_line=idx * 60,
            end_line=idx * 60 + 50,
            chunk_hash=f"hash_{idx}",
            language="python",
            content=f"def helper_{idx}(self):\n    return {idx}\n",
        ))
    # Chunk 6: actual build_request implementation containing bug symbols
    isolated_db.add(CodeChunk(
        repository_id=1,
        source_type="code",
        file_path="httpx/_client.py",
        start_line=410,
        end_line=460,
        chunk_hash="hash_6",
        language="python",
        content="def build_request(self, method: str, url: URLTypes, *, extensions: dict | None = None):\n    return Request(method, url, extensions=extensions)\n",
    ))
    isolated_db.commit()

    class MockRAG:
        async def retrieve_evidence(self, **kwargs):
            return [
                {
                    "id": 999,
                    "file_path": ".github/workflows/test.yml",
                    "start_line": 1,
                    "end_line": 30,
                    "language": "yaml",
                    "repository_id": 1,
                    "content": "name: test build_request workflow",
                    "relevance_score": 0.90,
                }
            ]

    state = {
        "repository_id": 1,
        "repository_full_name": "encode/httpx",
        "title": "Client.build_request drops timeout extension in httpx/_client.py",
        "body": "Look at httpx/_client.py build_request()",
        "understanding": {
            "problem_description": "build_request ignores extension",
            "technical_terms": ["build_request", "extensions"],
            "suspected_components": ["httpx/_client.py"],
        },
    }
    res = await initial_code_retrieval_node(state, isolated_db, MockRAG())
    ev = res["evidence"]

    httpx_chunks = [c for c in ev if c["file_path"] == "httpx/_client.py"]
    assert httpx_chunks, "Expected httpx/_client.py chunks in evidence"
    assert httpx_chunks[0]["start_line"] == 410  # Bug implementation beats L1 imports
    # Workflow .yml should be demoted below actual source code
    yml_indices = [i for i, c in enumerate(ev) if c["file_path"].endswith(".yml")]
    if yml_indices:
        assert yml_indices[0] > 0


@pytest.mark.asyncio
async def test_multi_hop_retrieval_counts_zero_new_chunks_and_stops_loop():
    existing = [
        {"file_path": "a.py", "start_line": 1, "end_line": 10, "content": "def a(): pass", "relevance_score": 0.9}
    ]

    class DuplicateRAG:
        async def retrieve_evidence(self, **kwargs):
            return [
                {"file_path": "a.py", "start_line": 1, "end_line": 10, "content": "def a(): pass", "relevance_score": 0.8}
            ]

    state = {
        "repository_id": 1,
        "repository_full_name": "org/repo",
        "evidence": existing,
        "retrieval_history": ["init"],
        "retrieval_hop_count": 1,
        "evidence_analysis": {
            "is_sufficient": False,
            "recommended_next_queries": ["find b"],
            "suspected_callees_or_dependencies": [],
        },
    }
    out = await multi_hop_retrieval_node(state, db=None, rag_service=DuplicateRAG())
    assert out["new_chunks_retrieved_in_last_hop"] == 0
    assert out["retrieval_hop_count"] == 2

    route = route_after_evidence_analysis({
        **state,
        **out,
        "evidence_analysis": {"is_sufficient": False, "recommended_next_queries": ["another query"]},
    })
    assert route == "investigate_root_cause"


@pytest.mark.asyncio
async def test_patch_nodes_wire_github_baseline_and_reject_truncated_tree():
    full_file_lines = [f"line_{i} = {i}" for i in range(1, 51)]
    full_file_lines[41] = "def buggy():"
    full_file_lines[42] = "    return 0"
    full_bytes = ("\n".join(full_file_lines) + "\n").encode("utf-8")
    blob_sha = compute_git_blob_sha(full_bytes)

    class FakeGitHubClient:
        def __init__(self, truncated: bool = False):
            self.truncated = truncated
            self.fetched_paths: list[str] = []

        async def get_repository_tree_with_metadata(self, owner: str, repo: str, default_branch: str = "main"):
            return {
                "truncated": self.truncated,
                "sha": "abc123commit",
                "tree": [{"path": "src/app.py", "sha": blob_sha}],
            }

        async def get_file_content_bytes(self, owner: str, repo: str, path: str, ref: str = "HEAD"):
            self.fetched_paths.append(path)
            return full_bytes, None

    diff_ok = (
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -42,2 +42,2 @@\n"
        " def buggy():\n"
        "-    return 0\n"
        "+    return 1\n"
    )
    llm_ok = RecordingLLMService()
    # Patch diff returned by LLM targets L42
    async def custom_generate(prompt, system_prompt=None, **kwargs):
        llm_ok.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        payload = {
            "can_safely_patch": True,
            "target_file": "src/app.py",
            "unified_diff": diff_ok,
            "patch_explanation": "Fix return value",
        }
        return LLMResponse(
            content=json.dumps(payload),
            provider="gemini",
            model="gemini-3.5-flash-lite",
            latency_seconds=0.05,
            parsed_json=payload,
            attempts=[ProviderAttempt(provider="gemini", model="gemini-3.5-flash-lite", attempt_number=1, status="ai_generated")],
        )
    llm_ok.generate = custom_generate

    base_state = {
        "repository_full_name": "org/repo",
        "execution_mode": "live",
        "evidence": [{"file_path": "src/app.py", "start_line": 1, "end_line": 10, "content": "\n".join(full_file_lines[:10])}],
        "root_cause": {"supporting_citations": [{"file_path": "src/app.py", "line_start": 42, "line_end": 43}]},
        "solution": {"target_files": ["src/app.py"], "implementation_steps": ["1. Return 1 in buggy()"]},
        "node_provenance": {},
        "provider_info": {},
    }

    gh_ok = FakeGitHubClient(truncated=False)
    gen_res = await generate_patch_node(dict(base_state), llm_ok, github_client=gh_ok)
    assert "42 | def buggy():" in llm_ok.calls[0]["prompt"]
    assert gen_res["patch"]["can_safely_patch"] is True
    assert "src/app.py" in gen_res["target_baselines"]

    val_res = await validate_patch_node({**base_state, **gen_res}, github_client=gh_ok)
    assert val_res["patch_validation"]["is_valid"] is True
    assert val_res["patch_validation"]["in_memory_applied"] is True

    # Truncated tree must suppress/reject patch verification
    gh_trunc = FakeGitHubClient(truncated=True)
    trunc_gen = await generate_patch_node(dict(base_state), llm_ok, github_client=gh_trunc)
    assert trunc_gen["patch"]["can_safely_patch"] is False
    assert trunc_gen["patch"]["unified_diff"] is None


@pytest.mark.asyncio
async def test_finalize_output_suppresses_rejected_patch_even_when_can_safely_patch_true(isolated_db):
    repo = Repository(
        id=2,
        github_repo_id=2002,
        full_name="org/demo",
        name="demo",
        owner="org",
        html_url="https://github.com/org/demo",
    )
    isolated_db.add(repo)
    issue = Issue(
        id=10,
        repository_id=2,
        github_issue_id=9001,
        issue_number=55,
        title="Patch validation block check",
        body="Body",
        html_url="https://github.com/org/demo/issues/55",
        labels=[],
        state="open",
    )
    isolated_db.add(issue)
    isolated_db.commit()

    state = {
        "issue_id": 10,
        "repository_id": 2,
        "issue_number": 55,
        "title": "Patch validation block check",
        "body": "Body",
        "understanding": {"problem_description": "Fail"},
        "evidence": [{"file_path": "pkg/a.py", "repository_id": 2, "start_line": 1, "end_line": 5, "content": "x = 1"}],
        "evidence_validation": {"is_sufficient": True, "confirmed_citations": [{"file_path": "pkg/a.py"}], "ungrounded_citations": []},
        "root_cause": {"category": "bug", "priority": "P2_MEDIUM", "failure_mechanism": "Bad", "priority_rationale": "Impact"},
        "solution": {"implementation_steps": ["Fix"]},
        "patch": {
            "can_safely_patch": True,
            "target_file": "pkg/a.py",
            "target_files": ["pkg/a.py"],
            "unified_diff": "--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,1 +1,1 @@\n-bad\n+good\n",
            "patch_explanation": "Unapplied bad diff",
        },
        "patch_validation": {
            "is_valid": False,
            "error_message": "Context mismatch on baseline",
            "hunk_structure_valid": False,
            "file_path_valid": True,
            "syntax_valid": False,
            "in_memory_applied": False,
            "language": "python",
            "target_files": ["pkg/a.py"],
        },
        "test_plan": {"test_framework": "pytest"},
        "node_provenance": {"root_cause": "ai", "solution": "ai"},
        "provider_info": {"steps": {}},
    }

    res = await finalize_output_node(state, isolated_db)
    fa = res["final_analysis"]
    assert fa["proposed_code_patch"] is None
    assert fa["fix_target_file"] is None
    assert any("withheld after failing strict validation" in a for a in fa["assumptions"])


# ==============================================================================
# Sprint B Correctness & Provider Reliability Tests
# ==============================================================================

def test_gemini_default_model_in_config_and_override():
    from app.config import Settings
    default_cfg = Settings(_env_file=None)
    assert default_cfg.GEMINI_MODEL == "gemini-3.5-flash-lite"

    svc_override = LLMService(gemini_model="gemini-3.1-flash-lite")
    assert svc_override.gemini_model == "gemini-3.1-flash-lite"


def test_extract_json_repairs_unquoted_keys_preserving_urls():
    from app.services.llm_service import extract_json_from_text

    malformed = (
        '```json\n'
        '{\n'
        '  type: "missing_diagnostic_info",\n'
        '  url: "https://github.com/encode/httpx/issues/1",\n'
        '  items: ["a", "b",],\n'
        '}\n'
        '```'
    )
    parsed = extract_json_from_text(malformed)
    assert parsed is not None
    assert parsed["type"] == "missing_diagnostic_info"
    assert parsed["url"] == "https://github.com/encode/httpx/issues/1"
    assert parsed["items"] == ["a", "b"]


def test_error_categorization_covers_503_and_retry_delay():
    from app.services.llm_service import _extract_retry_delay_seconds, categorize_and_sanitize_error

    _, cat_503 = categorize_and_sanitize_error(RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand."))
    assert cat_503 == "service_unavailable"

    _, cat_429 = categorize_and_sanitize_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert cat_429 == "rate_limit"

    assert _extract_retry_delay_seconds("{'retryDelay': '14s'}") == 14.0
    assert _extract_retry_delay_seconds("Please retry in 99.5s.") == 30.0  # bounded cap


@pytest.mark.asyncio
async def test_gemini_primary_success_and_permanent_error_no_ollama_none():
    svc = LLMService(
        primary_provider="gemini",
        fallback_provider="none",
        gemini_api_key="fake-key",
        gemini_model="gemini-3.5-flash-lite",
        max_retries=2,
    )

    async def fake_gemini_ok(prompt, system_prompt=None, temperature=0.1, format=None):
        svc._last_call_usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
        return '{"ok": true}'

    svc._call_gemini = fake_gemini_ok
    resp = await svc.generate(prompt="hello", response_format="json")
    assert resp.provider == "gemini"
    assert resp.fallback_used is False
    assert resp.provider_failover is False
    assert resp.total_tokens == 150

    calls = 0

    async def fake_gemini_404(prompt, system_prompt=None, temperature=0.1, format=None):
        nonlocal calls
        calls += 1
        raise RuntimeError("404 NOT_FOUND: models/gemini-bad is not found for API version v1beta")

    svc._call_gemini = fake_gemini_404
    with pytest.raises(LLMServiceError) as exc_info:
        await svc.generate(prompt="hello")

    # Permanent 404 model_not_found must not retry 3 times and must not print "Ollama Error: None"
    assert calls == 1
    assert "Ollama Error: None" not in str(exc_info.value)
    assert "Primary provider (Gemini/gemini-3.5-flash-lite) failed" in str(exc_info.value)


@pytest.mark.asyncio
async def test_ungrounded_handler_clears_affected_components_and_strip_placeholders(isolated_db):
    from app.agents.issue_solver.nodes import insufficient_evidence_handler_node

    repo = Repository(
        id=3,
        github_repo_id=3003,
        full_name="org/ungrounded",
        name="ungrounded",
        owner="org",
        html_url="https://github.com/org/ungrounded",
    )
    isolated_db.add(repo)
    issue = Issue(
        id=11,
        repository_id=3,
        github_issue_id=9002,
        issue_number=12,
        title="Ambiguous question",
        body="How does this work?",
        html_url="https://github.com/org/ungrounded/issues/12",
        labels=[],
        state="open",
    )
    isolated_db.add(issue)
    isolated_db.commit()

    # Check placeholder stripping & null problem_description handling in understand_issue_node
    class PlaceholderLLM:
        async def generate(self, **kwargs):
            payload = {
                "problem_description": None,
                "expected_behavior": None,
                "suspected_components": ["path/to/suspected_file.py", "pkg/real.py"],
                "technical_terms": ["function_name", "real_sym"],
            }
            return LLMResponse(
                content=json.dumps(payload),
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.1,
                parsed_json=payload,
                attempts=[ProviderAttempt(provider="gemini", model="gemini-3.5-flash-lite", attempt_number=1, status="success")],
            )

    u_out = await understand_issue_node({"title": "Ambiguous question", "body": ""}, PlaceholderLLM())
    assert u_out["understanding"]["problem_description"] == "Ambiguous question"
    assert u_out["understanding"]["suspected_components"] == ["pkg/real.py"]
    assert u_out["understanding"]["technical_terms"] == ["real_sym"]

    # Check insufficient_evidence_handler_node -> finalize_output_node clears affected_components
    handler_out = await insufficient_evidence_handler_node({"node_provenance": {}, "provider_info": {}})
    assert handler_out["suppress_ungrounded_components"] is True

    final = await finalize_output_node(
        {
            "issue_id": 11,
            "repository_id": 3,
            "issue_number": 12,
            "title": "Ambiguous question",
            "body": "How does this work?",
            "understanding": u_out["understanding"],
            "evidence": [{"file_path": "unrelated.py", "repository_id": 3, "start_line": 1, "end_line": 5, "content": "x = 1"}],
            "evidence_validation": {"is_sufficient": False, "confirmed_citations": [], "ungrounded_citations": []},
            "root_cause": {"category": "question", "priority": "P3_LOW", "failure_mechanism": "Insufficient evidence"},
            **handler_out,
        },
        isolated_db,
    )
    assert final["final_analysis"]["affected_components"] == []


@pytest.mark.asyncio
async def test_generate_tests_node_detects_non_python_language():
    from app.agents.issue_solver.nodes import generate_tests_node

    llm = RecordingLLMService()
    res = await generate_tests_node(
        {
            "title": "Fix panic in cmd/server.go",
            "understanding": {"problem_description": "Nil pointer panic"},
            "root_cause": {"failure_mechanism": "Missing nil check"},
            "patch": {"target_file": "cmd/server.go", "target_files": ["cmd/server.go"], "patch_explanation": "Check nil"},
            "evidence": [{"file_path": "cmd/server.go", "content": "package main"}],
            "node_provenance": {},
            "provider_info": {},
        },
        llm,
    )
    assert "go test" in llm.calls[0]["prompt"]
    assert "Go" in llm.calls[0]["prompt"]
