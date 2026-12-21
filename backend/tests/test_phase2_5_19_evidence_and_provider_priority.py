import hashlib
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.issue_solver.nodes import (
    _align_chunks_to_historical_commit,
    _format_evidence_context,
    compile_telemetry_summary,
    extract_stack_trace_signals,
    extract_targeted_search_targets,
    finalize_output_node,
    initial_code_retrieval_node,
    insufficient_evidence_handler_node,
    root_cause_investigation_node,
    understand_issue_node,
)
from app.agents.issue_solver.patch_validator import compute_git_blob_sha
from app.config import Settings
from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.services.llm_service import LLMResponse, LLMService, LLMServiceError, ProviderAttempt
from app.services.rag_service import deduplicate_evidence_chunks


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


class _StubRAGService:
    """Stub semantic/FTS service returning noise chunks so targeted retrieval behavior is isolated."""

    def __init__(self, extra_chunks=None):
        self.extra_chunks = extra_chunks or []

    async def retrieve_evidence(self, **kwargs):
        return list(self.extra_chunks)


def _seed_flask_6071_repo(db):
    repo = Repository(
        github_repo_id=596892,
        full_name="pallets/flask",
        owner="pallets",
        name="flask",
        html_url="https://github.com/pallets/flask",
    )
    db.add(repo)
    db.flush()

    raw_chunks = [
        (
            "examples/tutorial/tests/conftest.py",
            1,
            60,
            "import pytest\nfrom flaskr import create_app\n@pytest.fixture\ndef app():\n    yield create_app()\n",
        ),
        (
            "tests/conftest.py",
            1,
            60,
            "import _pytest.monkeypatch\nimport pytest\n@pytest.fixture(autouse=True)\ndef _patch_environ(monkeypatch):\n    orig = _pytest.monkeypatch.notset\n",
        ),
        (
            "tests/test_cli.py",
            360,
            410,
            "def test_dotenv_not_loaded_twice(runner, monkeypatch):\n    monkeypatch.setitem(os.environ, 'FLASK_RUN_FROM_CLI', 'true')\n    result = runner.invoke(cli, ['run'])\n",
        ),
        (
            "tests/test_async.py",
            1,
            35,
            "import pytest\nasync def test_async_view(app, client):\n    assert True\n",
        ),
    ]
    for fp, s_ln, e_ln, content in raw_chunks:
        db.add(
            CodeChunk(
                repository_id=repo.id,
                file_path=fp,
                language="python",
                start_line=s_ln,
                end_line=e_ln,
                chunk_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                content=content,
            )
        )

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=1006071,
        issue_number=6071,
        title="pytest 9.1 removes _pytest.monkeypatch.notset breaking tests/conftest.py",
        body=(
            "Running pytest 9.1 fails in test_cli:\n"
            "Traceback:\n"
            '  File "tests/test_cli.py", line 390, in test_dotenv\n'
            '  File "tests/conftest.py", line 21, in _patch_environ\n'
            "    orig = _pytest.monkeypatch.notset\n"
            "AttributeError: module '_pytest.monkeypatch' has no attribute 'notset'\n"
        ),
        state="open",
        labels=[],
        html_url="https://github.com/pallets/flask/issues/6071",
    )
    db.add(issue)
    db.commit()
    db.refresh(repo)
    db.refresh(issue)
    return repo, issue


def test_deduplicate_evidence_chunks_prioritizes_relevance_over_insertion_order():
    distractors = [
        {
            "file_path": f"examples/tutorial/file_{i}.py",
            "start_line": 1,
            "end_line": 20,
            "content": f"# example distractor {i}",
            "relevance_score": 0.40 - i * 0.01,
            "metadata": {},
        }
        for i in range(11)
    ]
    late_exact = {
        "file_path": "tests/conftest.py",
        "start_line": 1,
        "end_line": 60,
        "content": "orig = _pytest.monkeypatch.notset",
        "relevance_score": 0.995,
        "metadata": {"exact_path_match": True, "commit_sha": "8285adf5"},
    }
    late_stack = {
        "file_path": "tests/test_cli.py",
        "start_line": 360,
        "end_line": 410,
        "content": "def test_dotenv_not_loaded_twice(): pass",
        "relevance_score": 0.96,
        "metadata": {"stack_trace_match": True},
    }

    selected = deduplicate_evidence_chunks(distractors + [late_exact, late_stack], limit=12)
    paths = [c["file_path"] for c in selected]
    assert len(selected) == 12
    assert paths[0] == "tests/test_cli.py"
    assert paths[1] == "tests/conftest.py"


def test_deduplicate_evidence_chunks_normalizes_paths_and_breaks_ties_deterministically():
    win_chunk = {
        "file_path": "tests\\conftest.py",
        "start_line": 1,
        "end_line": 60,
        "content": "orig = _pytest.monkeypatch.notset",
        "relevance_score": 0.95,
        "metadata": {"exact_path_match": True},
    }
    posix_dup = {
        "file_path": "tests/conftest.py",
        "start_line": 1,
        "end_line": 60,
        "content": "orig = _pytest.monkeypatch.notset",
        "relevance_score": 0.95,
        "metadata": {"exact_path_match": True},
    }
    other = {
        "file_path": "src/flask/cli.py",
        "start_line": 10,
        "end_line": 30,
        "content": "def run(): pass",
        "relevance_score": 0.80,
        "metadata": {},
    }

    deduped_a = deduplicate_evidence_chunks([other, win_chunk, posix_dup], limit=10)
    deduped_b = deduplicate_evidence_chunks([other, win_chunk, posix_dup], limit=10)
    assert len(deduped_a) == 2
    assert deduped_a == deduped_b
    assert deduped_a[0]["file_path"] == "tests\\conftest.py"


def test_format_evidence_context_prioritizes_critical_evidence_and_logs_exclusions():
    chunks = [
        {
            "file_path": f"examples/noise_{i}.py",
            "start_line": 1,
            "end_line": 50,
            "content": ("noise_line = 'x' * 50\n" * 20),
            "relevance_score": 0.35,
            "source_type": "code",
            "matched_terms": ["noise"],
            "metadata": {},
        }
        for i in range(11)
    ]
    critical = {
        "file_path": "tests/conftest.py",
        "start_line": 1,
        "end_line": 60,
        "content": "import _pytest.monkeypatch\norig = _pytest.monkeypatch.notset\n",
        "relevance_score": 0.995,
        "source_type": "code",
        "matched_terms": ["monkeypatch", "notset"],
        "metadata": {
            "exact_path_match": True,
            "stack_trace_match": True,
            "commit_sha": "8285adf5",
        },
    }
    excluded = []
    formatted = _format_evidence_context(
        chunks + [critical],
        max_total_chars=3000,
        max_chars_per_chunk=900,
        excluded_out=excluded,
    )

    assert len(formatted) <= 3000
    assert "[1] tests/conftest.py (L1-L60):" in formatted
    assert "_pytest.monkeypatch.notset" in formatted
    assert len(excluded) >= 1
    assert any(item["reason"] in ("global_context_budget_exhausted", "per_file_budget_reached") for item in excluded)


@pytest.mark.asyncio
async def test_initial_retrieval_prefers_exact_path_and_stack_trace_for_flask_6071(isolated_db):
    repo, issue = _seed_flask_6071_repo(isolated_db)
    rag_stub = _StubRAGService(
        extra_chunks=[
            {
                "file_path": "examples/tutorial/tests/conftest.py",
                "start_line": 1,
                "end_line": 60,
                "content": "import pytest\n",
                "relevance_score": 0.90,
                "source_type": "code",
                "matched_terms": ["conftest.py"],
                "metadata": {},
            }
        ]
    )
    state = {
        "repository_id": repo.id,
        "repository_full_name": repo.full_name,
        "issue_number": issue.issue_number,
        "title": issue.title,
        "body": issue.body,
        "understanding": {
            "technical_terms": ["_pytest.monkeypatch.notset", "monkeypatch", "notset"],
            "suspected_components": ["tests/conftest.py", "tests/test_cli.py"],
            "error_type": "AttributeError",
            "stack_trace": issue.body,
            "has_stack_trace": True,
        },
        "target_commit_sha": None,
        "github_token": None,
        "evidence": [],
    }

    out = await initial_code_retrieval_node(state, isolated_db, rag_stub, github_client=None)
    evidence = out["evidence"]
    paths = [c["file_path"] for c in evidence]

    assert "tests/conftest.py" in paths
    assert "tests/test_cli.py" in paths
    assert paths.index("tests/conftest.py") < paths.index("examples/tutorial/tests/conftest.py")

    # End-to-end check into _format_evidence_context with tight budget
    formatted = _format_evidence_context(evidence, max_total_chars=12000)
    assert "tests/conftest.py (L1-L60)" in formatted
    assert "_pytest.monkeypatch.notset" in formatted
    assert "tests/test_cli.py (L360-L410)" in formatted


@pytest.mark.asyncio
async def test_align_chunks_to_historical_commit_prefers_exact_tree_match_and_preserves_metadata():
    root_bytes = b"import _pytest.monkeypatch\norig = _pytest.monkeypatch.notset\n"
    example_bytes = b"from flaskr import create_app\n"
    github_client = MagicMock()
    github_client.get_repository_tree_with_metadata = AsyncMock(
        return_value={
            "truncated": False,
            "tree": [
                {"type": "blob", "path": "examples/tutorial/tests/conftest.py", "sha": compute_git_blob_sha(example_bytes)},
                {"type": "blob", "path": "tests/conftest.py", "sha": compute_git_blob_sha(root_bytes)},
            ],
        }
    )

    async def _fake_get_bytes(owner, repo, path, ref=None):
        if path == "tests/conftest.py":
            return (root_bytes, None)
        return (example_bytes, None)

    github_client.get_file_content_bytes = AsyncMock(side_effect=_fake_get_bytes)

    state = {
        "repository_full_name": "pallets/flask",
        "baseline_commit_sha": "8285adf5",
        "baseline_resolution": {"commit_sha": "8285adf5", "strict_historical": True, "source": "historical_commit"},
        "target_baselines": {},
    }
    chunks, baselines = await _align_chunks_to_historical_commit(
        collected_chunks=[],
        candidate_paths=["tests/conftest.py"],
        state=state,
        github_client=github_client,
        candidate_symbols=["notset"],
        terms=["monkeypatch"],
        query_context="monkeypatch.notset tests/conftest.py",
        stack_trace_lines={"tests/conftest.py": [2]},
    )

    root_chunks = [c for c in chunks if c["file_path"] == "tests/conftest.py"]
    assert root_chunks
    meta = root_chunks[0]["metadata"]
    assert meta["exact_path_match"] is True
    assert meta["stack_trace_match"] is True
    assert meta["commit_sha"] == "8285adf5"
    assert "tests/conftest.py" in baselines


def test_stack_trace_extraction_captures_files_lines_and_attributes():
    tb = (
        '  File "tests/test_cli.py", line 390, in test_dotenv\n'
        '  File "tests/conftest.py", line 21, in _patch_environ\n'
        "    orig = _pytest.monkeypatch.notset\n"
        "AttributeError: module '_pytest.monkeypatch' has no attribute 'notset'\n"
    )
    signals = extract_stack_trace_signals(tb)
    assert "tests/test_cli.py" in signals["file_lines"]
    assert "tests/conftest.py" in signals["file_lines"]
    assert signals["file_lines"]["tests/conftest.py"] == [21]
    assert "notset" in signals["imported_symbols"]
    assert "AttributeError" in signals["exceptions"]
    paths, syms = extract_targeted_search_targets("pytest 9.1 error", tb, ["notset"], [])
    assert paths[0] in ("tests/test_cli.py", "tests/conftest.py")
    assert set(["tests/test_cli.py", "tests/conftest.py"]).issubset(set(paths))
    assert "notset" in syms


def test_config_defaults_use_gemini_first_and_ollama_fallback(monkeypatch):
    for key in ("LLM_PRIMARY_PROVIDER", "LLM_FALLBACK_PROVIDER", "GEMINI_MODEL", "OLLAMA_MODEL"):
        monkeypatch.delenv(key, raising=False)
    s = Settings(_env_file=None)
    assert s.LLM_PRIMARY_PROVIDER == "gemini"
    assert s.LLM_FALLBACK_PROVIDER == "ollama"
    assert s.GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert s.OLLAMA_MODEL == "llama3.2"


@pytest.mark.asyncio
async def test_llm_service_gemini_primary_succeeds_without_invoking_ollama(monkeypatch):
    monkeypatch.setattr("app.services.llm_service.settings.LLM_PRIMARY_PROVIDER", "gemini")
    monkeypatch.setattr("app.services.llm_service.settings.LLM_FALLBACK_PROVIDER", "ollama")
    monkeypatch.setattr("app.services.llm_service.settings.GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr("app.services.llm_service.settings.OLLAMA_MODEL", "llama3.2")
    monkeypatch.setattr("app.services.llm_service.settings.GEMINI_API_KEY", "dummy-key-for-unit-test")

    svc = LLMService()

    async def _gemini_ok(**kwargs):
        svc._last_call_usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return '{"ok": true}'

    gemini_mock = AsyncMock(side_effect=_gemini_ok)
    ollama_mock = AsyncMock()
    monkeypatch.setattr(svc, "_call_gemini", gemini_mock)
    monkeypatch.setattr(svc, "_call_ollama", ollama_mock)

    resp = await svc.generate(prompt="hello", response_format="json", trace_id="trace_gemini_ok")
    assert resp.provider == "gemini"
    assert resp.model == "gemini-3.5-flash-lite"
    assert resp.provider_failover is False
    assert resp.fallback_used is False
    assert gemini_mock.await_count == 1
    assert ollama_mock.await_count == 0


@pytest.mark.asyncio
async def test_llm_service_failover_to_ollama_and_trace_circuit_breaker(monkeypatch):
    monkeypatch.setattr("app.services.llm_service.settings.LLM_PRIMARY_PROVIDER", "gemini")
    monkeypatch.setattr("app.services.llm_service.settings.LLM_FALLBACK_PROVIDER", "ollama")
    monkeypatch.setattr("app.services.llm_service.settings.GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr("app.services.llm_service.settings.OLLAMA_MODEL", "llama3.2")
    monkeypatch.setattr("app.services.llm_service.settings.GEMINI_API_KEY", "dummy-key-for-unit-test")

    svc = LLMService()
    gemini_fail_count = 0

    async def _gemini_404(**kwargs):
        nonlocal gemini_fail_count
        gemini_fail_count += 1
        raise RuntimeError("404 NOT_FOUND: models/gemini-3.5-flash-lite is not found")

    async def _ollama_ok(**kwargs):
        svc._last_call_usage = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
        return '{"ok": true}'

    monkeypatch.setattr(svc, "_call_gemini", _gemini_404)
    monkeypatch.setattr(svc, "_call_ollama", _ollama_ok)

    trace_id = "trace_cb_404"
    resp1 = await svc.generate(prompt="step 1", response_format="json", trace_id=trace_id)
    assert resp1.provider == "ollama"
    assert resp1.model == "llama3.2"
    assert resp1.provider_failover is True
    assert resp1.fallback_used is True
    assert gemini_fail_count == 1

    # Second call in the same investigation trace should short-circuit Gemini via circuit breaker
    resp2 = await svc.generate(prompt="step 2", response_format="json", trace_id=trace_id)
    assert resp2.provider == "ollama"
    assert resp2.provider_failover is True
    assert gemini_fail_count == 1
    assert resp2.attempts[0].provider == "gemini"
    assert resp2.attempts[0].error_category == "circuit_open"


@pytest.mark.asyncio
async def test_nodes_avoid_duplicate_retry_on_exhausted_llm_error_and_retry_malformed_json():
    class _ExhaustedLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            raise LLMServiceError(
                "All LLM providers failed",
                attempts=[
                    ProviderAttempt(
                        provider="gemini",
                        model="gemini-3.5-flash-lite",
                        attempt_number=1,
                        status="failed",
                        error="Connection failed",
                        error_category="connection_failure",
                    )
                ],
            )

    exhausted = _ExhaustedLLM()
    out1 = await understand_issue_node(
        {
            "issue_number": 6071,
            "title": "pytest 9.1 error",
            "body": "AttributeError: notset",
            "trace_id": "t_no_dup",
            "node_provenance": {},
            "provider_info": {},
        },
        exhausted,
    )
    assert exhausted.calls == 1
    assert out1["node_provenance"]["understand_issue"] == "fallback"

    # Malformed JSON triggers exactly 1 bounded JSON repair retry
    class _MalformedThenValidLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    content="not-json",
                    parsed_json=None,
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    provider_failover=False,
                    fallback_used=False,
                    latency_seconds=0.1,
                    attempts=[],
                )
            return LLMResponse(
                content='{"category":"bug","priority":"P1_HIGH","priority_rationale":"Breaks suite","confidence":0.9,"failure_mechanism":"Removed attribute","supporting_citations":[]}',
                parsed_json={
                    "category": "bug",
                    "priority": "P1_HIGH",
                    "priority_rationale": "Breaks suite",
                    "confidence": 0.9,
                    "failure_mechanism": "Removed attribute",
                    "supporting_citations": [],
                },
                provider="gemini",
                model="gemini-3.5-flash-lite",
                provider_failover=False,
                fallback_used=False,
                latency_seconds=0.1,
                attempts=[],
            )

    repair_llm = _MalformedThenValidLLM()
    out2 = await root_cause_investigation_node(
        {
            "issue_number": 6071,
            "title": "pytest 9.1 error",
            "body": "AttributeError: notset",
            "understanding": {},
            "evidence": [],
            "evidence_analysis": {},
            "trace_id": "t_json_repair",
            "node_provenance": {},
            "provider_info": {},
        },
        repair_llm,
    )
    assert repair_llm.calls == 2
    assert out2["node_provenance"]["root_cause"] == "ai"


def test_compile_telemetry_summary_records_per_artifact_providers():
    provider_info = {
        "steps": {
            "investigate_root_cause": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 1,
            },
            "generate_solution": {
                "status": "ai_generated",
                "provider": "ollama",
                "model": "llama3.2",
                "provider_failover": True,
                "fallback_used": True,
                "logical_calls": 1,
                "provider_attempts": 2,
            },
            "generate_patch": {
                "status": "ai_generated",
                "provider": "ollama",
                "model": "llama3.2",
                "provider_failover": True,
                "fallback_used": True,
                "logical_calls": 1,
                "provider_attempts": 1,
            },
        }
    }
    compiled = compile_telemetry_summary(provider_info, trace_id="trace_mixed")
    summary = compiled["summary"]
    assert summary["llm_provider"] == "mixed"
    assert summary["providers_used"] == ["gemini", "ollama"]
    assert summary["artifact_providers"]["diagnosis"]["provider"] == "gemini"
    assert summary["artifact_providers"]["solution"]["provider"] == "ollama"
    assert summary["artifact_providers"]["patch"]["provider"] == "ollama"


@pytest.mark.asyncio
async def test_insufficient_evidence_suppresses_patch_and_clears_patch_provenance(isolated_db):
    repo, issue = _seed_flask_6071_repo(isolated_db)
    suppressed = await insufficient_evidence_handler_node({"node_provenance": {}, "provider_info": {}})
    assert suppressed["patch"]["unified_diff"] is None
    assert suppressed["patch"]["can_safely_patch"] is False

    finalized = await finalize_output_node(
        {
            "issue_id": issue.id,
            "repository_id": repo.id,
            "issue_number": issue.issue_number,
            "title": issue.title,
            "body": issue.body,
            "understanding": {},
            "root_cause": {
                "category": "bug",
                "priority": "P1_HIGH",
                "confidence": 0.6,
                "failure_mechanism": "Grounded diagnosis only.",
                "priority_rationale": "Test suite fails.",
                "uncertainties": [],
            },
            "solution": {"recommended_solution": "Replace deprecated attribute."},
            "patch": suppressed["patch"],
            "test_plan": suppressed["test_plan"],
            "evidence_validation": {
                "all_citations_grounded": True,
                "confirmed_citations": [],
                "ungrounded_citations": [],
            },
            "patch_validation": {
                "is_valid": False,
                "error_message": "No patch generated",
            },
            "evidence": [],
            "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai", "solution": "rule", "patch": "rule"},
            "provider_info": {
                "steps": {
                    "investigate_root_cause": {
                        "status": "ai_generated",
                        "provider": "gemini",
                        "model": "gemini-3.5-flash-lite",
                    }
                }
            },
            "trace_id": "trace_no_patch",
        },
        isolated_db,
    )
    analysis = finalized["final_analysis"]
    assert analysis["proposed_code_patch"] is None
    assert analysis["provider_info"]["summary"]["artifact_providers"]["diagnosis"]["provider"] == "gemini"
    assert analysis["provider_info"]["summary"]["artifact_providers"]["patch"] is None


@pytest.mark.asyncio
async def test_llm_service_default_trace_does_not_poison_future_calls_and_ttl_expires(monkeypatch):
    monkeypatch.setattr("app.services.llm_service.settings.LLM_PRIMARY_PROVIDER", "gemini")
    monkeypatch.setattr("app.services.llm_service.settings.LLM_FALLBACK_PROVIDER", "ollama")
    monkeypatch.setattr("app.services.llm_service.settings.GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr("app.services.llm_service.settings.OLLAMA_MODEL", "llama3.2")
    monkeypatch.setattr("app.services.llm_service.settings.GEMINI_API_KEY", "dummy-key-for-unit-test")

    svc = LLMService(max_retries=0)
    gemini_calls = 0

    async def _gemini_flaky(**kwargs):
        nonlocal gemini_calls
        gemini_calls += 1
        if gemini_calls == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: transient quota spike")
        return "Gemini recovered response."

    async def _ollama_ok(**kwargs):
        return "Ollama fallback response."

    monkeypatch.setattr(svc, "_call_gemini", _gemini_flaky)
    monkeypatch.setattr(svc, "_call_ollama", _ollama_ok)

    # First call without trace_id fails transiently and falls back to Ollama
    resp1 = await svc.generate(prompt="turn 1", trace_id=None)
    assert resp1.provider == "ollama"
    assert gemini_calls == 1

    # Next call without trace_id must NOT be poisoned by a __default__ circuit breaker
    resp2 = await svc.generate(prompt="turn 2", trace_id=None)
    assert resp2.provider == "gemini"
    assert resp2.content == "Gemini recovered response."
    assert gemini_calls == 2

    # Explicit trace short-circuits within TTL, then recovers once TTL expires
    async def _gemini_fail_then_recover(**kwargs):
        nonlocal gemini_calls
        gemini_calls += 1
        if gemini_calls == 3:
            raise RuntimeError("404 NOT_FOUND: temporary")
        return "Recovered after TTL"

    monkeypatch.setattr(svc, "_call_gemini", _gemini_fail_then_recover)
    resp3 = await svc.generate(prompt="step 1", trace_id="ttl_trace")
    assert resp3.provider == "ollama"
    assert gemini_calls == 3

    resp4 = await svc.generate(prompt="step 2", trace_id="ttl_trace")
    assert resp4.provider == "ollama"
    assert resp4.attempts[0].error_category == "circuit_open"
    assert gemini_calls == 3

    monkeypatch.setattr(svc, "_TRACE_CIRCUIT_TTL_SECONDS", -1.0)
    resp5 = await svc.generate(prompt="step 3", trace_id="ttl_trace")
    assert resp5.provider == "gemini"
    assert resp5.content == "Recovered after TTL"
    assert gemini_calls == 4
