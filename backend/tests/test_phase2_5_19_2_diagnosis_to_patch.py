import hashlib
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.issue_solver.nodes import (
    _build_proposal_from_parsed_patch,
    _score_chunk_for_issue,
    analyze_evidence_node,
    finalize_output_node,
    generate_patch_node,
    generate_tests_node,
    multi_hop_retrieval_node,
)
from app.agents.issue_solver.patch_validator import normalize_unified_diff_newlines
from app.agents.issue_solver.symbol_verifier import (
    build_repository_symbol_index,
    verify_generated_python_test,
    verify_text_symbol_references,
)
from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.services.llm_service import LLMResponse, LLMServiceError, ProviderAttempt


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


class _EmptyRAG:
    async def retrieve_evidence(self, **kwargs):
        return []


def _add_chunk(db, repo_id: int, fp: str, start_ln: int, end_ln: int, content: str):
    db.add(
        CodeChunk(
            repository_id=repo_id,
            file_path=fp,
            language="python",
            start_line=start_ln,
            end_line=end_ln,
            chunk_hash=hashlib.sha256(f"{fp}:{start_ln}:{content}".encode("utf-8")).hexdigest(),
            content=content,
            source_type="code",
        )
    )


def _seed_flask_32_repo(db):
    repo = Repository(
        github_repo_id=596892,
        full_name="pallets/flask",
        owner="pallets",
        name="flask",
        html_url="https://github.com/pallets/flask",
    )
    db.add(repo)
    db.flush()

    _add_chunk(
        db,
        repo.id,
        "src/flask/__init__.py",
        1,
        20,
        (
            "from .app import Flask as Flask\n"
            "from .ctx import has_app_context as has_app_context\n"
            "from .ctx import has_request_context as has_request_context\n"
            "from .globals import current_app as current_app\n"
            "from .globals import g as g\n"
            "from .globals import request as request\n"
            "from .globals import session as session\n"
        ),
    )
    _add_chunk(
        db,
        repo.id,
        "src/flask/globals.py",
        1,
        25,
        (
            "from contextvars import ContextVar\n"
            "from werkzeug.local import LocalProxy\n"
            "_cv_app = ContextVar('flask.app_ctx')\n"
            "g = LocalProxy(_cv_app, 'g')\n"
        ),
    )
    _add_chunk(
        db,
        repo.id,
        "src/flask/ctx.py",
        1,
        60,
        (
            "from __future__ import annotations\n"
            "import warnings\n"
            "from .globals import _cv_app\n"
            "class _AppCtxGlobals:\n"
            '    """\n'
            "    A plain object for storing request and app context data.\n"
            "    This docstring talks about session, request, open_session, push, pop.\n"
            '    """\n'
            "    def get(self, name, default=None):\n"
            "        return self.__dict__.get(name, default)\n"
        ),
    )
    _add_chunk(
        db,
        repo.id,
        "src/flask/ctx.py",
        61,
        259,
        "def helper_in_ctx():\n    return True\n",
    )
    _add_chunk(
        db,
        repo.id,
        "src/flask/ctx.py",
        260,
        340,
        (
            "class AppContext:\n"
            '    """\n'
            "    An app context contains request and session information.\n"
            "    Merged with RequestContext alias.\n"
            '    """\n'
            "    def __init__(self, app, *, request=None, session=None):\n"
            "        self.app = app\n"
            "        self._request = request\n"
            "        self._session = session\n"
            "        self._cv_token = None\n"
            "        self._push_count = 0\n"
        ),
    )
    _add_chunk(
        db,
        repo.id,
        "src/flask/ctx.py",
        341,
        379,
        "def has_request_context():\n    return _cv_app.get(None) is not None\n",
    )
    _add_chunk(
        db,
        repo.id,
        "src/flask/ctx.py",
        380,
        450,
        (
            "    def _get_session(self):\n"
            "        if self._session is None:\n"
            "            si = self.app.session_interface\n"
            "            self._session = si.open_session(self.app, self.request)\n"
            "        return self._session\n"
            "    def push(self) -> None:\n"
            "        self._push_count += 1\n"
            "        if self._cv_token is not None:\n"
            "            return\n"
            "        self._cv_token = _cv_app.set(self)\n"
            "        if self._request is not None:\n"
            "            self._get_session()\n"
        ),
    )
    _add_chunk(
        db,
        repo.id,
        "src/flask/ctx.py",
        451,
        540,
        (
            "    def pop(self, exc=None) -> None:\n"
            "        if self._cv_token is None:\n"
            "            raise RuntimeError('not pushed')\n"
            "        self._push_count -= 1\n"
            "        if self._push_count > 0:\n"
            "            return\n"
            "        _cv_app.reset(self._cv_token)\n"
            "        self._cv_token = None\n"
            "    def __enter__(self):\n"
            "        self.push()\n"
            "        return self\n"
            "    def __exit__(self, exc_type, exc_value, tb):\n"
            "        self.pop(exc_value)\n"
            "def __getattr__(name: str):\n"
            "    if name == 'RequestContext':\n"
            "        warnings.warn(\"'RequestContext' has merged with 'AppContext'. Use 'AppContext' instead.\", DeprecationWarning, stacklevel=2)\n"
            "        return AppContext\n"
            "    raise AttributeError(name)\n"
        ),
    )

    # Create >45 filler chunks in src/flask/app.py so wsgi_app at line 2500 tests past .limit(40)
    for i in range(44):
        s_ln = i * 50 + 1
        _add_chunk(
            db,
            repo.id,
            "src/flask/app.py",
            s_ln,
            s_ln + 49,
            f'"""\nDocstring block {i} mentioning session and request context\n"""\nx_{i} = {i}\n',
        )
    _add_chunk(
        db,
        repo.id,
        "src/flask/app.py",
        2480,
        2530,
        (
            "    def wsgi_app(self, environ, start_response):\n"
            "        ctx = self.request_context(environ)\n"
            "        error = None\n"
            "        try:\n"
            "            ctx.push()\n"
            "        except Exception as e:\n"
            "            error = e\n"
            "        finally:\n"
            "            ctx.pop(error)\n"
        ),
    )

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=619000,
        issue_number=6190,
        title="Request context remains active when open_session() raises during test_request_context() entry",
        body="When SessionInterface.open_session() raises during push() in __enter__(), has_request_context() stays True.",
        state="open",
        labels=[],
        html_url="https://github.com/pallets/flask/issues/6190",
    )
    db.add(issue)
    db.commit()
    db.refresh(repo)
    db.refresh(issue)
    return repo, issue


def test_score_chunk_penalizes_docstrings_for_code_bugs_but_not_doc_queries():
    docstring_heavy = (
        '"""\n'
        "Long documentation explanation about push, pop, open_session, and __enter__.\n"
        "More prose lines explaining test_request_context behavior.\n"
        "Example usage instructions in docstring.\n"
        "Even more docstring lines so executable lines stay low.\n"
        "Line 6\nLine 7\nLine 8\n"
        '"""\n'
        "x = 1\n"
    )
    impl_chunk = (
        "def push(self):\n"
        "    self._push_count += 1\n"
        "    if self._cv_token is not None:\n"
        "        return\n"
        "    self._cv_token = _cv_app.set(self)\n"
        "    try:\n"
        "        self._get_session()\n"
        "    except Exception:\n"
        "        raise\n"
    )
    code_doc_score = _score_chunk_for_issue(
        "src/flask/ctx.py",
        docstring_heavy,
        ["push", "open_session"],
        ["__enter__"],
        "open_session raises in push during __enter__",
    )
    code_impl_score = _score_chunk_for_issue(
        "src/flask/ctx.py",
        impl_chunk,
        ["push", "open_session"],
        ["__enter__"],
        "open_session raises in push during __enter__",
    )
    assert code_impl_score > code_doc_score

    # Documentation queries do NOT receive the docstring penalty
    doc_query_score = _score_chunk_for_issue(
        "src/flask/ctx.py",
        docstring_heavy,
        ["push", "open_session"],
        ["__enter__"],
        "Update documentation docstring for test_request_context",
    )
    assert doc_query_score > code_doc_score


@pytest.mark.asyncio
async def test_multi_hop_retrieval_finds_deep_implementation_past_40_chunks(isolated_db):
    repo, issue = _seed_flask_32_repo(isolated_db)
    state = {
        "repository_id": repo.id,
        "repository_full_name": repo.full_name,
        "title": issue.title,
        "body": issue.body,
        "understanding": {
            "technical_terms": ["open_session", "push", "pop", "__enter__", "_cv_app"],
            "suspected_components": [],
        },
        "evidence_analysis": {
            "recommended_next_queries": ["src/flask/ctx.py", "src/flask/app.py"],
            "suspected_callees_or_dependencies": ["AppContext.push", "wsgi_app"],
        },
        "retrieval_history": [],
        "retrieval_hop_count": 1,
        "evidence": [],
    }
    out = await multi_hop_retrieval_node(state, isolated_db, _EmptyRAG(), github_client=None)
    ctx_ranges = [(c["start_line"], c["end_line"]) for c in out["evidence"] if c["file_path"] == "src/flask/ctx.py"]
    app_ranges = [(c["start_line"], c["end_line"]) for c in out["evidence"] if c["file_path"] == "src/flask/app.py"]

    assert (380, 450) in ctx_ranges or (451, 540) in ctx_ranges
    assert (2480, 2530) in app_ranges


def test_symbol_verifier_catches_stale_flask_api_without_false_positives(isolated_db):
    repo, _ = _seed_flask_32_repo(isolated_db)
    idx = build_repository_symbol_index(db=isolated_db, repository_id=repo.id)

    assert "flask" in idx.top_level_packages
    assert idx.classes["AppContext"].is_complete is True
    assert "RequestContext" in idx.modules["flask.ctx"].deprecated_aliases

    bad_test = (
        "from flask import Flask, RequestContext\n"
        "def test_fail():\n"
        "    return RequestContext._cv.get(None)\n"
    )
    ok_bad, errs_bad = verify_generated_python_test(bad_test, idx)
    assert ok_bad is False
    assert any("RequestContext" in e for e in errs_bad)
    assert any("_cv" in e for e in errs_bad)

    # Dynamic Python behavior (g proxy attributes, dynamic helper classes, third-party imports) passes cleanly
    valid_dynamic_test = (
        "import flask\n"
        "import pytest\n"
        "class DynamicHelper:\n"
        "    pass\n"
        "def test_valid():\n"
        "    flask.g.user = 'ok'\n"
        "    assert not flask.has_request_context()\n"
        "    assert DynamicHelper() is not None\n"
    )
    ok_good, errs_good = verify_generated_python_test(valid_dynamic_test, idx)
    assert ok_good is True
    assert errs_good == []

    notes = verify_text_symbol_references("Wrap RequestContext.__enter__ and check RequestContext._cv.", idx)
    assert any("RequestContext" in n and "AppContext" in n for n in notes)
    assert any("_cv" in n for n in notes)


@pytest.mark.asyncio
async def test_generate_tests_node_repairs_broken_import_and_withholds_unfixable(isolated_db):
    repo, issue = _seed_flask_32_repo(isolated_db)
    base_state = {
        "repository_id": repo.id,
        "title": issue.title,
        "understanding": {"problem_description": "open_session raises in __enter__"},
        "root_cause": {"failure_mechanism": "AppContext.push sets _cv_app before _get_session()", "supporting_citations": []},
        "patch": {"target_file": "src/flask/ctx.py", "target_files": ["src/flask/ctx.py"], "patch_explanation": "Pop with exc"},
        "evidence": [{"file_path": "src/flask/ctx.py", "start_line": 451, "end_line": 540, "content": "def __enter__(self): self.push()"}],
        "node_provenance": {},
        "provider_info": {},
        "trace_id": "t_test_repair",
    }

    # Case 1: Initial broken test is repaired cleanly on bounded retry
    call_count = 0

    class _RepairingLLM:
        async def generate(self, prompt, **kwargs):
            nonlocal call_count
            call_count += 1
            assert "Repository Public API & Symbol Summary:" in prompt
            if call_count == 1:
                code = "from flask import Flask, RequestContext\ndef test_leak(): return RequestContext._cv.get(None)"
            else:
                code = "import flask\ndef test_leak(): assert not flask.has_request_context()"
            return LLMResponse(
                content="{}",
                parsed_json={"test_framework": "pytest", "suggested_test_code": code},
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.05,
                attempts=[],
            )

    res1 = await generate_tests_node(dict(base_state), _RepairingLLM(), db=isolated_db)
    assert call_count == 2
    assert "has_request_context" in (res1["test_plan"]["suggested_test_code"] or "")
    assert res1["node_provenance"]["test_plan"] == "ai"

    # Case 2: Repeated broken test is withheld instead of persisted
    class _StubbornBrokenLLM:
        async def generate(self, prompt, **kwargs):
            return LLMResponse(
                content="{}",
                parsed_json={
                    "test_framework": "pytest",
                    "suggested_test_code": "from flask import RequestContext\ndef test_bad(): return RequestContext._cv",
                },
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.05,
                attempts=[],
            )

    res2 = await generate_tests_node(dict(base_state), _StubbornBrokenLLM(), db=isolated_db)
    assert res2["test_plan"]["suggested_test_code"] is None
    assert res2["node_provenance"]["test_plan"] == "fallback"
    assert res2["test_plan"].get("validation_notes")


def test_raw_patch_diff_is_newline_terminated_for_git_apply():
    raw_without_nl = "--- a/tests/conftest.py\n+++ b/tests/conftest.py\n@@ -1,2 +1,2 @@\n-old\n+new"
    normalized = normalize_unified_diff_newlines(raw_without_nl)
    assert normalized is not None
    assert normalized.endswith("\n")

    proposal = _build_proposal_from_parsed_patch(
        parsed={"can_safely_patch": True, "unified_diff": raw_without_nl, "patch_explanation": "Fix"},
        default_targets=["tests/conftest.py"],
        prompt_target="tests/conftest.py",
        evidence=[{"file_path": "tests/conftest.py", "start_line": 1, "end_line": 5, "content": "old\ncontext"}],
        baselines={},
    )
    assert proposal.unified_diff is not None
    assert proposal.unified_diff.endswith("\n")


@pytest.mark.asyncio
async def test_max_hop_rule_stop_preserves_ai_provenance_and_reused_patch_provider(isolated_db):
    repo, issue = _seed_flask_32_repo(isolated_db)

    # Hop 3 rule stop should NOT erase prior AI analyze_evidence provenance
    ae_out = await analyze_evidence_node(
        {
            "understanding": {},
            "evidence": [{"file_path": "src/flask/ctx.py", "content": "def push(self): pass"}],
            "retrieval_hop_count": 3,
            "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai"},
            "provider_info": {"steps": {"analyze_evidence": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"}}},
        },
        llm_service=AsyncMock(),
    )
    assert ae_out["node_provenance"]["analyze_evidence"] == "ai"

    # Reused precomputed patch inherits solution provider cleanly & enforces trailing newline
    raw_diff = "--- a/src/flask/ctx.py\n+++ b/src/flask/ctx.py\n@@ -451,4 +451,4 @@\n-        self._push_count -= 1\n+        self._push_count -= 1\n"
    gp_out = await generate_patch_node(
        {
            "solution": {"target_files": ["src/flask/ctx.py"], "implementation_steps": ["Fix"]},
            "precomputed_patch": {
                "can_safely_patch": True,
                "target_file": "src/flask/ctx.py",
                "target_files": ["src/flask/ctx.py"],
                "unified_diff": raw_diff.rstrip("\n"),
                "patch_explanation": "Reuse",
            },
            "evidence": [{"file_path": "src/flask/ctx.py", "start_line": 451, "end_line": 465, "content": "        self._push_count -= 1"}],
            "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai", "solution": "ai"},
            "provider_info": {
                "steps": {
                    "investigate_root_cause": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
                    "generate_solution": {"status": "ai_generated", "provider": "ollama", "model": "llama3.2", "provider_failover": True, "fallback_used": True},
                }
            },
            "execution_mode": "mock",
        },
        llm_service=AsyncMock(),
        db=isolated_db,
    )
    assert gp_out["patch"]["unified_diff"].endswith("\n")
    gp_step = gp_out["provider_info"]["steps"]["generate_patch"]
    assert gp_step["provider"] == "ollama"
    assert gp_step["model"] == "llama3.2"

    # Also test provider failure fallback keeps diagnosis=gemini vs solution/patch=None when both fail
    finalized = await finalize_output_node(
        {
            "issue_id": issue.id,
            "repository_id": repo.id,
            "issue_number": issue.issue_number,
            "title": issue.title,
            "body": issue.body,
            "understanding": {},
            "root_cause": {"category": "bug", "priority": "P2_MEDIUM", "confidence": 0.9, "failure_mechanism": "Uses RequestContext._cv", "uncertainties": []},
            "solution": {"recommended_solution": "Use AppContext"},
            "patch": gp_out["patch"],
            "test_plan": {"test_framework": "pytest", "suggested_test_code": None},
            "evidence_validation": {"all_citations_grounded": True, "confirmed_citations": [], "ungrounded_citations": []},
            "patch_validation": {"is_valid": True, "target_files": ["src/flask/ctx.py"]},
            "evidence": [],
            "node_provenance": {**ae_out["node_provenance"], "root_cause": "ai", "solution": "ai", "patch": "ai"},
            "provider_info": gp_out["provider_info"],
            "trace_id": "trace_prov_test",
        },
        isolated_db,
    )
    fa = finalized["final_analysis"]
    assert fa["triage_source"] == "ai_langgraph"
    art = fa["provider_info"]["summary"]["artifact_providers"]
    assert art["diagnosis"]["provider"] == "gemini"
    assert art["solution"]["provider"] == "ollama"
    assert art["patch"]["provider"] == "ollama"
    assert any("RequestContext" in a for a in fa["assumptions"])


@pytest.mark.asyncio
async def test_provider_failure_simulation_keeps_independent_provenance(isolated_db):
    from app.agents.issue_solver.nodes import generate_solution_node

    repo, issue = _seed_flask_32_repo(isolated_db)

    class _AlwaysFailLLM:
        async def generate(self, **kwargs):
            raise LLMServiceError(
                "Both Gemini and Ollama failed",
                attempts=[
                    ProviderAttempt(provider="gemini", model="gemini-3.5-flash-lite", attempt_number=1, status="failed", error="timeout", error_category="timeout"),
                    ProviderAttempt(provider="ollama", model="llama3.2", attempt_number=1, status="failed", error="connection refused", error_category="connection_failure"),
                ],
            )

    sol_out = await generate_solution_node(
        {
            "issue_number": issue.issue_number,
            "title": issue.title,
            "root_cause": {"failure_mechanism": "Context leak in AppContext"},
            "evidence": [{"file_path": "src/flask/ctx.py", "start_line": 451, "end_line": 540, "content": "def __enter__(self): self.push()"}],
            "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai"},
            "provider_info": {
                "steps": {
                    "understand_issue": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
                    "analyze_evidence": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
                    "investigate_root_cause": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
                }
            },
            "trace_id": "trace_sim_fail",
        },
        _AlwaysFailLLM(),
    )
    assert sol_out["node_provenance"]["solution"] == "fallback"

    finalized = await finalize_output_node(
        {
            "issue_id": issue.id,
            "repository_id": repo.id,
            "issue_number": issue.issue_number,
            "title": issue.title,
            "body": issue.body,
            "understanding": {},
            "root_cause": {"category": "bug", "priority": "P2_MEDIUM", "confidence": 0.9, "failure_mechanism": "AppContext leak", "uncertainties": []},
            "solution": sol_out["solution"],
            "patch": {"unified_diff": None, "can_safely_patch": False},
            "test_plan": {"test_framework": "pytest", "suggested_test_code": None},
            "evidence_validation": {"all_citations_grounded": True, "confirmed_citations": [], "ungrounded_citations": []},
            "patch_validation": {"is_valid": False, "error_message": "Skipped"},
            "evidence": [],
            "node_provenance": sol_out["node_provenance"],
            "provider_info": sol_out["provider_info"],
            "trace_id": "trace_sim_fail",
        },
        isolated_db,
    )
    fa = finalized["final_analysis"]
    summary = fa["provider_info"]["summary"]
    assert summary["execution_status"] == "partial_fallback"
    assert summary["fallback_used"] is True
    art = summary["artifact_providers"]
    assert art["diagnosis"]["provider"] == "gemini"
    assert art["solution"] is None
    assert art["patch"] is None
