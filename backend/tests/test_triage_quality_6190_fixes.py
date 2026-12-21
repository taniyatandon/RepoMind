"""
Focused regression tests for Flask #6190 triage quality fixes:
1. Root-cause accuracy, unverified-hypothesis separation, and non-fabrication prompts
2. Evidence formatting, src/flask/ctx.py retrieval priority, and line-numbered citation validation
3. Solution plan non-priming and actionable next steps on unverified root causes
4. Regression test duplication prevention (existing passing test vs failing repro path)
5. Full 5-output provider attribution (evidence_analysis, diagnosis, solution, patch, verification_test)
"""

import hashlib
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.issue_solver.nodes import (
    _format_evidence_context,
    compile_telemetry_summary,
    finalize_output_node,
    generate_tests_node,
    initial_code_retrieval_node,
    insufficient_evidence_handler_node,
    multi_hop_retrieval_node,
    validate_evidence_node,
    verify_citation_snippet,
)
from app.agents.issue_solver.prompts import ROOT_CAUSE_TEMPLATE, SOLUTION_PLAN_TEMPLATE, VERIFICATION_TEST_TEMPLATE
from app.agents.issue_solver.symbol_verifier import verify_test_against_issue_duplication
from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.services.llm_service import LLMResponse


@pytest.fixture
def db_session():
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


def _add_chunk(db, repo_id: int, fp: str, s_ln: int, e_ln: int, content: str):
    db.add(
        CodeChunk(
            repository_id=repo_id,
            file_path=fp,
            language="python",
            start_line=s_ln,
            end_line=e_ln,
            chunk_hash=hashlib.sha256(f"{fp}:{s_ln}:{content}".encode("utf-8")).hexdigest(),
            content=content,
            source_type="code",
        )
    )


def test_prompts_enforce_grounding_and_avoid_defensive_check_priming():
    rc_tmpl = ROOT_CAUSE_TEMPLATE.template
    assert "race conditions" in rc_tmpl.lower()
    assert "do not cite" in rc_tmpl.lower()
    assert '"is_confirmed": false' in rc_tmpl

    sol_tmpl = SOLUTION_PLAN_TEMPLATE.template
    assert "BaseException/token guards" not in sol_tmpl
    assert "2. Add defensive check..." not in sol_tmpl
    assert "_cv_token" in sol_tmpl  # explicitly forbids speculative _cv_token guards

    test_tmpl = VERIFICATION_TEST_TEMPLATE.template
    assert "already passing test" in test_tmpl.lower() or "existing passing test" in test_tmpl.lower()


@pytest.mark.asyncio
async def test_test_only_citations_with_ungrounded_src_marks_hypothesis_unverified(db_session):
    repo = Repository(
        github_repo_id=61901,
        full_name="pallets/flask",
        owner="pallets",
        name="flask",
        html_url="https://github.com/pallets/flask",
    )
    db_session.add(repo)
    db_session.flush()
    issue = Issue(
        repository_id=repo.id,
        github_issue_id=619010,
        issue_number=6190,
        title="Request context stays active when open_session raises",
        body="with app.test_request_context(): pass fails cleanup",
        state="open",
        labels=[],
        html_url="https://github.com/pallets/flask/issues/6190",
    )
    db_session.add(issue)
    db_session.commit()

    evidence = [
        {
            "id": 1,
            "repository_id": repo.id,
            "file_path": "tests/test_reqctx.py",
            "start_line": 151,
            "end_line": 210,
            "content": "def test_session_error_pops_context():\n    response = app.test_client().get('/')\n",
        },
        {
            "id": 2,
            "repository_id": repo.id,
            "file_path": "src/flask/ctx.py",
            "start_line": 451,
            "end_line": 510,
            "content": "def pop(self, exc=None):\n    if self._cv_token is None:\n        raise RuntimeError()\n",
        },
    ]

    val_out = await validate_evidence_node(
        {
            "repository_id": repo.id,
            "evidence": evidence,
            "root_cause": {
                "category": "bug",
                "priority": "P2_MEDIUM",
                "confidence": 0.8,
                "failure_mechanism": "Speculative mechanism in push()",
                "supporting_citations": [
                    {
                        "file_path": "tests/test_reqctx.py",
                        "start_line": 151,
                        "end_line": 210,
                        "snippet": "def test_session_error_pops_context():",
                    },
                    {
                        "file_path": "src/flask/ctx.py",
                        "start_line": 451,
                        "end_line": 510,
                        "snippet": "def invented_push_helper(): pass",
                    },
                ],
                "is_confirmed": True,
                "uncertainties": [],
            },
        }
    )

    assert val_out["evidence_validation"]["grounding_status"] == "UNGROUNDED"
    assert val_out["evidence_validation"]["is_sufficient"] is False
    assert val_out["root_cause"]["is_confirmed"] is False
    assert any("only reference test files" in u for u in val_out["root_cause"]["uncertainties"])

    suppressed = await insufficient_evidence_handler_node(
        {
            "understanding": {"suspected_components": ["src/flask/ctx.py"]},
            "evidence": evidence,
            "evidence_validation": val_out["evidence_validation"],
            "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai"},
            "provider_info": {},
        }
    )
    assert suppressed["patch"]["can_safely_patch"] is False
    assert suppressed["patch"]["unified_diff"] is None
    assert len(suppressed["solution"]["implementation_steps"]) >= 2
    assert any("src/flask/ctx.py" in s for s in suppressed["solution"]["implementation_steps"])

    finalized = await finalize_output_node(
        {
            "issue_id": issue.id,
            "repository_id": repo.id,
            "issue_number": 6190,
            "title": issue.title,
            "body": issue.body,
            "understanding": {"problem_description": issue.body},
            "root_cause": val_out["root_cause"],
            "solution": suppressed["solution"],
            "patch": suppressed["patch"],
            "test_plan": suppressed["test_plan"],
            "evidence_validation": val_out["evidence_validation"],
            "patch_validation": {"is_valid": False, "error_message": "Suppressed"},
            "evidence": evidence,
            "node_provenance": suppressed["node_provenance"],
            "provider_info": {},
            "trace_id": "t_unverified_rc",
        },
        db_session,
    )
    assert finalized["final_analysis"]["root_cause_hypothesis"].startswith(
        "Unverified hypothesis (insufficient grounded source evidence):"
    )


def test_format_evidence_omits_numbered_stubs_and_handles_large_ctx_chunk():
    chunks = [
        {"file_path": "src/flask/ctx.py", "start_line": 401, "end_line": 460, "content": "def push(self):\n" + ("    x = 1\n" * 30)},
        {"file_path": "src/flask/ctx.py", "start_line": 1, "end_line": 60, "content": "a" * 5000},
    ]
    formatted_full = _format_evidence_context([chunks[0]], max_total_chars=16000)
    assert "... [Truncated:" not in formatted_full

    budgeted = _format_evidence_context(
        [
            {"file_path": "big.py", "start_line": 1, "end_line": 50, "content": "x" * 2000},
            {"file_path": "big.py", "start_line": 51, "end_line": 100, "content": "y" * 2000},
            {"file_path": "big.py", "start_line": 101, "end_line": 150, "content": "z" * 2000},
        ],
        max_total_chars=8000,
        max_per_file_ratio=0.40,
    )
    assert "DO NOT CITE OR FABRICATE SNIPPETS" in budgeted
    assert "[3] big.py (L101-L150):" not in budgeted


def test_verify_citation_snippet_handles_numbered_lines_and_rejects_fakes():
    chunk = "    def push(self) -> None:\n        self._push_count += 1\n        self._cv_token = _cv_app.set(self)\n"
    assert verify_citation_snippet("428 |         self._push_count += 1\n429 |         self._cv_token = _cv_app.set(self)", chunk)
    assert not verify_citation_snippet("428 |         with self._lock:\n429 |             pass", chunk)


@pytest.mark.asyncio
async def test_retrieval_prioritizes_ctx_push_over_non_trace_test_files(db_session):
    repo = Repository(
        github_repo_id=61902,
        full_name="pallets/flask",
        owner="pallets",
        name="flask",
        html_url="https://github.com/pallets/flask",
    )
    db_session.add(repo)
    db_session.flush()

    for idx in range(4):
        s_ln = idx * 50 + 1
        _add_chunk(
            db_session,
            repo.id,
            "tests/test_reqctx.py",
            s_ln,
            s_ln + 49,
            f"def test_case_{idx}():\n    # test_request_context push open_session\n    assert True\n",
        )
    for idx in range(6):
        s_ln = idx * 50 + 1
        _add_chunk(
            db_session,
            repo.id,
            "src/flask/ctx.py",
            s_ln,
            s_ln + 49,
            f'"""docstring helper {idx} for session request"""\nx_{idx} = {idx}\n',
        )
    _add_chunk(
        db_session,
        repo.id,
        "src/flask/ctx.py",
        401,
        460,
        "    def push(self) -> None:\n        self._push_count += 1\n        self._cv_token = _cv_app.set(self)\n        if self._request is not None:\n            self._get_session()\n",
    )
    _add_chunk(
        db_session,
        repo.id,
        "src/flask/ctx.py",
        451,
        510,
        "    def pop(self, exc=None) -> None:\n        _cv_app.reset(self._cv_token)\n",
    )
    db_session.commit()

    init_out = await initial_code_retrieval_node(
        {
            "repository_id": repo.id,
            "repository_full_name": "pallets/flask",
            "title": "Request context stays active when open_session raises during test_request_context",
            "body": "Added test in tests/test_reqctx.py. Existing test_session_error_pops_context passes.",
            "understanding": {
                "problem_description": "open_session raises in push()",
                "technical_terms": ["open_session", "push", "test_request_context"],
                "suspected_components": ["tests/test_reqctx.py", "src/flask/ctx.py"],
            },
        },
        db_session,
        _EmptyRAG(),
    )
    init_test_chunks = [c for c in init_out["evidence"] if c["file_path"] == "tests/test_reqctx.py"]
    assert len(init_test_chunks) <= 2

    hop_out = await multi_hop_retrieval_node(
        {
            "repository_id": repo.id,
            "repository_full_name": "pallets/flask",
            "title": "Request context stays active when open_session raises",
            "body": "push() calls _get_session()",
            "understanding": {"technical_terms": ["push", "open_session"], "suspected_components": ["src/flask/ctx.py"]},
            "evidence_analysis": {
                "recommended_next_queries": ["src/flask/ctx.py push _get_session"],
                "suspected_callees_or_dependencies": ["push", "_get_session"],
            },
            "evidence": init_out["evidence"],
            "retrieval_history": init_out["retrieval_history"],
            "retrieval_hop_count": 1,
        },
        db_session,
        _EmptyRAG(),
    )
    assert any(
        c["file_path"] == "src/flask/ctx.py" and c["start_line"] == 401
        for c in hop_out["evidence"]
    )


@pytest.mark.asyncio
async def test_generate_tests_node_rejects_and_repairs_duplicate_passing_test(db_session):
    repo = Repository(
        github_repo_id=61903,
        full_name="pallets/flask",
        owner="pallets",
        name="flask",
        html_url="https://github.com/pallets/flask",
    )
    db_session.add(repo)
    db_session.flush()
    _add_chunk(
        db_session,
        repo.id,
        "src/flask/__init__.py",
        1,
        10,
        "from .app import Flask as Flask\nfrom .ctx import has_request_context as has_request_context\nfrom .ctx import has_app_context as has_app_context\n",
    )
    _add_chunk(
        db_session,
        repo.id,
        "src/flask/sessions.py",
        1,
        10,
        "class SessionInterface:\n    def open_session(self, app, request): pass\n",
    )
    issue = Issue(
        repository_id=repo.id,
        github_issue_id=619030,
        issue_number=6190,
        title="Request context stays active when open_session() raises during test_request_context() entry",
        body=(
            "Fails on:\nwith app.test_request_context('/failure'): pass\n"
            "Existing `test_session_error_pops_context` passes."
        ),
        state="open",
        labels=[],
        html_url="https://github.com/pallets/flask/issues/6190",
    )
    db_session.add(issue)
    db_session.commit()

    evidence = [
        {
            "file_path": "tests/test_reqctx.py",
            "start_line": 175,
            "end_line": 200,
            "content": (
                "def test_session_error_pops_context():\n"
                "    response = app.test_client().get('/')\n"
                "    assert response.status_code == 500\n"
            ),
        }
    ]

    dup_code = (
        "import flask\n"
        "def test_session_error_pops_context():\n"
        "    app = flask.Flask(__name__)\n"
        "    rv = app.test_client().get('/')\n"
        "    assert rv.status_code == 500\n"
    )
    dup_ok, dup_errs = verify_test_against_issue_duplication(dup_code, f"{issue.title}\n{issue.body}", evidence)
    assert dup_ok is False
    assert any("test_session_error_pops_context" in e for e in dup_errs)
    assert any("test_request_context" in e for e in dup_errs)

    calls = 0

    class _RepairDupLLM:
        async def generate(self, prompt, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                code = dup_code
            else:
                code = (
                    "import pytest\nimport flask\n"
                    "def test_request_context_cleanup_on_open_session_error():\n"
                    "    app = flask.Flask(__name__)\n"
                    "    with pytest.raises(RuntimeError):\n"
                    "        with app.test_request_context('/failure'):\n"
                    "            pass\n"
                    "    assert not flask.has_request_context()\n"
                )
            return LLMResponse(
                content="{}",
                parsed_json={"test_framework": "pytest", "suggested_test_code": code},
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.05,
                attempts=[],
            )

    res = await generate_tests_node(
        {
            "repository_id": repo.id,
            "title": issue.title,
            "body": issue.body,
            "understanding": {"problem_description": "test_request_context cleanup fails"},
            "root_cause": {"failure_mechanism": "push() raises after setting _cv_app", "is_confirmed": True},
            "patch": {"target_file": "src/flask/ctx.py", "target_files": ["src/flask/ctx.py"], "patch_explanation": "Pop on push error"},
            "evidence": evidence,
            "node_provenance": {},
            "provider_info": {},
            "trace_id": "t_dup_repair",
        },
        _RepairDupLLM(),
        db=db_session,
    )
    assert calls == 2
    assert "test_request_context_cleanup_on_open_session_error" in (res["test_plan"]["suggested_test_code"] or "")
    assert res["node_provenance"]["test_plan"] == "ai"


def test_compile_telemetry_summary_attributes_all_five_outputs():
    provider_info = {
        "steps": {
            "analyze_evidence": {
                "status": "ai_generated",
                "provider": "ollama",
                "model": "llama3.2",
                "provider_failover": True,
                "fallback_used": True,
                "logical_calls": 1,
                "provider_attempts": 3,
            },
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
                "status": "deterministic_fallback",
                "provider": None,
                "model": None,
                "provider_failover": False,
                "fallback_used": True,
                "error_category": "service_unavailable",
                "logical_calls": 1,
                "provider_attempts": 2,
            },
            "generate_tests": {
                "status": "ai_generated",
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls": 1,
                "provider_attempts": 1,
            },
        }
    }
    compiled = compile_telemetry_summary(provider_info, trace_id="trace_5_outputs")
    summary = compiled["summary"]
    art_prov = summary["artifact_providers"]
    art_attr = summary["artifact_attribution"]

    assert art_prov["evidence_analysis"]["provider"] == "ollama"
    assert art_prov["evidence_analysis"]["fallback_used"] is True
    assert art_prov["diagnosis"]["provider"] == "gemini"
    assert art_prov["solution"] is None  # backward-compatible None on fallback
    assert art_prov["patch"] is None
    assert art_prov["verification_test"]["provider"] == "gemini"

    assert art_attr["solution"]["deterministic_fallback"] is True
    assert art_attr["solution"]["fallback_used"] is True
    assert art_attr["solution"]["error_category"] == "service_unavailable"
    assert art_attr["patch"]["status"] == "skipped"
    assert art_attr["verification_test"]["provider"] == "gemini"
