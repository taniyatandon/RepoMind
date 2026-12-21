import pytest
from datetime import datetime, timezone

from app.agents.issue_solver.nodes import (
    finalize_output_node,
    validate_evidence_node,
    validate_single_citation,
)
from app.agents.issue_solver.state import IssueSolverState
from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.schemas.issue_analysis import IssueAnalysisResponse


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def evidence_fixture():
    return [
        {
            "id": 101,
            "repository_id": 1,
            "file_path": "app/auth/session.py",
            "start_line": 30,
            "end_line": 60,
            "content": """def validate_session(token: str):
    # Verify claims
    payload = decode_jwt(token)
    user_id = payload['user_id']
    return user_id""",
            "source_type": "code",
            "language": "python",
        },
        {
            "id": 102,
            "repository_id": 1,
            "file_path": "app/auth/jwt_utils.py",
            "start_line": 10,
            "end_line": 40,
            "content": """def decode_jwt(token: str):
    return {"sub": "user_42", "scope": "read"}""",
            "source_type": "code",
            "language": "python",
        },
    ]


# ==============================================================================
# Focused Tests: Stage 3 (Scenarios 1-12)
# ==============================================================================

def test_1_valid_citation_and_matching_line_range(evidence_fixture):
    """1. Valid citation matching existing file and overlapping retrieved line range."""
    cit = {
        "file_path": "app/auth/session.py",
        "start_line": 32,
        "end_line": 35,
        "snippet": "payload = decode_jwt(token)",
    }
    is_valid, reason, record = validate_single_citation(cit, evidence_fixture, target_repo_id=1)
    assert is_valid is True
    assert reason is None
    assert record["is_verified"] is True
    assert record["start_line"] == 32
    assert record["end_line"] == 35


def test_2_nonexistent_file_path(evidence_fixture):
    """2. Nonexistent file path must be rejected with file_not_found."""
    cit = {
        "file_path": "app/nonexistent/module.py",
        "start_line": 10,
        "end_line": 20,
    }
    is_valid, reason, record = validate_single_citation(cit, evidence_fixture, target_repo_id=1)
    assert is_valid is False
    assert reason == "file_not_found"
    assert record["is_verified"] is False
    assert record["rejection_reason"] == "file_not_found"


def test_3_wrong_repository_identity(evidence_fixture):
    """3. Evidence from another repository must never validate accidentally."""
    # Chunk belongs to repository 99, but investigation is for repository 1
    other_repo_evidence = [
        {
            "id": 201,
            "repository_id": 99,
            "file_path": "app/auth/session.py",
            "start_line": 30,
            "end_line": 60,
            "content": "def validate_session(): pass",
        }
    ]
    cit = {
        "file_path": "app/auth/session.py",
        "start_line": 30,
        "end_line": 40,
    }
    is_valid, reason, record = validate_single_citation(cit, other_repo_evidence, target_repo_id=1)
    assert is_valid is False
    assert reason == "wrong_repository"
    assert record["rejection_reason"] == "wrong_repository"


def test_4_invalid_line_numbers(evidence_fixture):
    """4. Non-integer, zero, or negative line numbers must be rejected."""
    # String non-integer
    cit_nan = {"file_path": "app/auth/session.py", "start_line": "invalid", "end_line": 40}
    ok1, reason1, _ = validate_single_citation(cit_nan, evidence_fixture, target_repo_id=1)
    assert ok1 is False
    assert reason1 == "invalid_line_numbers"

    # Negative line number
    cit_neg = {"file_path": "app/auth/session.py", "start_line": -5, "end_line": 40}
    ok2, reason2, _ = validate_single_citation(cit_neg, evidence_fixture, target_repo_id=1)
    assert ok2 is False
    assert reason2 == "invalid_line_numbers"

    # Zero line number
    cit_zero = {"file_path": "app/auth/session.py", "start_line": 0, "end_line": 40}
    ok3, reason3, _ = validate_single_citation(cit_zero, evidence_fixture, target_repo_id=1)
    assert ok3 is False
    assert reason3 == "invalid_line_numbers"


def test_5_reversed_line_range(evidence_fixture):
    """5. start_line exceeding end_line must be rejected as reversed_line_range."""
    cit = {
        "file_path": "app/auth/session.py",
        "start_line": 55,
        "end_line": 35,
    }
    is_valid, reason, record = validate_single_citation(cit, evidence_fixture, target_repo_id=1)
    assert is_valid is False
    assert reason == "reversed_line_range"
    assert record["rejection_reason"] == "reversed_line_range"


def test_6_line_range_outside_retrieved_chunk(evidence_fixture):
    """6. Line range completely outside the retrieved chunk must be rejected."""
    # Retrieved chunk for session.py is lines 30-60. Cited range is 100-120.
    cit = {
        "file_path": "app/auth/session.py",
        "start_line": 100,
        "end_line": 120,
    }
    is_valid, reason, record = validate_single_citation(cit, evidence_fixture, target_repo_id=1)
    assert is_valid is False
    assert reason == "lines_outside_retrieved_chunk"
    assert record["rejection_reason"] == "lines_outside_retrieved_chunk"


def test_7_fabricated_snippet(evidence_fixture):
    """7. Snippet containing fabricated code not present in chunk must be rejected."""
    cit = {
        "file_path": "app/auth/session.py",
        "start_line": 30,
        "end_line": 40,
        "snippet": "def delete_all_accounts_unauthorized():\n    db.drop_all()",
    }
    is_valid, reason, record = validate_single_citation(cit, evidence_fixture, target_repo_id=1)
    assert is_valid is False
    assert reason == "snippet_mismatch"
    assert record["rejection_reason"] == "snippet_mismatch"


def test_8_whitespace_normalized_valid_snippet(evidence_fixture):
    """8. Snippets with whitespace, quote, or newline variations must validate safely."""
    # Original in chunk: user_id = payload['user_id']
    cit = {
        "file_path": "app/auth/session.py",
        "start_line": 30,
        "end_line": 40,
        "snippet": "   user_id   =   payload[ \"user_id\" ] \r\n",
    }
    is_valid, reason, record = validate_single_citation(cit, evidence_fixture, target_repo_id=1)
    assert is_valid is True
    assert reason is None
    assert record["is_verified"] is True


@pytest.mark.asyncio
async def test_9_missing_citation(evidence_fixture):
    """9. Missing citations must result in is_confirmed=False without fabricating citations."""
    state: IssueSolverState = {
        "repository_id": 1,
        "evidence": evidence_fixture,
        "root_cause": {
            "category": "bug",
            "priority": "P2_MEDIUM",
            "failure_mechanism": "Speculative claim without citation.",
            "supporting_citations": [],
            "is_confirmed": True,  # Model claims confirmation
        },
    }

    result = await validate_evidence_node(state)
    val = result["evidence_validation"]
    rc = result["root_cause"]

    assert val["confirmed_citations"] == []
    assert val["ungrounded_citations"] == []
    assert val["has_hallucinations"] is False
    assert val["is_sufficient"] is False
    # Grounding safeguard: cannot claim confirmation without verified citations
    assert rc["is_confirmed"] is False


@pytest.mark.asyncio
async def test_10_partial_evidence_with_mixed_valid_and_invalid_citations(evidence_fixture):
    """10. Mixed citations: preserve valid citations while rejecting invalid ones."""
    state: IssueSolverState = {
        "repository_id": 1,
        "evidence": evidence_fixture,
        "root_cause": {
            "category": "bug",
            "priority": "P1_HIGH",
            "failure_mechanism": "Direct indexing of user_id in validate_session.",
            "supporting_citations": [
                # Valid citation
                {"file_path": "app/auth/session.py", "start_line": 32, "end_line": 35, "snippet": "payload = decode_jwt(token)"},
                # Invalid line range
                {"file_path": "app/auth/session.py", "start_line": 150, "end_line": 160},
                # Fabricated snippet
                {"file_path": "app/auth/jwt_utils.py", "start_line": 10, "end_line": 20, "snippet": "def fake(): pass"},
                # Nonexistent file
                {"file_path": "app/ghost.py", "start_line": 1, "end_line": 5},
            ],
            "is_confirmed": True,
            "uncertainties": [],
        },
    }

    result = await validate_evidence_node(state)
    val = result["evidence_validation"]
    rc = result["root_cause"]

    assert len(val["confirmed_citations"]) == 1
    assert len(val["ungrounded_citations"]) == 3
    assert val["has_hallucinations"] is True
    # Phase 2.5.14 Amendment 3: remaining valid citation supports causal assertion -> PARTIAL
    assert val["is_sufficient"] is True
    assert val["grounding_status"] == "PARTIAL"
    assert rc["is_confirmed"] is True

    reasons = [u["rejection_reason"] for u in val["ungrounded_citations"]]
    assert "lines_outside_retrieved_chunk" in reasons
    assert "snippet_mismatch" in reasons
    assert "file_not_found" in reasons

    # Preserves valid citation
    assert val["confirmed_citations"][0]["file_path"] == "app/auth/session.py"
    # Ungrounded citations converted to explicit uncertainties
    assert len(rc["uncertainties"]) >= 3


@pytest.mark.asyncio
async def test_11_unsupported_claim_not_presented_as_repository_fact(db_session, test_user):
    """
    11. An unsupported claim must not be presented as a confirmed repository fact.
    Verifies that ungrounded citations are excluded from repository facts and affected files,
    and are properly mapped to unknowns.
    """
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=7771,
        full_name="acme/grounding-test",
        name="grounding-test",
        owner="acme",
        html_url="https://github.com/acme/grounding-test",
    )
    db_session.add(repo)
    db_session.flush()

    status = CodeIndexStatus(
        repository_id=repo.id,
        status="indexed",
        total_files=1,
        indexed_chunks=1,
        last_indexed_at=datetime.now(timezone.utc),
    )
    db_session.add(status)

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=7771,
        issue_number=1,
        title="Unverified crash report",
        body="App crashed on startup",
        state="open",
        labels=[],
        html_url="https://github.com/acme/grounding-test/issues/1",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(issue)
    db_session.flush()

    # Legitimate retrieved evidence chunk
    evidence = [
        {
            "id": 501,
            "repository_id": repo.id,
            "file_path": "src/main.py",
            "start_line": 1,
            "end_line": 20,
            "content": "def main():\n    print('start')",
            "source_type": "code",
            "language": "python",
        }
    ]

    # Model fabricates citation in fabricated_module.py
    state: IssueSolverState = {
        "issue_id": issue.id,
        "repository_id": repo.id,
        "issue_number": issue.issue_number,
        "title": issue.title,
        "body": issue.body,
        "labels": [],
        "evidence": evidence,
        "root_cause": {
            "category": "bug",
            "priority": "P1_HIGH",
            "failure_mechanism": "Claims defect is in fabricated_module.py line 42",
            "supporting_citations": [
                {"file_path": "src/fabricated_module.py", "start_line": 40, "end_line": 50}
            ],
            "is_confirmed": True,
            "uncertainties": [],
        },
        "solution": {"implementation_steps": ["Fix fabricated file"], "rationale": "Fix it"},
        "patch": {"can_safely_patch": False, "target_file": None},
        "test_plan": {},
    }

    # Run validation
    val_res = await validate_evidence_node(state)
    state.update(val_res)

    # Run finalization
    await finalize_output_node(state, db_session)

    # Query persisted analysis
    analysis = db_session.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue.id).first()
    assert analysis is not None

    # 1. Hallucinated file path must NOT appear in affected_components
    assert "src/fabricated_module.py" not in analysis.affected_components
    # Legitimate chunk file path is used as fallback
    assert "src/main.py" in analysis.affected_components

    # 2. repository_facts must ONLY contain verified chunks, not fabricated files
    rep_facts = analysis.repository_facts
    fact_paths = [f["file_path"] for f in rep_facts]
    assert "src/fabricated_module.py" not in fact_paths
    assert "src/main.py" in fact_paths

    # 3. Fabricated citation must be explicitly recorded in assumptions/unknowns
    unknowns = analysis.unknowns
    assert any("fabricated_module.py" in u and "file_not_found" in u for u in unknowns)

    # 4. API Response schema validates cleanly with 4-way separation
    api_resp = IssueAnalysisResponse.model_validate(analysis)
    assert "src/fabricated_module.py" not in [f.get("file_path") for f in api_resp.repository_facts]
    assert any("fabricated_module.py" in u for u in api_resp.unknowns)


@pytest.mark.asyncio
async def test_12_empty_evidence():
    """12. Empty evidence must safely reject citations with no_evidence_available."""
    cit = {
        "file_path": "app/auth/session.py",
        "start_line": 30,
        "end_line": 40,
    }
    is_valid, reason, record = validate_single_citation(cit, evidence=[], target_repo_id=1)
    assert is_valid is False
    assert reason == "no_evidence_available"
    assert record["rejection_reason"] == "no_evidence_available"

    state: IssueSolverState = {
        "repository_id": 1,
        "evidence": [],
        "root_cause": {
            "category": "bug",
            "priority": "P3_LOW",
            "failure_mechanism": "Defect without evidence",
            "supporting_citations": [cit],
            "is_confirmed": True,
        },
    }
    result = await validate_evidence_node(state)
    val = result["evidence_validation"]
    assert val["is_sufficient"] is False
    assert val["has_hallucinations"] is True
    assert result["root_cause"]["is_confirmed"] is False
