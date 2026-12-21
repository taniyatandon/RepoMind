import pytest
from unittest.mock import AsyncMock, MagicMock
from app.agents.issue_solver.nodes import (
    _format_evidence_context,
    understand_issue_node,
    analyze_evidence_node,
    root_cause_investigation_node,
    finalize_output_node,
)
from app.agents.issue_solver.prompts import ROOT_CAUSE_TEMPLATE
from app.agents.issue_solver.state import IssueSolverState
from app.models.issue import Issue
from app.models.repository import Repository
from app.models.issue_analysis import IssueAnalysis
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMResponse, LLMService


# ------------------------------------------------------------------------------
# 1. Empty parsed JSON triggers retry
# ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_empty_parsed_json_triggers_retry():
    mock_llm = MagicMock(spec=LLMService)
    # First call returns empty parsed JSON ({}), second call returns valid JSON
    call_1 = LLMResponse(content="{}", parsed_json={}, provider="ollama", model="llama3.2")
    call_2 = LLMResponse(
        content='{"category": "bug", "priority": "P1_HIGH", "priority_rationale": "Severe outage", "confidence": 0.9, "failure_mechanism": "Null reference crash"}',
        parsed_json={
            "category": "bug",
            "priority": "P1_HIGH",
            "priority_rationale": "Severe outage",
            "confidence": 0.9,
            "failure_mechanism": "Null reference crash",
            "supporting_citations": [],
            "alternative_explanations": [],
            "uncertainties": [],
            "is_confirmed": True,
        },
        provider="ollama",
        model="llama3.2",
    )
    mock_llm.generate = AsyncMock(side_effect=[call_1, call_2])

    state: IssueSolverState = {
        "title": "Application crash on startup",
        "body": "NullPointerException at line 42",
        "understanding": {"problem_description": "Crash on startup"},
        "evidence": [],
        "node_provenance": {},
    }

    result = await root_cause_investigation_node(state, mock_llm)

    assert mock_llm.generate.call_count == 2
    assert result["node_provenance"]["root_cause"] == "ai"
    assert result["root_cause"]["category"] == "bug"
    assert result["root_cause"]["priority"] == "P1_HIGH"


# ------------------------------------------------------------------------------
# 2. None parsed JSON triggers retry
# ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_none_parsed_json_triggers_retry():
    mock_llm = MagicMock(spec=LLMService)
    # First call returns markdown prose without JSON, second call returns valid JSON
    call_1 = LLMResponse(content="Here is my explanation without JSON...", parsed_json=None, provider="ollama", model="llama3.2")
    call_2 = LLMResponse(
        content='{"problem_description": "Memory leak detected"}',
        parsed_json={
            "problem_description": "Memory leak detected",
            "expected_behavior": "Stable memory usage",
            "actual_behavior": "Memory continuously grows",
            "error_type": "OutOfMemoryError",
        },
        provider="ollama",
        model="llama3.2",
    )
    mock_llm.generate = AsyncMock(side_effect=[call_1, call_2])

    state: IssueSolverState = {
        "title": "Memory leak",
        "body": "Server OOMs after 2 hours",
        "node_provenance": {},
    }

    result = await understand_issue_node(state, mock_llm)

    assert mock_llm.generate.call_count == 2
    assert result["node_provenance"]["understand_issue"] == "ai"
    assert result["understanding"]["problem_description"] == "Memory leak detected"


# ------------------------------------------------------------------------------
# 3. Malformed structured output cannot be accepted as a successful AI result
# ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_malformed_structured_output_cannot_be_accepted_as_ai_result():
    mock_llm = MagicMock(spec=LLMService)
    # Both calls return malformed JSON (missing category and priority)
    call_bad = LLMResponse(
        content='{"unrelated_field": "foo"}',
        parsed_json={"unrelated_field": "foo"},
        provider="ollama",
        model="llama3.2",
    )
    mock_llm.generate = AsyncMock(side_effect=[call_bad, call_bad])

    state: IssueSolverState = {
        "title": "Bug in payments",
        "body": "Payment processing fails",
        "understanding": {"problem_description": "Payment fails"},
        "evidence": [],
        "node_provenance": {},
    }

    result = await root_cause_investigation_node(state, mock_llm)

    assert mock_llm.generate.call_count == 2
    # Must NOT be marked as "ai"
    assert result["node_provenance"]["root_cause"] == "fallback"


# ------------------------------------------------------------------------------
# 4. Successful retry produces validated AI output
# ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_successful_retry_produces_validated_ai_output():
    mock_llm = MagicMock(spec=LLMService)
    # First call returns None, second call returns valid EvidenceAnalysisResult
    call_1 = LLMResponse(content="Error in formatting", parsed_json=None, provider="ollama", model="llama3.2")
    call_2 = LLMResponse(
        content='{"is_sufficient": true, "confirmed_facts": ["Endpoint auth verified"]}',
        parsed_json={
            "is_sufficient": True,
            "confirmed_facts": ["Endpoint auth verified"],
            "unverified_hypotheses": [],
            "missing_evidence_details": [],
            "suspected_callees_or_dependencies": [],
            "recommended_next_queries": [],
        },
        provider="ollama",
        model="llama3.2",
    )
    mock_llm.generate = AsyncMock(side_effect=[call_1, call_2])

    state: IssueSolverState = {
        "title": "Auth failure",
        "understanding": {"problem_description": "Auth failure"},
        "evidence": [{"file_path": "auth.py", "start_line": 1, "end_line": 10, "content": "def auth(): pass"}],
        "retrieval_hop_count": 1,
        "node_provenance": {},
    }

    result = await analyze_evidence_node(state, mock_llm)

    assert mock_llm.generate.call_count == 2
    assert result["node_provenance"]["analyze_evidence"] == "ai"
    assert result["evidence_analysis"]["is_sufficient"] is True
    assert "Endpoint auth verified" in result["evidence_analysis"]["confirmed_facts"]


# ------------------------------------------------------------------------------
# 5. Failed retries are explicitly identified as fallback
# ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_failed_retries_explicitly_identified_as_fallback():
    mock_llm = MagicMock(spec=LLMService)
    # Both initial call and retry fail with prose
    call_fail = LLMResponse(content="I am sorry but I cannot parse this", parsed_json=None, provider="ollama", model="llama3.2")
    mock_llm.generate = AsyncMock(side_effect=[call_fail, call_fail])

    state: IssueSolverState = {
        "title": "CLI flag fails",
        "body": "Passing --verbose raises error",
        "understanding": {"problem_description": "CLI flag fails"},
        "evidence": [],
        "node_provenance": {},
    }

    result = await root_cause_investigation_node(state, mock_llm)

    assert mock_llm.generate.call_count == 2
    assert result["node_provenance"]["root_cause"] == "fallback"
    # Priority rationale or uncertainties should document fallback
    assert any("fallback" in u.lower() for u in result["root_cause"]["uncertainties"])


# ------------------------------------------------------------------------------
# 6. Field-level provenance reflects actual supplying node/source
# ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_field_level_provenance_reflects_actual_sources(db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=9901,
        full_name="org/prov-test",
        name="prov-test",
        owner="org",
        html_url="https://github.com/org/prov-test",
    )
    db_session.add(repo)
    db_session.flush()

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=9901,
        issue_number=1,
        title="Test provenance tracking",
        body="Testing field level provenance",
        state="open",
        labels=[],
        html_url="https://github.com/org/prov-test/issues/1",
    )
    db_session.add(issue)
    db_session.commit()

    # Case A: AI succeeded across all key nodes
    state_ai: IssueSolverState = {
        "issue_id": issue.id,
        "repository_id": repo.id,
        "issue_number": 1,
        "title": issue.title,
        "body": issue.body,
        "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai", "solution": "ai"},
        "root_cause": {"category": "bug", "priority": "P2_MEDIUM", "confidence": 0.88, "failure_mechanism": "AI verified"},
        "understanding": {},
        "solution": {"recommended_solution": "AI proposed fix", "implementation_steps": []},
        "patch": {},
        "test_plan": {},
        "evidence": [],
    }
    await finalize_output_node(state_ai, db_session)
    db_session.commit()

    analysis = db_session.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue.id).first()
    assert analysis.triage_source == "ai_langgraph"
    assert analysis.field_provenance["category"] == "ai_validated"
    assert analysis.field_provenance["priority"] == "ai_validated"
    assert analysis.field_provenance["priority_rationale"] == "ai_validated"
    assert analysis.field_provenance["root_cause"] == "ai_validated"
    assert analysis.field_provenance["recommended_solution"] == "ai_validated"

    # Case B: Root cause fell back to deterministic regex
    state_fallback: IssueSolverState = {
        "issue_id": issue.id,
        "repository_id": repo.id,
        "issue_number": 1,
        "title": issue.title,
        "body": issue.body,
        "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "fallback", "solution": "fallback"},
        "root_cause": {"category": "bug", "priority": "P3_LOW", "confidence": 0.55, "failure_mechanism": "Fallback regex"},
        "understanding": {},
        "solution": {"recommended_solution": "Fallback fix", "implementation_steps": []},
        "patch": {},
        "test_plan": {},
        "evidence": [],
    }
    await finalize_output_node(state_fallback, db_session)
    db_session.commit()

    db_session.refresh(analysis)
    # MUST be deterministic_fallback when root_cause fell back
    assert analysis.triage_source == "deterministic_fallback"
    assert analysis.field_provenance["category"] == "deterministic_fallback"
    assert analysis.field_provenance["priority"] == "deterministic_fallback"
    assert analysis.field_provenance["root_cause"] == "deterministic_fallback"


# ------------------------------------------------------------------------------
# 7. Successful AI category is not overwritten by regex fallback
# ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_successful_ai_category_not_overwritten(db_session, test_user):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=9902,
        full_name="org/ai-cat-test",
        name="ai-cat-test",
        owner="org",
        html_url="https://github.com/org/ai-cat-test",
    )
    db_session.add(repo)
    db_session.flush()

    # The title would trigger "bug" in regex fallback, but AI classifies as feature_request
    issue = Issue(
        repository_id=repo.id,
        github_issue_id=9902,
        issue_number=2,
        title="Unexpected behavior in token generator: please add support for JWT",
        body="Feature request to support JWT tokens instead of plain tokens",
        state="open",
        labels=[],
        html_url="https://github.com/org/ai-cat-test/issues/2",
    )
    db_session.add(issue)
    db_session.commit()

    state: IssueSolverState = {
        "issue_id": issue.id,
        "repository_id": repo.id,
        "issue_number": 2,
        "title": issue.title,
        "body": issue.body,
        "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai", "solution": "ai"},
        "root_cause": {
            "category": "feature_request",
            "priority": "P3_LOW",
            "confidence": 0.92,
            "failure_mechanism": "Requested enhancement for JWT encoding",
        },
        "understanding": {},
        "solution": {"recommended_solution": "Add JWT encoder", "implementation_steps": []},
        "patch": {},
        "test_plan": {},
        "evidence": [],
    }
    await finalize_output_node(state, db_session)
    db_session.commit()

    analysis = db_session.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue.id).first()
    assert analysis.category == "feature_request"
    assert analysis.priority == "P3_LOW"
    assert analysis.field_provenance["category"] == "ai_validated"


# ------------------------------------------------------------------------------
# 8. Feature/question prompts do not presume a defect
# ------------------------------------------------------------------------------
def test_feature_question_prompts_do_not_presume_defect():
    template_str = ROOT_CAUSE_TEMPLATE.template
    # Instruction 1 must distinguish bug vs feature vs question
    assert "If this describes a defect/bug" in template_str
    assert "If this is a feature request or improvement" in template_str
    assert "Do NOT invent a runtime failure or defect" in template_str
    assert "If this is a question or documentation request" in template_str
    assert "Do NOT invent a software failure" in template_str


# ------------------------------------------------------------------------------
# 9. Evidence truncation preserves file paths and line references
# ------------------------------------------------------------------------------
def test_evidence_truncation_preserves_file_paths_and_line_references():
    large_lines = [f"line_{i} = do_work({i})" for i in range(1, 151)]
    large_chunk = {
        "file_path": "backend/app/large_worker.py",
        "start_line": 100,
        "end_line": 250,
        "content": "\n".join(large_lines),
    }

    formatted = _format_evidence_context(
        [large_chunk],
        max_chars_per_chunk=1000,
        max_lines_per_chunk=30,
        max_total_chars=5000,
    )

    # Must preserve exact citation header with file path and line numbers
    assert "[1] backend/app/large_worker.py (L100-L250):" in formatted
    # Must report truncation explicitly with original range
    assert "... [Truncated:" in formatted
    assert "original range L100-L250" in formatted
    # Must not contain all 150 lines
    assert "line_150" not in formatted
    assert "line_1" in formatted


# ------------------------------------------------------------------------------
# 10. Missing embeddings do not trigger the unapproved production fallback
# ------------------------------------------------------------------------------
def test_missing_embeddings_do_not_trigger_unapproved_fallback():
    # If content_embedding is None, cosine_similarity is 0.0,
    # and the score MUST strictly use (0.50 * 0.0) + (0.30 * keyword_overlap) + path_boost + concept_match_boost
    query = "database connection timeout"
    query_emb = [0.1] * 128
    content = "database connection handler"
    file_path = "db/connection.py"

    score_without_emb = EmbeddingService.hybrid_relevance_score(
        query=query,
        query_embedding=query_emb,
        content=content,
        content_embedding=None,
        file_path=file_path,
    )

    # Calculate what the unapproved fallback would have produced:
    # combined = keyword_overlap + path_boost + concept_match_boost (where vector_sim weight was omitted)
    query_terms = {"database", "connection", "timeout"}
    content_terms = {"database", "connection", "handler", "db", "py"}
    kw_overlap = len(query_terms.intersection(content_terms)) / len(query_terms)  # 2/3 = 0.6667
    path_boost = 0.15
    concept_match_boost = 0.20  # "database" matches concept "db" in CONCEPT_MAP

    unapproved_fallback_score = round(min(1.0, kw_overlap + path_boost + concept_match_boost), 4)  # 1.0

    # Standard formula with vector_sim=0: (0.50 * 0.0) + (0.30 * 0.6667) + 0.15 + 0.20 = 0.55
    standard_score = round(min(1.0, (0.30 * kw_overlap) + path_boost + concept_match_boost), 4)

    assert score_without_emb == standard_score
    assert score_without_emb != unapproved_fallback_score
