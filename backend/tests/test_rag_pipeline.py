import asyncio
from datetime import datetime, timezone
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import settings
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.services.code_chunker import CodeChunker, normalize_content
from app.services.embedding_service import EmbeddingService, EMBEDDING_DIM
from app.services.llm_service import LLMResponse, LLMService, LLMServiceError
from app.services.rag_service import RAGService


# ==============================================================================
# 1. Chunking and Ingestion Tests
# ==============================================================================

def test_recursive_chunker_basic_and_overlap():
    """Verifies RecursiveCharacterTextSplitter splits documents with configured chunk_size and overlap."""
    chunker = CodeChunker(chunk_size=120, chunk_overlap=30)
    text = (
        "Introduction to RepoMind RAG.\n\n"
        "RepoMind analyzes open-source repositories and issues using retrieval-augmented generation.\n\n"
        "It splits documentation into structured semantic paragraphs and overlaps adjacent segments.\n\n"
        "This ensures retrieval context retains sufficient syntactic cohesion for local LLMs."
    )
    chunks = chunker.chunk_document(
        document_id="doc_101",
        content=text,
        source_type="documentation",
        repository_id=1,
        repository_name="test/repomind",
    )

    assert len(chunks) >= 2
    assert all(c.document_id == "doc_101" for c in chunks)
    assert all(c.source_type == "documentation" for c in chunks)
    assert all(c.repository_id == 1 for c in chunks)
    assert all(c.chunk_hash != "" for c in chunks)
    # Check that chunks overlap or preserve context
    assert "RepoMind" in chunks[0].content


def test_chunker_metadata_preservation():
    """Verifies rich metadata is attached to every chunk."""
    chunker = CodeChunker()
    meta = {"author": "alice", "issue_number": 42, "state": "open"}
    chunks = chunker.chunk_document(
        document_id="issue_42",
        content="Bug: Memory leak when parsing large log files repeatedly in background task.",
        source_type="issue",
        source_url="https://github.com/test/repo/issues/42",
        repository_id=99,
        repository_name="test/repo",
        extra_metadata=meta,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.metadata["author"] == "alice"
    assert chunk.metadata["issue_number"] == 42
    assert chunk.metadata["source_type"] == "issue"
    assert chunk.metadata["source_url"] == "https://github.com/test/repo/issues/42"
    assert chunk.metadata["repository_id"] == 99
    assert chunk.metadata["repository_name"] == "test/repo"


def test_chunker_empty_and_oversized_documents():
    """Handles empty strings, whitespace, null characters, and oversized content."""
    chunker = CodeChunker(chunk_size=200, chunk_overlap=50)

    # Empty and whitespace
    assert chunker.chunk_document("empty_1", "") == []
    assert chunker.chunk_document("empty_2", "   \n\t  ") == []
    assert normalize_content("\x00\r\nHello\r\n\x00") == "Hello"

    # Oversized document
    large_text = "def process_data(item):\n    return item * 2\n\n" * 80
    chunks = chunker.chunk_document("large_doc", large_text, source_type="code")
    assert len(chunks) >= 5
    assert all(len(c.content) <= 350 for c in chunks)


@pytest.mark.asyncio
async def test_incremental_indexing_and_stale_chunk_removal(db_session, test_user):
    """Verifies incremental indexing avoids duplicate embeddings and deletes stale chunks."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=12345,
        full_name="org/incremental-test",
        name="incremental-test",
        owner="org",
        html_url="https://github.com/org/incremental-test",
    )
    db_session.add(repo)
    db_session.commit()

    rag = RAGService()

    # Initial indexing
    content_v1 = "First version of component documentation.\nParagraph explaining authentication."
    c1 = await rag.index_document(
        db=db_session,
        repository_id=repo.id,
        document_id="guide_1",
        content=content_v1,
        source_type="documentation",
    )
    assert c1 >= 1

    chunks_v1 = db_session.query(CodeChunk).filter(CodeChunk.document_id == "guide_1").all()
    assert len(chunks_v1) >= 1
    original_hashes = {c.chunk_hash for c in chunks_v1}

    # Re-indexing unchanged content: must not duplicate chunks
    c2 = await rag.index_document(
        db=db_session,
        repository_id=repo.id,
        document_id="guide_1",
        content=content_v1,
        source_type="documentation",
    )
    chunks_after_dup = db_session.query(CodeChunk).filter(CodeChunk.document_id == "guide_1").all()
    assert len(chunks_after_dup) == len(chunks_v1)

    # Update with new content: stale chunks must be replaced
    content_v2 = "Second completely rewritten guide about database migrations and schema indexes."
    await rag.index_document(
        db=db_session,
        repository_id=repo.id,
        document_id="guide_1",
        content=content_v2,
        source_type="documentation",
    )
    chunks_v2 = db_session.query(CodeChunk).filter(CodeChunk.document_id == "guide_1").all()
    new_hashes = {c.chunk_hash for c in chunks_v2}
    assert original_hashes != new_hashes


# ==============================================================================
# 2. Embeddings and Semantic Retrieval Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_embedding_generation_and_dimensional_consistency():
    """Verifies local embedding service produces dimensionally consistent normalized vectors."""
    service = EmbeddingService(provider="local")
    emb1 = await service.get_embedding("user authentication and JWT verification")
    emb2 = await service.get_embedding("database connection pooling and migrations")
    emb_empty = await service.get_embedding("")

    assert len(emb1) == EMBEDDING_DIM
    assert len(emb2) == EMBEDDING_DIM
    assert len(emb_empty) == EMBEDDING_DIM
    assert any(x != 0.0 for x in emb1)

    sim = service.cosine_similarity(emb1, emb2)
    assert 0.0 <= sim <= 1.0


@pytest.mark.asyncio
async def test_semantic_retrieval_and_repository_isolation(db_session, test_user):
    """Verifies semantic top-k retrieval, threshold filtering, and multi-tenant repository isolation."""
    # Create two repositories
    repo1 = Repository(
        user_id=test_user.id,
        github_repo_id=2001,
        full_name="tenant1/auth-service",
        name="auth-service",
        owner="tenant1",
        html_url="https://github.com/tenant1/auth-service",
    )
    repo2 = Repository(
        user_id=test_user.id,
        github_repo_id=2002,
        full_name="tenant2/billing-service",
        name="billing-service",
        owner="tenant2",
        html_url="https://github.com/tenant2/billing-service",
    )
    db_session.add_all([repo1, repo2])
    db_session.commit()

    rag = RAGService()

    # Index auth chunk in repo1
    await rag.index_document(
        db=db_session,
        repository_id=repo1.id,
        document_id="auth_file",
        content="def verify_jwt_token(token: str):\n    # verifies user jwt credentials and scope\n    return decode(token)",
        source_type="code",
        file_path="src/security.py",
    )

    # Index billing chunk in repo2
    await rag.index_document(
        db=db_session,
        repository_id=repo2.id,
        document_id="billing_file",
        content="def calculate_monthly_invoice(customer_id: int):\n    # computes taxes and subscription charges\n    return total",
        source_type="code",
        file_path="src/billing.py",
    )

    # Retrieve for auth query scoped to repo1
    results_repo1 = await rag.retrieve_evidence(
        db=db_session,
        query="verify jwt authentication token",
        repository_id=repo1.id,
        top_k=3,
        threshold=0.10,
    )
    assert len(results_repo1) == 1
    assert results_repo1[0]["file_path"] == "src/security.py"
    assert results_repo1[0]["repository_id"] == repo1.id

    # Cross-repository isolation: querying repo2 for auth query must not return repo1's chunks
    results_repo2 = await rag.retrieve_evidence(
        db=db_session,
        query="verify jwt authentication token",
        repository_id=repo2.id,
        top_k=3,
        threshold=0.30,
    )
    assert all(r["repository_id"] == repo2.id for r in results_repo2)


# ==============================================================================
# 3. RAG Generation & Grounding Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_rag_generation_supplies_evidence_to_llm(db_session, test_user):
    """Verifies retrieved repository chunks actually reach the generation model."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=3001,
        full_name="org/payment-repo",
        name="payment-repo",
        owner="org",
        html_url="https://github.com/org/payment-repo",
    )
    db_session.add(repo)
    db_session.commit()

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=4001,
        issue_number=17,
        title="Payment gateway timeout on checkout",
        body="Stripe webhook returns HTTP 504 during charge confirmation.",
        state="open",
        html_url="https://github.com/org/payment-repo/issues/17",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session.add(issue)
    db_session.commit()

    # Index evidence
    rag = RAGService()
    await rag.index_document(
        db=db_session,
        repository_id=repo.id,
        document_id="stripe_client",
        content="class StripeGateway:\n    async def charge(self):\n        # timeout threshold is 10s\n        pass",
        source_type="code",
        file_path="gateways/stripe.py",
    )

    # Mock LLM to capture prompt
    captured_prompts = []

    mock_llm = LLMService(primary_provider="mock")
    async def mock_generate(prompt, **kwargs):
        captured_prompts.append(prompt)
        return LLMResponse(
            content='{"category": "bug", "priority": "P1_HIGH", "confidence": 0.9, "root_cause_hypothesis": "Timeout threshold in gateways/stripe.py", "affected_components": ["gateways/stripe.py"]}',
            parsed_json={"category": "bug", "priority": "P1_HIGH", "confidence": 0.9, "root_cause_hypothesis": "Timeout threshold in gateways/stripe.py", "affected_components": ["gateways/stripe.py"]},
            provider="ollama",
            model="llama3.2",
        )
    mock_llm.generate = mock_generate
    rag.llm_service = mock_llm

    result = await rag.diagnose_issue_rag(db_session, issue)

    assert len(captured_prompts) == 1
    # Check that retrieved evidence reached the prompt
    assert "gateways/stripe.py" in captured_prompts[0]
    assert "StripeGateway" in captured_prompts[0]
    assert result["category"] == "bug"
    assert result["priority"] == "P1_HIGH"


# ==============================================================================
# 4. Provider Fallback Tests (Ollama Primary -> Gemini Fallback)
# ==============================================================================

@pytest.mark.asyncio
async def test_provider_ollama_success_no_gemini_call():
    """When Ollama succeeds, Gemini is never called."""
    service = LLMService(
        primary_provider="ollama",
        fallback_provider="gemini",
        external_fallback_enabled=True,
        gemini_api_key="fake-gemini-key",
    )

    service._call_ollama = AsyncMock(return_value="Local Llama generated answer.")
    service._call_gemini = AsyncMock()

    resp = await service.generate("Explain repository caching")

    assert resp.content == "Local Llama generated answer."
    assert resp.provider == "ollama"
    assert resp.fallback_used is False
    service._call_ollama.assert_called_once()
    service._call_gemini.assert_not_called()


@pytest.mark.asyncio
async def test_provider_ollama_fails_gemini_fallback_succeeds():
    """When Ollama fails with a connection error, it automatically falls back to Gemini."""
    service = LLMService(
        primary_provider="ollama",
        fallback_provider="gemini",
        external_fallback_enabled=True,
        gemini_api_key="valid-gemini-key",
        gemini_model="gemini-2.5-flash",
        max_retries=0,
    )

    service._call_ollama = AsyncMock(side_effect=ConnectionError("Failed to connect to Ollama:11434"))
    service._call_gemini = AsyncMock(return_value="Gemini fallback answer grounded in evidence.")

    resp = await service.generate("How to triage bug #12?")

    assert resp.content == "Gemini fallback answer grounded in evidence."
    assert resp.provider == "gemini"
    assert resp.model == "gemini-2.5-flash"
    assert resp.fallback_used is True
    service._call_ollama.assert_called_once()
    service._call_gemini.assert_called_once()


@pytest.mark.asyncio
async def test_provider_both_fail_returns_actionable_error():
    """When both Ollama and Gemini fail, a clear actionable LLMServiceError is raised."""
    service = LLMService(
        primary_provider="ollama",
        fallback_provider="gemini",
        external_fallback_enabled=True,
        gemini_api_key="valid-key",
        max_retries=0,
    )

    service._call_ollama = AsyncMock(side_effect=RuntimeError("Ollama service down"))
    service._call_gemini = AsyncMock(side_effect=RuntimeError("Gemini quota exceeded HTTP 429"))

    with pytest.raises(LLMServiceError) as exc_info:
        await service.generate("Query")

    err_msg = str(exc_info.value)
    assert "Both primary provider" in err_msg
    assert "Ollama Error" in err_msg
    assert "Gemini Error" in err_msg


@pytest.mark.asyncio
async def test_fallback_disabled_setting_prevents_gemini_call():
    """When external fallback is disabled, Gemini is never called even if configured."""
    service = LLMService(
        primary_provider="ollama",
        external_fallback_enabled=False,
        gemini_api_key="valid-key",
        max_retries=0,
    )

    service._call_ollama = AsyncMock(side_effect=ConnectionError("Ollama offline"))
    service._call_gemini = AsyncMock()

    with pytest.raises(LLMServiceError) as exc_info:
        await service.generate("Query")

    assert "External fallback to Gemini is disabled" in str(exc_info.value)
    service._call_gemini.assert_not_called()


@pytest.mark.asyncio
async def test_unconfigured_gemini_reports_actionable_error():
    """When Ollama fails and Gemini API key is missing, reports that fallback is unconfigured."""
    service = LLMService(
        primary_provider="ollama",
        external_fallback_enabled=True,
        gemini_api_key=None,
        max_retries=0,
    )

    service._call_ollama = AsyncMock(side_effect=ConnectionError("Ollama offline"))

    with pytest.raises(LLMServiceError) as exc_info:
        await service.generate("Query")

    assert "GEMINI_API_KEY is not configured" in str(exc_info.value)


# ==============================================================================
# 5. Live Local Ollama Verification Test
# ==============================================================================

@pytest.mark.asyncio
async def test_live_ollama_generation_if_available():
    """
    Directly exercises live local Ollama with llama3.2 if running locally.
    Gracefully skips if Ollama daemon is not running on localhost:11434.
    """
    import httpx
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            res = await client.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags")
            if res.status_code != 200:
                pytest.skip("Ollama is not running locally.")
    except Exception:
        pytest.skip("Ollama is not accessible locally.")

    service = LLMService(
        primary_provider="ollama",
        ollama_base_url=settings.OLLAMA_BASE_URL,
        ollama_model=settings.OLLAMA_MODEL,
        timeout_seconds=90,
        max_retries=0,
    )
    prompt = "Reply with exactly: {\"status\": \"ok\", \"ping\": \"pong\"}"
    resp = await service.generate(prompt=prompt)

    assert resp.provider == "ollama"
    assert resp.model == settings.OLLAMA_MODEL
    assert len(resp.content) > 0


# ==============================================================================
# 6. Proposed Solution, Type-Aware Analysis & Evidence Separation Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_rag_proposed_solution_generation(db_session, test_user):
    """Verifies that RAG diagnosis generates grounded proposed solutions with implementation steps, diff patch, and validation tests."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=98765,
        full_name="acme/cache-service",
        name="cache-service",
        owner="acme",
        html_url="https://github.com/acme/cache-service",
    )
    db_session.add(repo)
    db_session.commit()

    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/cache/lru.py",
        language="python",
        start_line=45,
        end_line=70,
        chunk_hash="hash_lru_1",
        content="def get(key):\n    if key not in cache:\n        raise KeyError(key)\n    return cache[key]",
        embedding=[0.05] * EMBEDDING_DIM,
        source_type="code",
        indexed_at=datetime.now(timezone.utc),
    )
    db_session.add(chunk)

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=10015,
        issue_number=15,
        title="KeyError in lru cache when key expires",
        body="Calling get() with an expired key throws unexpected KeyError instead of returning None.",
        state="open",
        html_url="https://github.com/acme/cache-service/issues/15",
    )
    db_session.add(issue)
    db_session.commit()

    mock_llm = MagicMock(spec=LLMService)
    mock_payload = {
        "category": "bug",
        "priority": "P2_MEDIUM",
        "confidence": 0.88,
        "root_cause_hypothesis": "Suspected cause: cache eviction raises KeyError rather than handling expiration gracefully.",
        "priority_rationale": "P2_MEDIUM is provisional based on functional impact reported by user.",
        "affected_components": ["src/cache/lru.py"],
        "evidence_breakdown": {
            "reporter_claims": ["get() throws KeyError on expired key"],
            "verified_facts": [{"fact": "get() explicitly raises KeyError", "citation": "src/cache/lru.py:L45-L70"}],
            "hypotheses": ["Cache cleanup worker did not remove the stale entry before lookup"],
            "unknowns": ["Python runtime version and expiration configuration"],
        },
        "proposed_solution": {
            "target_file": "src/cache/lru.py",
            "implementation_steps": [
                "Inspect get() in src/cache/lru.py",
                "Check whether key is expired before raising KeyError",
                "Return default value (None) if expired",
            ],
            "proposed_code_patch": "--- a/src/cache/lru.py\n+++ b/src/cache/lru.py\n@@ -46,3 +46,4 @@\n-    raise KeyError(key)\n+    return None",
            "verification_test_code": "def test_get_expired_key():\n    cache = LRUCache()\n    assert cache.get('expired') is None",
            "explanation": "Return None instead of KeyError on expired key lookup to conform to cache contract.",
        },
        "recommendations": [
            {
                "action_type": "fix",
                "action_title": "Handle expired keys gracefully in get()",
                "rationale": "Grounded in src/cache/lru.py",
                "severity": "medium",
            }
        ],
    }

    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps(mock_payload),
            parsed_json=mock_payload,
            provider="ollama",
            model="llama3.2",
            prompt_tokens=250,
            completion_tokens=180,
            fallback_used=False,
        )
    )

    rag = RAGService(llm_service=mock_llm)
    result = await rag.diagnose_issue_rag(db_session, issue)

    assert result["category"] == "bug"
    assert result["priority"] == "P2_MEDIUM"
    assert result["fix_target_file"] == "src/cache/lru.py"
    assert len(result["implementation_steps"]) == 3
    assert "--- a/src/cache/lru.py" in result["proposed_code_patch"]
    assert "test_get_expired_key" in result["verification_test_code"]
    assert len(result["reporter_claims"]) == 1
    assert len(result["verified_facts"]) == 1
    assert "Suspected cause" in result["root_cause_hypothesis"]


@pytest.mark.asyncio
async def test_rag_missing_context_suppresses_invented_files(db_session, test_user):
    """When the repository has no matching chunks, invented file paths are suppressed to prevent hallucinations."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=99999,
        full_name="acme/empty-repo",
        name="empty-repo",
        owner="acme",
        html_url="https://github.com/acme/empty-repo",
    )
    db_session.add(repo)
    db_session.commit()

    issue = Issue(
        repository_id=repo.id,
        github_issue_id=10001,
        issue_number=1,
        title="Unclear failure without code",
        body="System crashes randomly",
        state="open",
        html_url="https://github.com/acme/empty-repo/issues/1",
    )
    db_session.add(issue)
    db_session.commit()

    mock_llm = MagicMock(spec=LLMService)
    mock_payload = {
        "category": "bug",
        "priority": "P3_LOW",
        "confidence": 0.5,
        "root_cause_hypothesis": "The issue text does not establish the mechanism.",
        "priority_rationale": "P3_LOW is provisional because impact scope is unknown.",
        "affected_components": ["completely/invented/path.py"],
        "proposed_solution": {
            "target_file": "completely/invented/path.py",
            "implementation_steps": ["Investigate logs"],
            "proposed_code_patch": None,
            "verification_test_code": None,
            "explanation": "No verified code path exists in repository.",
        },
    }

    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps(mock_payload),
            parsed_json=mock_payload,
            provider="ollama",
            model="llama3.2",
            prompt_tokens=100,
            completion_tokens=50,
            fallback_used=False,
        )
    )

    rag = RAGService(llm_service=mock_llm)
    result = await rag.diagnose_issue_rag(db_session, issue)

    # Invented path must be suppressed because empty-repo has no matching chunks
    assert result["fix_target_file"] is None
    assert result["affected_components"] == []


def test_issue_analysis_properties_and_pydantic_schema(test_user):
    """Verifies that IssueAnalysis properties correctly extract steps, claims, citations, and unknowns."""
    from app.models.issue_analysis import IssueAnalysis
    from app.schemas.issue_analysis import IssueAnalysisResponse

    analysis = IssueAnalysis(
        issue_id=101,
        category="documentation",
        priority="P3_LOW",
        confidence=0.85,
        model_version="repomind-triage-v1.4-evidence",
        root_cause_hypothesis="Documentation Clarification: The quickstart guide omits auth token setup.",
        stack_trace_detected=False,
        reproduction_steps_detected=False,
        affected_components=["docs/quickstart.md"],
        fix_target_file="docs/quickstart.md",
        proposed_code_patch="--- docs/quickstart.md\n+++ docs/quickstart.md\n@@ -10,1 +10,2 @@\n+Add REPOMIND_TOKEN",
        verification_test_code="npm run test:docs",
        patch_explanation=(
            "### Implementation Steps:\n"
            "1. Open docs/quickstart.md\n"
            "2. Add export REPOMIND_TOKEN=... to installation steps\n"
            "3. Verify markdown renders cleanly\n\n"
            "### Design & Rationale:\n"
            "Users need the auth token configured before running example commands."
        ),
        issue_facts=[
            {"kind": "github_issue", "label": "Issue #5", "value": "Missing quickstart auth"},
            {"kind": "reporter_claim", "label": "Reported Claim", "value": "Auth token is not mentioned in quickstart"},
        ],
        repository_evidence=[
            {
                "file_path": "docs/quickstart.md",
                "start_line": 1,
                "end_line": 25,
                "matched_terms": ["quickstart", "token"],
                "snippet": "# Quickstart Guide\nRun `repomind start`",
            }
        ],
        assumptions=[
            "RepoMind has not tested whether omitting the token fails in all environments.",
            "Missing environment details from reporter.",
        ],
        priority_rationale="P3_LOW is provisional because documentation clarification does not cause service outages.",
    )

    # 1. Implementation steps property
    steps = analysis.implementation_steps
    assert len(steps) == 3
    assert steps[0] == "Open docs/quickstart.md"
    assert steps[1] == "Add export REPOMIND_TOKEN=... to installation steps"
    assert steps[2] == "Verify markdown renders cleanly"

    # 2. Reporter claims property
    claims = analysis.reporter_claims
    assert len(claims) == 2
    assert claims[1]["value"] == "Auth token is not mentioned in quickstart"

    # 3. Repository facts citations property
    facts = analysis.repository_facts
    assert len(facts) == 1
    assert facts[0]["citation"] == "docs/quickstart.md:L1-L25"
    assert facts[0]["file_path"] == "docs/quickstart.md"

    # 4. Unknowns property
    unknowns = analysis.unknowns
    assert len(unknowns) == 2
    assert "Missing environment details" in unknowns[1]

    # 5. Serialization through IssueAnalysisResponse
    analysis.id = 1
    analysis.analyzed_at = datetime.now(timezone.utc)
    resp = IssueAnalysisResponse.model_validate(analysis)

    assert resp.category == "documentation"
    assert resp.priority == "P3_LOW"
    assert resp.fix_target_file == "docs/quickstart.md"
    assert len(resp.implementation_steps) == 3
    assert len(resp.reporter_claims) == 2
    assert len(resp.repository_facts) == 1
    assert resp.repository_facts[0]["citation"] == "docs/quickstart.md:L1-L25"
    assert len(resp.unknowns) == 2


def test_priority_provisional_when_impact_unknown():
    """Verifies that priority evaluation preserves provisional priority when impact is unknown or ambiguous."""
    from app.services.triage_service import TriageService

    service = TriageService()
    issue_text = "I ran into a problem with the dashboard. It didn't load properly."
    category, _ = service.classify_category("Dashboard issue", issue_text, None, False)
    priority, score = service.estimate_priority(category, issue_text, False, False)
    rationale = service.priority_rationale(priority, [], issue_text, category)

    assert priority == "P3_LOW"
    assert "provisional" in rationale.lower()
    # Ensure heuristic score is not presented as a probability
    assert "probability" not in rationale.lower()
