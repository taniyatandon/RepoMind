from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.code_chunk import CodeChunk
from app.models.conversation import ChatMessage, Conversation
from app.models.repository import Repository
from app.models.user import User
from app.security import create_access_token
from app.services.conversation_service import (
    extract_code_symbols_and_files,
    extract_patch_from_text,
    is_solution_requested,
    is_test_requested,
)
from app.services.llm_service import LLMResponse

PRECOMPUTED_HASH = "$argon2id$v=19$m=65536,t=3,p=4$R/W2lLnx+qVCeldzPw+Udw$jDeRBa6LcPqcXIxitmnyztNhujqz2XKQ+uxrOo8O3xM"


@pytest.fixture
def auth_headers(test_user: User):
    token = create_access_token(data={"sub": test_user.email})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def fastapi_repo(db_session: Session, test_user: User) -> Repository:
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=99901,
        full_name="fastapi/fastapi",
        name="fastapi",
        owner="fastapi",
        description="FastAPI framework, high performance, easy to learn, fast to code, ready for production",
        html_url="https://github.com/fastapi/fastapi",
        language="Python",
        open_issues_count=10,
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    chunks = [
        CodeChunk(
            repository_id=repo.id,
            file_path="fastapi/exception_handlers.py",
            chunk_hash="hash_exc",
            start_line=20,
            end_line=30,
            content=(
                "async def request_validation_exception_handler(\n"
                "    request: Request, exc: RequestValidationError\n"
                ") -> JSONResponse:\n"
                "    return JSONResponse(\n"
                "        status_code=HTTP_422_UNPROCESSABLE_ENTITY,\n"
                "        content={\"detail\": jsonable_encoder(exc.errors())},\n"
                "    )\n"
            ),
            source_type="code",
        ),
        CodeChunk(
            repository_id=repo.id,
            file_path="fastapi/encoders.py",
            chunk_hash="hash_enc",
            start_line=270,
            end_line=290,
            content=(
                "def jsonable_encoder(obj: Any, ...) -> Any:\n"
                "    if isinstance(obj, (str, int, float, type(None))):\n"
                "        return obj\n"
            ),
            source_type="code",
        ),
        CodeChunk(
            repository_id=repo.id,
            file_path="fastapi/applications.py",
            chunk_hash="hash_app",
            start_line=1025,
            end_line=1040,
            content=(
                "self.exception_handlers.setdefault(\n"
                "    RequestValidationError, request_validation_exception_handler\n"
                ")\n"
            ),
            source_type="code",
        ),
        CodeChunk(
            repository_id=repo.id,
            file_path="tests/test_allow_inf_nan_in_enforcing.py",
            chunk_hash="hash_test",
            start_line=40,
            end_line=60,
            content=(
                "def test_allow_inf_nan_disabled():\n"
                "    response = client.post('/items', json={'val': float('nan')})\n"
                "    assert response.status_code == 422\n"
            ),
            source_type="code",
        ),
    ]
    db_session.add_all(chunks)
    db_session.commit()
    return repo


# ==============================================================================
# 1. Helper Unit Tests (Intent, Symbol Extraction, Patch Extraction)
# ==============================================================================

def test_intent_detection():
    assert is_solution_requested("What is the proposed solution to fix this?")
    assert is_solution_requested("Provide an evidence-grounded unified diff patch.")
    assert is_solution_requested("What is the smallest correct source-code change?")
    assert not is_solution_requested("Where is the function defined?")

    assert is_test_requested("Which regression tests should verify the fix?")
    assert is_test_requested("How to test this failure?")
    assert not is_test_requested("Show the architecture overview")


def test_symbol_and_file_extraction():
    text = "In fastapi/exception_handlers.py, how does request_validation_exception_handler call jsonable_encoder?"
    files, symbols = extract_code_symbols_and_files(text)
    assert "fastapi/exception_handlers.py" in files
    assert "request_validation_exception_handler" in symbols
    assert "jsonable_encoder" in symbols


def test_patch_extraction():
    diff_text = (
        "Here is the patch:\n"
        "```diff\n"
        "--- a/fastapi/encoders.py\n"
        "+++ b/fastapi/encoders.py\n"
        "@@ -270,3 +270,6 @@\n"
        "     if isinstance(obj, (str, int, float, type(None))):\n"
        "+        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):\n"
        "+            return None\n"
        "         return obj\n"
        "```\n"
    )
    extracted = extract_patch_from_text(diff_text)
    assert extracted is not None
    assert "--- a/fastapi/encoders.py" in extracted
    assert "+++ b/fastapi/encoders.py" in extracted


# ==============================================================================
# 2. Scope & Hybrid Routing Enforcement Tests
# ==============================================================================

@patch("app.services.llm_service.LLMService.generate")
def test_conversation_without_repo_explains_scope(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
):
    """When zero repos exist, codebase-specific queries return onboarding guidance while general questions work via AI."""
    mock_llm.return_value = LLMResponse(
        content="Python is a high-level programming language known for readability and versatility.",
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"title": "General Chat", "repository_id": None},
    )
    assert c_res.status_code == 201
    conv_id = c_res.json()["id"]

    # 1. Codebase-specific question without any indexed repo explains how to connect & index a repository
    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "Explain my project's architecture."},
    )
    assert msg_res.status_code == 200
    body = msg_res.json()
    assert "Connect & Analyze" in body["content"]
    assert body["message_metadata"]["response_mode"] == "insufficient_evidence"
    assert body["message_metadata"]["repository_id"] is None
    mock_llm.assert_not_called()

    # 2. General programming question works directly without requiring a connected repository
    gen_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "What is Python?"},
    )
    assert gen_res.status_code == 200
    gen_body = gen_res.json()
    assert gen_body["message_metadata"]["response_mode"] == "general_ai"
    assert gen_body["message_metadata"]["query_route"] == "general_ai"
    assert gen_body["message_metadata"]["citations"] == []
    assert "Python" in gen_body["content"]
    assert mock_llm.await_count == 1


# ==============================================================================
# 3. Exact Function & Class Lookup with Citations
# ==============================================================================

@patch("app.services.llm_service.LLMService.generate")
def test_exact_symbol_lookup_retrieves_definitions(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    fastapi_repo: Repository,
):
    """Querying for request_validation_exception_handler retrieves its exact file and line definition."""
    mock_llm.return_value = LLMResponse(
        content=(
            "### Verified Fact\n"
            "`request_validation_exception_handler` is defined in `fastapi/exception_handlers.py:20-30` "
            "and registered in `fastapi/applications.py:1025-1040`."
        ),
        provider="ollama",
        model="llama3.2",
    )

    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": fastapi_repo.id, "title": "Symbol Lookup"},
    )
    assert c_res.status_code == 201
    conv_id = c_res.json()["id"]

    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "Where is request_validation_exception_handler defined and registered?"},
    )
    assert msg_res.status_code == 200
    meta = msg_res.json()["message_metadata"]
    citations = meta.get("citations", [])
    cited_files = [c["file_path"] for c in citations]

    assert "fastapi/exception_handlers.py" in cited_files
    assert any(c["file_path"] == "fastapi/exception_handlers.py" and c["start_line"] == 20 for c in citations)


# ==============================================================================
# 4. Contextual Dialogue Enrichment
# ==============================================================================

@patch("app.services.llm_service.LLMService.generate")
def test_contextual_follow_up_retrieves_relevant_files(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    fastapi_repo: Repository,
):
    """Follow up questions with pronouns/short queries inherit dialogue context symbols."""
    mock_llm.return_value = LLMResponse(
        content="Grounded answer based on encoders and exception_handlers.",
        provider="ollama",
        model="llama3.2",
    )

    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": fastapi_repo.id, "title": "Multi-Turn Dialogue"},
    )
    assert c_res.status_code == 201
    conv_id = c_res.json()["id"]

    # Turn 1: Discusses jsonable_encoder and RequestValidationError
    client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How does jsonable_encoder handle NaN in RequestValidationError?"},
    )

    # Turn 2: Follow-up question with pronoun
    msg_res2 = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "What is the smallest change to fix it?"},
    )
    assert msg_res2.status_code == 200

    # Ensure LLM was invoked with enriched prompt containing both dialogue and code evidence
    prompt = mock_llm.call_args.kwargs.get("prompt", "")
    assert "=== CURRENT RETRIEVED REPOSITORY EVIDENCE ===" in prompt
    assert "=== RECENT DIALOGUE CONTEXT (Reference Only) ===" in prompt
    assert "jsonable_encoder" in prompt


# ==============================================================================
# 5. Proposed Solution and AST Patch Validation
# ==============================================================================

@patch("app.services.llm_service.LLMService.generate")
def test_proposed_solution_generates_and_validates_patch(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    fastapi_repo: Repository,
):
    """When solution is requested, generated unified diff is validated with AST and recorded in metadata."""
    sample_solution = (
        "## Proposed Solution: FastAPI NaN 500 Handling\n\n"
        "### 1. Root Cause Summary\n"
        "In `fastapi/encoders.py:270-290`, `jsonable_encoder` treats `float('nan')` as a raw float and returns it unmodified.\n"
        "Starlette's `JSONResponse` rejects NaN values, causing HTTP 500.\n\n"
        "### 2. Target File(s)\n"
        "`fastapi/encoders.py` (lines 270-290)\n\n"
        "### 3. Modification Rationale\n"
        "Sanitize non-finite floats in `jsonable_encoder` so that validation error responses can be serialized as valid JSON.\n\n"
        "### 4. Unified Diff Patch\n"
        "```diff\n"
        "--- a/fastapi/encoders.py\n"
        "+++ b/fastapi/encoders.py\n"
        "@@ -270,3 +270,6 @@\n"
        "     if isinstance(obj, (str, int, float, type(None))):\n"
        "+        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):\n"
        "+            return None\n"
        "         return obj\n"
        "```\n\n"
        "### 5. Detailed Explanation\n"
        "Transforms NaN and Inf values into JSON-compliant `null` before serialization.\n\n"
        "### 6. Regression Tests\n"
        "In `tests/test_allow_inf_nan_in_enforcing.py:40-60`, verify `test_allow_inf_nan_disabled` returns 422.\n\n"
        "### 7. Patch Validation Results\n"
        "AST validated and syntactically clean.\n\n"
        "### 8. Limitations & Edge Cases\n"
        "Only affects encoding via `jsonable_encoder`."
    )
    mock_llm.return_value = LLMResponse(
        content=sample_solution,
        provider="ollama",
        model="llama3.2",
    )

    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": fastapi_repo.id, "title": "Patch Test"},
    )
    assert c_res.status_code == 201
    conv_id = c_res.json()["id"]

    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "What is the smallest correct source-code change to fix the FastAPI NaN 500 error?"},
    )
    assert msg_res.status_code == 200
    body = msg_res.json()
    meta = body["message_metadata"]

    assert meta.get("has_patch") is True
    patch_val = meta.get("patch_validation")
    assert patch_val is not None
    assert patch_val["hunk_structure_valid"] is True
    assert patch_val["syntax_valid"] is True
    assert "fastapi/encoders.py" in patch_val["target_files"]


@patch("app.services.llm_service.LLMService.generate")
def test_all_repositories_mode_retrieves_owned_repos_only_and_preserves_attribution(
    mock_llm: AsyncMock,
    client: TestClient,
    db_session: Session,
    test_user: User,
    auth_headers: dict,
    fastapi_repo: Repository,
):
    """All Repositories (repository_id=None) retrieves across user-owned repos only, preserves distinct same-named files, and fails closed on off-topic queries."""
    second_repo = Repository(
        user_id=test_user.id,
        github_repo_id=99902,
        full_name="repodev/billing-service",
        name="billing-service",
        owner="repodev",
        description="Billing microservice",
        html_url="https://github.com/repodev/billing-service",
        language="Python",
        open_issues_count=1,
    )
    intruder_user = User(
        email="intruder@repomind.io",
        username="intruder",
        password_hash=PRECOMPUTED_HASH,
        is_active=True,
    )
    db_session.add_all([second_repo, intruder_user])
    db_session.commit()
    db_session.refresh(second_repo)
    db_session.refresh(intruder_user)

    foreign_repo = Repository(
        user_id=intruder_user.id,
        github_repo_id=99903,
        full_name="intruder/private-secret",
        name="private-secret",
        owner="intruder",
        description="Should never be visible to test_user",
        html_url="https://github.com/intruder/private-secret",
        language="Python",
        open_issues_count=0,
    )
    db_session.add(foreign_repo)
    db_session.commit()
    db_session.refresh(foreign_repo)

    db_session.add_all([
        CodeChunk(
            repository_id=second_repo.id,
            file_path="app/billing.py",
            chunk_hash="billing_1",
            start_line=10,
            end_line=28,
            language="python",
            source_type="code",
            content=(
                "def calculate_invoice_total(subtotal_cents: int, tax_bps: int) -> int:\n"
                "    return subtotal_cents + (subtotal_cents * tax_bps) // 10000\n"
            ),
        ),
        CodeChunk(
            repository_id=fastapi_repo.id,
            file_path="app/main.py",
            chunk_hash="fastapi_main_1",
            start_line=1,
            end_line=15,
            language="python",
            source_type="code",
            content="def create_app():\n    return FastAPI()\n",
        ),
        CodeChunk(
            repository_id=second_repo.id,
            file_path="app/main.py",
            chunk_hash="billing_main_1",
            start_line=1,
            end_line=15,
            language="python",
            source_type="code",
            content="def calculate_invoice_total_entry():\n    return calculate_invoice_total(100, 500)\n",
        ),
        CodeChunk(
            repository_id=foreign_repo.id,
            file_path="app/secret_vault.py",
            chunk_hash="foreign_1",
            start_line=1,
            end_line=15,
            language="python",
            source_type="code",
            content="def calculate_invoice_total_secret():\n    return 'TOP_SECRET_LEAK'\n",
        ),
    ])
    db_session.commit()

    mock_llm.return_value = LLMResponse(
        content="In `repodev/billing-service`, `calculate_invoice_total` is implemented in `app/billing.py:10-28`.",
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )

    conv_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"title": "All Repos Inquiry", "repository_id": None},
    )
    assert conv_res.status_code == 201
    conv_id = conv_res.json()["id"]

    # 1. Cross-repository question finds owned billing-service code and excludes foreign_repo
    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How does calculate_invoice_total calculate taxes?"},
    )
    assert msg_res.status_code == 200
    body = msg_res.json()
    meta = body["message_metadata"]
    citations = meta.get("citations", [])
    assert meta["repository_id"] is None
    assert meta["response_mode"] == "ai_answer"
    assert any(
        c["file_path"] == "app/billing.py" and c["repository_name"] == "repodev/billing-service" and c["start_line"] == 10
        for c in citations
    )
    assert all(c["repository_name"] != "intruder/private-secret" for c in citations)

    # 2. Off-topic general trivia must fail closed (insufficient_evidence), not answer Paris
    calls_before = mock_llm.await_count
    offtopic_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How is kubernetes_ingress_controller configured in this codebase?"},
    )
    assert offtopic_res.status_code == 200
    off_body = offtopic_res.json()
    assert off_body["message_metadata"]["response_mode"] == "insufficient_evidence"
    assert off_body["message_metadata"]["citations"] == []
    assert mock_llm.await_count == calls_before


def test_hybrid_query_router_handles_all_five_canonical_patterns_and_followups():
    """Validates General AI, Repo-Grounded RAG, Hybrid comparison routing, and contextual follow-up inheritance."""
    from types import SimpleNamespace
    from app.services.chatbot_rag_service import analyze_chat_query, route_chat_query

    # 1. Pure general questions route to general_ai regardless of repo availability
    for q in (
        "What is Python?",
        "What is JWT?",
        "Explain Java OOP concepts",
        "Explain SQL vs NoSQL",
        "What are REST APIs?",
    ):
        a = analyze_chat_query(q)
        d_no_repo = route_chat_query(q, a, [], has_selected_repo=False, has_indexed_repos=False)
        d_with_repo = route_chat_query(q, a, [], has_selected_repo=True, has_indexed_repos=True)
        assert d_no_repo.route == "general_ai", f"Expected general_ai for {q!r} without repo"
        assert d_with_repo.route == "general_ai", f"Expected general_ai for {q!r} with repo"

    # 2. Repository-targeted questions route to repo_grounded and request onboarding only if unindexed
    for q in (
        "How does JWT authentication work in my project?",
        "Explain my project's architecture.",
    ):
        a = analyze_chat_query(q, is_architecture=("architecture" in q.lower()))
        d_no_repo = route_chat_query(q, a, [], has_selected_repo=False, has_indexed_repos=False)
        d_with_repo = route_chat_query(q, a, [], has_selected_repo=True, has_indexed_repos=True)
        assert d_no_repo.route == "repo_grounded"
        assert d_no_repo.needs_repo_onboarding is True
        assert d_with_repo.route == "repo_grounded"
        assert d_with_repo.needs_repo_onboarding is False

    # 3. Hybrid comparative prompts route to hybrid
    hq = "Explain JWT and compare it with how my project implements it."
    ha = analyze_chat_query(hq)
    hd = route_chat_query(hq, ha, [], has_selected_repo=True, has_indexed_repos=True)
    assert hd.route == "hybrid"
    assert hd.has_general_intent is True
    assert hd.has_repo_intent is True

    # 4. Contextual follow-up preserves general_ai turn mode unless user pivots to repo
    gen_hist = [
        SimpleNamespace(role="user", content="What is JWT?", message_metadata=None),
        SimpleNamespace(role="assistant", content="JWT is JSON Web Token.", message_metadata={"response_mode": "general_ai", "citations": []}),
    ]
    fu_gen = analyze_chat_query("Show me a short payload example for it.", gen_hist)
    assert route_chat_query("Show me a short payload example for it.", fu_gen, gen_hist, has_selected_repo=True, has_indexed_repos=True).route == "general_ai"

    fu_pivot = analyze_chat_query("How does my project verify it?", gen_hist)
    assert route_chat_query("How does my project verify it?", fu_pivot, gen_hist, has_selected_repo=True, has_indexed_repos=True).route == "repo_grounded"


@patch("app.services.llm_service.LLMService.generate")
def test_hybrid_and_general_conversations_with_indexed_repo(
    mock_llm: AsyncMock,
    client: TestClient,
    db_session: Session,
    auth_headers: dict,
    fastapi_repo: Repository,
):
    """When a repo IS indexed, general conceptual queries skip RAG while hybrid queries retrieve verified citations."""
    db_session.add(
        CodeChunk(
            repository_id=fastapi_repo.id,
            file_path="fastapi/security/jwt_auth.py",
            chunk_hash="jwt_chunk_hybrid",
            start_line=15,
            end_line=35,
            language="python",
            source_type="code",
            content="def verify_jwt_signature(token: str, secret: str) -> dict:\n    return decode_hs256(token, secret)\n",
        )
    )
    db_session.commit()

    conv_id = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": fastapi_repo.id, "title": "Hybrid Flow"},
    ).json()["id"]

    # 1. "What is JWT?" -> general_ai (no repo citations attached or needed)
    mock_llm.return_value = LLMResponse(
        content="### General Concepts\nJWT stands for JSON Web Token (RFC 7519).",
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    r_gen = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "What is JWT?"},
    )
    assert r_gen.status_code == 200
    g_body = r_gen.json()
    assert g_body["message_metadata"]["response_mode"] == "general_ai"
    assert g_body["message_metadata"]["query_route"] == "general_ai"
    assert g_body["message_metadata"]["citations"] == []

    # 2. Hybrid comparison -> retrieves verified repo chunk + returns hybrid_answer with citations
    mock_llm.return_value = LLMResponse(
        content=(
            "### General Concepts & Best Practices\n"
            "JWT uses signed header, payload, and signature segments.\n\n"
            "### In Your Repository (`fastapi/fastapi`)\n"
            "`verify_jwt_signature` decodes HS256 tokens in `fastapi/security/jwt_auth.py:15-35`."
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    r_hyb = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "Explain JWT and compare it with how my project implements it."},
    )
    assert r_hyb.status_code == 200
    h_body = r_hyb.json()
    h_meta = h_body["message_metadata"]
    assert h_meta["response_mode"] == "hybrid_answer"
    assert h_meta["query_route"] == "hybrid"
    assert any(c["file_path"] == "fastapi/security/jwt_auth.py" and c["start_line"] == 15 for c in h_meta["citations"])
    assert "Verification Notice" not in h_body["content"]
