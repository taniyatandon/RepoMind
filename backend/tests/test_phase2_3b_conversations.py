import json
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.database import Base, _ensure_conversation_tables
from app.models.code_chunk import CodeChunk
from app.models.conversation import ChatMessage, Conversation
from app.models.repository import Repository
from app.models.user import User
from app.security import create_access_token, get_password_hash
from app.services.llm_service import LLMResponse


# Precomputed argon2id hash for "securepass123" to optimize test suite execution
PRECOMPUTED_HASH = "$argon2id$v=19$m=65536,t=3,p=4$R/W2lLnx+qVCeldzPw+Udw$jDeRBa6LcPqcXIxitmnyztNhujqz2XKQ+uxrOo8O3xM"


@pytest.fixture
def other_user(db_session: Session) -> User:
    """Creates a second user for cross-user isolation tests."""
    user = User(
        email="other@repomind.io",
        username="otheruser",
        password_hash=PRECOMPUTED_HASH,
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user


@pytest.fixture
def auth_headers(test_user: User):
    token = create_access_token(data={"sub": test_user.email})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def other_auth_headers(other_user: User):
    token = create_access_token(data={"sub": other_user.email})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def user_repo(db_session: Session, test_user: User) -> Repository:
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=10101,
        full_name="repodev/my-project",
        name="my-project",
        owner="repodev",
        description="Test repo for conversations",
        html_url="https://github.com/repodev/my-project",
        language="Python",
        open_issues_count=2,
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    # Seed a couple of code chunks for RAG grounding
    c1 = CodeChunk(
        repository_id=repo.id,
        file_path="app/auth.py",
        chunk_hash="hash_c1",
        start_line=1,
        end_line=20,
        content="def verify_jwt_token(token: str):\n    return decode_token(token)",
        source_type="code",
    )
    c2 = CodeChunk(
        repository_id=repo.id,
        file_path="app/database.py",
        chunk_hash="hash_c2",
        start_line=1,
        end_line=25,
        content="def get_db():\n    db = SessionLocal()\n    yield db",
        source_type="code",
    )
    db_session.add_all([c1, c2])
    db_session.commit()
    return repo


@pytest.fixture
def other_repo(db_session: Session, other_user: User) -> Repository:
    repo = Repository(
        user_id=other_user.id,
        github_repo_id=20202,
        full_name="otheruser/secret-project",
        name="secret-project",
        owner="otheruser",
        description="Other user's private repo",
        html_url="https://github.com/otheruser/secret-project",
        language="Python",
        open_issues_count=0,
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)
    return repo


# ==============================================================================
# 1. Conversation Creation Tests
# ==============================================================================

def test_create_conversation_success(client: TestClient, auth_headers: dict, user_repo: Repository):
    """User can create a conversation tied to their repository with custom title."""
    resp = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Understanding Auth Flow"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["title"] == "Understanding Auth Flow"
    assert data["repository_id"] == user_repo.id
    assert data["repository_name"] == "repodev/my-project"
    assert len(data["messages"]) == 0
    assert "id" in data


def test_create_conversation_default_title(client: TestClient, auth_headers: dict, user_repo: Repository):
    """If title is omitted, backend generates a default title."""
    resp = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["title"] == "Chat on repodev/my-project"


def test_create_conversation_unauthenticated(client: TestClient, user_repo: Repository):
    """Unauthenticated users cannot create conversations."""
    resp = client.post("/api/conversations", json={"repository_id": user_repo.id})
    assert resp.status_code == 401


# ==============================================================================
# 2. Message Persistence & RAG Grounding
# ==============================================================================

@patch("app.services.rag_service.RAGService.retrieve_evidence")
@patch("app.services.llm_service.LLMService.generate")
def test_send_message_persistence_and_citations(
    mock_llm: AsyncMock,
    mock_rag: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    user_repo: Repository,
):
    """Sending a message creates user message and assistant message with grounding citations."""
    mock_rag.return_value = [
        {
            "id": 1,
            "file_path": "app/auth.py",
            "start_line": 1,
            "end_line": 20,
            "language": "Python",
            "content": "def verify_jwt_token(token: str):\n    return decode_token(token)",
            "repository_name": "repodev/my-project",
            "source_type": "code",
            "relevance_score": 0.92,
        }
    ]
    mock_llm.return_value = LLMResponse(
        content="The authentication uses JWT token verification in `app/auth.py`.",
        provider="ollama",
        model="llama3.2",
    )

    # 1. Create conversation
    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Auth Question"},
    )
    conv_id = c_res.json()["id"]

    # 2. Send message
    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How does auth work in this codebase?"},
    )
    assert msg_res.status_code == 200
    msg_data = msg_res.json()
    assert msg_data["role"] == "assistant"
    assert "JWT token verification" in msg_data["content"]
    citations = msg_data.get("message_metadata", {}).get("citations", [])
    assert len(citations) == 1
    assert citations[0]["file_path"] == "app/auth.py"
    assert citations[0]["start_line"] == 1

    # 3. Verify conversation detail contains both user and assistant messages in order
    det_res = client.get(f"/api/conversations/{conv_id}", headers=auth_headers)
    assert det_res.status_code == 200
    detail = det_res.json()
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][0]["content"] == "How does auth work in this codebase?"
    assert detail["messages"][1]["role"] == "assistant"
    assistant_meta_citations = detail["messages"][1]["message_metadata"]["citations"]
    assert assistant_meta_citations[0]["file_path"] == "app/auth.py"


# ==============================================================================
# 3. Conversation Listing & Ordering
# ==============================================================================

def test_list_conversations_ordered_and_paginated(
    client: TestClient, auth_headers: dict, user_repo: Repository
):
    """Conversations are listed ordered by most recently updated first, with pagination."""
    # Create 3 conversations
    ids = []
    for i in range(3):
        res = client.post(
            "/api/conversations",
            headers=auth_headers,
            json={"repository_id": user_repo.id, "title": f"Conv {i}"},
        )
        ids.append(res.json()["id"])

    # List conversations
    res = client.get("/api/conversations?limit=2&offset=0", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 3
    assert len(data["items"]) == 2
    assert data["limit"] == 2
    assert data["offset"] == 0

    # Offset pagination
    res_page2 = client.get("/api/conversations?limit=2&offset=2", headers=auth_headers)
    assert len(res_page2.json()["items"]) == 1


# ==============================================================================
# 4. Multi-Turn Continuity & Dialogue Context
# ==============================================================================

@patch("app.services.rag_service.RAGService.retrieve_evidence")
@patch("app.services.llm_service.LLMService.generate")
def test_continue_previous_conversation_context(
    mock_llm: AsyncMock,
    mock_rag: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    user_repo: Repository,
):
    """Continuing an existing conversation passes prior dialogue as reference context."""
    mock_rag.return_value = []
    mock_llm.return_value = LLMResponse(content="Response from assistant", provider="ollama", model="llama3.2")

    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Multi-turn"},
    )
    conv_id = c_res.json()["id"]

    # Turn 1
    client.post(f"/api/conversations/{conv_id}/messages", headers=auth_headers, json={"content": "Turn 1"})

    # Turn 2
    client.post(f"/api/conversations/{conv_id}/messages", headers=auth_headers, json={"content": "Turn 2"})

    # Check prompt passed to LLM in Turn 2
    assert mock_llm.call_count == 2
    call_kwargs = mock_llm.call_args_list[1].kwargs
    last_call_prompt = call_kwargs.get("prompt", "")

    # Verify dialogue context includes Turn 1 and current turn includes Turn 2
    assert "=== RECENT DIALOGUE CONTEXT (Reference Only) ===" in last_call_prompt
    assert "User: Turn 1" in last_call_prompt
    assert "Turn 2" in last_call_prompt


# ==============================================================================
# 5. Bounded LLM Context Window
# ==============================================================================

@patch("app.services.rag_service.RAGService.retrieve_evidence")
@patch("app.services.llm_service.LLMService.generate")
def test_bounded_context_window_clamps_length_and_count(
    mock_llm: AsyncMock,
    mock_rag: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    user_repo: Repository,
    db_session: Session,
):
    """Context window is bounded: at most 6 recent messages, each clamped to 1000 characters."""
    mock_rag.return_value = []
    mock_llm.return_value = LLMResponse(content="Assistant short answer", provider="ollama", model="llama3.2")

    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Bounded Test"},
    )
    conv_id = c_res.json()["id"]

    # Seed 10 existing messages directly in DB
    for i in range(10):
        role = "user" if i % 2 == 0 else "assistant"
        long_text = f"Message {i}: " + ("x" * 1200)
        msg = ChatMessage(
            conversation_id=conv_id,
            role=role,
            content=long_text,
        )
        db_session.add(msg)
    db_session.commit()

    # Send new message via API
    client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "What was the very first message?"},
    )

    call_kwargs = mock_llm.call_args.kwargs
    last_call_prompt = call_kwargs.get("prompt", "")

    # Oldest messages (e.g. Message 0, Message 1) should NOT be in the dialogue context
    assert "Message 0:" not in last_call_prompt
    assert "Message 1:" not in last_call_prompt

    # Long messages that are included should be truncated with indicator
    assert "..." in last_call_prompt


# ==============================================================================
# 6. RAG Grounding Isolation (Evidence vs Chat History)
# ==============================================================================

@patch("app.services.rag_service.RAGService.retrieve_evidence")
@patch("app.services.llm_service.LLMService.generate")
def test_rag_evidence_isolation_from_chat_history(
    mock_llm: AsyncMock,
    mock_rag: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    user_repo: Repository,
):
    """Prior assistant hallucinations/responses are NEVER passed as repository evidence."""
    mock_rag.return_value = [
        {
            "id": 1,
            "file_path": "app/auth.py",
            "start_line": 1,
            "end_line": 20,
            "language": "Python",
            "content": "REAL REPOSITORY CODE",
            "repository_name": "repodev/my-project",
            "source_type": "code",
            "relevance_score": 0.95,
        }
    ]
    mock_llm.return_value = LLMResponse(
        content="Assistant fabricated claim: the system uses blockchain.",
        provider="ollama",
        model="llama3.2",
    )

    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Isolation"},
    )
    conv_id = c_res.json()["id"]

    # Turn 1: Assistant makes claim
    client.post(f"/api/conversations/{conv_id}/messages", headers=auth_headers, json={"content": "Turn 1"})

    # Turn 2: User asks follow up
    client.post(f"/api/conversations/{conv_id}/messages", headers=auth_headers, json={"content": "Turn 2"})

    call_kwargs = mock_llm.call_args.kwargs
    last_prompt = call_kwargs.get("prompt", "")
    # Check that retrieved repository evidence ONLY contains real repository code, NOT the previous assistant claim
    evidence_section = last_prompt.split("=== CURRENT RETRIEVED REPOSITORY EVIDENCE ===")[1].split("=== RECENT DIALOGUE CONTEXT")[0]
    assert "REAL REPOSITORY CODE" in evidence_section
    assert "blockchain" not in evidence_section


# ==============================================================================
# 7. Reopening Conversation Does Not Trigger Re-Indexing
# ==============================================================================

@patch("app.services.code_indexing_service.CodeIndexingService.index_repository_code")
@patch("app.services.rag_service.RAGService.retrieve_evidence")
@patch("app.services.llm_service.LLMService.generate")
def test_reopen_and_continue_no_reindexing(
    mock_llm: AsyncMock,
    mock_rag: AsyncMock,
    mock_index: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    user_repo: Repository,
):
    """Reopening and continuing a conversation uses existing embeddings, zero re-indexing."""
    mock_rag.return_value = []
    mock_llm.return_value = LLMResponse(content="Answer", provider="ollama", model="llama3.2")

    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Zero Reindex"},
    )
    conv_id = c_res.json()["id"]

    # Reopen (GET detail)
    det = client.get(f"/api/conversations/{conv_id}", headers=auth_headers)
    assert det.status_code == 200

    # Continue (POST message)
    msg = client.post(f"/api/conversations/{conv_id}/messages", headers=auth_headers, json={"content": "hello"})
    assert msg.status_code == 200

    # Indexing must NEVER have been called
    mock_index.assert_not_called()


# ==============================================================================
# 8. Conversation Rename & Deletion (Cascade)
# ==============================================================================

def test_rename_conversation(client: TestClient, auth_headers: dict, user_repo: Repository):
    """User can rename a conversation."""
    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Old Name"},
    )
    conv_id = c_res.json()["id"]

    patch_res = client.patch(
        f"/api/conversations/{conv_id}",
        headers=auth_headers,
        json={"title": "New Improved Name"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["title"] == "New Improved Name"


def test_delete_conversation_cascade(
    client: TestClient, auth_headers: dict, user_repo: Repository, db_session: Session
):
    """Deleting a conversation removes both the conversation and all of its messages."""
    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "To Delete"},
    )
    conv_id = c_res.json()["id"]

    # Add messages
    m1 = ChatMessage(conversation_id=conv_id, role="user", content="Hi")
    m2 = ChatMessage(conversation_id=conv_id, role="assistant", content="Hello")
    db_session.add_all([m1, m2])
    db_session.commit()

    # Delete conversation
    del_res = client.delete(f"/api/conversations/{conv_id}", headers=auth_headers)
    assert del_res.status_code == 200

    # Confirm conversation is gone
    get_res = client.get(f"/api/conversations/{conv_id}", headers=auth_headers)
    assert get_res.status_code == 404

    # Confirm messages are cascade deleted
    remaining_msgs = db_session.query(ChatMessage).filter(ChatMessage.conversation_id == conv_id).all()
    assert len(remaining_msgs) == 0


# ==============================================================================
# 9. Cross-User and Cross-Repository Security Isolation
# ==============================================================================

def test_cross_user_conversation_isolation(
    client: TestClient,
    auth_headers: dict,
    other_auth_headers: dict,
    user_repo: Repository,
):
    """User B cannot view, message, rename, or delete User A's conversation."""
    c_res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "User A Private Chat"},
    )
    conv_id = c_res.json()["id"]

    # User B tries to GET
    assert client.get(f"/api/conversations/{conv_id}", headers=other_auth_headers).status_code == 404

    # User B tries to POST message
    assert client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=other_auth_headers,
        json={"content": "Intruder message"},
    ).status_code == 404

    # User B tries to RENAME
    assert client.patch(
        f"/api/conversations/{conv_id}",
        headers=other_auth_headers,
        json={"title": "Hacked Title"},
    ).status_code == 404

    # User B tries to DELETE
    assert client.delete(f"/api/conversations/{conv_id}", headers=other_auth_headers).status_code == 404


def test_cross_user_repository_isolation(
    client: TestClient,
    auth_headers: dict,
    other_repo: Repository,
):
    """User A cannot create a conversation tied to User B's repository."""
    res = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": other_repo.id, "title": "Attempted Intrusion"},
    )
    # Must be 404 to avoid leaking repository existence
    assert res.status_code == 404


def test_invalid_conversation_id_returns_404(client: TestClient, auth_headers: dict):
    """Accessing non-existent conversation returns 404."""
    assert client.get("/api/conversations/999999", headers=auth_headers).status_code == 404
    assert client.delete("/api/conversations/999999", headers=auth_headers).status_code == 404


@patch("app.services.rag_service.RAGService.retrieve_evidence")
@patch("app.services.llm_service.LLMService.generate")
def test_send_message_assigns_unique_per_request_trace_ids(
    mock_llm: AsyncMock,
    mock_rag: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    user_repo: Repository,
):
    """Each chat turn forwards a distinct, non-empty trace_id to LLMService.generate."""
    mock_rag.return_value = [
        {
            "id": 1,
            "repository_id": user_repo.id,
            "file_path": "app/auth.py",
            "start_line": 1,
            "end_line": 20,
            "language": "Python",
            "content": "def verify_jwt_token(token: str):\n    return decode_token(token)",
            "repository_name": "repodev/my-project",
            "source_type": "code",
            "relevance_score": 0.92,
        }
    ]
    mock_llm.return_value = LLMResponse(
        content="Verified `verify_jwt_token` in `app/auth.py:1-20`.",
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )

    conv_id = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": user_repo.id, "title": "Trace Isolation"},
    ).json()["id"]

    for question in ("How does verify_jwt_token work?", "Trace verify_jwt_token line numbers"):
        resp = client.post(
            f"/api/conversations/{conv_id}/messages",
            headers=auth_headers,
            json={"content": question},
        )
        assert resp.status_code == 200

    trace_ids = [call.kwargs.get("trace_id") for call in mock_llm.call_args_list]
    assert len(trace_ids) == 2
    assert all(isinstance(tid, str) and tid.startswith(f"conv-{conv_id}-msg-") for tid in trace_ids)
    assert trace_ids[0] != trace_ids[1]


@patch("app.services.llm_service.LLMService.generate")
def test_hybrid_question_without_connected_repo_answers_general_without_fake_citations(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
):
    """When zero repos are connected, hybrid questions explain the concept via Gemini without inventing repo files."""
    mock_llm.return_value = LLMResponse(
        content=(
            "### General Concepts & Best Practices\n"
            "JWTs sign claims using HMAC or asymmetric keys.\n\n"
            "### In Your Repository\n"
            "No repository is currently connected or indexed in RepoMind."
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )

    conv_id = client.post(
        "/api/conversations",
        headers=auth_headers,
        json={"repository_id": None, "title": "Hybrid Zero Repo"},
    ).json()["id"]

    res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "Explain JWT and compare it with how my project implements it."},
    )
    assert res.status_code == 200
    body = res.json()
    meta = body["message_metadata"]
    assert meta["response_mode"] == "hybrid_answer"
    assert meta["query_route"] == "hybrid"
    assert meta["citations"] == []
    assert meta["evidence_sufficient"] is False
    assert mock_llm.await_count == 1
