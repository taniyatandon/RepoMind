import asyncio
import json
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, _ensure_conversation_tables
from app.models.code_chunk import CodeChunk
from app.models.conversation import ChatMessage, Conversation
from app.models.repository import Repository
from app.models.user import User
from app.security import create_access_token, get_password_hash
from app.services.conversation_service import ConversationService
from app.services.llm_service import LLMResponse, LLMServiceError


# ==============================================================================
# SECTION 1: Database Integrity & Foreign Key Enforcement in Isolated DB
# ==============================================================================

def test_sqlite_foreign_key_enforcement():
    """Verify SQLite foreign-key constraints reject non-existent user_id and conversation_id."""
    iso_engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)

    @event.listens_for(iso_engine, "connect")
    def set_fk(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=iso_engine)
    with iso_engine.begin() as conn:
        _ensure_conversation_tables(conn)

    SessionIso = sessionmaker(bind=iso_engine)
    session = SessionIso()

    try:
        # 1. Non-existent user_id must raise IntegrityError
        bad_conv = Conversation(
            user_id=999999,  # Does not exist
            title="Invalid User Conv",
        )
        session.add(bad_conv)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        # 2. Non-existent conversation_id must raise IntegrityError
        bad_msg = ChatMessage(
            conversation_id=888888,  # Does not exist
            role="user",
            content="Ghost message",
        )
        session.add(bad_msg)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

    finally:
        session.close()


def test_user_deletion_cascades_conversations_and_messages():
    """Verify deleting a User removes all associated Conversations and ChatMessages."""
    iso_engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)

    @event.listens_for(iso_engine, "connect")
    def set_fk(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=iso_engine)
    with iso_engine.begin() as conn:
        _ensure_conversation_tables(conn)

    SessionIso = sessionmaker(bind=iso_engine)
    session = SessionIso()

    try:
        user = User(email="cascade@repomind.io", username="cascade_user", password_hash="hash")
        session.add(user)
        session.commit()
        session.refresh(user)

        conv = Conversation(user_id=user.id, title="User Conversation")
        session.add(conv)
        session.commit()
        session.refresh(conv)

        msg1 = ChatMessage(conversation_id=conv.id, role="user", content="Hello")
        msg2 = ChatMessage(conversation_id=conv.id, role="assistant", content="Hi")
        session.add_all([msg1, msg2])
        session.commit()

        user_id = user.id
        conv_id = conv.id

        # Verify records exist
        assert session.query(Conversation).filter(Conversation.user_id == user_id).count() == 1
        assert session.query(ChatMessage).filter(ChatMessage.conversation_id == conv_id).count() == 2

        # Delete User
        session.delete(user)
        session.commit()

        # Verify Conversations and ChatMessages were completely cascade-deleted
        assert session.query(Conversation).filter(Conversation.id == conv_id).count() == 0
        assert session.query(ChatMessage).filter(ChatMessage.conversation_id == conv_id).count() == 0

    finally:
        session.close()


def test_repository_deletion_cascades_conversations():
    """Verify deleting a Repository cascades or cleans up associated Conversations."""
    iso_engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)

    @event.listens_for(iso_engine, "connect")
    def set_fk(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=iso_engine)
    with iso_engine.begin() as conn:
        _ensure_conversation_tables(conn)

    SessionIso = sessionmaker(bind=iso_engine)
    session = SessionIso()

    try:
        user = User(email="repouser@repomind.io", username="repouser", password_hash="hash")
        session.add(user)
        session.commit()
        session.refresh(user)

        repo = Repository(
            user_id=user.id,
            github_repo_id=9876,
            full_name="repouser/test-cascade",
            name="test-cascade",
            owner="repouser",
            html_url="https://github.com/repouser/test-cascade",
        )
        session.add(repo)
        session.commit()
        session.refresh(repo)

        conv = Conversation(user_id=user.id, repository_id=repo.id, title="Repo Bound Conv")
        session.add(conv)
        session.commit()
        session.refresh(conv)

        msg = ChatMessage(conversation_id=conv.id, role="user", content="Repo question")
        session.add(msg)
        session.commit()

        conv_id = conv.id

        # Delete Repository
        session.delete(repo)
        session.commit()

        # Verify conversation and messages are removed
        assert session.query(Conversation).filter(Conversation.id == conv_id).count() == 0
        assert session.query(ChatMessage).filter(ChatMessage.conversation_id == conv_id).count() == 0

    finally:
        session.close()


def test_repeated_migration_startup_idempotency():
    """Verify running _ensure_conversation_tables repeatedly does not crash or corrupt tables."""
    iso_engine = create_engine("sqlite:///:memory:", poolclass=StaticPool)
    Base.metadata.create_all(bind=iso_engine)

    # Call migration 5 consecutive times
    for _ in range(5):
        with iso_engine.begin() as conn:
            _ensure_conversation_tables(conn)

    SessionIso = sessionmaker(bind=iso_engine)
    session = SessionIso()
    try:
        user = User(email="idempotent@repomind.io", username="idempotent", password_hash="hash")
        session.add(user)
        session.commit()
        session.refresh(user)

        conv = Conversation(user_id=user.id, title="Idempotent Conv")
        session.add(conv)
        session.commit()
        assert conv.id is not None
    finally:
        session.close()


# ==============================================================================
# SECTION 2: LLM Failure Handling & Retry Deduplication
# ==============================================================================

@pytest.mark.asyncio
async def test_llm_failure_graceful_fallback(db_session: Session, test_user: User):
    """When Ollama is unavailable, send_message returns a fallback message and saves the turn."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=111,
        full_name="user/app",
        name="app",
        owner="user",
        html_url="https://github.com/user/app",
    )
    db_session.add(repo)
    db_session.commit()

    conv_service = ConversationService()
    conv = conv_service.create_conversation(db=db_session, user_id=test_user.id, repository_id=repo.id)

    with patch("app.services.llm_service.LLMService.generate", side_effect=LLMServiceError("Connection refused: Ollama is down")):
        with patch("app.services.rag_service.RAGService.retrieve_evidence", return_value=[]):
            user_msg, asst_msg = await conv_service.send_message(
                db=db_session,
                conversation_id=conv.id,
                user_id=test_user.id,
                user_content="Why is Ollama offline?",
            )

    assert user_msg.id is not None
    assert asst_msg.id is not None
    assert asst_msg.role == "assistant"
    assert "unable to reach the AI model service" in asst_msg.content


@pytest.mark.asyncio
async def test_llm_timeout_handling(db_session: Session, test_user: User):
    """When LLM times out, send_message handles the exception and returns actionable guidance."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=112,
        full_name="user/timeout",
        name="timeout",
        owner="user",
        html_url="https://github.com/user/timeout",
    )
    db_session.add(repo)
    db_session.commit()

    conv_service = ConversationService()
    conv = conv_service.create_conversation(db=db_session, user_id=test_user.id, repository_id=repo.id)

    with patch("app.services.llm_service.LLMService.generate", side_effect=asyncio.TimeoutError("Inference timed out")):
        with patch("app.services.rag_service.RAGService.retrieve_evidence", return_value=[]):
            user_msg, asst_msg = await conv_service.send_message(
                db=db_session,
                conversation_id=conv.id,
                user_id=test_user.id,
                user_content="Heavy computation query",
            )

    assert asst_msg.role == "assistant"
    assert "unable to reach the AI model service" in asst_msg.content


@pytest.mark.asyncio
async def test_rag_retrieval_failure_does_not_abort_turn(db_session: Session, test_user: User):
    """When RAG retrieval fails, the turn proceeds using available context rather than crashing."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=113,
        full_name="user/ragfail",
        name="ragfail",
        owner="user",
        html_url="https://github.com/user/ragfail",
    )
    db_session.add(repo)
    db_session.commit()

    conv_service = ConversationService()
    conv = conv_service.create_conversation(db=db_session, user_id=test_user.id, repository_id=repo.id)

    with patch("app.services.rag_service.RAGService.retrieve_evidence", side_effect=RuntimeError("Vector index corrupted")):
        with patch("app.services.llm_service.LLMService.generate", return_value=LLMResponse(content="General answer without code evidence", provider="ollama", model="llama3.2")):
            user_msg, asst_msg = await conv_service.send_message(
                db=db_session,
                conversation_id=conv.id,
                user_id=test_user.id,
                user_content="General architecture question",
            )

    assert asst_msg.role == "assistant"
    assert "General answer" in asst_msg.content
    assert (asst_msg.message_metadata or {}).get("citations") == []


@pytest.mark.asyncio
async def test_client_retry_after_failed_assistant_response_no_duplicate(db_session: Session, test_user: User):
    """
    If a previous turn persisted a user message but failed before persisting the assistant response,
    a client retry with the same query reuses the existing user message without duplicating it.
    """
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=114,
        full_name="user/retry",
        name="retry",
        owner="user",
        html_url="https://github.com/user/retry",
    )
    db_session.add(repo)
    db_session.commit()

    conv_service = ConversationService()
    conv = conv_service.create_conversation(db=db_session, user_id=test_user.id, repository_id=repo.id)

    # 1. Simulate partial turn: User message was persisted, but system crashed before assistant message
    initial_user_msg = ChatMessage(
        conversation_id=conv.id,
        role="user",
        content="What is the database configuration?",
    )
    db_session.add(initial_user_msg)
    db_session.commit()
    db_session.refresh(initial_user_msg)

    # Verify only 1 message in DB currently (the unreplied user message)
    total_before = db_session.query(ChatMessage).filter(ChatMessage.conversation_id == conv.id).count()
    assert total_before == 1

    # 2. Client retries sending the exact same message
    with patch("app.services.rag_service.RAGService.retrieve_evidence", return_value=[]):
        with patch("app.services.llm_service.LLMService.generate", return_value=LLMResponse(content="The database uses SQLite/PostgreSQL.", provider="ollama", model="llama3.2")):
            retried_user_msg, asst_msg = await conv_service.send_message(
                db=db_session,
                conversation_id=conv.id,
                user_id=test_user.id,
                user_content="What is the database configuration?",
            )

    # 3. Verify the existing user message was REUSED (no duplicate user message inserted)
    assert retried_user_msg.id == initial_user_msg.id

    messages = (
        db_session.query(ChatMessage)
        .filter(ChatMessage.conversation_id == conv.id)
        .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        .all()
    )
    # Must have exactly 2 messages: 1 user, 1 assistant
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[0].id == initial_user_msg.id
    assert messages[1].role == "assistant"
    assert "SQLite/PostgreSQL" in messages[1].content


# ==============================================================================
# SECTION 3: Security & Grounding Verifications
# ==============================================================================

def test_api_ignores_frontend_supplied_user_ids(client: TestClient, db_session: Session, test_user: User):
    """Backend always binds user_id from JWT token, ignoring any spoofed user_id in payloads."""
    token = create_access_token(data={"sub": test_user.email})
    headers = {"Authorization": f"Bearer {token}"}

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=115,
        full_name="user/spoof",
        name="spoof",
        owner="user",
        html_url="https://github.com/user/spoof",
    )
    db_session.add(repo)
    db_session.commit()

    # Client tries to send "user_id": 999999 in payload
    resp = client.post(
        "/api/conversations",
        headers=headers,
        json={"repository_id": repo.id, "title": "Spoof Test", "user_id": 999999},
    )
    assert resp.status_code == 201
    data = resp.json()
    # Stored user_id must be the authenticated user's ID
    assert data["user_id"] == test_user.id


@pytest.mark.asyncio
async def test_rem01_unindexed_repo_allows_general_ai_while_gating_repo_questions(
    db_session: Session, test_user: User
):
    """
    REM-01 regression test:
    - General programming/diagnostic/architecture questions with an unindexed repo selected
      must route to `general_ai` and invoke the LLM directly.
    - Code, file, symbol, and implementation questions on an unindexed repo must still
      route to `repo_grounded` with `needs_repo_onboarding=True` and fail closed with onboarding.
    """
    from app.services.chatbot_rag_service import analyze_chat_query, route_chat_query

    general_queries = (
        "Why is Ollama offline?",
        "General architecture question",
        "How do I debug circular imports in Python?",
        "What causes database deadlocks?",
        "Best practices for repository pattern in Python",
    )
    for q in general_queries:
        analysis = analyze_chat_query(q)
        decision = route_chat_query(
            q,
            analysis,
            [],
            has_selected_repo=True,
            has_indexed_repos=False,
            owned_repo_names=("user/unindexed-app",),
        )
        assert decision.route == "general_ai", f"Expected general_ai for {q!r}, got {decision}"
        assert decision.needs_repo_onboarding is False

    repo_queries = (
        "How does auth work?",
        "Where is verify_jwt_token defined?",
        "Explain app/services/conversation_service.py",
        "How are API endpoints authenticated?",
        "Show repository structure",
        "Explain my project's architecture.",
    )
    for q in repo_queries:
        analysis = analyze_chat_query(q)
        decision = route_chat_query(
            q,
            analysis,
            [],
            has_selected_repo=True,
            has_indexed_repos=False,
            owned_repo_names=("user/unindexed-app",),
        )
        assert decision.route == "repo_grounded", f"Expected repo_grounded for {q!r}, got {decision}"
        assert decision.needs_repo_onboarding is True

    # End-to-end ConversationService check on an unindexed selected repository
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=9116,
        full_name="user/unindexed-app",
        name="unindexed-app",
        owner="user",
        html_url="https://github.com/user/unindexed-app",
    )
    db_session.add(repo)
    db_session.commit()

    conv_service = ConversationService()
    conv = conv_service.create_conversation(db=db_session, user_id=test_user.id, repository_id=repo.id)

    mock_llm = AsyncMock(
        return_value=LLMResponse(
            content="Check whether the Ollama daemon is running on port 11434.",
            provider="gemini",
            model="gemini-3.5-flash-lite",
        )
    )
    with patch("app.services.llm_service.LLMService.generate", mock_llm):
        _, gen_msg = await conv_service.send_message(
            db=db_session,
            conversation_id=conv.id,
            user_id=test_user.id,
            user_content="Why is Ollama offline?",
        )
        assert (gen_msg.message_metadata or {}).get("response_mode") == "general_ai"
        assert (gen_msg.message_metadata or {}).get("query_route") == "general_ai"
        assert (gen_msg.message_metadata or {}).get("citations") == []
        assert "Ollama" in gen_msg.content
        assert mock_llm.await_count == 1

        # Repo-specific implementation question on the same unindexed repo stays gated (does not call LLM)
        _, gated_msg = await conv_service.send_message(
            db=db_session,
            conversation_id=conv.id,
            user_id=test_user.id,
            user_content="Where is verify_jwt_token implemented?",
        )
        assert (gated_msg.message_metadata or {}).get("response_mode") == "insufficient_evidence"
        assert (gated_msg.message_metadata or {}).get("citations") == []
        assert "has not been indexed yet" in gated_msg.content
        assert mock_llm.await_count == 1
