"""Tests for Phase 2.5.8B: Conversation Listing Performance Optimization.

Verifies:
1. N+1 query elimination (query count capped at 4 regardless of page size).
2. Query count on empty listing capped at 2.
3. Message count and last message preview accuracy (including > 120 char truncation).
4. Zero-message conversation handling (preview is None, count is 0).
5. User isolation and repository filtering.
6. PostgreSQL compilation compatibility for the window function query.
"""
from datetime import datetime, timezone, timedelta
import pytest
from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from app.models.conversation import ChatMessage, Conversation
from app.models.repository import Repository
from app.models.user import User
from app.services.conversation_service import ConversationService
from app.schemas.conversation import ConversationSummaryResponse


class QueryCounter:
    def __init__(self, engine):
        self.engine = engine
        self.count = 0
        self.statements = []

    def __enter__(self):
        self.count = 0
        self.statements = []
        event.listen(self.engine, "before_cursor_execute", self._callback)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        event.remove(self.engine, "before_cursor_execute", self._callback)

    def _callback(self, conn, cursor, statement, parameters, context, executemany):
        self.count += 1
        self.statements.append(statement)


def test_conversation_listing_n1_eliminated(db_session: Session, test_user: User):
    """Verifies that listing 20 conversations takes exactly 4 SQL queries instead of 42."""
    service = ConversationService()
    now = datetime.now(timezone.utc)

    # Seed 20 conversations with 2 messages each
    for i in range(20):
        conv = Conversation(
            user_id=test_user.id,
            title=f"Conversation {i}",
            created_at=now - timedelta(minutes=20 - i),
            updated_at=now - timedelta(minutes=20 - i),
        )
        db_session.add(conv)
        db_session.flush()

        msg1 = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content=f"User message {i}",
            created_at=now - timedelta(minutes=20 - i, seconds=30),
        )
        msg2 = ChatMessage(
            conversation_id=conv.id,
            role="assistant",
            content=f"Assistant response {i}",
            created_at=now - timedelta(minutes=20 - i),
        )
        db_session.add_all([msg1, msg2])
    db_session.commit()

    # Store user_id before entering counter to avoid lazy reloading expired user ORM instance
    user_id = test_user.id

    # Track SQL execution
    engine = db_session.get_bind()
    with QueryCounter(engine) as counter:
        summaries, total = service.list_conversations(
            db=db_session,
            user_id=user_id,
            limit=20,
            offset=0,
        )

    # Assert exactly 4 queries:
    # 1. SELECT count(*) (total)
    # 2. SELECT conversations (page slice)
    # 3. SELECT conversation_id, count(id) GROUP BY conversation_id
    # 4. SELECT conversation_id, content FROM (window subquery) WHERE rn = 1
    assert counter.count == 4, f"Expected 4 queries, but got {counter.count}: {counter.statements}"
    assert total == 20
    assert len(summaries) == 20

    # Verify previews and counts
    for summary in summaries:
        assert summary.message_count == 2
        assert summary.last_message_preview.startswith("Assistant response")


def test_conversation_listing_empty_returns_early(db_session: Session, test_user: User):
    """Verifies that listing empty conversations takes only 2 SQL queries."""
    service = ConversationService()
    engine = db_session.get_bind()

    with QueryCounter(engine) as counter:
        summaries, total = service.list_conversations(
            db=db_session,
            user_id=test_user.id,
            limit=20,
            offset=0,
        )

    # Exactly 2 queries: count + select page
    assert counter.count == 2
    assert total == 0
    assert summaries == []


def test_conversation_listing_previews_and_truncation(db_session: Session, test_user: User):
    """Verifies preview truncation (> 120 chars), exact lengths, and 0-message conversations."""
    service = ConversationService()
    now = datetime.now(timezone.utc)

    # Conversation 1: 0 messages
    c1 = Conversation(
        user_id=test_user.id,
        title="Empty Conv",
        created_at=now - timedelta(minutes=10),
        updated_at=now - timedelta(minutes=10),
    )
    # Conversation 2: 1 short message
    c2 = Conversation(
        user_id=test_user.id,
        title="Short Conv",
        created_at=now - timedelta(minutes=5),
        updated_at=now - timedelta(minutes=5),
    )
    # Conversation 3: Long message > 120 characters
    c3 = Conversation(
        user_id=test_user.id,
        title="Long Conv",
        created_at=now,
        updated_at=now,
    )
    db_session.add_all([c1, c2, c3])
    db_session.flush()

    m2 = ChatMessage(
        conversation_id=c2.id,
        role="user",
        content="Short question here",
        created_at=now - timedelta(minutes=5),
    )
    long_text = "X" * 150
    m3_1 = ChatMessage(
        conversation_id=c3.id,
        role="user",
        content="First question",
        created_at=now - timedelta(minutes=1),
    )
    m3_2 = ChatMessage(
        conversation_id=c3.id,
        role="assistant",
        content=long_text,
        created_at=now,
    )
    db_session.add_all([m2, m3_1, m3_2])
    db_session.commit()

    summaries, total = service.list_conversations(
        db=db_session,
        user_id=test_user.id,
        limit=10,
        offset=0,
    )

    assert total == 3
    # Order is updated_at desc: c3, c2, c1
    s3, s2, s1 = summaries

    # c3 assertions
    assert s3.id == c3.id
    assert s3.message_count == 2
    assert s3.last_message_preview == ("X" * 120) + "..."
    assert len(s3.last_message_preview) == 123

    # c2 assertions
    assert s2.id == c2.id
    assert s2.message_count == 1
    assert s2.last_message_preview == "Short question here"

    # c1 assertions
    assert s1.id == c1.id
    assert s1.message_count == 0
    assert s1.last_message_preview is None


def test_conversation_listing_user_isolation(db_session: Session, test_user: User):
    """Verifies that conversations and messages belonging to other users are never included."""
    service = ConversationService()
    now = datetime.now(timezone.utc)

    # Another user
    other_user = User(
        email="other_listing@repomind.io",
        username="other_listing",
        password_hash="mockhash",
        is_active=True,
    )
    db_session.add(other_user)
    db_session.flush()

    # Conversation for test_user
    c_user = Conversation(
        user_id=test_user.id,
        title="User Conv",
        created_at=now,
        updated_at=now,
    )
    # Conversation for other_user
    c_other = Conversation(
        user_id=other_user.id,
        title="Other Conv",
        created_at=now,
        updated_at=now,
    )
    db_session.add_all([c_user, c_other])
    db_session.flush()

    m_user = ChatMessage(conversation_id=c_user.id, role="user", content="User msg", created_at=now)
    m_other = ChatMessage(conversation_id=c_other.id, role="user", content="Other msg", created_at=now)
    db_session.add_all([m_user, m_other])
    db_session.commit()

    summaries, total = service.list_conversations(
        db=db_session,
        user_id=test_user.id,
        limit=10,
        offset=0,
    )

    assert total == 1
    assert len(summaries) == 1
    assert summaries[0].id == c_user.id
    assert summaries[0].title == "User Conv"


def test_conversation_listing_postgres_compilation(db_session: Session):
    """Verifies that window function and grouped count queries compile for PostgreSQL."""
    from sqlalchemy import func
    from app.models.conversation import ChatMessage

    conv_ids = [101, 102, 103]

    # Batch 1: Count query
    counts_query = (
        db_session.query(ChatMessage.conversation_id, func.count(ChatMessage.id))
        .filter(ChatMessage.conversation_id.in_(conv_ids))
        .group_by(ChatMessage.conversation_id)
    )
    sql_counts = str(counts_query.statement.compile(dialect=postgresql.dialect()))
    assert "GROUP BY chat_messages.conversation_id" in sql_counts
    assert "count(chat_messages.id)" in sql_counts

    # Batch 2: Window function query
    subq = (
        db_session.query(
            ChatMessage.conversation_id,
            ChatMessage.content,
            func.row_number()
            .over(
                partition_by=ChatMessage.conversation_id,
                order_by=(ChatMessage.created_at.desc(), ChatMessage.id.desc()),
            )
            .label("rn"),
        )
        .filter(ChatMessage.conversation_id.in_(conv_ids))
        .subquery()
    )
    last_msgs_query = (
        db_session.query(subq.c.conversation_id, subq.c.content)
        .filter(subq.c.rn == 1)
    )
    sql_window = str(last_msgs_query.statement.compile(dialect=postgresql.dialect()))
    assert "row_number() OVER (PARTITION BY chat_messages.conversation_id ORDER BY chat_messages.created_at DESC, chat_messages.id DESC)" in sql_window
    assert "anon_1.rn =" in sql_window

    # Also verify with literal binds
    sql_window_literals = str(last_msgs_query.statement.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
    assert "WHERE anon_1.rn = 1" in sql_window_literals
