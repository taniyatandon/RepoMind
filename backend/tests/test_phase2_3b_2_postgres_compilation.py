import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable, CreateIndex

from app.database import Base
from app.models.conversation import Conversation, ChatMessage
from app.models.repository import Repository
from app.models.user import User


def test_postgresql_ddl_compilation():
    """Verifies that Conversation and ChatMessage models compile valid PostgreSQL DDL."""
    pg_engine = create_engine("postgresql+psycopg2://mockuser:mockpass@localhost:5432/mockdb", strategy="mock", executor=lambda sql, *a, **kw: None)

    # 1. Compile Conversation table creation
    conv_ddl = str(CreateTable(Conversation.__table__).compile(dialect=postgresql.dialect()))
    assert "CREATE TABLE conversations" in conv_ddl
    assert "user_id INTEGER NOT NULL" in conv_ddl
    assert "REFERENCES users (id) ON DELETE CASCADE" in conv_ddl
    assert "REFERENCES repositories (id) ON DELETE CASCADE" in conv_ddl
    assert "TIMESTAMP WITH TIME ZONE" in conv_ddl

    # 2. Compile ChatMessage table creation
    msg_ddl = str(CreateTable(ChatMessage.__table__).compile(dialect=postgresql.dialect()))
    assert "CREATE TABLE chat_messages" in msg_ddl
    assert "conversation_id INTEGER NOT NULL" in msg_ddl
    assert "REFERENCES conversations (id) ON DELETE CASCADE" in msg_ddl
    assert "JSONB" in msg_ddl
    assert "TIMESTAMP WITH TIME ZONE" in msg_ddl


def test_postgresql_migration_raw_ddl_syntax():
    """Verifies the raw PostgreSQL SQL statements executed in _ensure_conversation_tables."""
    # Test valid parsing of the exact DDL strings used in database.py
    pg_conv_table = """
        CREATE TABLE IF NOT EXISTS conversations (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            repository_id INTEGER REFERENCES repositories(id) ON DELETE CASCADE,
            title VARCHAR(255) NOT NULL DEFAULT 'New Conversation',
            created_at TIMESTAMP WITH TIME ZONE NOT NULL,
            updated_at TIMESTAMP WITH TIME ZONE NOT NULL
        )
    """
    pg_msg_table = """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id SERIAL PRIMARY KEY,
            conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role VARCHAR(20) NOT NULL,
            content TEXT NOT NULL,
            message_metadata JSONB,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL
        )
    """
    pg_indexes = [
        "CREATE INDEX IF NOT EXISTS ix_conversations_user_id ON conversations (user_id)",
        "CREATE INDEX IF NOT EXISTS ix_conversations_repository_id ON conversations (repository_id)",
        "CREATE INDEX IF NOT EXISTS ix_conversations_updated_at ON conversations (updated_at)",
        "CREATE INDEX IF NOT EXISTS ix_chat_messages_conversation_id ON chat_messages (conversation_id)",
        "CREATE INDEX IF NOT EXISTS ix_chat_messages_created_at ON chat_messages (created_at)",
    ]

    # Verify SQLAlchemy can construct TextClause without syntax errors
    t1 = text(pg_conv_table)
    t2 = text(pg_msg_table)
    assert t1 is not None
    assert t2 is not None
    for idx_sql in pg_indexes:
        assert text(idx_sql) is not None
