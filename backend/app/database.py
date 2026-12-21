from collections.abc import Generator
import logging
import uuid
from weakref import WeakKeyDictionary
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from app.config import settings

logger = logging.getLogger(__name__)

FTS_AUTO_REBUILD_MAX_ROWS = 50_000

# Tracks per-Engine FTS5 readiness determined by _ensure_code_chunks_fts / init_fts_index.
# None/absent means not explicitly marked unavailable; False forces SQL LIKE fallback.
_ENGINE_FTS_READY: WeakKeyDictionary = WeakKeyDictionary()


def _resolve_engine_key(target_or_bind):
    if target_or_bind is None:
        return None
    engine_obj = getattr(target_or_bind, "engine", None)
    if engine_obj is not None:
        return engine_obj
    return target_or_bind


def _set_engine_fts_ready(target_or_bind, ready: bool | None) -> None:
    key = _resolve_engine_key(target_or_bind)
    if key is None:
        return
    try:
        if ready is None:
            _ENGINE_FTS_READY.pop(key, None)
        else:
            _ENGINE_FTS_READY[key] = ready
    except TypeError:
        # Mock objects or non-weakrefable binds simply skip registry tracking
        pass


def is_engine_fts_ready(target_or_bind) -> bool | None:
    """Returns recorded FTS5 readiness for an Engine, or None if not explicitly tracked."""
    key = _resolve_engine_key(target_or_bind)
    if key is None:
        return None
    try:
        return _ENGINE_FTS_READY.get(key)
    except TypeError:
        return None

_FTS_TABLE_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS code_chunks_fts USING fts5(
    file_path,
    content,
    content='code_chunks',
    content_rowid='id',
    tokenize='unicode61'
)
""".strip()

_FTS_TRIGGER_SPECS: dict[str, tuple[str, str]] = {
    "code_chunks_fts_ai": (
        """
        CREATE TRIGGER code_chunks_fts_ai AFTER INSERT ON code_chunks BEGIN
          INSERT INTO code_chunks_fts(rowid, file_path, content) VALUES (new.id, new.file_path, new.content);
        END
        """.strip(),
        """
        CREATE TRIGGER IF NOT EXISTS code_chunks_fts_ai AFTER INSERT ON code_chunks BEGIN
          INSERT INTO code_chunks_fts(rowid, file_path, content) VALUES (new.id, new.file_path, new.content);
        END;
        """.strip(),
    ),
    "code_chunks_fts_ad": (
        """
        CREATE TRIGGER code_chunks_fts_ad AFTER DELETE ON code_chunks BEGIN
          INSERT INTO code_chunks_fts(code_chunks_fts, rowid, file_path, content) VALUES('delete', old.id, old.file_path, old.content);
        END
        """.strip(),
        """
        CREATE TRIGGER IF NOT EXISTS code_chunks_fts_ad AFTER DELETE ON code_chunks BEGIN
          INSERT INTO code_chunks_fts(code_chunks_fts, rowid, file_path, content) VALUES('delete', old.id, old.file_path, old.content);
        END;
        """.strip(),
    ),
    "code_chunks_fts_au": (
        """
        CREATE TRIGGER code_chunks_fts_au AFTER UPDATE ON code_chunks BEGIN
          INSERT INTO code_chunks_fts(code_chunks_fts, rowid, file_path, content) VALUES('delete', old.id, old.file_path, old.content);
          INSERT INTO code_chunks_fts(rowid, file_path, content) VALUES (new.id, new.file_path, new.content);
        END
        """.strip(),
        """
        CREATE TRIGGER IF NOT EXISTS code_chunks_fts_au AFTER UPDATE ON code_chunks BEGIN
          INSERT INTO code_chunks_fts(code_chunks_fts, rowid, file_path, content) VALUES('delete', old.id, old.file_path, old.content);
          INSERT INTO code_chunks_fts(rowid, file_path, content) VALUES (new.id, new.file_path, new.content);
        END;
        """.strip(),
    ),
}


def _normalize_ddl_sql(sql: str | None) -> str:
    return " ".join((sql or "").split()).lower().rstrip(";")

def is_in_memory_sqlite(target_engine) -> bool:
    """Returns True when `target_engine` points to an in-memory SQLite database."""
    url = getattr(target_engine, "url", None)
    if url is None or not str(url).startswith("sqlite"):
        return False
    db_name = getattr(url, "database", None)
    return not db_name or db_name == ":memory:"


def configure_sqlite_engine(
    target_engine,
    *,
    enable_wal: bool | None = None,
    busy_timeout_ms: int | None = None,
) -> None:
    """
    Attaches SQLite connection PRAGMAs idempotently:
    - foreign_keys=ON
    - busy_timeout=<configured ms> (default 5000)
    - temp_store=MEMORY
    - journal_mode=WAL & synchronous=NORMAL for file-backed SQLite databases when enabled
    """
    if getattr(target_engine, "_repomind_sqlite_configured", False):
        return
    setattr(target_engine, "_repomind_sqlite_configured", True)

    @event.listens_for(target_engine, "connect")
    def _on_sqlite_connect(dbapi_connection, _connection_record):
        timeout_ms = int(
            busy_timeout_ms if busy_timeout_ms is not None else settings.SQLITE_BUSY_TIMEOUT_MS
        )
        wal_wanted = (
            enable_wal
            if enable_wal is not None
            else (settings.SQLITE_WAL_ENABLED and not getattr(target_engine, "_skip_wal_in_tests", False))
        )

        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute(f"PRAGMA busy_timeout={max(0, timeout_ms)}")
            cursor.execute("PRAGMA temp_store=MEMORY")

            if wal_wanted and not is_in_memory_sqlite(target_engine):
                db_list = cursor.execute("PRAGMA database_list").fetchall()
                main_file = ""
                for row in db_list:
                    if len(row) >= 3 and str(row[1]).lower() == "main":
                        main_file = str(row[2] or "")
                        break
                if main_file and main_file != ":memory:":
                    mode_row = cursor.execute("PRAGMA journal_mode").fetchone()
                    current_mode = str(mode_row[0]).lower() if mode_row and mode_row[0] else ""
                    if current_mode != "wal":
                        cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA synchronous=NORMAL")
        finally:
            cursor.close()


connect_args = {}
if settings.DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False
    connect_args["timeout"] = max(5.0, float(settings.SQLITE_BUSY_TIMEOUT_MS) / 1000.0)

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)

if settings.DATABASE_URL.startswith("sqlite"):
    configure_sqlite_engine(engine)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def _ensure_issue_analysis_content_digest(conn) -> None:
    """Add the nullable digest column to existing analysis tables once."""
    inspector = inspect(conn)
    if "issue_analyses" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("issue_analyses")}
    if "source_content_digest" not in columns:
        conn.execute(text(
            "ALTER TABLE issue_analyses ADD COLUMN source_content_digest VARCHAR(64)"
        ))
    if "triage_source" not in columns:
        conn.execute(text(
            "ALTER TABLE issue_analyses ADD COLUMN triage_source VARCHAR(50) DEFAULT 'ai_langgraph'"
        ))
    if "field_provenance" not in columns:
        dialect_name = getattr(getattr(conn, "dialect", None), "name", "")
        json_type = "JSONB" if dialect_name == "postgresql" else "JSON"
        conn.execute(text(
            f"ALTER TABLE issue_analyses ADD COLUMN field_provenance {json_type}"
        ))
    _ensure_issue_analysis_provider_columns(conn)

def _ensure_issue_analysis_provider_columns(conn) -> None:
    """Add nullable telemetry, provider, and trace_id columns to existing analysis tables once."""
    inspector = inspect(conn)
    if "issue_analyses" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("issue_analyses")}
    dialect_name = getattr(getattr(conn, "dialect", None), "name", "").lower()
    json_type = "JSONB" if dialect_name == "postgresql" else "JSON"
    bool_type = "BOOLEAN"

    if "trace_id" not in columns:
        conn.execute(text("ALTER TABLE issue_analyses ADD COLUMN trace_id VARCHAR(64)"))
        try:
            conn.execute(text("CREATE INDEX ix_issue_analyses_trace_id ON issue_analyses (trace_id)"))
        except Exception:
            pass

    if "llm_provider" not in columns:
        conn.execute(text("ALTER TABLE issue_analyses ADD COLUMN llm_provider VARCHAR(50)"))

    if "llm_model" not in columns:
        conn.execute(text("ALTER TABLE issue_analyses ADD COLUMN llm_model VARCHAR(100)"))

    if "provider_failover" not in columns:
        conn.execute(text(f"ALTER TABLE issue_analyses ADD COLUMN provider_failover {bool_type} DEFAULT FALSE"))

    if "fallback_used" not in columns:
        conn.execute(text(f"ALTER TABLE issue_analyses ADD COLUMN fallback_used {bool_type} DEFAULT FALSE"))

    if "execution_status" not in columns:
        conn.execute(text("ALTER TABLE issue_analyses ADD COLUMN execution_status VARCHAR(50)"))

    if "provider_info" not in columns:
        conn.execute(text(f"ALTER TABLE issue_analyses ADD COLUMN provider_info {json_type}"))

def _ensure_code_chunk_rag_columns(conn) -> None:
    """Add nullable RAG metadata columns to existing code_chunks table once."""
    inspector = inspect(conn)
    if "code_chunks" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("code_chunks")}
    if "source_type" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN source_type VARCHAR(50) DEFAULT 'code'"
        ))
    if "document_id" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN document_id VARCHAR(100)"
        ))
    if "source_url" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN source_url VARCHAR(500)"
        ))
    if "chunk_metadata" not in columns:
        dialect_name = getattr(getattr(conn, "dialect", None), "name", "")
        json_type = "JSONB" if dialect_name == "postgresql" else "JSON"
        conn.execute(text(
            f"ALTER TABLE code_chunks ADD COLUMN chunk_metadata {json_type}"
        ))

def _ensure_code_chunk_embedding_columns(conn) -> None:
    """Add nullable incremental indexing and embedding metadata columns to code_chunks once."""
    inspector = inspect(conn)
    if "code_chunks" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("code_chunks")}
    if "file_hash" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN file_hash VARCHAR(64)"
        ))
        try:
            conn.execute(text("CREATE INDEX ix_code_chunks_file_hash ON code_chunks (file_hash)"))
        except Exception:
            pass
    if "embedding_provider" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN embedding_provider VARCHAR(50) DEFAULT 'local'"
        ))
    if "embedding_model" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN embedding_model VARCHAR(100)"
        ))
    if "embedding_dim" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN embedding_dim INTEGER DEFAULT 128"
        ))
    if "embedding_version" not in columns:
        conn.execute(text(
            "ALTER TABLE code_chunks ADD COLUMN embedding_version VARCHAR(30) DEFAULT '1.0'"
        ))


def _ensure_auth_tables(conn) -> None:
    """Ensures persistent JWT revocation table and indexes exist idempotently without modifying users."""
    inspector = inspect(conn)
    tables = inspector.get_table_names()
    if "users" not in tables or "revoked_tokens" in tables:
        return
    dialect_name = getattr(getattr(conn, "dialect", None), "name", "").lower()
    timestamp_type = "TIMESTAMP WITH TIME ZONE" if dialect_name == "postgresql" else "TIMESTAMP"
    if dialect_name == "sqlite":
        conn.execute(text("""
            CREATE TABLE revoked_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                jti VARCHAR(64) UNIQUE,
                token_hash VARCHAR(64) NOT NULL UNIQUE,
                user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                expires_at TIMESTAMP NOT NULL,
                revoked_at TIMESTAMP NOT NULL
            )
        """))
    else:
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS revoked_tokens (
                id SERIAL PRIMARY KEY,
                jti VARCHAR(64) UNIQUE,
                token_hash VARCHAR(64) NOT NULL UNIQUE,
                user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                expires_at {timestamp_type} NOT NULL,
                revoked_at {timestamp_type} NOT NULL
            )
        """))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_revoked_tokens_jti ON revoked_tokens (jti)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_revoked_tokens_token_hash ON revoked_tokens (token_hash)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_revoked_tokens_user_id ON revoked_tokens (user_id)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_revoked_tokens_expires_at ON revoked_tokens (expires_at)"))


def _ensure_code_index_status_columns(conn) -> None:
    """Add nullable lock/heartbeat timestamp columns to code_index_statuses idempotently."""
    inspector = inspect(conn)
    if "code_index_statuses" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("code_index_statuses")}
    dialect_name = getattr(getattr(conn, "dialect", None), "name", "").lower()
    timestamp_type = "TIMESTAMP WITH TIME ZONE" if dialect_name == "postgresql" else "TIMESTAMP"
    if "started_at" not in columns:
        conn.execute(text(f"ALTER TABLE code_index_statuses ADD COLUMN started_at {timestamp_type}"))
    if "heartbeat_at" not in columns:
        conn.execute(text(f"ALTER TABLE code_index_statuses ADD COLUMN heartbeat_at {timestamp_type}"))


def _ensure_pull_request_sync_columns(conn) -> None:
    """Add nullable PR diff synchronization tracking columns to pull_requests idempotently."""
    inspector = inspect(conn)
    if "pull_requests" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("pull_requests")}
    dialect_name = getattr(getattr(conn, "dialect", None), "name", "").lower()
    timestamp_type = "TIMESTAMP WITH TIME ZONE" if dialect_name == "postgresql" else "TIMESTAMP"
    if "diff_sync_status" not in columns:
        conn.execute(text("ALTER TABLE pull_requests ADD COLUMN diff_sync_status VARCHAR(20)"))
    if "diffs_synced_at" not in columns:
        conn.execute(text(f"ALTER TABLE pull_requests ADD COLUMN diffs_synced_at {timestamp_type}"))
    if "diff_sync_error" not in columns:
        conn.execute(text("ALTER TABLE pull_requests ADD COLUMN diff_sync_error TEXT"))


def _ensure_batch_triage_tables(conn) -> None:
    """Ensures persistent batch_triage_jobs table and partial active-job uniqueness exist idempotently."""
    inspector = inspect(conn)
    tables = inspector.get_table_names()
    if "repositories" not in tables:
        return
    dialect_name = getattr(getattr(conn, "dialect", None), "name", "").lower()
    json_type = "JSONB" if dialect_name == "postgresql" else "JSON"
    timestamp_type = "TIMESTAMP WITH TIME ZONE" if dialect_name == "postgresql" else "TIMESTAMP"

    if "batch_triage_jobs" not in tables:
        if dialect_name == "sqlite":
            conn.execute(text(f"""
                CREATE TABLE batch_triage_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
                    status VARCHAR(20) NOT NULL DEFAULT 'running',
                    total_candidates INTEGER NOT NULL DEFAULT 0,
                    processed INTEGER NOT NULL DEFAULT 0,
                    total_analyzed INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    target_issue_ids {json_type} NOT NULL DEFAULT '[]',
                    started_at TIMESTAMP NOT NULL,
                    heartbeat_at TIMESTAMP NOT NULL,
                    completed_at TIMESTAMP
                )
            """))
        else:
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS batch_triage_jobs (
                    id SERIAL PRIMARY KEY,
                    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
                    status VARCHAR(20) NOT NULL DEFAULT 'running',
                    total_candidates INTEGER NOT NULL DEFAULT 0,
                    processed INTEGER NOT NULL DEFAULT 0,
                    total_analyzed INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    target_issue_ids {json_type} NOT NULL DEFAULT '[]',
                    started_at {timestamp_type} NOT NULL,
                    heartbeat_at {timestamp_type} NOT NULL,
                    completed_at {timestamp_type}
                )
            """))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_batch_triage_jobs_repository_id ON batch_triage_jobs (repository_id)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_batch_triage_jobs_status ON batch_triage_jobs (status)"))

    conn.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_batch_triage_jobs_active_repo "
            "ON batch_triage_jobs (repository_id) WHERE status = 'running'"
        )
    )


def _ensure_conversation_tables(conn) -> None:
    """Ensures conversation and message tables and indexes exist idempotently."""
    inspector = inspect(conn)
    tables = inspector.get_table_names()
    dialect_name = getattr(getattr(conn, "dialect", None), "name", "")
    json_type = "JSONB" if dialect_name == "postgresql" else "JSON"
    timestamp_type = "TIMESTAMP WITH TIME ZONE" if dialect_name == "postgresql" else "TIMESTAMP"

    if "conversations" not in tables:
        if dialect_name == "sqlite":
            conn.execute(text("""
                CREATE TABLE conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    repository_id INTEGER REFERENCES repositories(id) ON DELETE CASCADE,
                    title VARCHAR(255) NOT NULL DEFAULT 'New Conversation',
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL
                )
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_conversations_id ON conversations (id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_conversations_user_id ON conversations (user_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_conversations_repository_id ON conversations (repository_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_conversations_updated_at ON conversations (updated_at)"))
        else:
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS conversations (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    repository_id INTEGER REFERENCES repositories(id) ON DELETE CASCADE,
                    title VARCHAR(255) NOT NULL DEFAULT 'New Conversation',
                    created_at {timestamp_type} NOT NULL,
                    updated_at {timestamp_type} NOT NULL
                )
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_conversations_user_id ON conversations (user_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_conversations_repository_id ON conversations (repository_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_conversations_updated_at ON conversations (updated_at)"))

    if "chat_messages" not in tables:
        if dialect_name == "sqlite":
            conn.execute(text(f"""
                CREATE TABLE chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role VARCHAR(20) NOT NULL,
                    content TEXT NOT NULL,
                    message_metadata {json_type},
                    created_at TIMESTAMP NOT NULL
                )
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chat_messages_id ON chat_messages (id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chat_messages_conversation_id ON chat_messages (conversation_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chat_messages_created_at ON chat_messages (created_at)"))
        else:
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id SERIAL PRIMARY KEY,
                    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role VARCHAR(20) NOT NULL,
                    content TEXT NOT NULL,
                    message_metadata {json_type},
                    created_at {timestamp_type} NOT NULL
                )
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chat_messages_conversation_id ON chat_messages (conversation_id)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chat_messages_created_at ON chat_messages (created_at)"))


def _ensure_repository_vector_generation(conn) -> None:
    """
    Adds `repositories.vector_generation` (VARCHAR(36)) and backfills a distinct
    UUID4 for any existing repository row lacking one. Leaves `code_chunks` untouched.
    """
    inspector = inspect(conn)
    if "repositories" not in inspector.get_table_names():
        return

    columns = {column["name"] for column in inspector.get_columns("repositories")}
    if "vector_generation" not in columns:
        conn.execute(text("ALTER TABLE repositories ADD COLUMN vector_generation VARCHAR(36)"))

    rows = conn.execute(
        text("SELECT id FROM repositories WHERE vector_generation IS NULL OR vector_generation = ''")
    ).fetchall()
    for (repo_id,) in rows:
        conn.execute(
            text("UPDATE repositories SET vector_generation = :gen WHERE id = :repo_id"),
            {"gen": str(uuid.uuid4()), "repo_id": repo_id},
        )

    try:
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_repositories_vector_generation ON repositories (vector_generation)"))
    except Exception:
        pass


def _ensure_vector_sync_tables(conn) -> None:
    """Ensures Stage 2B/2C vector synchronization tables and indexes exist idempotently."""
    from app.models.vector_sync import (
        FileVectorVersion,
        RepositoryReconcileFlag,
        RepositoryVectorTombstone,
        VectorSyncCheckpoint,
        VectorSyncLease,
        VectorSyncOutbox,
        VectorSyncSchedule,
    )

    Base.metadata.create_all(
        bind=conn,
        tables=[
            FileVectorVersion.__table__,
            RepositoryVectorTombstone.__table__,
            VectorSyncCheckpoint.__table__,
            VectorSyncLease.__table__,
            RepositoryReconcileFlag.__table__,
            VectorSyncOutbox.__table__,
            VectorSyncSchedule.__table__,
        ],
        checkfirst=True,
    )


def _ensure_architecture_tables(conn) -> None:
    """Ensures Repository Architecture Intelligence additive tables exist idempotently."""
    from app.models.architecture import (
        ArchitectureChange,
        ArchitectureDiagram,
        ArchitectureEdge,
        ArchitectureNode,
        ArchitectureSnapshot,
        DiagramConversation,
        DiagramMessage,
    )

    Base.metadata.create_all(
        bind=conn,
        tables=[
            ArchitectureSnapshot.__table__,
            ArchitectureNode.__table__,
            ArchitectureEdge.__table__,
            ArchitectureChange.__table__,
            ArchitectureDiagram.__table__,
            DiagramConversation.__table__,
            DiagramMessage.__table__,
        ],
        checkfirst=True,
    )

    # Idempotently enforce uniqueness on (repository_id, version) for pre-existing tables without dropping/altering data.
    snap_indexes = {idx.get("name") for idx in inspect(conn).get_indexes("architecture_snapshots")}
    snap_uqs = {uq.get("name") for uq in inspect(conn).get_unique_constraints("architecture_snapshots")}
    if "uq_arch_snapshots_repo_version" not in snap_indexes and "uq_arch_snapshots_repo_version" not in snap_uqs:
        dup_row = conn.execute(
            text(
                "SELECT repository_id, version FROM architecture_snapshots "
                "GROUP BY repository_id, version HAVING COUNT(*) > 1 LIMIT 1"
            )
        ).first()
        if dup_row is None:
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_arch_snapshots_repo_version "
                    "ON architecture_snapshots (repository_id, version)"
                )
            )
        else:
            logger.warning(
                "Skipped creating uq_arch_snapshots_repo_version due to existing duplicate snapshots (%s).",
                dup_row,
            )

    if "uq_arch_snapshots_active_repo" not in snap_indexes:
        dup_active = conn.execute(
            text(
                "SELECT repository_id FROM architecture_snapshots "
                "WHERE status IN ('pending', 'analyzing') "
                "GROUP BY repository_id HAVING COUNT(*) > 1 LIMIT 1"
            )
        ).first()
        if dup_active is None:
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_arch_snapshots_active_repo "
                    "ON architecture_snapshots (repository_id) "
                    "WHERE status IN ('pending', 'analyzing')"
                )
            )
        else:
            logger.warning(
                "Skipped creating uq_arch_snapshots_active_repo due to multiple active snapshots (%s).",
                dup_active,
            )


def migrate_user_ownership(target_engine=None) -> dict[str, bool]:
    """Migrate older databases to per-user repository ownership, metadata columns, and safe FTS5 setup."""
    active_engine = target_engine or engine
    inspector = inspect(active_engine)
    with active_engine.begin() as conn:
        dialect_name = getattr(getattr(conn, "dialect", None), "name", "")
        for table in ("repositories", "ingestion_jobs"):
            if table not in inspector.get_table_names():
                continue
            columns = {column["name"] for column in inspector.get_columns(table)}
            if "user_id" not in columns:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE"))
                conn.execute(text(f"CREATE INDEX ix_{table}_user_id ON {table} (user_id)"))
        # Existing installations had shared repositories and no owner field.
        # Preserve them under the first account created; later accounts start empty.
        first_user_id = conn.execute(text("SELECT id FROM users ORDER BY id LIMIT 1")).scalar()
        if first_user_id is not None:
            conn.execute(
                text("UPDATE repositories SET user_id = :user_id WHERE user_id IS NULL"),
                {"user_id": first_user_id},
            )
            conn.execute(
                text("UPDATE ingestion_jobs SET user_id = :user_id WHERE user_id IS NULL"),
                {"user_id": first_user_id},
            )

        if "repositories" in inspector.get_table_names():
            # Older schemas made GitHub repositories globally unique, which prevented
            # another account from independently adding the same public repository.
            repo_indexes = {item["name"]: item for item in inspector.get_indexes("repositories")}
            for index in repo_indexes.values():
                if index.get("unique") and index.get("column_names") in (["github_repo_id"], ["full_name"]):
                    conn.execute(text(f'DROP INDEX "{index["name"]}"'))

            current_indexes = {item["name"] for item in inspect(conn).get_indexes("repositories")}
            scoped_indexes = (
                ("uq_repositories_user_github_repo_id", "github_repo_id"),
                ("uq_repositories_user_full_name", "full_name"),
            )
            for index_name, column in scoped_indexes:
                if index_name not in current_indexes:
                    conn.execute(text(
                        f'CREATE UNIQUE INDEX "{index_name}" ON repositories (user_id, "{column}")'
                    ))
            current_indexes = {item["name"] for item in inspect(conn).get_indexes("repositories")}
            for column in ("github_repo_id", "full_name"):
                index_name = f"ix_repositories_{column}"
                if index_name not in current_indexes:
                    conn.execute(text(
                        f'CREATE INDEX "{index_name}" ON repositories ("{column}")'
                    ))

        if "issue_analyses" in inspector.get_table_names():
            analysis_columns = {
                column["name"] for column in inspector.get_columns("issue_analyses")
            }
            json_type = "JSONB" if dialect_name == "postgresql" else "JSON"
            timestamp_type = "TIMESTAMP WITH TIME ZONE" if dialect_name == "postgresql" else "TIMESTAMP"
            for column_name in ("issue_facts", "repository_evidence", "assumptions"):
                if column_name not in analysis_columns:
                    conn.execute(text(
                        f"ALTER TABLE issue_analyses ADD COLUMN {column_name} {json_type} NOT NULL DEFAULT '[]'"
                    ))
            if "priority_rationale" not in analysis_columns:
                conn.execute(text(
                    "ALTER TABLE issue_analyses ADD COLUMN priority_rationale TEXT"
                ))
            if "repository_index_status" not in analysis_columns:
                conn.execute(text(
                    "ALTER TABLE issue_analyses ADD COLUMN repository_index_status VARCHAR(30)"
                ))
            if "repository_indexed_at" not in analysis_columns:
                conn.execute(text(
                    f"ALTER TABLE issue_analyses ADD COLUMN repository_indexed_at {timestamp_type}"
                ))
            _ensure_issue_analysis_content_digest(conn)
            _ensure_issue_analysis_provider_columns(conn)

        _ensure_code_chunk_rag_columns(conn)
        _ensure_code_chunk_embedding_columns(conn)
        _ensure_code_index_status_columns(conn)
        _ensure_pull_request_sync_columns(conn)
        _ensure_repository_vector_generation(conn)
        _ensure_auth_tables(conn)
        _ensure_batch_triage_tables(conn)
        _ensure_conversation_tables(conn)
        _ensure_vector_sync_tables(conn)
        _ensure_architecture_tables(conn)

    # Isolate FTS5 initialization/integrity check in its own transaction so schema migrations
    # are preserved and any FTS5 failure is logged loudly without silently reporting success.
    fts_ready = False
    if getattr(active_engine.dialect, "name", "") == "sqlite":
        try:
            with active_engine.begin() as fts_conn:
                fts_ready = _ensure_code_chunks_fts(fts_conn, rebuild=None)
        except Exception as exc:
            logger.error("Failed to initialize SQLite FTS5 during startup migration: %s", exc, exc_info=True)
            _set_engine_fts_ready(active_engine, False)
            fts_ready = False

    return {"fts_ready": fts_ready}


def _execute_preserving_transaction(target, bind, ddl_fn) -> None:
    """
    Executes DDL on a Session, Connection, or Engine without prematurely committing
    or unexpectedly rolling back a caller-owned outer transaction.
    """
    if isinstance(target, Session):
        was_in_tx = target.in_transaction()
        if was_in_tx:
            with target.begin_nested():
                ddl_fn(target)
        else:
            try:
                ddl_fn(target)
                target.commit()
            except Exception:
                target.rollback()
                raise
        return

    if hasattr(target, "execute"):
        in_tx_attr = getattr(target, "in_transaction", None)
        was_in_tx = bool(in_tx_attr()) if callable(in_tx_attr) else True
        if was_in_tx:
            if hasattr(target, "begin_nested"):
                with target.begin_nested():
                    ddl_fn(target)
            else:
                ddl_fn(target)
        else:
            try:
                ddl_fn(target)
                if hasattr(target, "commit"):
                    target.commit()
            except Exception:
                if hasattr(target, "rollback"):
                    target.rollback()
                raise
        return

    with bind.begin() as conn:
        ddl_fn(conn)


def init_fts_index(target=None, rebuild: bool = True) -> bool:
    """
    Initializes SQLite FTS5 external content virtual table `code_chunks_fts`
    and synchronization triggers for code_chunks.
    Safe, idempotent, and preserves caller-owned outer transactions.
    If the target database dialect is not SQLite, or initialization fails, returns False.
    """
    if target is None:
        target = engine

    # Resolve dialect
    bind = target
    if hasattr(target, "bind") and target.bind is not None:
        bind = target.bind
    elif hasattr(target, "get_bind"):
        bind = target.get_bind()
    elif hasattr(target, "engine"):
        bind = target.engine

    dialect_name = getattr(bind, "dialect", None)
    dialect_name = getattr(dialect_name, "name", "")
    if dialect_name != "sqlite":
        return False

    def _execute_ddl(connection):
        connection.execute(text(_FTS_TABLE_DDL))
        for _, (_, trigger_create_ddl) in _FTS_TRIGGER_SPECS.items():
            connection.execute(text(trigger_create_ddl))
        if rebuild:
            connection.execute(text("INSERT INTO code_chunks_fts(code_chunks_fts) VALUES('rebuild')"))

    try:
        _execute_preserving_transaction(target, bind, _execute_ddl)
        _set_engine_fts_ready(bind, True)
        return True
    except Exception as exc:
        logger.error("SQLite FTS5 init_fts_index failed: %s", exc, exc_info=True)
        _set_engine_fts_ready(bind, False)
        return False


def drop_fts_index(target=None) -> bool:
    """Drops the SQLite FTS5 table and triggers if present without committing caller transactions."""
    if target is None:
        target = engine

    bind = target
    if hasattr(target, "bind") and target.bind is not None:
        bind = target.bind
    elif hasattr(target, "get_bind"):
        bind = target.get_bind()
    elif hasattr(target, "engine"):
        bind = target.engine

    dialect_name = getattr(bind, "dialect", None)
    dialect_name = getattr(dialect_name, "name", "")
    if dialect_name != "sqlite":
        return False

    def _execute_drop(connection):
        connection.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_ai"))
        connection.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_ad"))
        connection.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_au"))
        connection.execute(text("DROP TABLE IF EXISTS code_chunks_fts"))

    _execute_preserving_transaction(target, bind, _execute_drop)
    _set_engine_fts_ready(bind, None)
    return True


def _ensure_code_chunks_fts(
    conn,
    rebuild: bool | None = None,
    max_auto_rebuild_rows: int = FTS_AUTO_REBUILD_MAX_ROWS,
) -> bool:
    """
    Safely verifies and initializes the SQLite FTS5 virtual table and sync triggers.

    - Valid existing table + all 3 valid triggers: fast-path NO-OP (no DDL writes, no rebuild).
    - Missing table: creates `code_chunks_fts` + triggers; when `rebuild is None`, rebuilds only if
      `0 < code_chunks <= max_auto_rebuild_rows` (empty fresh DBs skip rebuild).
    - Trigger drift (one or more triggers missing or inconsistent): repairs affected triggers and
      treats the existing FTS5 index as potentially stale; when `rebuild is None`, runs a bounded
      rebuild if `code_chunks <= max_auto_rebuild_rows`, otherwise skips automatic rebuild, marks
      FTS5 unavailable (`fts_ready=False`), logs the reason, and routes queries to SQL LIKE fallback.
    - Failure: logs error visibly, marks FTS5 unavailable, and returns False.
    """
    dialect_name = getattr(getattr(conn, "dialect", None), "name", "")
    if dialect_name != "sqlite":
        return False

    try:
        inspector = inspect(conn)
        if "code_chunks" not in inspector.get_table_names():
            return False

        fts_table_exists = bool(
            conn.execute(
                text("SELECT 1 FROM sqlite_master WHERE type='table' AND name='code_chunks_fts'")
            ).scalar()
        )
        existing_triggers = dict(
            conn.execute(
                text("SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='code_chunks'")
            ).fetchall()
        )

        missing_triggers = [name for name in _FTS_TRIGGER_SPECS if name not in existing_triggers]
        drifted_triggers = [
            name
            for name, (expected_sql, _) in _FTS_TRIGGER_SPECS.items()
            if name in existing_triggers
            and _normalize_ddl_sql(existing_triggers[name]) != _normalize_ddl_sql(expected_sql)
        ]

        # Fast path: existing valid FTS5 infrastructure -> no rebuild, no DDL writes.
        if fts_table_exists and not missing_triggers and not drifted_triggers and rebuild is not True:
            conn.execute(text("SELECT rowid FROM code_chunks_fts LIMIT 1")).fetchall()
            _set_engine_fts_ready(conn, True)
            return True

        if not fts_table_exists:
            if not init_fts_index(conn, rebuild=False):
                _set_engine_fts_ready(conn, False)
                return False

            if rebuild is True:
                conn.execute(text("INSERT INTO code_chunks_fts(code_chunks_fts) VALUES('rebuild')"))
            elif rebuild is None:
                bounded_count = (
                    conn.execute(
                        text("SELECT COUNT(*) FROM (SELECT 1 FROM code_chunks LIMIT :lim)"),
                        {"lim": max_auto_rebuild_rows + 1},
                    ).scalar()
                    or 0
                )
                if 0 < bounded_count <= max_auto_rebuild_rows:
                    logger.info(
                        "Populating newly created code_chunks_fts for %d existing code_chunks rows.",
                        bounded_count,
                    )
                    conn.execute(text("INSERT INTO code_chunks_fts(code_chunks_fts) VALUES('rebuild')"))
                elif bounded_count > max_auto_rebuild_rows:
                    logger.error(
                        "Created code_chunks_fts and triggers, but skipped automatic rebuild because "
                        "code_chunks exceeds max_auto_rebuild_rows=%d; marking FTS5 unavailable for SQL LIKE fallback.",
                        max_auto_rebuild_rows,
                    )
                    _set_engine_fts_ready(conn, False)
                    return False

            conn.execute(text("SELECT rowid FROM code_chunks_fts LIMIT 1")).fetchall()
            _set_engine_fts_ready(conn, True)
            return True

        # Existing FTS5 table with missing or drifted triggers: treat existing index as potentially stale.
        has_trigger_drift = bool(missing_triggers or drifted_triggers)
        if has_trigger_drift:
            logger.warning(
                "Repairing SQLite FTS5 triggers on code_chunks (missing=%s, inconsistent=%s); "
                "index treated as potentially stale.",
                missing_triggers,
                drifted_triggers,
            )
            for name in drifted_triggers:
                conn.execute(text(f"DROP TRIGGER IF EXISTS {name}"))
            for name in (*drifted_triggers, *missing_triggers):
                _, create_ddl = _FTS_TRIGGER_SPECS[name]
                conn.execute(text(create_ddl))

        if rebuild is True:
            conn.execute(text("INSERT INTO code_chunks_fts(code_chunks_fts) VALUES('rebuild')"))
        elif has_trigger_drift and rebuild is None:
            bounded_count = (
                conn.execute(
                    text("SELECT COUNT(*) FROM (SELECT 1 FROM code_chunks LIMIT :lim)"),
                    {"lim": max_auto_rebuild_rows + 1},
                ).scalar()
                or 0
            )
            if bounded_count <= max_auto_rebuild_rows:
                logger.info(
                    "Rebuilding code_chunks_fts after trigger repair (%d rows <= max_auto_rebuild_rows=%d).",
                    bounded_count,
                    max_auto_rebuild_rows,
                )
                conn.execute(text("INSERT INTO code_chunks_fts(code_chunks_fts) VALUES('rebuild')"))
            else:
                logger.error(
                    "Repaired FTS5 triggers, but skipped automatic rebuild after trigger drift because "
                    "code_chunks exceeds max_auto_rebuild_rows=%d; marking FTS5 unavailable so SQL LIKE fallback operates.",
                    max_auto_rebuild_rows,
                )
                _set_engine_fts_ready(conn, False)
                return False

        # Confirm FTS5 table is readable and all required triggers exist after repair.
        conn.execute(text("SELECT rowid FROM code_chunks_fts LIMIT 1")).fetchall()
        post_triggers = {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='code_chunks'")
            ).fetchall()
        }
        if not set(_FTS_TRIGGER_SPECS).issubset(post_triggers):
            logger.error("SQLite FTS5 trigger verification failed after repair; triggers=%s", sorted(post_triggers))
            _set_engine_fts_ready(conn, False)
            return False

        _set_engine_fts_ready(conn, True)
        return True
    except Exception as exc:
        logger.error("SQLite FTS5 initialization/integrity check failed: %s", exc, exc_info=True)
        _set_engine_fts_ready(conn, False)
        return False


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
