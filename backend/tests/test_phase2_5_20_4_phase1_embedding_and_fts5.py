"""
Phase 2.5.20.4 (Phase 1): Embedding Integrity, Cache Compatibility & Safe FTS5 Initialization Tests.

All tests execute strictly against isolated in-memory or `tmp_path` SQLite databases
and never touch or modify `repomind.db`.
"""

import asyncio
from datetime import datetime, timezone
import logging
from unittest.mock import AsyncMock, patch
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import (
    Base,
    _ensure_code_chunks_fts,
    drop_fts_index,
    init_fts_index,
    migrate_user_ownership,
)
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.services.code_indexing_service import CodeIndexingService
from app.services.embedding_service import (
    EMBEDDING_DIM,
    HASH_EMBEDDING_MODEL,
    HASH_EMBEDDING_VERSION,
    REPRESENTATION_HASH,
    REPRESENTATION_SEMANTIC,
    EmbeddingService,
    classify_stored_embedding,
    is_genuine_minilm_embedding,
)
from app.services.github_client import GitHubClient
from app.services.rag_service import RAGService, fetch_candidate_chunks, is_fts5_available


# ==============================================================================
# Helper Fixtures
# ==============================================================================


@pytest.fixture
def isolated_file_db(tmp_path):
    """Creates a brand-new isolated SQLite file engine (no production DB access)."""
    db_file = tmp_path / "phase1_isolated.db"
    eng = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    yield eng, db_file
    eng.dispose()


def _seed_user_and_repo(session, suffix: str = "1") -> tuple[User, Repository]:
    user = User(
        email=f"phase1_{suffix}@repomind.local",
        username=f"phase1_user_{suffix}",
        password_hash="fakehash",
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    repo = Repository(
        user_id=user.id,
        github_repo_id=70000 + int(suffix),
        full_name=f"org/phase1-repo-{suffix}",
        name=f"phase1-repo-{suffix}",
        owner="org",
        html_url=f"https://github.com/org/phase1-repo-{suffix}",
    )
    session.add(repo)
    session.commit()
    session.refresh(repo)
    return user, repo


# ==============================================================================
# 1. Embedding Integrity & Compatibility Tests
# ==============================================================================


def test_legacy_128d_mislabelled_minilm_never_identified_as_genuine_minilm():
    """4,056-row pattern (`provider='local'`, `model='all-MiniLM-L6-v2'`, `dim=128`) is hash, NOT MiniLM."""
    fake_vec_128 = [0.1] * 128
    info = classify_stored_embedding(
        provider="local",
        model="all-MiniLM-L6-v2",
        dim=128,
        version="1.0",
        vector=fake_vec_128,
    )
    assert info["is_hash"] is True
    assert info["is_semantic"] is False
    assert info["is_genuine_minilm"] is False
    assert info["is_mislabelled"] is True
    assert info["representation"] == REPRESENTATION_HASH
    assert is_genuine_minilm_embedding("local", "all-MiniLM-L6-v2", 128, "1.0", fake_vec_128) is False

    # Even if provider was accidentally written as semantic while dim=128 & model claims MiniLM, reject it
    spoofed = classify_stored_embedding(
        provider="fastembed",
        model="sentence-transformers/all-MiniLM-L6-v2",
        dim=128,
        version="1.0",
        vector=fake_vec_128,
    )
    assert spoofed["is_genuine_minilm"] is False
    assert spoofed["is_mislabelled"] is True


def test_genuine_minilm_384d_is_independently_identifiable():
    """True MiniLM requires semantic provider, MiniLM model, 384D length, and semantic classification."""
    vec_384 = [0.05] * 384
    info = classify_stored_embedding(
        provider="fastembed",
        model="sentence-transformers/all-MiniLM-L6-v2",
        dim=384,
        version="minilm-384d-v1",
        vector=vec_384,
    )
    assert info["is_semantic"] is True
    assert info["is_hash"] is False
    assert info["is_genuine_minilm"] is True
    assert info["is_mislabelled"] is False
    assert info["representation"] == REPRESENTATION_SEMANTIC
    assert info["dim"] == 384
    assert info["version"] == "minilm-384d-v1"
    assert is_genuine_minilm_embedding(
        "fastembed", "sentence-transformers/all-MiniLM-L6-v2", 384, "minilm-384d-v1", vec_384
    ) is True


def test_local_embedding_service_ignores_default_minilm_config_name(monkeypatch):
    """When EMBEDDING_PROVIDER='local' and EMBEDDING_MODEL='all-MiniLM-L6-v2', service stamps hash model."""
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    svc = EmbeddingService()
    assert svc.provider == "local"
    assert svc.model == HASH_EMBEDDING_MODEL
    assert svc.dimension == EMBEDDING_DIM
    assert svc.representation == REPRESENTATION_HASH
    assert svc.version == HASH_EMBEDDING_VERSION


def test_dimension_inference_for_semantic_models():
    """EmbeddingService.dimension must not hardcode 128 for semantic models."""
    minilm_svc = EmbeddingService(provider="fastembed", model="sentence-transformers/all-MiniLM-L6-v2")
    assert minilm_svc.dimension == 384
    assert minilm_svc.representation == REPRESENTATION_SEMANTIC

    ollama_svc = EmbeddingService(provider="ollama", model="nomic-embed-text:latest")
    assert ollama_svc.dimension == 768
    assert ollama_svc.representation == REPRESENTATION_SEMANTIC

    gemini_svc = EmbeddingService(provider="gemini")
    assert gemini_svc.dimension == 768
    assert gemini_svc.model == "text-embedding-004"


def test_cosine_similarity_rejects_dimension_mismatch():
    """Dimension mismatch (e.g., 128D vs 384D) must return 0.0 instead of prefix-slicing similarity."""
    vec_128 = [1.0] * 128
    vec_384 = [1.0] * 384

    # Previously min(128, 384) silently returned 1.0!
    assert EmbeddingService.cosine_similarity(vec_128, vec_384) == 0.0
    assert EmbeddingService.cosine_similarity(vec_384, vec_128) == 0.0

    # Same-dimension identical vectors still return 1.0
    assert EmbeddingService.cosine_similarity(vec_128, vec_128) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_existing_128d_vectors_remain_compatible_and_new_writes_use_hash_model(db_session, test_user):
    """Legacy 128D local rows (NULL or 'all-MiniLM-L6-v2') stay usable without bulk re-embedding."""
    _, repo = _seed_user_and_repo(db_session, "101")
    emb_svc = EmbeddingService(provider="local")
    legacy_content = "def legacy_auth_check(token: str):\n    return len(token) > 10\n"
    legacy_vec = emb_svc.local_provider.embed_text(legacy_content)
    legacy_hash = CodeIndexingService.compute_content_hash(legacy_content)

    # Row matching the 4,056 repomind.db rows (local + all-MiniLM-L6-v2 + dim=128)
    chunk_legacy_label = CodeChunk(
        repository_id=repo.id,
        file_path="app/legacy_labelled.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="hash_lbl_1",
        file_hash=legacy_hash,
        content=legacy_content,
        commit_sha="sha_1",
        embedding=legacy_vec,
        source_type="code",
        embedding_provider="local",
        embedding_model="all-MiniLM-L6-v2",
        embedding_dim=128,
        embedding_version="1.0",
    )
    # Row matching the 2,307 repomind.db rows (local + NULL + dim=128)
    chunk_legacy_null = CodeChunk(
        repository_id=repo.id,
        file_path="app/legacy_null.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="hash_null_1",
        file_hash=legacy_hash,
        content=legacy_content,
        commit_sha="sha_2",
        embedding=legacy_vec,
        source_type="code",
        embedding_provider="local",
        embedding_model=None,
        embedding_dim=128,
        embedding_version="1.0",
    )
    db_session.add_all([chunk_legacy_label, chunk_legacy_null])
    db_session.commit()

    assert emb_svc.is_compatible_chunk(chunk_legacy_label) is True
    assert emb_svc.is_compatible_chunk(chunk_legacy_null) is True

    # Incompatible semantic request must reject both legacy 128D rows
    minilm_svc = EmbeddingService(provider="fastembed", model="sentence-transformers/all-MiniLM-L6-v2")
    assert minilm_svc.is_compatible_chunk(chunk_legacy_label) is False
    assert minilm_svc.is_compatible_chunk(chunk_legacy_null) is False

    # Re-indexing with local 128D skips unchanged legacy files without touching existing rows,
    # while writing a brand-new file uses HASH_EMBEDDING_MODEL (never 'all-MiniLM-L6-v2').
    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/legacy_labelled.py", "type": "blob", "size": 100, "sha": "sha_1"},
        {"path": "app/legacy_null.py", "type": "blob", "size": 100, "sha": "sha_2"},
        {"path": "app/fresh.py", "type": "blob", "size": 100, "sha": "sha_3"},
    ]

    async def fake_content(owner, repo_name, path):
        if path == "app/fresh.py":
            return "def newly_indexed_helper():\n    return 'fresh'\n"
        raise AssertionError(f"Should not fetch unchanged legacy file: {path}")

    mock_gh.get_file_content.side_effect = fake_content
    indexer = CodeIndexingService(github_client=mock_gh, embedding_service=emb_svc)
    status = await indexer.index_repository_code(db_session, repo)
    assert status.status == "indexed"

    # Existing legacy metadata preserved; new row accurately stamped
    db_session.refresh(chunk_legacy_label)
    assert chunk_legacy_label.embedding_model == "all-MiniLM-L6-v2"
    fresh_chunk = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == repo.id,
        CodeChunk.file_path == "app/fresh.py",
    ).one()
    assert fresh_chunk.embedding_provider == "local"
    assert fresh_chunk.embedding_model == HASH_EMBEDDING_MODEL
    assert fresh_chunk.embedding_dim == 128
    assert fresh_chunk.embedding_version == "1.0"


@pytest.mark.asyncio
async def test_incompatible_model_or_dimension_cache_rejected_in_indexing_and_rag(db_session):
    """Same chunk_hash + same dim (768D) from Model A must NEVER be reused when active model is Model B."""
    _, repo = _seed_user_and_repo(db_session, "102")
    shared_text = "def shared_business_logic(x: int) -> int:\n    return x * 42\n"
    chunker = CodeIndexingService().chunker
    chunk_obj = chunker.chunk_file_content("app/logic.py", shared_text)[0]

    # Seed existing 768D chunk produced by ollama / nomic-embed-text
    old_vec = [0.25] * 768
    seeded = CodeChunk(
        repository_id=repo.id,
        file_path="app/logic.py",
        language="python",
        start_line=chunk_obj.start_line,
        end_line=chunk_obj.end_line,
        chunk_hash=chunk_obj.chunk_hash,
        file_hash=CodeIndexingService.compute_content_hash(shared_text),
        content=shared_text,
        commit_sha="sha_v1",
        embedding=old_vec,
        source_type="code",
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        embedding_dim=768,
        embedding_version="1.0",
    )
    db_session.add(seeded)
    db_session.commit()

    # Switch to a DIFFERENT 768D model on same provider ('bge-base-en-v1.5')
    new_vec = [0.75] * 768
    bge_svc = EmbeddingService(provider="ollama", model="bge-base-en-v1.5")
    assert bge_svc.dimension == 768
    assert bge_svc.is_compatible_chunk(seeded) is False

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/logic.py", "type": "blob", "size": 100, "sha": "sha_v1"},
    ]
    mock_gh.get_file_content.return_value = shared_text

    with patch.object(bge_svc, "_get_ollama_embedding", AsyncMock(return_value=new_vec)):
        indexer = CodeIndexingService(github_client=mock_gh, embedding_service=bge_svc)
        await indexer.index_repository_code(db_session, repo)

    refreshed = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == repo.id,
        CodeChunk.file_path == "app/logic.py",
    ).one()
    assert refreshed.embedding_model == "bge-base-en-v1.5"
    assert refreshed.embedding_dim == 768
    assert refreshed.embedding == new_vec

    # Also verify RAGService.index_document rejects incompatible cached doc chunk (e.g. 128D vs 384D)
    rag_local = RAGService(embedding_service=EmbeddingService(provider="local"))
    await rag_local.index_document(
        db=db_session,
        repository_id=repo.id,
        document_id="issue_77",
        content="Authentication middleware fails on expired JWT token",
        source_type="issue",
    )
    doc_chunk = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == repo.id,
        CodeChunk.document_id == "issue_77",
    ).one()
    assert doc_chunk.embedding_provider == "local"
    assert doc_chunk.embedding_model == HASH_EMBEDDING_MODEL
    assert doc_chunk.embedding_dim == 128

    rag_semantic = RAGService(embedding_service=bge_svc)
    with patch.object(bge_svc, "_get_ollama_embedding", AsyncMock(return_value=new_vec)):
        await rag_semantic.index_document(
            db=db_session,
            repository_id=repo.id,
            document_id="issue_77",
            content="Authentication middleware fails on expired JWT token",
            source_type="issue",
        )
    updated_doc = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == repo.id,
        CodeChunk.document_id == "issue_77",
    ).one()
    assert updated_doc.embedding_provider == "ollama"
    assert updated_doc.embedding_model == "bge-base-en-v1.5"
    assert updated_doc.embedding_dim == 768
    assert updated_doc.embedding == new_vec


@pytest.mark.asyncio
async def test_provider_fallback_records_actual_hash_metadata(db_session):
    """When Ollama fails and falls back to local 128D hash, stored provenance must reflect local hash."""
    _, repo = _seed_user_and_repo(db_session, "103")
    ollama_svc = EmbeddingService(provider="ollama", model="nomic-embed-text")

    mock_gh = AsyncMock(spec=GitHubClient)
    mock_gh.get_repository_tree.return_value = [
        {"path": "app/fallback.py", "type": "blob", "size": 120, "sha": "sha_fb"},
    ]
    mock_gh.get_file_content.return_value = "def fallback_probe():\n    return 'hash_vector'\n"

    with patch.object(ollama_svc, "_get_ollama_embedding", AsyncMock(side_effect=RuntimeError("Ollama down"))):
        indexer = CodeIndexingService(github_client=mock_gh, embedding_service=ollama_svc)
        status = await indexer.index_repository_code(db_session, repo)

    assert status.status == "indexed"
    chunk = db_session.query(CodeChunk).filter(
        CodeChunk.repository_id == repo.id,
        CodeChunk.file_path == "app/fallback.py",
    ).one()
    assert chunk.embedding_dim == 128
    assert len(chunk.embedding) == 128
    # Must NOT mislabel fallback 128D hash as ollama/nomic-embed-text
    assert chunk.embedding_provider == "local"
    assert chunk.embedding_model == HASH_EMBEDDING_MODEL
    assert chunk.chunk_metadata.get("embedding_representation") == REPRESENTATION_HASH


# ==============================================================================
# 2. Safe, Idempotent FTS5 Initialization Tests
# ==============================================================================


def test_fts5_fresh_database_initialization_and_sync(isolated_file_db):
    """Fresh SQLite DB initialized via create_all + migrate_user_ownership gets working FTS5."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    result = migrate_user_ownership(target_engine=eng)
    assert result["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        assert is_fts5_available(db) is True
        triggers = set(
            db.execute(text("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='code_chunks'")).scalars().all()
        )
        assert triggers == {"code_chunks_fts_ai", "code_chunks_fts_ad", "code_chunks_fts_au"}

        # Insert -> Update -> Delete sync verification
        _, repo = _seed_user_and_repo(db, "201")
        chunk = CodeChunk(
            repository_id=repo.id,
            file_path="src/fts_sync_probe.py",
            content="def phase1_alpha_omega_symbol(): return 1",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="sync_hash_1",
            embedding=[0.1] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db.add(chunk)
        db.commit()
        db.refresh(chunk)

        assert db.execute(text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'phase1_alpha_omega_symbol'")).scalars().all() == [chunk.id]

        # Update
        chunk.content = "def phase1_beta_gamma_symbol(): return 2"
        db.commit()
        assert db.execute(text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'phase1_alpha_omega_symbol'")).scalars().all() == []
        assert db.execute(text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'phase1_beta_gamma_symbol'")).scalars().all() == [chunk.id]

        # Delete
        db.delete(chunk)
        db.commit()
        assert db.execute(text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'phase1_beta_gamma_symbol'")).scalars().all() == []
    finally:
        db.close()


def test_fts5_existing_valid_db_does_not_trigger_unnecessary_rebuild(isolated_file_db):
    """Valid existing FTS5 DB must NOT run rebuild on startup or repeated migrate_user_ownership calls."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "202")
        chunk = CodeChunk(
            repository_id=repo.id,
            file_path="src/intact.py",
            content="def intact_existing_function(): return True",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="intact_h1",
            embedding=[0.2] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db.add(chunk)
        db.commit()
    finally:
        db.close()

    # Spy on SQL statements executed on repeated startup migrations
    executed_sql: list[str] = []
    with eng.begin() as conn:
        orig_execute = conn.execute

        def tracking_execute(stmt, *args, **kwargs):
            executed_sql.append(str(stmt))
            return orig_execute(stmt, *args, **kwargs)

        with patch.object(conn, "execute", side_effect=tracking_execute):
            assert _ensure_code_chunks_fts(conn, rebuild=None) is True

    assert not any("VALUES('rebuild')" in s or "DROP " in s or "CREATE " in s for s in executed_sql)

    # Repeated full migrate_user_ownership calls stay safe and preserve existing records
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    db2 = SessionLocal()
    try:
        assert db2.query(CodeChunk).count() == 1
        assert db2.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'intact_existing_function'")).scalar() == 1
    finally:
        db2.close()


def test_fts5_missing_table_with_existing_data_created_and_bounded_rebuild(isolated_file_db):
    """Existing DB missing code_chunks_fts creates table/triggers safely while preserving code_chunks."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "203")
        chunk = CodeChunk(
            repository_id=repo.id,
            file_path="src/preexisting.py",
            content="def preexisting_unindexed_symbol(): return 42",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="pre_h1",
            embedding=[0.3] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db.add(chunk)
        db.commit()
        assert is_fts5_available(db) is False
    finally:
        db.close()

    # Run startup initialization: creates FTS5 table + triggers + bounded rebuild for existing chunk
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    db2 = SessionLocal()
    try:
        assert db2.query(CodeChunk).count() == 1
        assert is_fts5_available(db2) is True
        matches = db2.execute(
            text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'preexisting_unindexed_symbol'")
        ).scalars().all()
        assert len(matches) == 1
    finally:
        db2.close()


def test_fts5_missing_table_skips_auto_rebuild_above_row_limit(isolated_file_db, caplog):
    """Safety guard: missing FTS5 on huge DB (> max_auto_rebuild_rows) does NOT auto-rebuild."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "204")
        db.add_all([
            CodeChunk(
                repository_id=repo.id,
                file_path=f"src/f_{i}.py",
                content=f"def fn_{i}(): pass",
                source_type="code",
                start_line=1,
                end_line=1,
                chunk_hash=f"h_{i}",
                embedding=[0.1] * 128,
                indexed_at=datetime.now(timezone.utc),
            )
            for i in range(5)
        ])
        db.commit()
    finally:
        db.close()

    with caplog.at_level(logging.ERROR):
        with eng.begin() as conn:
            ok = _ensure_code_chunks_fts(conn, rebuild=None, max_auto_rebuild_rows=3)

    assert ok is False
    assert "skipped automatic rebuild" in caplog.text
    # Existing rows remain completely untouched
    db2 = SessionLocal()
    try:
        assert db2.query(CodeChunk).count() == 5
    finally:
        db2.close()


def test_fts5_missing_and_inconsistent_triggers_repaired_with_bounded_rebuild(isolated_file_db, caplog):
    """Missing or altered triggers on existing FTS5 DB are repaired with bounded rebuild; repeated init skips rebuild."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "205")
        c = CodeChunk(
            repository_id=repo.id,
            file_path="src/keep_me.py",
            content="def keep_existing_fts_entry(): pass",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="keep_h1",
            embedding=[0.1] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db.add(c)
        db.commit()
    finally:
        db.close()

    # Corrupt FTS triggers: drop AD trigger and alter AI trigger body
    with eng.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_ad"))
        conn.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_ai"))
        conn.execute(text(
            "CREATE TRIGGER code_chunks_fts_ai AFTER INSERT ON code_chunks BEGIN SELECT 1; END;"
        ))

    executed_sql: list[str] = []
    with caplog.at_level(logging.WARNING):
        with eng.begin() as conn:
            orig_execute = conn.execute

            def track_sql(stmt, *args, **kwargs):
                executed_sql.append(str(stmt))
                return orig_execute(stmt, *args, **kwargs)

            with patch.object(conn, "execute", side_effect=track_sql):
                repaired = _ensure_code_chunks_fts(conn, rebuild=None)

    assert repaired is True
    assert "Repairing SQLite FTS5 triggers" in caplog.text
    assert any("VALUES('rebuild')" in s for s in executed_sql)

    # Repeated initialization after recovery must NOT rebuild again
    repeat_sql: list[str] = []
    with eng.begin() as conn:
        orig_execute = conn.execute

        def track_repeat(stmt, *args, **kwargs):
            repeat_sql.append(str(stmt))
            return orig_execute(stmt, *args, **kwargs)

        with patch.object(conn, "execute", side_effect=track_repeat):
            assert _ensure_code_chunks_fts(conn, rebuild=None) is True

    assert not any("VALUES('rebuild')" in s or "DROP " in s or "CREATE " in s for s in repeat_sql)

    # Verify repaired triggers synchronize subsequent insert & delete
    db2 = SessionLocal()
    try:
        assert db2.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'keep_existing_fts_entry'")).scalar() == 1
        repo_id = db2.query(Repository.id).scalar()
        c2 = CodeChunk(
            repository_id=repo_id,
            file_path="src/post_repair.py",
            content="def post_repair_synced_symbol(): pass",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="repair_h2",
            embedding=[0.2] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db2.add(c2)
        db2.commit()
        assert db2.execute(text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'post_repair_synced_symbol'")).scalars().all() == [c2.id]
        db2.delete(c2)
        db2.commit()
        assert db2.execute(text("SELECT rowid FROM code_chunks_fts WHERE code_chunks_fts MATCH 'post_repair_synced_symbol'")).scalars().all() == []
    finally:
        db2.close()


def test_fts5_delete_trigger_drift_clears_stale_entries_on_recovery(isolated_file_db):
    """Missing delete trigger leaves stale FTS row until startup recovery clears it safely."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "301")
        chunk = CodeChunk(
            repository_id=repo.id,
            file_path="src/stale_del.py",
            content="def stale_deleted_symbol_probe(): return 1",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="del_drift_h1",
            embedding=[0.1] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db.add(chunk)
        db.commit()
        assert db.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'stale_deleted_symbol_probe'")).scalar() == 1
    finally:
        db.close()

    # Drop delete trigger and delete the authoritative row (including leaving 0 rows in code_chunks!)
    with eng.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_ad"))
        conn.execute(text("DELETE FROM code_chunks"))

    db_stale = SessionLocal()
    try:
        assert db_stale.query(CodeChunk).count() == 0
        # Pre-recovery: stale entry remains in external FTS table
        assert db_stale.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'stale_deleted_symbol_probe'")).scalar() == 1
    finally:
        db_stale.close()

    # Startup recovery repairs trigger and rebuilds index, clearing stale FTS entry
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    db_clean = SessionLocal()
    try:
        assert db_clean.query(CodeChunk).count() == 0
        assert db_clean.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'stale_deleted_symbol_probe'")).scalar() == 0
    finally:
        db_clean.close()


def test_fts5_update_trigger_drift_replaces_stale_content_on_recovery(isolated_file_db):
    """Missing update trigger leaves old text searchable until recovery replaces it with new content."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "302")
        chunk = CodeChunk(
            repository_id=repo.id,
            file_path="src/stale_upd.py",
            content="def legacy_before_update_token(): return 1",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="upd_drift_h1",
            embedding=[0.1] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db.add(chunk)
        db.commit()
    finally:
        db.close()

    with eng.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_au"))
        conn.execute(text("UPDATE code_chunks SET content = 'def modernized_after_update_token(): return 2'"))

    db_stale = SessionLocal()
    try:
        assert db_stale.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'legacy_before_update_token'")).scalar() == 1
        assert db_stale.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'modernized_after_update_token'")).scalar() == 0
    finally:
        db_stale.close()

    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    db_clean = SessionLocal()
    try:
        assert db_clean.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'legacy_before_update_token'")).scalar() == 0
        assert db_clean.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'modernized_after_update_token'")).scalar() == 1
    finally:
        db_clean.close()


def test_fts5_insert_trigger_drift_indexes_missed_chunks_on_recovery(isolated_file_db):
    """Missing insert trigger leaves newly added chunk unindexed until recovery rebuilds FTS5."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "303")
        repo_id = repo.id
    finally:
        db.close()

    with eng.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_ai"))

    db_ins = SessionLocal()
    try:
        c = CodeChunk(
            repository_id=repo_id,
            file_path="src/missed_ins.py",
            content="def missed_insert_symbol_probe(): return 99",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="ins_drift_h1",
            embedding=[0.1] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db_ins.add(c)
        db_ins.commit()
        assert db_ins.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'missed_insert_symbol_probe'")).scalar() == 0
    finally:
        db_ins.close()

    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    db_recovered = SessionLocal()
    try:
        assert db_recovered.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'missed_insert_symbol_probe'")).scalar() == 1
    finally:
        db_recovered.close()


def test_fts5_inconsistent_trigger_sql_recovers_and_repeated_init_does_not_rebuild(isolated_file_db):
    """Inconsistent trigger DDL triggers safe repair+rebuild once; subsequent startup is zero-rebuild."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "304")
        c = CodeChunk(
            repository_id=repo.id,
            file_path="src/drifted_au.py",
            content="def before_inconsistent_au(): return 1",
            source_type="code",
            start_line=1,
            end_line=1,
            chunk_hash="au_drift_h1",
            embedding=[0.1] * 128,
            indexed_at=datetime.now(timezone.utc),
        )
        db.add(c)
        db.commit()
    finally:
        db.close()

    # Replace AU trigger with incorrect no-op body and mutate code_chunks
    with eng.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_au"))
        conn.execute(text("CREATE TRIGGER code_chunks_fts_au AFTER UPDATE ON code_chunks BEGIN SELECT 1; END;"))
        conn.execute(text("UPDATE code_chunks SET content = 'def after_inconsistent_au(): return 2'"))

    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    db2 = SessionLocal()
    try:
        assert db2.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'before_inconsistent_au'")).scalar() == 0
        assert db2.execute(text("SELECT count(*) FROM code_chunks_fts WHERE code_chunks_fts MATCH 'after_inconsistent_au'")).scalar() == 1
    finally:
        db2.close()

    # Subsequent startup must execute zero DDL/rebuild statements
    statements: list[str] = []
    with eng.begin() as conn:
        orig_exec = conn.execute

        def spy_exec(stmt, *args, **kwargs):
            statements.append(str(stmt))
            return orig_exec(stmt, *args, **kwargs)

        with patch.object(conn, "execute", side_effect=spy_exec):
            assert _ensure_code_chunks_fts(conn, rebuild=None) is True

    assert not any("VALUES('rebuild')" in s or "DROP " in s or "CREATE " in s for s in statements)


def test_fts5_trigger_drift_exceeding_rebuild_limit_reports_unavailable_and_uses_like_fallback(isolated_file_db, caplog):
    """Trigger drift above FTS_AUTO_REBUILD_MAX_ROWS skips rebuild, marks FTS unavailable, and keeps LIKE fallback working."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    assert migrate_user_ownership(target_engine=eng)["fts_ready"] is True

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        _, repo = _seed_user_and_repo(db, "305")
        repo_id = repo.id
        db.add_all([
            CodeChunk(
                repository_id=repo_id,
                file_path=f"src/large_{i}.py",
                content=f"def large_repo_symbol_{i}(): return {i}",
                source_type="code",
                start_line=1,
                end_line=1,
                chunk_hash=f"large_h_{i}",
                embedding=[0.1] * 128,
                indexed_at=datetime.now(timezone.utc),
            )
            for i in range(6)
        ])
        db.commit()
    finally:
        db.close()

    # Drop AI trigger and insert row 6 (unindexed)
    with eng.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS code_chunks_fts_ai"))

    db_ins = SessionLocal()
    try:
        db_ins.add(
            CodeChunk(
                repository_id=repo_id,
                file_path="src/large_target.py",
                content="def large_drift_fallback_target(): return 'ok'",
                source_type="code",
                start_line=1,
                end_line=1,
                chunk_hash="large_h_target",
                embedding=[0.1] * 128,
                indexed_at=datetime.now(timezone.utc),
            )
        )
        db_ins.commit()
    finally:
        db_ins.close()

    # Simulate startup with FTS_AUTO_REBUILD_MAX_ROWS=3 (< 7 rows in table)
    with caplog.at_level(logging.ERROR):
        with patch("app.database.FTS_AUTO_REBUILD_MAX_ROWS", 3):
            # Also track SQL to guarantee no VALUES('rebuild') runs
            executed_sql: list[str] = []
            orig_ensure = _ensure_code_chunks_fts

            def wrapped_ensure(conn, rebuild=None, max_auto_rebuild_rows=3):
                orig_exec = conn.execute

                def spy(stmt, *a, **kw):
                    executed_sql.append(str(stmt))
                    return orig_exec(stmt, *a, **kw)

                with patch.object(conn, "execute", side_effect=spy):
                    return orig_ensure(conn, rebuild=rebuild, max_auto_rebuild_rows=max_auto_rebuild_rows)

            with patch("app.database._ensure_code_chunks_fts", side_effect=wrapped_ensure):
                res = migrate_user_ownership(target_engine=eng)

    assert res["fts_ready"] is False
    assert not any("VALUES('rebuild')" in s for s in executed_sql)
    assert "exceeds max_auto_rebuild_rows=3" in caplog.text

    # Authoritative rows remain intact, FTS5 reports unavailable, and SQL LIKE fallback retrieves target!
    db_after = SessionLocal()
    try:
        assert db_after.query(CodeChunk).count() == 7
        assert is_fts5_available(db_after) is False
        q = db_after.query(CodeChunk, Repository.full_name).join(
            Repository, CodeChunk.repository_id == Repository.id
        ).filter(CodeChunk.repository_id == repo_id)
        hits = fetch_candidate_chunks(q, "large_drift_fallback_target", max_candidates=10)
        assert any(c.file_path == "src/large_target.py" for c, _ in hits)
    finally:
        db_after.close()


def test_fts5_initialization_failure_is_logged_and_not_reported_available(isolated_file_db, caplog):
    """Initialization failure logs visibly, returns False, and does not falsely claim FTS5 success."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)

    with caplog.at_level(logging.ERROR):
        with patch("app.database.init_fts_index", return_value=False):
            status = migrate_user_ownership(target_engine=eng)

    assert status["fts_ready"] is False

    # Also test direct exception inside DDL / FTS availability probe
    with caplog.at_level(logging.ERROR):
        with patch("app.database._FTS_TABLE_DDL", "INVALID SQL SYNTAX FOR FTS5"):
            ok = init_fts_index(eng, rebuild=False)
    assert ok is False
    assert "SQLite FTS5 init_fts_index failed" in caplog.text

    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = SessionLocal()
    try:
        assert is_fts5_available(db) is False
    finally:
        db.close()

    # Corrupt/shadow code_chunks_fts with an unreadable view -> is_fts5_available returns False
    drop_fts_index(eng)
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE code_chunks_fts (broken_col INTEGER)"))
    db2 = SessionLocal()
    try:
        # Table exists, but lacks `rowid`? Note SQLite normal tables DO have rowid unless WITHOUT ROWID!
        # Use WITHOUT ROWID or broken view to trigger probe failure.
        pass
    finally:
        db2.close()
    with eng.begin() as conn:
        conn.execute(text("DROP TABLE code_chunks_fts"))
        conn.execute(text("CREATE TABLE code_chunks_fts (id INTEGER PRIMARY KEY) WITHOUT ROWID"))
    db3 = SessionLocal()
    try:
        assert is_fts5_available(db3) is False
    finally:
        db3.close()


# ==============================================================================
# 3. Transaction-Safety Tests (Connection, Session & migrate_user_ownership)
# ==============================================================================


def test_init_fts_index_preserves_caller_transaction_on_connection_and_session(isolated_file_db):
    """init_fts_index must neither prematurely commit nor roll back caller-owned transactions."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    # A. Caller-owned SQLAlchemy Connection transaction -> caller rollback undoes caller insert
    conn = eng.connect()
    tx = conn.begin()
    try:
        conn.execute(
            text("INSERT INTO users(email, username, password_hash, is_active, created_at) VALUES ('conn_tx@x.io', 'conn_tx', 'h', 1, CURRENT_TIMESTAMP)")
        )
        assert init_fts_index(conn, rebuild=False) is True
        # DDL failure inside savepoint must NOT break or roll back caller's pending insert
        with patch("app.database._FTS_TABLE_DDL", "INVALID SQL DDL"):
            assert init_fts_index(conn, rebuild=False) is False
        count_in_tx = conn.execute(text("SELECT count(*) FROM users WHERE email='conn_tx@x.io'")).scalar()
        assert count_in_tx == 1
        tx.rollback()
    finally:
        conn.close()

    with eng.connect() as verify_conn:
        # Caller rollback succeeded because init_fts_index did NOT prematurely commit!
        assert verify_conn.execute(text("SELECT count(*) FROM users WHERE email='conn_tx@x.io'")).scalar() == 0

    drop_fts_index(eng)

    # B. Caller-owned SQLAlchemy Session transaction -> rollback undoes caller object; DDL error preserves it
    s1 = SessionLocal()
    try:
        u1 = User(email="sess_rb@x.io", username="sess_rb", password_hash="h", is_active=True)
        s1.add(u1)
        s1.flush()
        assert init_fts_index(s1, rebuild=False) is True
        s1.rollback()
    finally:
        s1.close()

    s_check = SessionLocal()
    try:
        assert s_check.query(User).filter(User.email == "sess_rb@x.io").count() == 0
    finally:
        s_check.close()

    # C. DDL failure inside caller Session transaction preserves caller object for subsequent commit
    s2 = SessionLocal()
    try:
        u2 = User(email="sess_keep@x.io", username="sess_keep", password_hash="h", is_active=True)
        s2.add(u2)
        s2.flush()
        with patch("app.database._FTS_TABLE_DDL", "INVALID SQL DDL"):
            assert init_fts_index(s2, rebuild=False) is False
        s2.commit()
    finally:
        s2.close()

    s_check2 = SessionLocal()
    try:
        assert s_check2.query(User).filter(User.email == "sess_keep@x.io").count() == 1
    finally:
        s_check2.close()


def test_migrate_user_ownership_isolates_fts_failure_from_schema_migration(tmp_path):
    """An FTS5 error in migrate_user_ownership must not roll back earlier ownership/schema migrations."""
    db_file = tmp_path / "legacy_schema.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    try:
        with eng.begin() as conn:
            conn.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT, username TEXT, password_hash TEXT, is_active INTEGER, created_at TIMESTAMP)"))
            conn.execute(text("INSERT INTO users (email, username, password_hash, is_active, created_at) VALUES ('owner@x.io', 'owner', 'h', 1, CURRENT_TIMESTAMP)"))
            conn.execute(text("CREATE TABLE repositories (id INTEGER PRIMARY KEY AUTOINCREMENT, github_repo_id INTEGER, full_name TEXT, name TEXT, owner TEXT, html_url TEXT, stargazers_count INTEGER DEFAULT 0, forks_count INTEGER DEFAULT 0, open_issues_count INTEGER DEFAULT 0, created_at TIMESTAMP)"))
            conn.execute(text("CREATE TABLE ingestion_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, repository_id INTEGER, repository_name TEXT, status TEXT)"))
            conn.execute(text("INSERT INTO repositories (github_repo_id, full_name, name, owner, html_url, created_at) VALUES (1, 'o/r', 'r', 'o', 'https://github.com/o/r', CURRENT_TIMESTAMP)"))
            conn.execute(text("CREATE TABLE code_chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, repository_id INTEGER, file_path TEXT, content TEXT, start_line INTEGER, end_line INTEGER, chunk_hash TEXT, indexed_at TIMESTAMP)"))

        with patch("app.database.init_fts_index", return_value=False):
            status = migrate_user_ownership(target_engine=eng)

        assert status["fts_ready"] is False
        # Ownership migration + embedding columns still committed cleanly
        with eng.connect() as conn:
            uid = conn.execute(text("SELECT user_id FROM repositories WHERE full_name='o/r'")).scalar()
            cols = [r[1] for r in conn.execute(text("PRAGMA table_info(code_chunks)")).fetchall()]
        assert uid == 1
        assert "embedding_provider" in cols
        assert "embedding_dim" in cols
    finally:
        eng.dispose()


# ==============================================================================
# 4. ContextVar Concurrency Verification Test
# ==============================================================================


@pytest.mark.asyncio
async def test_concurrent_contextvar_embedding_fallback_metadata_isolation(isolated_file_db):
    """Two concurrent tasks sharing EmbeddingService isolate primary vs fallback metadata via ContextVar."""
    eng, _ = isolated_file_db
    Base.metadata.create_all(bind=eng)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    shared_svc = EmbeddingService(provider="ollama", model="nomic-embed-text")
    semantic_vec = [0.42] * 768

    async def fake_ollama_for_prompt(prompt_text: str) -> list[float]:
        if "SUCCEED_TASK" in prompt_text:
            await asyncio.sleep(0.03)
            return list(semantic_vec)
        await asyncio.sleep(0.01)
        raise RuntimeError("Simulated intermittent Ollama timeout for Task B")

    with SessionLocal() as setup_db:
        _, repo = _seed_user_and_repo(setup_db, "401")
        repo_id = repo.id

    async def run_task(task_tag: str, file_path: str, text_body: str) -> tuple[list[float], dict]:
        vec = await shared_svc.get_embedding(text_body)
        assert isinstance(vec, list)
        # Deliberately yield between get_embedding() and resolve_embedding_metadata() to test task isolation
        await asyncio.sleep(0.02 if task_tag == "A" else 0.005)
        meta = shared_svc.resolve_embedding_metadata(vec)

        with SessionLocal() as task_db:
            task_db.add(
                CodeChunk(
                    repository_id=repo_id,
                    file_path=file_path,
                    content=text_body,
                    source_type="code",
                    start_line=1,
                    end_line=1,
                    chunk_hash=f"conc_{task_tag}",
                    embedding=vec,
                    embedding_provider=meta["provider"],
                    embedding_model=meta["model"],
                    embedding_dim=meta["dim"],
                    embedding_version=meta["version"],
                    chunk_metadata={
                        "embedding_representation": meta["representation"],
                        "fallback_used": meta["fallback_used"],
                    },
                    indexed_at=datetime.now(timezone.utc),
                )
            )
            task_db.commit()
        return vec, meta

    with patch.object(shared_svc, "_get_ollama_embedding", side_effect=fake_ollama_for_prompt):
        (vec_a, meta_a), (vec_b, meta_b) = await asyncio.gather(
            run_task("A", "src/task_a.py", "def SUCCEED_TASK(): return 'semantic'"),
            run_task("B", "src/task_b.py", "def FALLBACK_TASK(): return 'hash'"),
        )

    assert len(vec_a) == 768
    assert meta_a["provider"] == "ollama"
    assert meta_a["model"] == "nomic-embed-text"
    assert meta_a["dim"] == 768
    assert meta_a["representation"] == REPRESENTATION_SEMANTIC
    assert meta_a["fallback_used"] is False

    assert len(vec_b) == 128
    assert meta_b["provider"] == "local"
    assert meta_b["model"] == HASH_EMBEDDING_MODEL
    assert meta_b["dim"] == 128
    assert meta_b["representation"] == REPRESENTATION_HASH
    assert meta_b["fallback_used"] is True

    with SessionLocal() as verify_db:
        row_a = verify_db.query(CodeChunk).filter(CodeChunk.file_path == "src/task_a.py").one()
        row_b = verify_db.query(CodeChunk).filter(CodeChunk.file_path == "src/task_b.py").one()
        assert row_a.embedding_provider == "ollama"
        assert row_a.embedding_model == "nomic-embed-text"
        assert row_a.embedding_dim == 768
        assert row_a.chunk_metadata["fallback_used"] is False

        assert row_b.embedding_provider == "local"
        assert row_b.embedding_model == HASH_EMBEDDING_MODEL
        assert row_b.embedding_dim == 128
        assert row_b.chunk_metadata["fallback_used"] is True

