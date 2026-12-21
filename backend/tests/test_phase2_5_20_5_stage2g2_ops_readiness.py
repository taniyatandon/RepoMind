from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from app.config import BASE_DIR, Settings, settings
from app.main import app
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.vector_sync import FileVectorVersion, VectorSyncOutbox
from app.scripts import backfill_qdrant, backup_sqlite, qdrant_snapshot
from app.security import create_access_token
from app.services.vector_store import (
    MiniLMEmbedder,
    VectorPoint,
    VectorRecord,
    VectorStoreUnavailableError,
    build_qdrant_point_id,
)
from app.services.vector_store.outbox_service import (
    OUTBOX_STATUS_DEAD_LETTER,
    OUTBOX_STATUS_DONE,
    OUTBOX_STATUS_PENDING,
    OutboxDrainWorker,
    enqueue_file_upsert,
    get_vector_sync_backlog_stats,
    replay_dead_letter_outbox_ops,
)
from app.services.vector_store.qdrant_store import QdrantVectorStore, redact_qdrant_secrets
from app.services.vector_store.retrieval_service import (
    VectorRetrievalCoordinator,
    reset_retrieval_telemetry,
)


@pytest.fixture(autouse=True)
def _reset_telemetry():
    reset_retrieval_telemetry()
    yield
    reset_retrieval_telemetry()


# ==============================================================================
# P0-1 & P0-2: Deployment Files & Exact Reproducibility Pins
# ==============================================================================


def test_requirements_dockerfile_and_compose_match_stage2g2_spec():
    repo_root = BASE_DIR
    req_txt = (repo_root / "backend" / "requirements.txt").read_text(encoding="utf-8")
    for exact_pin in (
        "qdrant-client==1.20.0",
        "fastembed==0.9.1",
        "tokenizers==0.23.3",
        "onnxruntime==1.32.0",
    ):
        assert exact_pin in req_txt

    dockerfile_txt = (repo_root / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "--reload" not in dockerfile_txt
    assert "--workers" in dockerfile_txt

    compose_txt = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
    assert "image: qdrant/qdrant:v1.20.3" in compose_txt
    assert '"127.0.0.1:6333:6333"' in compose_txt
    assert '"127.0.0.1:6334:6334"' in compose_txt
    assert "DOCKER_QDRANT_URL:-http://qdrant:6333" in compose_txt
    assert "QDRANT_ENABLED:-false" in compose_txt
    assert "mem_limit: 512m" in compose_txt
    assert "mem_limit: 1536m" in compose_txt


# ==============================================================================
# P0-3: TLS, Custom CA, REST/gRPC Policy & API-Key Redaction
# ==============================================================================


def test_qdrant_transport_security_validation_loopback_and_non_local(tmp_path):
    # Loopback & internal Compose DNS succeed without API key
    s_local = Settings(_env_file=None, QDRANT_ENABLED=True, QDRANT_URL="http://127.0.0.1:6333")
    assert s_local.QDRANT_API_KEY is None
    s_dns = Settings(_env_file=None, QDRANT_ENABLED=True, QDRANT_URL="http://qdrant:6333")
    assert s_dns.QDRANT_URL == "http://qdrant:6333"

    # Embedded URL credentials rejected
    with pytest.raises(ValidationError):
        Settings(_env_file=None, QDRANT_URL="http://user:pass@localhost:6333")

    # Non-local HTTP with QDRANT_ENABLED=True rejected
    with pytest.raises(ValidationError):
        Settings(_env_file=None, QDRANT_ENABLED=True, QDRANT_URL="http://qdrant.internal.example:6333")

    # API key over non-loopback plaintext HTTP rejected even when disabled
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            QDRANT_ENABLED=False,
            QDRANT_URL="http://qdrant:6333",
            QDRANT_API_KEY="tok_plaintext_leak",
        )

    # Non-local HTTPS without API key rejected when enabled
    with pytest.raises(ValidationError):
        Settings(_env_file=None, QDRANT_ENABLED=True, QDRANT_URL="https://qdrant.example.com:6333")

    # Missing CA file rejected when enabled
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            QDRANT_ENABLED=True,
            QDRANT_URL="https://qdrant.example.com:6333",
            QDRANT_API_KEY="tok_ok",
            QDRANT_CA_CERT_PATH=str(tmp_path / "missing_ca.pem"),
        )

    # Valid non-local HTTPS + API key + existing CA bundle succeeds
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("-----BEGIN CERTIFICATE-----\nTEST\n-----END CERTIFICATE-----\n", encoding="utf-8")
    s_tls = Settings(
        _env_file=None,
        QDRANT_ENABLED=True,
        QDRANT_URL="https://qdrant.example.com:6333",
        QDRANT_API_KEY="tok_valid",
        QDRANT_CA_CERT_PATH=str(ca_file),
    )
    assert s_tls.QDRANT_API_KEY == "tok_valid"


def test_qdrant_store_enforces_rest_for_custom_ca_and_insecure_tls(monkeypatch, tmp_path):
    captured_kwargs: list[dict] = []

    class _DummyClient:
        def close(self):
            pass

    def _fake_qdrant_client(**kwargs):
        captured_kwargs.append(kwargs)
        return _DummyClient()

    fake_qdrant_mod = SimpleNamespace(
        QdrantClient=_fake_qdrant_client,
        models=SimpleNamespace(),
    )
    import sys

    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant_mod)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", fake_qdrant_mod.models)

    ca_file = tmp_path / "custom_ca.pem"
    ca_file.write_text("CA", encoding="utf-8")

    # 1. Custom CA path -> enforces REST-only (prefer_grpc=False) & forwards verify=<ca_path>
    store_ca = QdrantVectorStore(
        url="https://qdrant.example.com:6333",
        prefer_grpc=True,
        api_key="sec_key_1",
        ca_cert_path=str(ca_file),
    )
    assert store_ca.prefer_grpc is False
    client_ca, _ = store_ca._get_client()
    assert isinstance(client_ca, _DummyClient)
    assert captured_kwargs[-1]["prefer_grpc"] is False
    assert captured_kwargs[-1]["verify"] == str(ca_file)
    assert captured_kwargs[-1]["api_key"] == "sec_key_1"

    # 2. verify_tls=False on HTTPS -> enforces REST-only (prefer_grpc=False) & verify=False
    store_insec = QdrantVectorStore(
        url="https://qdrant.example.com:6333",
        prefer_grpc=True,
        api_key="sec_key_2",
        verify_tls=False,
    )
    assert store_insec.prefer_grpc is False
    store_insec._get_client()
    assert captured_kwargs[-1]["prefer_grpc"] is False
    assert captured_kwargs[-1]["verify"] is False

    # 3. Standard HTTPS with system CAs preserves prefer_grpc=True
    store_std = QdrantVectorStore(
        url="https://qdrant.example.com:6333",
        prefer_grpc=True,
        api_key="sec_key_3",
        verify_tls=True,
    )
    assert store_std.prefer_grpc is True
    store_std._get_client()
    assert captured_kwargs[-1]["prefer_grpc"] is True
    assert "verify" not in captured_kwargs[-1]


async def test_api_key_is_redacted_across_logs_exceptions_and_outbox(
    monkeypatch, caplog, db_session, test_user
):
    secret = "qdrant-secret-token-canary-777"
    monkeypatch.setattr(settings, "QDRANT_API_KEY", secret)

    class _ExplodingClient:
        def get_collections(self):
            raise RuntimeError(f"401 Unauthorized for https://u:pw@qdrant.example.com header api-key={secret}")

        def close(self):
            pass

    store = QdrantVectorStore(
        url="https://qdrant.example.com:6333",
        api_key=secret,
        client_factory=lambda: _ExplodingClient(),
        models_module=SimpleNamespace(),
    )

    caplog.set_level(logging.WARNING)
    with pytest.raises(VectorStoreUnavailableError) as exc_info:
        await store._run_rpc("health_check", lambda c, _m: c.get_collections())

    assert secret not in str(exc_info.value)
    assert "u:pw@" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert secret not in (store.last_error or "")
    for rec in caplog.records:
        assert secret not in rec.getMessage()

    # Outbox persistence also redacts secret from last_error
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=97101,
        full_name="org/redact-outbox",
        name="redact-outbox",
        owner="org",
        html_url="https://github.com/org/redact-outbox",
    )
    db_session.add(repo)
    db_session.flush()
    db_session.add(
        CodeChunk(
            repository_id=repo.id,
            file_path="src/sec.py",
            language="python",
            start_line=1,
            end_line=2,
            chunk_hash="h_sec",
            content="def sec(): return 1",
            source_type="code",
        )
    )
    enqueue_file_upsert(
        db_session,
        repository_id=repo.id,
        repo_generation=rgen,
        file_path="src/sec.py",
        collection_name=settings.QDRANT_COLLECTION,
        enabled=True,
    )
    db_session.commit()

    class _FailStore:
        enabled = True
        async def ensure_collection(self):
            raise VectorStoreUnavailableError(f"Auth failure using {secret}")

    worker = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=_FailStore(),
        embedder=MiniLMEmbedder(),
    )
    res = await worker.drain_once(batch_limit=5)
    assert res["failed"] == 1
    op = db_session.query(VectorSyncOutbox).filter(VectorSyncOutbox.repository_id == repo.id).one()
    assert secret not in (op.last_error or "")
    assert "[REDACTED]" in (op.last_error or "")


# ==============================================================================
# P0-4: SQLite Backup, Parity, Isolated Restore & Qdrant Snapshot Restore
# ==============================================================================


def test_sqlite_backup_checksum_fts_parity_and_isolated_restore(tmp_path):
    from app.database import Base, migrate_user_ownership
    import app.models  # noqa: F401
    from app.models.user import User
    from sqlalchemy import create_engine, event

    src_db = tmp_path / "src_repomind.db"
    eng = create_engine(f"sqlite:///{src_db.as_posix()}", connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _fk(dbapi_conn, _rec):
        c = dbapi_conn.cursor()
        c.execute("PRAGMA foreign_keys=ON")
        c.close()

    Base.metadata.create_all(bind=eng)
    migrate_user_ownership(eng)
    Sess = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    db = Sess()
    u = User(email="bk@repomind.io", username="bk", password_hash="x", is_active=True)
    db.add(u)
    db.flush()
    r = Repository(
        user_id=u.id,
        vector_generation=str(uuid.uuid4()),
        github_repo_id=97201,
        full_name="org/backup-repo",
        name="backup-repo",
        owner="org",
        html_url="https://github.com/org/backup-repo",
    )
    db.add(r)
    db.flush()
    db.add(
        CodeChunk(
            repository_id=r.id,
            file_path="src/backup_token_module.py",
            language="python",
            start_line=1,
            end_line=3,
            chunk_hash="h_bk",
            content="def verify_backup_parity(): return True\n",
            source_type="code",
            embedding=[0.1] * 128,
            embedding_dim=128,
        )
    )
    db.commit()
    db.close()
    eng.dispose()

    # Record initial journal mode cleanly
    c_ro = sqlite3.connect(f"file:{src_db.as_posix()}?mode=ro", uri=True)
    orig_jm = c_ro.execute("PRAGMA journal_mode").fetchone()[0]
    c_ro.close()

    out_dir = tmp_path / "backups"
    bk_res = backup_sqlite.backup_sqlite_db(source_path=src_db, output_dir=out_dir, keep_last=2)
    bk_path = Path(bk_res["backup_path"])
    assert bk_path.exists()
    assert Path(bk_res["checksum_path"]).exists()

    # Source DB journal mode unchanged
    c_ro2 = sqlite3.connect(f"file:{src_db.as_posix()}?mode=ro", uri=True)
    assert c_ro2.execute("PRAGMA journal_mode").fetchone()[0] == orig_jm
    c_ro2.close()

    # Verification passes with exact FTS parity
    ver = backup_sqlite.verify_sqlite_backup(bk_path, require_checksum=True)
    assert ver["integrity_check"] == "ok"
    assert ver["fts_parity_ok"] is True
    assert ver["code_chunks_total"] == 1
    assert ver["code_chunks_fts"] == 1

    # Isolated restore test runs FTS5 internal integrity check & search
    rest = backup_sqlite.test_restore_sqlite_backup(bk_path)
    assert rest["restore_tested"] is True
    assert rest["fts5_internal_integrity_ok"] is True

    # Tampering FTS index fails verification (delete-all clears external-content FTS inverted index)
    bad_copy = tmp_path / "desynced.db"
    bad_copy.write_bytes(bk_path.read_bytes())
    c_bad = sqlite3.connect(str(bad_copy))
    c_bad.execute("INSERT INTO code_chunks_fts(code_chunks_fts) VALUES('delete-all')")
    c_bad.commit()
    c_bad.close()
    with pytest.raises(ValueError, match="FTS parity count mismatch"):
        backup_sqlite.verify_sqlite_backup(bad_copy, require_checksum=False)

    # Tampering SHA-256 fails verification
    Path(bk_res["checksum_path"]).write_text("0" * 64 + f"  {bk_path.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        backup_sqlite.verify_sqlite_backup(bk_path, require_checksum=True)


async def test_qdrant_snapshot_create_restore_and_reconcile_mock_transport(
    db_session, test_user, tmp_path
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=97202,
        full_name="org/snap-repo",
        name="snap-repo",
        owner="org",
        html_url="https://github.com/org/snap-repo",
    )
    db_session.add(repo)
    db_session.flush()
    ch = CodeChunk(
        repository_id=repo.id,
        file_path="src/snap.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="h_snap",
        content="def snap(): return 1",
        source_type="code",
    )
    db_session.add(ch)
    db_session.flush()
    db_session.add(
        FileVectorVersion(
            repository_id=repo.id,
            repo_generation=rgen,
            source_type="code",
            file_path="src/snap.py",
            file_sync_version=1,
        )
    )
    db_session.commit()

    snap_bytes = b"FAKE_QDRANT_SNAPSHOT_ARCHIVE_V1203"
    uploaded_payloads: list[bytes] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/collections/test_col":
            return httpx.Response(200, json={"result": {"points_count": 1}})
        if request.method == "POST" and request.url.path == "/collections/test_col/snapshots":
            return httpx.Response(200, json={"result": {"name": "col-snap-1.snapshot"}})
        if request.method == "GET" and request.url.path == "/collections/test_col/snapshots/col-snap-1.snapshot":
            return httpx.Response(200, content=snap_bytes)
        if request.method == "POST" and request.url.path == "/collections/test_col/snapshots/upload":
            uploaded_payloads.append(request.content)
            return httpx.Response(200, json={"result": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    manifest = await qdrant_snapshot.create_qdrant_snapshot(
        qdrant_url="http://127.0.0.1:6333",
        collection_name="test_col",
        output_dir=tmp_path / "qsnaps",
        session_factory=SessionMaker,
        transport=transport,
    )
    assert manifest["qdrant_points_count"] == 1
    assert manifest["sqlite_code_chunks_at_snapshot"] == 1

    # Mock vector store where snapshot restore still lacked chunk `ch` -> reconcile + drain heals it
    class _StubSnapStore:
        enabled = True
        def __init__(self):
            self.points: dict[str, VectorPoint] = {}
        async def ensure_collection(self): return True
        async def upsert_points(self, points, wait=True):
            for p in points:
                self.points[p.id] = p
            return True
        async def delete_by_ids(self, point_ids, wait=True):
            for pid in point_ids:
                self.points.pop(pid, None)
            return True
        async def delete_by_filter(self, **kwargs): return True
        async def scroll_records(self, **kwargs): return [], None
        async def count_points(self, **kwargs): return len(self.points)

    class _StubSnapEmb:
        async def embed_texts(self, texts, batch_size=16):
            return [[0.1] * 384 for _ in texts]

    stub_store = _StubSnapStore()
    restored = await qdrant_snapshot.restore_qdrant_snapshot(
        snapshot_path=manifest["snapshot_path"],
        qdrant_url="http://127.0.0.1:6333",
        collection_name="test_col",
        reconcile=True,
        session_factory=SessionMaker,
        vector_store=stub_store,
        embedder=_StubSnapEmb(),
        transport=transport,
    )
    assert len(uploaded_payloads) == 1
    assert restored["drain"]["succeeded"] == 1
    assert len(stub_store.points) == 1


# ==============================================================================
# P0-5 & P1-1: Readiness Auth, Telemetry Allowlisting, Dead-Letter & Backfill Yield
# ==============================================================================


def test_readiness_and_authenticated_telemetry_allowlist_prevent_secret_leaks(
    monkeypatch, db_session, test_user
):
    from app.database import get_db

    canary_secret = "canary-qdrant-api-key-99999"
    canary_path = "private/canary_secret_module.py"
    canary_code = "SECRET_IMPL_TOKEN_CANARY = 'do_not_expose'"
    canary_query = "find secret_impl_token_canary"

    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=97301,
        full_name="private-org/canary-repo",
        name="canary-repo",
        owner="private-org",
        html_url="https://github.com/private-org/canary-repo",
    )
    db_session.add(repo)
    db_session.flush()
    db_session.add(
        CodeChunk(
            repository_id=repo.id,
            file_path=canary_path,
            language="python",
            start_line=1,
            end_line=2,
            chunk_hash="h_canary",
            content=canary_code,
            source_type="code",
        )
    )
    db_session.add(
        VectorSyncOutbox(
            op_type="UPSERT_FILE",
            repository_id=repo.id,
            repo_generation=rgen,
            source_type="code",
            file_path=canary_path,
            collection_name="col",
            sync_version=1,
            status=OUTBOX_STATUS_DEAD_LETTER,
            retry_count=5,
            last_error=f"Should never leak {canary_secret} or {canary_path}",
            created_at=datetime.now(timezone.utc) - timedelta(minutes=10),
        )
    )
    db_session.commit()

    def _override_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)

        # Unauthenticated telemetry rejected cleanly
        unauth = client.get("/api/system/vector-telemetry")
        assert unauth.status_code == 401

        # Readiness stays disabled cleanly by default
        r_disabled = client.get("/api/health/readiness")
        assert r_disabled.status_code == 200
        assert r_disabled.json() == {
            "status": "ok",
            "db": "ok",
            "qdrant": "disabled",
            "effective_retrieval_mode": "disabled",
            "circuit_breaker_state": "closed",
        }

        # Simulated telemetry event with error containing secret
        from app.services.vector_store.retrieval_service import RetrievalTelemetryEvent, get_retrieval_telemetry

        monkeypatch.setattr(settings, "QDRANT_API_KEY", canary_secret)
        get_retrieval_telemetry().record(
            RetrievalTelemetryEvent(
                mode="shadow",
                serving_path="sqlite",
                sqlite_latency_ms=12.5,
                qdrant_latency_ms=3.1,
                sqlite_count=1,
                qdrant_count=0,
                fallback_reason="VectorStoreUnavailableError",
                error=f"Failed query '{canary_query}' on '{canary_path}' with key={canary_secret}",
            )
        )

        token = create_access_token(data={"sub": test_user.email, "user_id": test_user.id})
        auth_resp = client.get(
            "/api/system/vector-telemetry",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert auth_resp.status_code == 200
        raw_json = auth_resp.text
        parsed = auth_resp.json()

        # Verify strict non-leakage across entire serialized HTTP payload
        for sensitive in (
            canary_secret,
            canary_path,
            canary_code,
            canary_query,
            "canary-repo",
            "private-org",
            settings.QDRANT_URL,
        ):
            assert sensitive not in raw_json

        assert parsed["sync"]["outbox_dead_letter"] == 1
        assert "outbox_dead_letter" in parsed["sync"]["alert_flags"]
        assert parsed["retrieval"]["recent_events"][0]["has_error"] is True
        assert "error" not in parsed["retrieval"]["recent_events"][0]
    finally:
        app.dependency_overrides.pop(get_db, None)


async def test_dead_letter_replay_and_backfill_sleep_throttle(db_session, test_user):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=97302,
        full_name="org/dl-replay",
        name="dl-replay",
        owner="org",
        html_url="https://github.com/org/dl-replay",
    )
    db_session.add(repo)
    db_session.flush()
    ch = CodeChunk(
        repository_id=repo.id,
        file_path="src/dl.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="h_dl",
        content="def dl(): return 42",
        source_type="code",
    )
    db_session.add(ch)
    db_session.add(
        VectorSyncOutbox(
            op_type="UPSERT_FILE",
            repository_id=repo.id,
            repo_generation=rgen,
            source_type="code",
            file_path="src/dl.py",
            collection_name=settings.QDRANT_COLLECTION,
            sync_version=1,
            status=OUTBOX_STATUS_DEAD_LETTER,
            retry_count=8,
            last_error="transient",
        )
    )
    db_session.commit()

    stats_before = get_vector_sync_backlog_stats(db_session)
    assert stats_before["outbox_dead_letter"] == 1
    assert "outbox_dead_letter" in stats_before["alert_flags"]

    replayed = replay_dead_letter_outbox_ops(db_session, repository_id=repo.id)
    assert replayed == 1
    stats_after = get_vector_sync_backlog_stats(db_session)
    assert stats_after["outbox_dead_letter"] == 0
    assert stats_after["outbox_pending"] == 1

    class _SpyStore:
        enabled = True
        points = {}
        async def ensure_collection(self): return True
        async def upsert_points(self, points, wait=True):
            for p in points:
                self.points[p.id] = p
            return True
        async def delete_by_filter(self, **kwargs): return True
        async def scroll_records(self, **kwargs): return [], None
        async def count_points(self, **kwargs): return len(self.points)

    class _SpyEmb:
        async def embed_texts(self, texts, batch_size=16):
            return [[0.1] * 384 for _ in texts]

    # Drain the replayed op cleanly via OutboxDrainWorker first
    drain_worker = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=_SpyStore(),
        embedder=_SpyEmb(),
    )
    drain_res = await drain_worker.drain_once(batch_limit=10)
    assert drain_res["succeeded"] == 1
    assert get_vector_sync_backlog_stats(db_session)["outbox_pending"] == 0

    # Verify sleep_between_batches_ms works cleanly with backfill_qdrant once no active outbox blocks file
    bf = await backfill_qdrant.run_backfill(
        session_factory=SessionMaker,
        vector_store=_SpyStore(),
        embedder=_SpyEmb(),
        repository_id=repo.id,
        run_reconcile=False,
        sleep_between_batches_ms=10,
    )
    assert bf["chunks_upserted"] == 1
