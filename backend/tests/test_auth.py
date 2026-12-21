from unittest.mock import patch
import pytest

def test_register_user_success(client):
    response = client.post(
        "/api/auth/register",
        json={
            "email": "alice@example.com",
            "password": "strongpassword123",
            "username": "alice",
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert data["email"] == "alice@example.com"
    assert data["username"] == "alice"
    assert "id" in data
    assert data["is_active"] is True

def test_register_user_duplicate_email(client, test_user):
    response = client.post(
        "/api/auth/register",
        json={
            "email": test_user.email,
            "password": "password123",
            "username": "duplicate_user",
        },
    )
    assert response.status_code == 400
    assert "already registered" in response.json()["detail"].lower()

def test_register_user_invalid_email(client):
    response = client.post(
        "/api/auth/register",
        json={
            "email": "not-an-email",
            "password": "validpassword123",
        },
    )
    assert response.status_code == 422

def test_register_user_short_password(client):
    response = client.post(
        "/api/auth/register",
        json={
            "email": "shortpass@example.com",
            "password": "123",
        },
    )
    assert response.status_code == 422

def test_login_success(client, test_user):
    response = client.post(
        "/api/auth/login",
        json={
            "email": test_user.email,
            "password": "securepass123",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["user"]["email"] == test_user.email

def test_login_invalid_password(client, test_user):
    response = client.post(
        "/api/auth/login",
        json={
            "email": test_user.email,
            "password": "wrongpassword",
        },
    )
    assert response.status_code == 401
    assert "incorrect" in response.json()["detail"].lower()

def test_login_nonexistent_user(client):
    response = client.post(
        "/api/auth/login",
        json={
            "email": "nobody@nowhere.com",
            "password": "anypassword",
        },
    )
    assert response.status_code == 401
    assert "incorrect" in response.json()["detail"].lower()

def test_get_current_user_me_success(client, auth_headers, test_user):
    response = client.get("/api/auth/me", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["email"] == test_user.email
    assert data["username"] == test_user.username

def test_get_current_user_me_unauthorized(client):
    response = client.get("/api/auth/me")
    assert response.status_code == 401


def test_persistent_jwt_secret_and_insecure_secret_validation(tmp_path):
    from app.config import Settings, load_or_create_persistent_jwt_secret

    secret_file = tmp_path / ".env.jwt_secret"
    first = load_or_create_persistent_jwt_secret(secret_file)
    second = load_or_create_persistent_jwt_secret(secret_file)
    assert len(first) >= 32
    assert first == second

    placeholder_settings = Settings(JWT_SECRET_KEY="replace-with-a-random-secure-secret-key-32-chars-minimum")
    warn_placeholder = placeholder_settings.validate_jwt_secret()
    assert warn_placeholder is not None
    assert "placeholder" in warn_placeholder.lower()

    short_settings = Settings(JWT_SECRET_KEY="short-key")
    warn_short = short_settings.validate_jwt_secret()
    assert warn_short is not None
    assert "32" in warn_short
    assert "short-key" not in warn_short

    strong_settings = Settings(JWT_SECRET_KEY="x" * 48)
    assert strong_settings.validate_jwt_secret() is None

    # Unreadable or corrupted existing secret file must fail rather than silently rotating
    bad_file = tmp_path / ".env.jwt_bad"
    bad_file.write_text("short", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_or_create_persistent_jwt_secret(bad_file)
    assert bad_file.read_text(encoding="utf-8") == "short"

    with patch("pathlib.Path.read_text", side_effect=OSError("permission denied")):
        with pytest.raises(RuntimeError):
            load_or_create_persistent_jwt_secret(secret_file)
    assert secret_file.read_text(encoding="utf-8").strip() == first


def test_docker_deployment_config_security_and_defaults():
    """Verify REM-02 & REM-03 deployment invariants across Compose, Dockerfiles, and Settings."""
    from pathlib import Path
    from app.config import Settings

    legacy_compose_secret = Settings(JWT_SECRET_KEY="repomind-insecure-dev-secret-change-me")
    assert legacy_compose_secret.validate_jwt_secret() is not None

    root_dir = Path(__file__).resolve().parents[2]
    compose_text = (root_dir / "docker-compose.yml").read_text(encoding="utf-8")
    backend_dockerfile = (root_dir / "backend" / "Dockerfile").read_text(encoding="utf-8")
    frontend_dockerfile = (root_dir / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    nginx_conf = (root_dir / "frontend" / "nginx.conf").read_text(encoding="utf-8")

    # REM-02: Required JWT_SECRET_KEY without hardcoded fallback; LLM defaults match config.py; directory SQLite volume
    assert "repomind-insecure-dev-secret-change-me" not in compose_text
    assert "${JWT_SECRET_KEY:?" in compose_text
    assert "LLM_PRIMARY_PROVIDER=${LLM_PRIMARY_PROVIDER:-gemini}" in compose_text
    assert "LLM_FALLBACK_PROVIDER=${LLM_FALLBACK_PROVIDER:-ollama}" in compose_text
    assert "GEMINI_MODEL=${GEMINI_MODEL:-gemini-3.5-flash-lite}" in compose_text
    assert "./repomind.db:/app/repomind.db" not in compose_text
    assert "sqlite_data:/app/data" in compose_text
    assert "sqlite:////app/data/repomind.db" in compose_text

    # REM-03: Backend has git for tree fallback; frontend builds static bundle served by nginx (no Vite dev mode)
    assert "git" in backend_dockerfile
    assert "/app/data" in backend_dockerfile
    assert "npm run dev" not in frontend_dockerfile
    assert "npm run build" in frontend_dockerfile
    assert "nginx" in frontend_dockerfile
    assert "proxy_pass http://backend:8000/api/" in nginx_conf


def test_login_rate_limiting_and_spoofed_header_protection(client, test_user):
    """Enforces 429 on repeated login failures, ignores X-Forwarded-For spoofing, and clears account bucket on success."""
    # 1. Legitimate retry followed by valid login succeeds and resets account bucket
    for _ in range(3):
        bad = client.post(
            "/api/auth/login",
            json={"email": test_user.email, "password": "wrongpassword"},
        )
        assert bad.status_code == 401

    good = client.post(
        "/api/auth/login",
        json={"email": test_user.email, "password": "securepass123"},
    )
    assert good.status_code == 200

    # 2. Repeated brute-force attempts against the account trigger HTTP 429 even if attacker rotates X-Forwarded-For
    for attempt in range(5):
        r = client.post(
            "/api/auth/login",
            headers={"X-Forwarded-For": f"198.51.100.{attempt + 1}", "X-Real-IP": f"203.0.113.{attempt + 1}"},
            json={"email": test_user.email, "password": "wrongpassword"},
        )
        assert r.status_code == 401

    blocked = client.post(
        "/api/auth/login",
        headers={"X-Forwarded-For": "198.51.100.99", "X-Real-IP": "203.0.113.99"},
        json={"email": test_user.email, "password": "securepass123"},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert "too many" in blocked.json()["detail"].lower()


def test_login_per_ip_rate_limiting_blocks_password_spraying(client):
    """Repeated logins across distinct emails from the same IP hit the per-IP rate limit (429)."""
    for idx in range(15):
        r = client.post(
            "/api/auth/login",
            headers={"X-Forwarded-For": f"10.0.0.{idx + 1}"},
            json={"email": f"spray{idx}@example.com", "password": "badpassword"},
        )
        assert r.status_code == 401

    blocked = client.post(
        "/api/auth/login",
        headers={"X-Forwarded-For": "10.0.0.250"},
        json={"email": "another@example.com", "password": "badpassword"},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1


def test_register_rate_limiting(client):
    """Repeated registration requests from the same peer IP trigger HTTP 429 and ignore spoofed headers."""
    for idx in range(10):
        r = client.post(
            "/api/auth/register",
            headers={"X-Forwarded-For": f"192.0.2.{idx + 1}"},
            json={"email": f"reguser{idx}@example.com", "password": "strongpassword123"},
        )
        assert r.status_code == 201

    blocked = client.post(
        "/api/auth/register",
        headers={"X-Forwarded-For": "192.0.2.200"},
        json={"email": "reguser_blocked@example.com", "password": "strongpassword123"},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1


def test_logout_revokes_token_persistently_and_preserves_other_sessions(client, db_session, test_user):
    """POST /api/auth/logout stores SHA-256 hash + jti in DB, blocks further use with 401, and leaves sibling sessions intact."""
    import jwt as pyjwt
    from datetime import datetime, timedelta, timezone
    from app.config import settings
    from app.models.user import RevokedToken

    tok_a = client.post(
        "/api/auth/login",
        json={"email": test_user.email, "password": "securepass123"},
    ).json()["access_token"]
    tok_b = client.post(
        "/api/auth/login",
        json={"email": test_user.email, "password": "securepass123"},
    ).json()["access_token"]

    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 200

    logout_res = client.post("/api/auth/logout", headers={"Authorization": f"Bearer {tok_a}"})
    assert logout_res.status_code == 200

    # Revoked record persisted with SHA-256 digest (never raw JWT)
    revoked_rows = db_session.query(RevokedToken).all()
    assert len(revoked_rows) == 1
    assert revoked_rows[0].token_hash != tok_a
    assert len(revoked_rows[0].token_hash) == 64

    # Revoked token cannot access protected routes or log out again; sibling session remains active
    me_revoked = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_a}"})
    assert me_revoked.status_code == 401
    assert "revoked" in me_revoked.json()["detail"].lower()
    assert client.post("/api/auth/logout", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 200

    # Legacy token without explicit `jti` claim can also be revoked cleanly via token_hash
    legacy_tok = pyjwt.encode(
        {
            "sub": test_user.email,
            "user_id": test_user.id,
            "exp": datetime.now(timezone.utc) + timedelta(minutes=15),
        },
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {legacy_tok}"}).status_code == 200
    assert client.post("/api/auth/logout", headers={"Authorization": f"Bearer {legacy_tok}"}).status_code == 200
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {legacy_tok}"}).status_code == 401


def test_case_insensitive_email_registration_and_login(client, db_session):
    """Email registration and login are case-insensitive while preserving legacy mixed-case user rows."""
    from app.models.user import User
    from app.security import get_password_hash

    reg_res = client.post(
        "/api/auth/register",
        json={"email": "MixedCase@Example.COM", "password": "strongpassword123"},
    )
    assert reg_res.status_code == 201
    assert reg_res.json()["email"] == "mixedcase@example.com"

    # Case-variant duplicate registration rejected
    dup_res = client.post(
        "/api/auth/register",
        json={"email": "mixedcase@example.com", "password": "strongpassword123"},
    )
    assert dup_res.status_code == 400
    assert "already registered" in dup_res.json()["detail"].lower()

    # Case-variant login succeeds
    login_res = client.post(
        "/api/auth/login",
        json={"email": "MIXEDCASE@example.COM", "password": "strongpassword123"},
    )
    assert login_res.status_code == 200
    tok = login_res.json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"}).status_code == 200

    # Pre-existing legacy mixed-case DB row preserved without rewrite and still able to log in
    legacy_user = User(
        email="LegacyAdmin@RepoMind.IO",
        username="legacy",
        password_hash=get_password_hash("legacypass123"),
        is_active=True,
    )
    db_session.add(legacy_user)
    db_session.commit()

    legacy_login = client.post(
        "/api/auth/login",
        json={"email": "legacyadmin@repomind.io", "password": "legacypass123"},
    )
    assert legacy_login.status_code == 200
    assert legacy_login.json()["user"]["email"] == "LegacyAdmin@RepoMind.IO"

    legacy_dup = client.post(
        "/api/auth/register",
        json={"email": "legacyadmin@repomind.io", "password": "anotherpassword123"},
    )
    assert legacy_dup.status_code == 400


def test_inactive_user_login_returns_403(client, db_session):
    """Inactive users receive HTTP 403 Forbidden (not 400) when logging in."""
    from app.models.user import User
    from app.security import get_password_hash

    inactive = User(
        email="disabled@example.com",
        username="disabled",
        password_hash=get_password_hash("disabledpass123"),
        is_active=False,
    )
    db_session.add(inactive)
    db_session.commit()

    res = client.post(
        "/api/auth/login",
        json={"email": "DISABLED@example.com", "password": "disabledpass123"},
    )
    assert res.status_code == 403
    assert "inactive" in res.json()["detail"].lower()


def test_scratch_db_migration_adds_revoked_tokens_idempotently(tmp_path):
    """Verifies _ensure_auth_tables creates revoked_tokens cleanly on an isolated scratch SQLite DB."""
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.orm import sessionmaker
    from app.database import _ensure_auth_tables
    from app.models.user import User
    from app.security import create_access_token, decode_access_token, revoke_access_token

    db_file = tmp_path / "scratch_auth.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    try:
        with eng.begin() as conn:
            conn.execute(text("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    username VARCHAR(100),
                    password_hash VARCHAR(255) NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT 1,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """))
            conn.execute(text(
                "INSERT INTO users (email, username, password_hash, is_active) "
                "VALUES ('ExistingUser@Example.COM', 'existing', 'hash', 1)"
            ))
            _ensure_auth_tables(conn)
            _ensure_auth_tables(conn)  # Idempotent second pass

        assert "revoked_tokens" in inspect(eng).get_table_names()

        ScratchSession = sessionmaker(bind=eng)
        s1 = ScratchSession()
        try:
            u = s1.query(User).first()
            assert u.email == "ExistingUser@Example.COM"  # Existing record untouched
            tok = create_access_token({"sub": u.email, "user_id": u.id})
            payload = decode_access_token(tok, db=s1)
            revoke_access_token(s1, token=tok, payload=payload, user_id=u.id)
        finally:
            s1.close()

        # Persistence verified across a fresh DB session
        s2 = ScratchSession()
        try:
            import pytest as _pt
            from fastapi import HTTPException as _HTTPExc
            with _pt.raises(_HTTPExc) as exc:
                decode_access_token(tok, db=s2)
            assert exc.value.status_code == 401
        finally:
            s2.close()
    finally:
        eng.dispose()
