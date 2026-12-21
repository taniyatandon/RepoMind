import sys
from pathlib import Path

# Ensure backend directory is in sys.path
backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.database import Base, engine as _prod_engine, get_db, migrate_user_ownership

# Ensure test runs that inspect prod_engine (`PRAGMA busy_timeout`) never switch repomind.db into WAL mode.
setattr(_prod_engine, "_skip_wal_in_tests", True)
from app.main import app
from app.models.user import User
from app.security import create_access_token, get_password_hash, reset_auth_rate_limits

# In-memory SQLite for blazing fast, isolated automated tests
SQLALCHEMY_TEST_DATABASE_URL = "sqlite:///:memory:"

engine_test = create_engine(
    SQLALCHEMY_TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

@event.listens_for(engine_test, "connect")
def enable_sqlite_foreign_keys(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()

TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine_test)

@pytest.fixture(autouse=True)
def default_mock_llm(monkeypatch):
    """Ensures unit test suites use deterministic mock LLM provider without network dependence."""
    monkeypatch.setattr(settings, "LLM_PRIMARY_PROVIDER", "mock")

@pytest.fixture(scope="function")
def db_session():
    Base.metadata.create_all(bind=engine_test)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine_test)

@pytest.fixture(scope="function")
def client(db_session, monkeypatch):
    import app.main as app_main

    reset_auth_rate_limits()
    monkeypatch.setattr(app_main, "engine", engine_test)
    monkeypatch.setattr(app_main, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(app_main, "migrate_user_ownership", lambda: migrate_user_ownership(engine_test))
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()

# Precomputed argon2id hash for "securepass123" to optimize test suite execution
PRECOMPUTED_HASH = "$argon2id$v=19$m=65536,t=3,p=4$R/W2lLnx+qVCeldzPw+Udw$jDeRBa6LcPqcXIxitmnyztNhujqz2XKQ+uxrOo8O3xM"

@pytest.fixture
def test_user(db_session):
    user = User(
        email="developer@repomind.io",
        username="repodev",
        password_hash=PRECOMPUTED_HASH,
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user

@pytest.fixture
def auth_headers(test_user):
    token = create_access_token(data={"sub": test_user.email, "user_id": test_user.id})
    return {"Authorization": f"Bearer {token}"}
