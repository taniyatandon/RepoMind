"""
Dedicated Chatbot Answer-Quality, RAG Retrieval & Evidence-Grounding Benchmark Suite.

Covers all 14 reliability/grounding scenarios and all 11 developer question categories,
including the confirmed morluto/rea authentication regression fixture, without hardcoding
repo names or expected filenames inside production logic.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.user import User
from app.security import create_access_token
from app.services.chatbot_rag_service import (
    analyze_chat_query,
    get_chat_telemetry,
    reset_chat_telemetry,
    verify_answer_citations,
)
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMResponse, LLMService, LLMServiceError

PRECOMPUTED_HASH = "$argon2id$v=19$m=65536,t=3,p=4$R/W2lLnx+qVCeldzPw+Udw$jDeRBa6LcPqcXIxitmnyztNhujqz2XKQ+uxrOo8O3xM"


async def _add_chunk(
    db: Session,
    emb_svc: EmbeddingService,
    *,
    repo_id: int,
    file_path: str,
    start_line: int,
    end_line: int,
    chunk_hash: str,
    content: str,
    language: str = "python",
) -> CodeChunk:
    vec = await emb_svc.get_embedding(content)
    ch = CodeChunk(
        repository_id=repo_id,
        file_path=file_path,
        language=language,
        start_line=start_line,
        end_line=end_line,
        chunk_hash=chunk_hash,
        content=content,
        embedding=vec,
        source_type="code",
        embedding_provider="local",
        embedding_model="hybrid-sha256-128d",
        embedding_dim=len(vec),
        embedding_version="1.0",
    )
    db.add(ch)
    return ch


@pytest.fixture
def auth_headers(test_user: User) -> dict[str, str]:
    token = create_access_token(data={"sub": test_user.email})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def morluto_rea_like_repo(db_session: Session, test_user: User) -> Repository:
    """Reproduces the exact morluto/rea reverse-engineering TypeScript corpus (no user auth)."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=77001,
        full_name="morluto/rea",
        name="rea",
        owner="morluto",
        html_url="https://github.com/morluto/rea",
        language="TypeScript",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    emb = EmbeddingService()
    samples = [
        (
            "src/apktool/ApktoolProvider.ts",
            201,
            260,
            "rea_apktool",
            "typescript",
            "const userProvidedTarget = targetPath;\nexport const runApktool = (targetPath: string) => commands.retainFailure(cause, operation, userProvidedTarget);",
        ),
        (
            "src/application/ClientConfigRoots.ts",
            51,
            110,
            "rea_roots",
            "typescript",
            "const userHomeDir = resolve(home);\nexport const mcporterConfigCandidates = () => join(userHomeDir, '.mcporter');",
        ),
        (
            "src/application/CapabilityInventory.ts",
            451,
            510,
            "rea_cap",
            "typescript",
            "export const buildCapabilityInventory = (entry: CapabilityEntry) => ({ reason: entry.reason, modes: entry.modes });",
        ),
        (
            "src/android/JadxConfiguration.ts",
            251,
            310,
            "rea_jadxcfg",
            "typescript",
            "/** Probe Java and archive prerequisites before starting a new engine session. */\nexport const validateJadxConfiguration = async (cfg: JadxConfiguration) => readJadxConfigurationInputs(cfg);",
        ),
        (
            "src/android/JadxProvider.ts",
            101,
            160,
            "rea_jadxprov",
            "typescript",
            "export const createJadxProvider = () => ({\n  id: 'jadx',\n  execute: async (input: JadxInput) => runJadxEngineSession(input),\n});",
        ),
        (
            "src/android/AndroidManifestComponents.ts",
            551,
            610,
            "rea_manifest",
            "typescript",
            "export const parseAndroidManifestComponents = (xml: string) => extractActivitiesAndServices(xml);",
        ),
        (
            "src/android/AndroidJniLibraries.ts",
            251,
            310,
            "rea_jni",
            "typescript",
            "// its digest only if those bytes actually completed authentication.\nif (factsBytes > ANDROID_JNI_LIBRARY_LIMITS.factsBytes) { inventory.status = 'partial'; }",
        ),
        (
            "src/application/AnalysisContextQueries.ts",
            1,
            60,
            "rea_acq",
            "typescript",
            "import { estimateJsonStorage } from './JsonAuthenticationHeadroom.js';\nexport const ADDRESS_CONTEXT_FACET_OPERATIONS = ['address_name', 'list_bookmarks'] as const;",
        ),
        (
            "src/application/BrowserScenarioEvidence.test.ts",
            51,
            110,
            "rea_bse_test",
            "typescript",
            "it('redacts literal credentials and cookie headers in capture', () => {\n  const password = 'demo';\n  expect(redacted.cookie).toBe('[REDACTED]');\n});",
        ),
    ]
    for fp, sl, el, chash, lang, body in samples:
        await _add_chunk(
            db_session, emb,
            repo_id=repo.id, file_path=fp, start_line=sl, end_line=el,
            chunk_hash=chash, language=lang, content=body,
        )
    db_session.commit()
    return repo


@pytest.fixture
async def fullstack_app_repo(db_session: Session, test_user: User) -> Repository:
    """Realistic Python/FastAPI service implementing auth, sessions, DB, error handling, and dependencies."""
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=77002,
        full_name="acme/webapp-backend",
        name="webapp-backend",
        owner="acme",
        html_url="https://github.com/acme/webapp-backend",
        language="Python",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    emb = EmbeddingService()
    files = [
        (
            "app/main.py",
            1,
            40,
            "fs_main",
            "from fastapi import FastAPI\nfrom app.routers import auth_router\napp = FastAPI(title='WebApp')\napp.include_router(auth_router)\n",
        ),
        (
            "app/routers/auth.py",
            1,
            65,
            "fs_auth_router",
            "from fastapi import APIRouter, Depends, HTTPException, Response\n"
            "from app.services.auth_service import authenticate_user, create_access_token\n"
            "from app.services.session_store import create_session, revoke_session\n"
            "auth_router = APIRouter(prefix='/auth')\n"
            "@auth_router.post('/login')\n"
            "def login_endpoint(creds: LoginRequest, response: Response, db: Session = Depends(get_db)):\n"
            "    user = authenticate_user(db, creds.email, creds.password)\n"
            "    if not user:\n"
            "        raise HTTPException(status_code=401, detail='Invalid credentials')\n"
            "    token = create_access_token({'sub': user.email})\n"
            "    session_id = create_session(db, user.id, token)\n"
            "    response.set_cookie('session_id', session_id, httponly=True)\n"
            "    return {'access_token': token}\n",
        ),
        (
            "app/services/auth_service.py",
            10,
            60,
            "fs_auth_svc",
            "import jwt\n"
            "from passlib.context import CryptContext\n"
            "JWT_ALGORITHM = 'HS256'\n"
            "pwd_context = CryptContext(schemes=['argon2'])\n"
            "def authenticate_user(db, email: str, password: str):\n"
            "    user = db.query(User).filter(User.email == email).first()\n"
            "    if not user or not pwd_context.verify(password, user.hashed_password):\n"
            "        return None\n"
            "    return user\n"
            "def create_access_token(data: dict) -> str:\n"
            "    return jwt.encode(data, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)\n",
        ),
        (
            "app/services/session_store.py",
            1,
            45,
            "fs_session_store",
            "def create_session(db, user_id: int, token: str) -> str:\n"
            "    rec = UserSession(user_id=user_id, refresh_token=token)\n"
            "    db.add(rec)\n"
            "    db.commit()\n"
            "    return str(rec.id)\n"
            "def revoke_session(db, session_id: str) -> None:\n"
            "    db.query(UserSession).filter(UserSession.id == session_id).delete()\n"
            "    db.commit()\n",
        ),
        (
            "app/models/user.py",
            1,
            35,
            "fs_models",
            "from sqlalchemy import Column, Integer, String, ForeignKey\n"
            "class User(Base):\n"
            "    __tablename__ = 'users'\n"
            "    id = Column(Integer, primary_key=True)\n"
            "    email = Column(String, unique=True)\n"
            "    hashed_password = Column(String)\n"
            "class UserSession(Base):\n"
            "    __tablename__ = 'user_sessions'\n"
            "    id = Column(Integer, primary_key=True)\n"
            "    user_id = Column(Integer, ForeignKey('users.id'))\n"
            "    refresh_token = Column(String)\n",
        ),
        (
            "app/services/external_client.py",
            1,
            40,
            "fs_ext",
            "import httpx\n"
            "async def fetch_remote_profile(url: str):\n"
            "    try:\n"
            "        async with httpx.AsyncClient(timeout=5.0) as client:\n"
            "            resp = await client.get(url)\n"
            "            resp.raise_for_status()\n"
            "            return resp.json()\n"
            "    except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:\n"
            "        raise RuntimeError(f'Upstream API failure: {exc}') from exc\n",
        ),
        # Unrelated decoy chunk
        (
            "src/apktool/ApktoolProvider.ts",
            201,
            240,
            "fs_decoy_apk",
            "const userDir = '/tmp/apktool';\nexport const decodeApk = () => runApktool(userDir);",
        ),
    ]
    for fp, sl, el, chash, body in files:
        await _add_chunk(
            db_session, emb,
            repo_id=repo.id, file_path=fp, start_line=sl, end_line=el,
            chunk_hash=chash, content=body,
        )
    db_session.commit()
    return repo


# ==============================================================================
# Scenario 3, 6 (Case B & C), 11: Exact morluto/rea Failure Regression
# ==============================================================================

@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_01_morluto_rea_auth_never_cites_apk_files_even_if_llm_up(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    morluto_rea_like_repo: Repository,
):
    reset_chat_telemetry()
    c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": morluto_rea_like_repo.id})
    conv_id = c_res.json()["id"]

    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How is user authentication and session management implemented?"},
    )
    assert msg_res.status_code == 200
    body = msg_res.json()
    meta = body["message_metadata"]

    # Must NEVER call LLM with junk or emit APK citations
    mock_llm.assert_not_called()
    assert meta["evidence_sufficient"] is False
    assert meta["response_mode"] == "insufficient_evidence"
    assert meta["citations"] == []
    assert "ApktoolProvider" not in body["content"]
    assert "JadxConfiguration" not in body["content"]
    assert "couldn't find sufficiently relevant code evidence" in body["content"].lower()

    events = get_chat_telemetry().recent_events(5)
    assert len(events) >= 1
    assert events[-1].insufficient_evidence is True
    assert events[-1].rejected_count >= 1


@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_02_morluto_rea_auth_when_llm_unavailable_does_not_misrepresent(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    morluto_rea_like_repo: Repository,
):
    mock_llm.side_effect = LLMServiceError("Gemini and Ollama unavailable")
    c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": morluto_rea_like_repo.id})
    conv_id = c_res.json()["id"]

    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How is user authentication and session management implemented?"},
    )
    assert msg_res.status_code == 200
    body = msg_res.json()
    meta = body["message_metadata"]

    assert meta["citations"] == []
    assert meta["evidence_sufficient"] is False
    assert meta["response_mode"] == "insufficient_evidence"
    assert "AI inference engine temporarily unavailable" not in body["content"]
    assert "ApktoolProvider" not in body["content"]


# ==============================================================================
# Scenario 1, 4, 5, 6 (Case A): Relevant, Mixed, Duplicates & Retrieval-Only Fallback
# ==============================================================================

@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_03_relevant_and_mixed_evidence_auth_session_grounding(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    fullstack_app_repo: Repository,
):
    mock_llm.return_value = LLMResponse(
        content=(
            "Authentication uses `authenticate_user` (`app/services/auth_service.py:10-60`) "
            "and HTTP-only session cookies via `create_session` (`app/services/session_store.py:1-45`)."
        ),
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": fullstack_app_repo.id})
    conv_id = c_res.json()["id"]

    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How is user authentication and session management implemented?"},
    )
    assert msg_res.status_code == 200
    meta = msg_res.json()["message_metadata"]
    cited_paths = [c["file_path"] for c in meta["citations"]]

    assert meta["evidence_sufficient"] is True
    assert meta["response_mode"] == "ai_answer"
    assert meta["provider_used"] == "gemini"
    assert any(p in cited_paths for p in ("app/routers/auth.py", "app/services/auth_service.py"))
    assert "app/services/session_store.py" in cited_paths
    assert "src/apktool/ApktoolProvider.ts" not in cited_paths


@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_04_llm_outage_with_relevant_evidence_uses_retrieval_only_mode(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    fullstack_app_repo: Repository,
):
    mock_llm.side_effect = LLMServiceError("Both providers unreachable")
    c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": fullstack_app_repo.id})
    conv_id = c_res.json()["id"]

    msg_res = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How is user authentication and session management implemented?"},
    )
    assert msg_res.status_code == 200
    body = msg_res.json()
    meta = body["message_metadata"]

    assert meta["is_error"] is True
    assert meta["response_mode"] == "retrieval_only"
    assert meta["evidence_sufficient"] is False
    assert len(meta["citations"]) >= 2
    assert "retrieval-only" in body["content"].lower()
    assert "src/apktool/ApktoolProvider.ts" not in [c["file_path"] for c in meta["citations"]]


@pytest.mark.asyncio
async def test_benchmark_05_duplicate_chunks_are_eliminated(
    db_session: Session,
    client: TestClient,
    auth_headers: dict,
    fullstack_app_repo: Repository,
):
    emb = EmbeddingService()
    dup_code = (
        "def authenticate_user(db, email: str, password: str):\n"
        "    user = db.query(User).filter(User.email == email).first()\n"
        "    return user\n"
    )
    await _add_chunk(
        db_session, emb,
        repo_id=fullstack_app_repo.id, file_path="app/services/auth_service.py",
        start_line=11, end_line=58, chunk_hash="dup_span_1", content=dup_code,
    )
    await _add_chunk(
        db_session, emb,
        repo_id=fullstack_app_repo.id, file_path="app/services/auth_service.py",
        start_line=12, end_line=57, chunk_hash="dup_span_2", content=dup_code,
    )
    db_session.commit()

    with patch("app.services.llm_service.LLMService.generate", return_value=LLMResponse(content="Grounded.", provider="gemini", model="m")):
        c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": fullstack_app_repo.id})
        msg_res = client.post(
            f"/api/conversations/{c_res.json()['id']}/messages",
            headers=auth_headers,
            json={"content": "How does authenticate_user work?"},
        )
    citations = msg_res.json()["message_metadata"]["citations"]
    keys = [(c["file_path"], c["start_line"], c["end_line"]) for c in citations]
    assert len(keys) == len(set(keys))


# ==============================================================================
# Scenario 7, 8, 9, 10, 12, 13, 14: Fallback, Partial, Follow-Up vs Switch, Isolation, Contradiction
# ==============================================================================

@pytest.mark.asyncio
async def test_benchmark_06_gemini_to_ollama_fallback_preserved():
    svc = LLMService(
        primary_provider="gemini",
        fallback_provider="ollama",
        gemini_api_key="test-key",
        max_retries=0,
    )
    svc._call_gemini = AsyncMock(side_effect=RuntimeError("HTTP 503 overloaded"))
    svc._call_ollama = AsyncMock(return_value="Grounded Ollama fallback answer.")
    resp = await svc.generate("Trace auth")
    assert resp.provider == "ollama"
    assert resp.fallback_used is True
    assert resp.provider_failover is True


@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_07_partial_evidence_and_topic_switch_isolation(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    db_session: Session,
    test_user: User,
):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=77003,
        full_name="acme/jwt-only-api",
        name="jwt-only-api",
        owner="acme",
        html_url="https://github.com/acme/jwt-only-api",
        language="Python",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    emb_svc = EmbeddingService()
    vec_auth = emb_svc.local_provider.embed_text("def verify_jwt_token(token: str): return decode_jwt(token)")
    vec_apk = emb_svc.local_provider.embed_text("def run_apk_tool(path: str): return exec_tool(path)")
    db_session.add_all([
        CodeChunk(
            repository_id=repo.id, file_path="app/security.py", language="python",
            start_line=1, end_line=25, chunk_hash="jwt_only", source_type="code",
            content="def verify_jwt_token(token: str):\n    return decode_jwt(token)\n", embedding=vec_auth,
        ),
        CodeChunk(
            repository_id=repo.id, file_path="app/tools/apk_runner.py", language="python",
            start_line=1, end_line=25, chunk_hash="apk_runner", source_type="code",
            content="def run_apk_tool(path: str):\n    return exec_tool(path)\n", embedding=vec_apk,
        ),
    ])
    db_session.commit()

    mock_llm.return_value = LLMResponse(content="JWT only in `app/security.py:1-25`.", provider="gemini", model="m")
    c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": repo.id})
    conv_id = c_res.json()["id"]

    # Turn 1: Unrelated tool topic
    client.post(f"/api/conversations/{conv_id}/messages", headers=auth_headers, json={"content": "Explain how run_apk_tool works"})

    # Turn 2: Self-contained new topic about auth & session -> MUST NOT pull apk_runner.py, and detects partial evidence!
    msg2 = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=auth_headers,
        json={"content": "How is user authentication and session management implemented?"},
    )
    meta2 = msg2.json()["message_metadata"]
    assert meta2["response_mode"] == "partial_answer"
    assert "session_management" in meta2["missing_aspects"]
    cited = [c["file_path"] for c in meta2["citations"]]
    assert "app/security.py" in cited
    assert "app/tools/apk_runner.py" not in cited


@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_08_contradictory_evidence_detected(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    db_session: Session,
    test_user: User,
):
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=77004,
        full_name="acme/conflict-config",
        name="conflict-config",
        owner="acme",
        html_url="https://github.com/acme/conflict-config",
        language="Python",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    db_session.add_all([
        CodeChunk(
            repository_id=repo.id, file_path="app/config_a.py", language="python",
            start_line=1, end_line=15, chunk_hash="cfg_a", source_type="code",
            content="JWT_ALGORITHM = 'HS256'\ndef authenticate_user(): pass",
        ),
        CodeChunk(
            repository_id=repo.id, file_path="app/config_b.py", language="python",
            start_line=1, end_line=15, chunk_hash="cfg_b", source_type="code",
            content="JWT_ALGORITHM = 'RS256'\ndef verify_token(): pass",
        ),
    ])
    db_session.commit()

    mock_llm.return_value = LLMResponse(content="Conflicting JWT algorithms found.", provider="gemini", model="m")
    c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": repo.id})
    msg = client.post(
        f"/api/conversations/{c_res.json()['id']}/messages",
        headers=auth_headers,
        json={"content": "How is JWT authentication implemented?"},
    )
    meta = msg.json()["message_metadata"]
    assert meta["response_mode"] == "contradictory_evidence"
    assert len(meta["contradictions"]) >= 1


@pytest.mark.parametrize(
    "question,expected_category,expected_files",
    [
        ("How is user authentication implemented?", "authentication", ["app/services/auth_service.py"]),
        ("How are sessions created and invalidated?", "session_management", ["app/services/session_store.py"]),
        ("Explain the backend architecture.", "architecture", ["app/main.py"]),
        ("What happens when login_endpoint is called?", "execution_flow", ["app/routers/auth.py"]),
        ("How is user data persisted in database models?", "database", ["app/models/user.py"]),
        ("How are external API failures handled in fetch_remote_profile?", "error_handling", ["app/services/external_client.py"]),
        ("Which services depend on create_access_token?", "dependencies", ["app/routers/auth.py", "app/services/auth_service.py"]),
        ("How are secrets and JWT_SECRET_KEY credentials handled?", "security", ["app/services/auth_service.py"]),
        ("Explain how revoke_session works.", "code_explanation", ["app/services/session_store.py"]),
        ("What might break if authenticate_user changes?", "change_impact", ["app/routers/auth.py", "app/services/auth_service.py"]),
        ("Trace the complete flow from login_endpoint to UserSession database persistence.", "cross_file_tracing", ["app/routers/auth.py", "app/services/session_store.py"]),
    ],
)
@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_09_all_developer_question_categories(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    fullstack_app_repo: Repository,
    question: str,
    expected_category: str,
    expected_files: list[str],
):
    mock_llm.return_value = LLMResponse(content="Grounded answer.", provider="gemini", model="m")
    c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": fullstack_app_repo.id})
    msg = client.post(
        f"/api/conversations/{c_res.json()['id']}/messages",
        headers=auth_headers,
        json={"content": question},
    )
    assert msg.status_code == 200
    meta = msg.json()["message_metadata"]
    cited_files = [c["file_path"] for c in meta["citations"]]
    assert meta["question_category"] == expected_category
    assert meta["evidence_sufficient"] is True
    assert any(ef in cited_files for ef in expected_files), f"Missing {expected_files} in {cited_files}"
    assert "src/apktool/ApktoolProvider.ts" not in cited_files


@patch("app.services.llm_service.LLMService.generate")
def test_benchmark_10_citation_cross_check_and_repo_isolation(
    mock_llm: AsyncMock,
    client: TestClient,
    auth_headers: dict,
    db_session: Session,
    fullstack_app_repo: Repository,
):
    mock_llm.return_value = LLMResponse(
        content="No source code has been indexed yet for this repository.",
        provider="gemini",
        model="m",
    )
    # Citation validator flags fabricated path in LLM output
    verified_text, unverified = verify_answer_citations(
        "Check `app/routers/auth.py:1-65` and `src/fabricated/GhostAuth.py:10-20`.",
        [{"file_path": "app/routers/auth.py", "start_line": 1, "end_line": 65}],
    )
    assert "src/fabricated/GhostAuth.py" in unverified
    assert "Verification Notice" in verified_text

    # Repo isolation: user cannot attach another user's repository
    other_user = User(email="other_bench@repomind.io", password_hash=PRECOMPUTED_HASH)
    db_session.add(other_user)
    db_session.commit()
    db_session.refresh(other_user)
    other_repo = Repository(
        user_id=other_user.id, github_repo_id=77099, full_name="other/private",
        name="private", owner="other", html_url="https://github.com/other/private",
    )
    db_session.add(other_repo)
    db_session.commit()
    db_session.refresh(other_repo)

    res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": other_repo.id})
    assert res.status_code in (403, 404)

    # Empty / unindexed repo returns insufficient_evidence
    empty_repo = Repository(
        user_id=fullstack_app_repo.user_id, github_repo_id=77098, full_name="acme/empty-repo",
        name="empty-repo", owner="acme", html_url="https://github.com/acme/empty-repo",
    )
    db_session.add(empty_repo)
    db_session.commit()
    db_session.refresh(empty_repo)

    c_empty = client.post("/api/conversations", headers=auth_headers, json={"repository_id": empty_repo.id}).json()["id"]
    m_empty = client.post(f"/api/conversations/{c_empty}/messages", headers=auth_headers, json={"content": "How does auth work?"}).json()
    assert m_empty["message_metadata"]["response_mode"] == "insufficient_evidence"
    assert m_empty["message_metadata"]["citations"] == []


@pytest.mark.parametrize(
    "question,expected_tokens,expected_category,forbidden_symbols",
    [
        (
            "How are user preferences stored?",
            ["user", "preferences", "stored"],
            "general",
            ["user", "preferences", "stored"],
        ),
        (
            "Where is state management handled?",
            ["state", "management"],
            "general",
            ["state", "management"],
        ),
        (
            "How is user authentication and session management implemented?",
            ["user", "authentication", "session", "management"],
            "authentication",
            ["user", "authentication", "session", "management"],
        ),
        (
            "How do users manage their sessions?",
            ["users", "sessions"],
            "session_management",
            ["users", "manage", "sessions"],
        ),
    ],
)
def test_benchmark_11_meaningful_query_terms_user_and_management_preserved(
    question: str,
    expected_tokens: list[str],
    expected_category: str,
    forbidden_symbols: list[str],
):
    analysis = analyze_chat_query(question)
    proc_tokens = analysis.processed_query.split()

    assert analysis.original_query == question
    assert analysis.question_category == expected_category
    for tok in expected_tokens:
        assert tok in analysis.lexical_terms
        assert tok in proc_tokens
    for prose_word in forbidden_symbols:
        assert prose_word not in analysis.explicit_symbols


def test_benchmark_12_preserved_terms_participate_in_lexical_scoring_without_false_positives(
    db_session: Session,
    test_user: User,
    client: TestClient,
    auth_headers: dict,
):
    from app.services.chatbot_rag_service import score_candidate_multi_signal

    # 1. Retained 'user' and 'management' boost lexical scoring on genuinely matching chunks
    q_state = "Where is state management handled?"
    a_state = analyze_chat_query(q_state)
    cand_state = {
        "id": 1,
        "repository_id": 1,
        "file_path": "src/state/management.py",
        "start_line": 1,
        "end_line": 20,
        "content": "def update_state_management(store):\n    return store.state\n",
        "channel": "rag_hybrid",
    }
    scored_state = score_candidate_multi_signal(cand_state, a_state)
    assert scored_state["evidence_signals"]["lexical_score"] == 1.0

    # 2. Ambiguous single-term 'user' alone does NOT inflate false-positive score
    q_auth = "How is user authentication and session management implemented?"
    a_auth = analyze_chat_query(q_auth)
    cand_apk = {
        "id": 2,
        "repository_id": 1,
        "file_path": "src/apktool/ApktoolProvider.ts",
        "start_line": 201,
        "end_line": 260,
        "content": "const userPath = targetPath;\nexport const runApktool = () => commands.retainFailure(userPath);",
        "channel": "rag_hybrid",
    }
    scored_apk = score_candidate_multi_signal(cand_apk, a_auth)
    assert scored_apk["evidence_signals"]["weak_ambiguous_only"] is True
    assert scored_apk["evidence_signals"]["is_meaningful_match"] is False
    assert scored_apk["rerank_score"] == 0.0

    # 3. End-to-end: 'user preferences' retrieval succeeds while APK auth false positive stays blocked
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=77055,
        full_name="acme/prefs-service",
        name="prefs-service",
        owner="acme",
        html_url="https://github.com/acme/prefs-service",
        language="Python",
    )
    db_session.add(repo)
    db_session.commit()
    db_session.refresh(repo)

    db_session.add(
        CodeChunk(
            repository_id=repo.id,
            file_path="app/preferences/user_prefs.py",
            language="python",
            start_line=1,
            end_line=25,
            chunk_hash="prefs_1",
            source_type="code",
            content="def save_user_preferences(db, user_id: int, prefs: dict):\n    return store_preferences(db, user_id, prefs)\n",
        )
    )
    db_session.commit()

    with patch("app.services.llm_service.LLMService.generate", return_value=LLMResponse(content="Stored via `save_user_preferences`.", provider="gemini", model="m")):
        c_res = client.post("/api/conversations", headers=auth_headers, json={"repository_id": repo.id})
        msg_res = client.post(
            f"/api/conversations/{c_res.json()['id']}/messages",
            headers=auth_headers,
            json={"content": "How are user preferences stored?"},
        )
    assert msg_res.status_code == 200
    meta = msg_res.json()["message_metadata"]
    assert meta["evidence_sufficient"] is True
    assert any(c["file_path"] == "app/preferences/user_prefs.py" for c in meta["citations"])
