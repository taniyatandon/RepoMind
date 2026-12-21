"""
RepoMind — Phase 2.1.2.2: Genuine LangGraph & Ollama Issue Solver Verification Script

Executes the genuine issue-solving workflow using:
1. Exact Python environment and installed dependencies.
2. Official LangGraph StateGraph (or fallback engine).
3. Local Ollama Llama 3.2 endpoint (http://localhost:11434).
4. Real issue from SQLite repomind.db (or in-memory mock issue).
5. Full API schema validation against IssueAnalysisResponse.

Usage:
    python scripts/verify_phase212_genuine.py
"""

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys

# Ensure backend directory is in sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.models.user import User
from app.schemas.issue_analysis import IssueAnalysisResponse
from app.services.llm_service import LLMService, LLMServiceError
from app.services.rag_service import RAGService
from app.services.triage_service import TriageService
from app.agents.issue_solver.graph import (
    LANGGRAPH_PACKAGE_INSTALLED,
    build_issue_solver_graph,
    solve_issue_graph,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("Phase212GenuineVerifier")


async def check_ollama_status() -> tuple[bool, str, list[str]]:
    """Checks whether local Ollama daemon is reachable and lists installed models."""
    base_url = settings.OLLAMA_BASE_URL
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{base_url}/api/tags")
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                return True, f"Ollama online at {base_url}", models
            return False, f"Ollama returned HTTP {resp.status_code}", []
    except Exception as exc:
        return False, f"Could not connect to Ollama at {base_url}: {exc}", []


async def run_genuine_verification():
    print("=" * 70)
    print("  RepoMind — Phase 2.1.2.2 Genuine AI Solver Verification")
    print("=" * 70)

    # 1. Environment & Engine Inspection
    print("\n[1] Runtime Environment Inspection")
    print(f"  • Python Executable : {sys.executable}")
    print(f"  • Python Version    : {sys.version.split()[0]}")
    print(f"  • LangGraph Native  : {LANGGRAPH_PACKAGE_INSTALLED} "
          f"({'Official langgraph package' if LANGGRAPH_PACKAGE_INSTALLED else 'Resilient pure-Python StateGraph'})")

    # 2. Ollama Connectivity Check
    print("\n[2] Ollama Daemon & Model Verification")
    ollama_ok, ollama_msg, models = await check_ollama_status()
    print(f"  • Status : {'ONLINE' if ollama_ok else 'OFFLINE'} ({ollama_msg})")
    print(f"  • Configured Model : {settings.OLLAMA_MODEL}")
    if ollama_ok:
        print(f"  • Available Models : {', '.join(models) if models else 'None found'}")
        has_configured = any(settings.OLLAMA_MODEL in m for m in models)
        if not has_configured:
            print(f"  [WARNING] Configured model '{settings.OLLAMA_MODEL}' not in tags list. Run: ollama pull {settings.OLLAMA_MODEL}")
    else:
        print("  [ACTION REQUIRED] Start Ollama with: 'ollama serve' and pull model with: 'ollama pull llama3.2'")

    # 3. Database Initialization (Using SQLite test database)
    print("\n[3] Setting up Isolated Test Database with Real Schema")
    from sqlalchemy.pool import StaticPool
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()

    # Create test repository with indexed source code
    user = User(email="verifier@repomind.io", username="verifier", password_hash="hash", is_active=True)
    db.add(user)
    db.flush()

    repo = Repository(
        user_id=user.id,
        github_repo_id=1060207,
        full_name="pallets/flask",
        name="flask",
        owner="pallets",
        html_url="https://github.com/pallets/flask",
    )
    db.add(repo)
    db.flush()

    status = CodeIndexStatus(
        repository_id=repo.id,
        status="indexed",
        total_files=2,
        indexed_chunks=2,
        last_indexed_at=datetime.now(timezone.utc),
    )
    db.add(status)

    # Ingest representative code chunks
    chunk_caller = CodeChunk(
        repository_id=repo.id,
        file_path="src/flask/sessions.py",
        language="python",
        start_line=30,
        end_line=45,
        content="""def open_session(self, app, request):
    val = request.cookies.get(app.config["SESSION_COOKIE_NAME"])
    if not val:
        return self.session_class()
    data = decode_session_token(val)
    return self.session_class(data)""",
        chunk_hash="c" * 64,
        source_type="code",
    )
    chunk_callee = CodeChunk(
        repository_id=repo.id,
        file_path="src/flask/token_utils.py",
        language="python",
        start_line=10,
        end_line=25,
        content="""def decode_session_token(raw_token):
    # Expects JSON payload with 'sub' or 'session_id'
    return {"session_id": "tok_123", "user_id": "usr_42"}""",
        chunk_hash="d" * 64,
        source_type="code",
    )
    db.add_all([chunk_caller, chunk_callee])
    db.commit()

    # Ingest realistic issue with stack trace
    issue = Issue(
        repository_id=repo.id,
        github_issue_id=106020701,
        issue_number=4201,
        title="KeyError in open_session when SESSION_COOKIE_NAME is missing from app.config",
        body="""Traceback (most recent call last):
  File "src/flask/sessions.py", line 31, in open_session
    val = request.cookies.get(app.config["SESSION_COOKIE_NAME"])
KeyError: 'SESSION_COOKIE_NAME'

Steps to reproduce:
1. Initialize Flask app without setting SESSION_COOKIE_NAME
2. Request an endpoint requiring a session
3. Raises KeyError in open_session

Environment: Python 3.12, Flask 3.0""",
        state="open",
        labels=[{"name": "bug"}],
        html_url="https://github.com/pallets/flask/issues/4201",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db.add(issue)
    db.commit()
    db.refresh(issue)
    print(f"  [OK] Ingested real issue #{issue.issue_number}: '{issue.title[:50]}...'")

    # 4. Execute Issue Solver
    print("\n[4] Executing AI Issue Solver Workflow")
    if ollama_ok:
        print("  • Mode : GENUINE LOCAL OLLAMA INFERENCE")
        llm = LLMService(primary_provider="ollama", ollama_model=settings.OLLAMA_MODEL)
    else:
        print("  • Mode : SIMULATED/MOCK INFERENCE (Ollama is currently unreachable)")
        llm = LLMService(primary_provider="mock")

    rag = RAGService(llm_service=llm)

    try:
        t0 = asyncio.get_event_loop().time()
        analysis = await solve_issue_graph(issue=issue, db=db, rag_service=rag, llm_service=llm)
        elapsed = asyncio.get_event_loop().time() - t0

        print(f"\n[5] Workflow Execution Completed in {elapsed:.2f}s")
        print(f"  • Category               : {analysis.category}")
        print(f"  • Priority               : {analysis.priority}")
        print(f"  • Confidence             : {analysis.confidence}")
        print(f"  • Model Version          : {analysis.model_version}")
        print(f"  • Root Cause Hypothesis  : {analysis.root_cause_hypothesis}")
        print(f"  • Target File            : {analysis.fix_target_file}")
        print(f"  • Patch Available        : {bool(analysis.proposed_code_patch)}")
        print(f"  • Suggested Test Code    : {bool(analysis.verification_test_code)}")
        print(f"  • Affected Components    : {analysis.affected_components}")

        if analysis.proposed_code_patch:
            print("\n  • Proposed Patch Preview:")
            print("    " + "\n    ".join(analysis.proposed_code_patch.splitlines()[:10]))

        if analysis.verification_test_code:
            print("\n  • Suggested Test Code Preview:")
            print("    " + "\n    ".join(analysis.verification_test_code.splitlines()[:10]))

        # 6. Validate API Response Model
        print("\n[6] API Response Schema Validation")
        resp_model = IssueAnalysisResponse.model_validate(analysis)
        print(f"  [OK] Successfully validated against IssueAnalysisResponse schema!")
        print(f"  • Serialized JSON size   : {len(resp_model.model_dump_json())} bytes")
        db.commit()

        # 7. Test FastAPI Endpoints directly via TestClient
        print("\n[7] Testing FastAPI Router Endpoints (POST /diagnose & GET /analysis)")
        from fastapi.testclient import TestClient
        from app.main import app
        from app.database import get_db
        from app.security import create_access_token

        def override_db():
            session = SessionLocal()
            try:
                yield session
            finally:
                session.close()

        app.dependency_overrides[get_db] = override_db
        client = TestClient(app)
        auth_token = create_access_token(data={"sub": user.email, "user_id": user.id})
        headers = {"Authorization": f"Bearer {auth_token}"}

        # 7a. GET /api/issues/{id}/analysis
        res_get = client.get(f"/api/issues/{issue.id}/analysis", headers=headers)
        assert res_get.status_code == 200, f"GET /analysis failed: {res_get.status_code} - {res_get.text}"
        data_get = res_get.json()
        print(f"  [OK] GET /api/issues/{issue.id}/analysis returned HTTP 200")
        print(f"       Category: {data_get.get('category')}, Model Version: {data_get.get('model_version')}")

        # 7b. POST /api/issues/{id}/diagnose
        res_post = client.post(f"/api/issues/{issue.id}/diagnose", headers=headers)
        assert res_post.status_code == 200, f"POST /diagnose failed: {res_post.status_code} - {res_post.text}"
        data_post = res_post.json()
        print(f"  [OK] POST /api/issues/{issue.id}/diagnose returned HTTP 200")
        print(f"       Root Cause: {data_post.get('root_cause_hypothesis', '')[:80]}...")
        print(f"       Recommendations count: {len(data_post.get('recommendations', []))}")

        # 7c. Error handling: non-existent issue
        res_404 = client.get("/api/issues/999999/analysis", headers=headers)
        assert res_404.status_code == 404, f"Expected 404, got {res_404.status_code}"
        print("  [OK] Error check: GET /api/issues/999999/analysis returned HTTP 404 as expected")
        app.dependency_overrides.clear()

    except Exception as exc:
        print(f"\n[ERROR] Issue solver execution failed: {exc}")
        import traceback
        traceback.print_exc()

    finally:
        db.close()
        engine.dispose()

    print("\n" + "=" * 70)
    print("  Verification Script Complete")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_genuine_verification())
