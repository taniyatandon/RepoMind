import json
import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.issue import Issue
from app.models.repository import Repository
from app.agents.issue_solver.nodes import (
    _align_chunks_to_historical_commit,
    _resolve_target_baselines,
    correct_patch_node,
    finalize_output_node,
    validate_patch_node,
)
from app.agents.issue_solver.patch_validator import parse_bytes_to_line_records
from app.services.github_client import GitHubClient, compute_git_blob_sha
from app.services.llm_service import LLMResponse, ProviderAttempt


@pytest.fixture
def isolated_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)


class _FailingGitHubClient:
    def __init__(self, exc: Exception):
        self._exc = exc

    async def get_repository_tree_with_metadata(self, owner, repo, default_branch="main"):
        raise self._exc

    async def get_file_content_bytes(self, owner, repo, path, ref="main"):
        raise self._exc


class _TruncatedTreeGitHubClient:
    def __init__(self, commit_sha: str = "deadbeef1234"):
        self.commit_sha = commit_sha

    async def get_repository_tree_with_metadata(self, owner, repo, default_branch="main"):
        return {
            "sha": self.commit_sha,
            "truncated": True,
            "tree": [
                {"path": "src/app.ts", "type": "blob", "sha": "abc", "size": 100},
            ],
        }

    async def get_file_content_bytes(self, owner, repo, path, ref="main"):
        return b"export const x = 1;\n", None


class _AuthoritativeGitHubClient:
    def __init__(self, files_by_ref: dict[tuple[str, str], bytes], head_ref: str = "main"):
        self.files_by_ref = files_by_ref
        self.head_ref = head_ref

    async def get_repository_tree_with_metadata(self, owner, repo, default_branch="main"):
        ref = default_branch or self.head_ref
        tree = []
        for (f_ref, f_path), raw in self.files_by_ref.items():
            if f_ref == ref:
                tree.append(
                    {
                        "path": f_path,
                        "type": "blob",
                        "sha": compute_git_blob_sha(raw),
                        "size": len(raw),
                    }
                )
        return {"sha": ref, "truncated": False, "tree": tree}

    async def get_file_content_bytes(self, owner, repo, path, ref="main"):
        raw = self.files_by_ref.get((ref, path))
        if raw is None:
            return None, ("not_found", f"Missing {path} at {ref}")
        return raw, None


class _FakeLLMService:
    def __init__(self, content_dict: dict):
        self._content_dict = content_dict
        self.prompts: list[str] = []

    async def generate(self, **kwargs):
        self.prompts.append(kwargs.get("prompt", ""))
        return LLMResponse(
            content=json.dumps(self._content_dict),
            provider="gemini",
            model="gemini-3.5-flash-lite",
            latency_seconds=0.01,
            parsed_json=self._content_dict,
            attempts=[
                ProviderAttempt(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    attempt_number=1,
                    status="success",
                )
            ],
        )


@pytest.mark.asyncio
async def test_resolve_target_baselines_fails_closed_on_github_api_errors():
    """Priority 6: API 500/403/timeout during pinned baseline fetch never falls back to HEAD or DB chunks."""
    for exc in (
        RuntimeError("500 Internal Server Error"),
        PermissionError("403 rate limit exceeded"),
        TimeoutError("request timed out"),
    ):
        state = {
            "repository_full_name": "owner/repo",
            "execution_mode": "live",
            "baseline_commit_sha": "abc1234567890",
            "baseline_resolution": {
                "commit_sha": "abc1234567890",
                "source": "pr_pre_fix_commit",
                "strict_historical": True,
            },
        }
        evidence = [
            {"file_path": "pkg/handler.go", "content": "func Handle() {}\n", "start_line": 1, "end_line": 1}
        ]
        baselines, truncated = await _resolve_target_baselines(
            ["pkg/handler.go"],
            state,
            evidence,
            github_client=_FailingGitHubClient(exc),
        )
        assert truncated is False
        tb = baselines["pkg/handler.go"]
        assert tb.is_complete is False
        assert tb.retrieval_tier == "unverified_historical_commit"
        assert "historical_tree_fetch_failed" in (tb.rejection_reason or "")


@pytest.mark.asyncio
async def test_resolve_target_baselines_rejects_inaccessible_pinned_commit():
    """Priority 6: Unverified 404/inaccessible pinned commit blocks baseline reconstruction without falling back to HEAD."""
    state = {
        "repository_full_name": "owner/repo",
        "execution_mode": "live",
        "baseline_commit_sha": None,
        "baseline_resolution": {
            "commit_sha": None,
            "source": "pinned_commit_unverified",
            "strict_historical": True,
        },
    }
    baselines, truncated = await _resolve_target_baselines(
        ["src/index.ts"],
        state,
        [],
        github_client=_AuthoritativeGitHubClient({("main", "src/index.ts"): b"export const live = true;\n"}),
    )
    assert truncated is False
    tb = baselines["src/index.ts"]
    assert tb.is_complete is False
    assert tb.retrieval_tier == "unverified_historical_commit"
    assert tb.rejection_reason == "historical_commit_unverified"


@pytest.mark.asyncio
async def test_resolve_issue_baseline_commit_handles_api_failure_and_404_commit(monkeypatch):
    """Priority 6: resolve_issue_baseline_commit degrades cleanly when API errors/timeouts occur or pinned SHA 404s."""

    class _ErrorAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            if "/commits/dead404" in url:
                return httpx.Response(404, request=httpx.Request("GET", url))
            if "/issues/42/timeline" in url:
                raise httpx.ReadTimeout("GitHub timeline timeout")
            return httpx.Response(503, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "AsyncClient", _ErrorAsyncClient)
    client = GitHubClient(token=None)

    res_err = await client.resolve_issue_baseline_commit("owner", "repo", 42)
    assert res_err["commit_sha"] is None
    assert res_err["source"] == "head_unavailable"
    assert res_err["strict_historical"] is False

    res_404 = await client.resolve_issue_baseline_commit("owner", "repo", 42, pinned_commit_sha="dead404")
    assert res_404["commit_sha"] is None
    assert res_404["source"] == "pinned_commit_unverified"
    assert res_404["strict_historical"] is True


@pytest.mark.asyncio
async def test_truncated_tree_blocks_patch_validation_and_historical_alignment():
    """Priority 6: Truncated GitHub trees fail closed in both historical chunk alignment and validate_patch_node."""
    client = _TruncatedTreeGitHubClient()
    state = {
        "repository_full_name": "owner/repo",
        "repository_id": 1,
        "execution_mode": "live",
        "baseline_commit_sha": "deadbeef1234",
        "baseline_resolution": {"commit_sha": "deadbeef1234", "strict_historical": True},
    }
    orig_chunks = [{"file_path": "src/app.ts", "content": "old", "start_line": 1, "end_line": 1, "relevance_score": 0.9}]
    chunks, baselines = await _align_chunks_to_historical_commit(
        collected_chunks=orig_chunks,
        candidate_paths=["src/app.ts"],
        state=state,
        github_client=client,
        candidate_symbols=["x"],
        terms=["app"],
        query_context="app bug",
    )
    assert chunks == orig_chunks
    assert baselines == {}

    val_out = await validate_patch_node(
        {
            **state,
            "patch": {
                "can_safely_patch": True,
                "target_file": "src/app.ts",
                "target_files": ["src/app.ts"],
                "unified_diff": "--- a/src/app.ts\n+++ b/src/app.ts\n@@ -1,1 +1,1 @@\n-export const x = 1;\n+export const x = 2;\n",
            },
            "evidence": [],
        },
        github_client=client,
    )
    assert val_out["patch_validation"]["is_valid"] is False
    assert "truncated" in val_out["patch_validation"]["error_message"].lower()


@pytest.mark.asyncio
async def test_stale_db_chunks_rejected_unpinned_and_replaced_with_language_when_pinned():
    """Priority 6 & Multi-language: Drifted DB chunks reject HEAD baseline; pinned commits replace chunks with accurate languages."""
    live_bytes = b"export function compute(v: number): number {\n  return v + 1;\n}\n"
    hist_bytes = b"export function compute(v: number): number {\n  return v * 2;\n}\n"
    client = _AuthoritativeGitHubClient(
        {
            ("main", "src/math.ts"): live_bytes,
            ("hist777", "src/math.ts"): hist_bytes,
            ("hist777", "src/lib.rs"): b"pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
        }
    )

    # Unpinned state with stale DB content differing from HEAD
    stale_evidence = [
        {"id": 101, "file_path": "src/math.ts", "content": "export function obsoleteLegacyName() {}", "start_line": 1, "end_line": 1}
    ]
    baselines, _ = await _resolve_target_baselines(
        ["src/math.ts"],
        {"repository_full_name": "owner/repo", "execution_mode": "live"},
        stale_evidence,
        github_client=client,
    )
    assert baselines["src/math.ts"].is_complete is False
    assert baselines["src/math.ts"].retrieval_tier == "head_db_drift"

    # Pinned historical commit aligns chunks cleanly and detects TypeScript & Rust languages
    pinned_state = {
        "repository_full_name": "owner/repo",
        "repository_id": 1,
        "execution_mode": "live",
        "baseline_commit_sha": "hist777",
        "baseline_resolution": {"commit_sha": "hist777", "strict_historical": True},
    }
    aligned, hist_baselines = await _align_chunks_to_historical_commit(
        collected_chunks=[
            {"file_path": "src/math.ts", "content": "stale ts", "start_line": 1, "end_line": 1, "relevance_score": 0.9},
            {"file_path": "src/lib.rs", "content": "stale rs", "start_line": 1, "end_line": 1, "relevance_score": 0.8},
        ],
        candidate_paths=["src/math.ts", "src/lib.rs"],
        state=pinned_state,
        github_client=client,
        candidate_symbols=["compute", "add"],
        terms=["compute", "add"],
        query_context="wrong return",
    )
    assert "src/math.ts" in hist_baselines and "src/lib.rs" in hist_baselines
    langs = {c["file_path"]: c["language"] for c in aligned}
    assert langs["src/math.ts"] == "typescript"
    assert langs["src/lib.rs"] == "rust"


@pytest.mark.asyncio
async def test_correct_patch_node_uses_hunk_focus_and_compiles_verbatim_edits():
    """Phase 2.5.18: Self-correction injects hunk focus window + edits guidance on hunk_line_count_mismatch."""
    lines = [
        f"def fn_{i}():\n    return {i}\n"
        if i != 120
        else "def buggy_target():\n    return None\n"
        for i in range(1, 160)
    ]
    raw_bytes = "".join(lines).encode("utf-8")
    text_lines, _ = parse_bytes_to_line_records(raw_bytes)
    target_ln = next(idx for idx, ln in enumerate(text_lines.splitlines(), 1) if "return None" in ln)

    client = _AuthoritativeGitHubClient({("hist999", "pkg/mod.py"): raw_bytes})
    llm = _FakeLLMService(
        {
            "can_safely_patch": True,
            "target_file": "pkg/mod.py",
            "target_files": ["pkg/mod.py"],
            "edits": [
                {
                    "file_path": "pkg/mod.py",
                    "start_line_hint": target_ln,
                    "original_code": "    return None",
                    "replacement_code": "    return True",
                }
            ],
            "unified_diff": None,
            "patch_explanation": "Return True cleanly.",
        }
    )

    state = {
        "repository_full_name": "owner/repo",
        "execution_mode": "live",
        "baseline_commit_sha": "hist999",
        "baseline_resolution": {"commit_sha": "hist999", "strict_historical": True},
        "patch_retry_count": 0,
        "patch": {
            "can_safely_patch": True,
            "target_file": "pkg/mod.py",
            "target_files": ["pkg/mod.py"],
            "unified_diff": f"--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -{target_ln - 1},2 +{target_ln - 1},99 @@\n-    return None\n+    return True\n",
        },
        "patch_validation": {
            "is_valid": False,
            "error_message": "Patch failed strict baseline validation for pkg/mod.py: hunk_line_count_mismatch: expected 99, got 2",
        },
        "root_cause": {"supporting_citations": []},
        "solution": {"recommended_solution": "Return True"},
        "evidence": [{"file_path": "pkg/mod.py", "start_line": 1, "end_line": 5, "content": "def fn_1():"}],
    }

    out = await correct_patch_node(state, llm_service=llm, github_client=client)
    assert len(llm.prompts) == 1
    assert "Do NOT manually count @@ hunk headers" in llm.prompts[0]
    assert "return None" in llm.prompts[0]
    assert out["patch"]["can_safely_patch"] is True
    assert "--- a/pkg/mod.py" in out["patch"]["unified_diff"]
    assert "+    return True" in out["patch"]["unified_diff"]


@pytest.mark.asyncio
async def test_finalize_output_clears_affected_files_on_explicit_non_defect(isolated_db):
    """Phase 2.5.18: Non-defect questions clear incidental affected_components while real bugs retain confirmed citations."""
    repo = Repository(
        github_repo_id=123,
        full_name="owner/repo",
        name="repo",
        owner="owner",
        html_url="https://github.com/owner/repo",
    )
    isolated_db.add(repo)
    isolated_db.commit()
    issue = Issue(
        repository_id=repo.id,
        github_issue_id=999001,
        issue_number=999,
        title="How do I configure auth?",
        body="Just asking how this works",
        state="open",
        author="user1",
        html_url="https://github.com/owner/repo/issues/999",
    )
    isolated_db.add(issue)
    isolated_db.commit()

    base_state = {
        "issue_id": issue.id,
        "repository_id": repo.id,
        "repository_full_name": "owner/repo",
        "title": issue.title,
        "body": issue.body,
        "understanding": {"category": "question", "summary": "User asks usage question; no software failure or bug exists."},
        "root_cause": {
            "priority": "P3_LOW",
            "priority_rationale": "Usage question only",
            "root_cause": "No software failure exists in the codebase.",
            "confidence": 0.9,
        },
        "solution": {"implementation_steps": ["Consult docs"], "rationale": "Answer usage question."},
        "patch": {"can_safely_patch": False, "safety_reason": "No software defect exists."},
        "patch_validation": {},
        "test_plan": {},
        "evidence": [{"file_path": "fastapi/security/open_id_connect_url.py", "repository_id": repo.id}],
        "evidence_validation": {
            "confirmed_citations": [{"file_path": "fastapi/security/open_id_connect_url.py", "line_start": 10}],
            "ungrounded_citations": [],
            "validation_status": "GROUNDED",
        },
        "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai", "solution": "ai"},
        "provider_info": {},
        "telemetry": {},
    }

    res_question = await finalize_output_node(base_state, isolated_db)
    assert res_question["final_analysis"]["affected_components"] == []

    # Real bug report without patch must retain confirmed citations
    bug_state = dict(base_state)
    bug_state["understanding"] = {"category": "bug", "summary": "Null pointer crash in handler."}
    bug_state["root_cause"] = {
        "priority": "P1_HIGH",
        "priority_rationale": "Crashes request handler",
        "root_cause": "Missing None guard in open_id_connect_url.",
        "confidence": 0.85,
    }
    res_bug = await finalize_output_node(bug_state, isolated_db)
    assert res_bug["final_analysis"]["affected_components"] == ["fastapi/security/open_id_connect_url.py"]
