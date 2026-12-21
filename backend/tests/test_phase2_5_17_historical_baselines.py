import json
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.agents.issue_solver.nodes import (
    _resolve_target_baselines,
    correct_patch_node,
    generate_patch_node,
    initial_code_retrieval_node,
    validate_patch_node,
)
from app.agents.issue_solver.patch_validator import (
    TargetFileBaseline,
    compile_edits_to_unified_diff,
    parse_bytes_to_line_records,
    validate_unified_diff,
)
from app.services.github_client import compute_git_blob_sha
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


def _make_baseline(file_path: str, raw_bytes: bytes, commit_sha: str = "hist123") -> TargetFileBaseline:
    text, recs = parse_bytes_to_line_records(raw_bytes)
    return TargetFileBaseline(
        file_path=file_path,
        content=text,
        bytes_content=raw_bytes,
        line_records=recs,
        is_complete=True,
        retrieval_tier="github_authoritative",
        commit_sha=commit_sha,
        blob_sha=compute_git_blob_sha(raw_bytes),
    )


@pytest.mark.asyncio
async def test_strict_historical_pin_never_falls_back_to_head():
    calls: list[str] = []

    class StrictGitHub:
        def __init__(self, fail_tree: bool = False):
            self.fail_tree = fail_tree

        async def get_repository_tree_with_metadata(self, owner: str, repo: str, default_branch: str = "main"):
            calls.append(default_branch)
            if self.fail_tree:
                raise RuntimeError("404 commit missing")
            content = b"def run():\n    return 'historical'\n"
            return {
                "truncated": False,
                "sha": default_branch,
                "tree": [{"path": "app.py", "type": "blob", "sha": compute_git_blob_sha(content)}],
            }

        async def get_file_content_bytes(self, owner: str, repo: str, path: str, ref: str = "HEAD"):
            calls.append(f"file:{ref}")
            return b"def run():\n    return 'historical'\n", None

    # Valid historical commit pin
    state_ok = {
        "repository_full_name": "org/repo",
        "execution_mode": "live",
        "baseline_commit_sha": "abc123hist",
        "baseline_resolution": {"commit_sha": "abc123hist", "source": "explicit_commit_pin", "strict_historical": True},
    }
    baselines, truncated = await _resolve_target_baselines(["app.py"], state_ok, [], github_client=StrictGitHub())
    assert truncated is False
    assert baselines["app.py"].is_complete is True
    assert baselines["app.py"].commit_sha == "abc123hist"
    assert calls == ["abc123hist", "file:abc123hist"]
    assert "main" not in calls and "HEAD" not in calls

    # Failed tree lookup in strict historical mode must reject, NEVER fall back to HEAD/main
    baselines_fail, _ = await _resolve_target_baselines(["app.py"], state_ok, [], github_client=StrictGitHub(fail_tree=True))
    assert baselines_fail["app.py"].is_complete is False
    assert "historical_tree" in (baselines_fail["app.py"].rejection_reason or "")

    # Unverified pinned commit (commit_sha=None, strict_historical=True) rejects immediately without network calls
    calls.clear()
    state_unverified = {
        "repository_full_name": "org/repo",
        "execution_mode": "live",
        "baseline_commit_sha": None,
        "baseline_resolution": {
            "commit_sha": None,
            "source": "pinned_commit_unverified",
            "strict_historical": True,
            "error": "Commit not found",
        },
    }
    baselines_unv, _ = await _resolve_target_baselines(["app.py"], state_unverified, [], github_client=StrictGitHub())
    assert baselines_unv["app.py"].is_complete is False
    assert baselines_unv["app.py"].rejection_reason == "Commit not found"
    assert calls == []


@pytest.mark.asyncio
async def test_unpinned_head_rejects_silent_db_drift():
    head_bytes = b"def f():\n    return 'new_head_code'\n"
    head_sha = compute_git_blob_sha(head_bytes)

    class HeadGitHub:
        async def get_repository_tree_with_metadata(self, owner: str, repo: str, default_branch: str = "main"):
            return {"truncated": False, "sha": "head_sha", "tree": [{"path": "mod.py", "sha": head_sha}]}

        async def get_file_content_bytes(self, owner: str, repo: str, path: str, ref: str = "HEAD"):
            return head_bytes, None

    state = {
        "repository_full_name": "org/repo",
        "execution_mode": "live",
        "baseline_resolution": {"commit_sha": "head_sha", "source": "repository_head", "strict_historical": False},
    }
    drifted_db_evidence = [{"id": 42, "file_path": "mod.py", "content": "def f():\n    return 'old_db_code'\n"}]
    baselines, _ = await _resolve_target_baselines(["mod.py"], state, drifted_db_evidence, github_client=HeadGitHub())
    assert baselines["mod.py"].is_complete is False
    assert baselines["mod.py"].rejection_reason == "db_chunks_diverged_from_repository_head"


def test_compile_edits_to_unified_diff_accuracy_and_strict_guards():
    src = b"def first():\n    x = 1\n    return x\n\ndef second():\n    y = 1\n    return y\n"
    tb = _make_baseline("pkg/calc.py", src)
    norm_map = {"pkg/calc.py": tb}

    # 1. Strips uniform `<lineno> | ` prefix automatically and builds strict diff
    diff, files, err = compile_edits_to_unified_diff(
        norm_map,
        [{
            "file_path": "pkg/calc.py",
            "start_line_hint": 5,
            "original_code": "   5 | def second():\n   6 |     y = 1\n   7 |     return y",
            "replacement_code": "   5 | def second():\n   6 |     y = 2\n   7 |     return y",
        }],
    )
    assert err is None
    assert files == ["pkg/calc.py"]
    val = validate_unified_diff(diff, target_file="pkg/calc.py", target_baselines=norm_map)
    assert val.is_valid is True and val.in_memory_applied is True and val.syntax_valid is True

    # 2. Ambiguous block rejected without disambiguating start_line_hint
    src_dup = b"def a():\n    return 1\n\ndef b():\n    return 1\n"
    dup_map = {"pkg/dup.py": _make_baseline("pkg/dup.py", src_dup)}
    d_amb, _, err_amb = compile_edits_to_unified_diff(
        dup_map,
        [{"file_path": "pkg/dup.py", "original_code": "    return 1", "replacement_code": "    return 2"}],
    )
    assert d_amb is None and "Ambiguous" in err_amb

    # With start_line_hint=5, uniquely targets def b()
    d_hint, _, err_hint = compile_edits_to_unified_diff(
        dup_map,
        [{"file_path": "pkg/dup.py", "start_line_hint": 5, "original_code": "    return 1", "replacement_code": "    return 2"}],
    )
    assert err_hint is None and d_hint is not None
    assert "@@ -2,4" in d_hint or "@@ -4,2" in d_hint

    # 3. Non-existent original_code rejected cleanly
    d_miss, _, err_miss = compile_edits_to_unified_diff(
        norm_map,
        [{"file_path": "pkg/calc.py", "original_code": "    nonexistent = 99", "replacement_code": "    x = 2"}],
    )
    assert d_miss is None and "not found verbatim" in err_miss

    # 4. Incomplete baseline rejected cleanly
    inc = TargetFileBaseline("pkg/calc.py", "", b"", [], is_complete=False, retrieval_tier="db_chunk_unverified", rejection_reason="unverified")
    d_inc, _, err_inc = compile_edits_to_unified_diff(
        {"pkg/calc.py": inc},
        [{"file_path": "pkg/calc.py", "original_code": "def first():", "replacement_code": "def f():"}],
    )
    assert d_inc is None and "incomplete baseline" in err_inc


def test_compile_multi_file_edits():
    tb1 = _make_baseline("a.py", b"VAL = 1\n")
    tb2 = _make_baseline("b.py", b"OTHER = 2\n")
    norm_map = {"a.py": tb1, "b.py": tb2}
    diff, files, err = compile_edits_to_unified_diff(
        norm_map,
        [
            {"file_path": "a.py", "original_code": "VAL = 1", "replacement_code": "VAL = 10"},
            {"file_path": "b.py", "original_code": "OTHER = 2", "replacement_code": "OTHER = 20"},
        ],
    )
    assert err is None
    assert files == ["a.py", "b.py"]
    val = validate_unified_diff(diff, target_file="a.py, b.py", target_baselines=norm_map)
    assert val.is_valid is True and val.in_memory_applied is True


@pytest.mark.asyncio
async def test_generate_and_correct_patch_recover_via_compiled_edits():
    src = b"def encode(obj):\n    return obj\n"
    tb = _make_baseline("enc.py", src, commit_sha="pin123")

    class EditRecoveryLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                # Attempt 1: non-matching edit -> triggers edit_compile_error -> validate_patch_node -> correct_patch_node
                payload = {
                    "can_safely_patch": True,
                    "target_file": "enc.py",
                    "edits": [{"file_path": "enc.py", "original_code": "    return missing", "replacement_code": "    return dict(obj)"}],
                    "unified_diff": None,
                    "patch_explanation": "First attempt",
                }
            else:
                # Self-correction attempt: exact verbatim edit
                payload = {
                    "can_safely_patch": True,
                    "target_file": "enc.py",
                    "edits": [{"file_path": "enc.py", "start_line_hint": 1, "original_code": "def encode(obj):\n    return obj", "replacement_code": "def encode(obj):\n    return dict(obj)"}],
                    "unified_diff": None,
                    "patch_explanation": "Corrected verbatim edit",
                }
            return LLMResponse(
                content=json.dumps(payload),
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.01,
                parsed_json=payload,
                attempts=[ProviderAttempt(provider="gemini", model="gemini-3.5-flash-lite", attempt_number=1, status="success")],
            )

    llm = EditRecoveryLLM()
    state = {
        "repository_full_name": "org/repo",
        "execution_mode": "live",
        "baseline_commit_sha": "pin123",
        "baseline_resolution": {"commit_sha": "pin123", "strict_historical": True},
        "target_baselines": {"enc.py": tb},
        "evidence": [{"file_path": "enc.py", "start_line": 1, "end_line": 2, "content": src.decode()}],
        "solution": {"target_files": ["enc.py"], "implementation_steps": ["Convert obj with dict(obj)"]},
        "node_provenance": {},
        "provider_info": {},
        "patch_retry_count": 0,
    }
    gp = await generate_patch_node(state, llm)
    assert gp["patch"]["unified_diff"] is None
    assert str(gp["patch"]["safety_reason"]).startswith("edit_compile_error:")

    vp1 = await validate_patch_node({**state, **gp})
    assert vp1["patch_validation"]["is_valid"] is False

    cp = await correct_patch_node({**state, **gp, **vp1}, llm)
    assert cp["patch"]["unified_diff"] is not None
    assert cp["patch"]["can_safely_patch"] is True

    vp2 = await validate_patch_node({**state, **cp})
    assert vp2["patch_validation"]["is_valid"] is True
    assert vp2["patch_validation"]["in_memory_applied"] is True


@pytest.mark.asyncio
async def test_historical_chunk_alignment_replaces_stale_db_chunks(isolated_db):
    repo = Repository(
        id=1,
        github_repo_id=501,
        full_name="org/proj",
        name="proj",
        owner="org",
        html_url="https://github.com/org/proj",
    )
    isolated_db.add(repo)
    # Stale DB chunk reflects post-fix HEAD rather than historical commit
    isolated_db.add(CodeChunk(
        repository_id=1,
        source_type="code",
        file_path="src/buggy.py",
        start_line=1,
        end_line=5,
        chunk_hash="stale_hash",
        language="python",
        content="def buggy():\n    return 'ALREADY_FIXED_IN_HEAD'\n",
    ))
    isolated_db.commit()

    hist_bytes = b"def buggy():\n    return 'UNFIXED_HISTORICAL_BUG'\n"
    hist_blob = compute_git_blob_sha(hist_bytes)

    class HistGitHub:
        async def get_repository_tree_with_metadata(self, owner: str, repo: str, default_branch: str = "main"):
            assert default_branch == "hist_sha_1"
            return {"truncated": False, "sha": "hist_sha_1", "tree": [{"path": "src/buggy.py", "type": "blob", "sha": hist_blob}]}

        async def get_file_content_bytes(self, owner: str, repo: str, path: str, ref: str = "HEAD"):
            assert ref == "hist_sha_1"
            return hist_bytes, None

    class EmptyRAG:
        async def retrieve_evidence(self, **kwargs):
            return []

    state = {
        "repository_id": 1,
        "repository_full_name": "org/proj",
        "execution_mode": "live",
        "baseline_commit_sha": "hist_sha_1",
        "baseline_resolution": {"commit_sha": "hist_sha_1", "strict_historical": True},
        "title": "Fix buggy() in src/buggy.py",
        "body": "buggy() returns wrong value",
        "understanding": {
            "problem_description": "buggy() wrong return",
            "technical_terms": ["buggy"],
            "suspected_components": ["src/buggy.py"],
        },
    }
    res = await initial_code_retrieval_node(state, isolated_db, EmptyRAG(), github_client=HistGitHub())
    contents = "\n".join(c["content"] for c in res["evidence"])
    assert "UNFIXED_HISTORICAL_BUG" in contents
    assert "ALREADY_FIXED_IN_HEAD" not in contents
    assert "src/buggy.py" in res["target_baselines"]
    assert res["target_baselines"]["src/buggy.py"].is_complete is True
