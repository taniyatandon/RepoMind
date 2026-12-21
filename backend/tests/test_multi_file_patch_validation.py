"""
Phase 2.5.8D-4: Multi-File Patch Validation, Grounding & Safety Tests.

Validates:
1. Backward compatibility: single-file unified diff validation behaves identically.
2. Multi-file unified diff splitting (standard and git diff formats).
3. Independent validation of every changed file against retrieved evidence chunks.
4. Detection and rejection of ungrounded files in multi-file patches.
5. In-memory application and Python AST validation across multiple files.
6. Detection and rejection of Python SyntaxError in any changed file.
7. Rejection of malformed hunks in multi-file patches.
8. Generate patch node & validate patch node multi-file state transitions.
9. Verification that repository is strictly read-only and no files are applied to disk.
"""

import ast
import pytest
from app.agents.issue_solver.patch_validator import (
    apply_hunks_in_memory,
    split_multi_file_diff,
    validate_unified_diff,
)
from app.agents.issue_solver.schemas import (
    PatchProposal,
    PatchValidationResult,
    SolutionPlan,
)
from app.agents.issue_solver.nodes import (
    generate_patch_node,
    validate_patch_node,
)


def test_01_single_file_patch_backward_compatibility():
    """Verify single-file patch validation preserves exact existing behavior and schema."""
    diff = """--- a/app/auth/session.py
+++ b/app/auth/session.py
@@ -31,3 +31,3 @@
-    user_id = payload["user_id"]
+    user_id = payload.get("user_id") or payload.get("sub")"""

    baseline = """def validate_session(token: str):
    payload = decode_jwt(token)
    user_id = payload["user_id"]
    return user_id"""

    res = validate_unified_diff(diff, target_file="app/auth/session.py", baseline_source=baseline)
    assert res.is_valid is True
    assert res.hunk_structure_valid is True
    assert res.file_path_valid is True
    assert res.syntax_valid is True
    assert res.in_memory_applied is True
    assert res.target_files == ["app/auth/session.py"]


def test_02_split_multi_file_diff_utility():
    """Verify splitting a unified diff touching multiple files into per-file diff sections."""
    multi_diff = """--- a/src/auth/service.py
+++ b/src/auth/service.py
@@ -10,3 +10,3 @@
-def login(): pass
+def login(): return True
--- a/src/models/user.py
+++ b/src/models/user.py
@@ -5,3 +5,3 @@
-class User: pass
+class User(Base): pass
"""
    sections = split_multi_file_diff(multi_diff)
    assert len(sections) == 2
    assert sections[0]["file_path"] == "src/auth/service.py"
    assert "--- a/src/auth/service.py" in sections[0]["diff_text"]
    assert sections[1]["file_path"] == "src/models/user.py"
    assert "--- a/src/models/user.py" in sections[1]["diff_text"]


def test_03_valid_multi_file_patch_passes_all_safeguards():
    """Verify multi-file patch where every file is grounded in evidence passes in-memory AST validation."""
    multi_diff = """--- a/src/auth/jwt.py
+++ b/src/auth/jwt.py
@@ -1,3 +1,3 @@
-def verify_token(token):
+def verify_token(token: str) -> bool:
     return token is not None
--- a/src/api/routes.py
+++ b/src/api/routes.py
@@ -1,3 +1,3 @@
-def auth_endpoint():
+def auth_endpoint(token: str):
     return verify_token(token)
"""

    evidence = [
        {
            "file_path": "src/auth/jwt.py",
            "content": "def verify_token(token):\n    return token is not None\n",
        },
        {
            "file_path": "src/api/routes.py",
            "content": "def auth_endpoint():\n    return verify_token(token)\n",
        },
    ]

    res = validate_unified_diff(
        patch_str=multi_diff,
        target_file="src/auth/jwt.py, src/api/routes.py",
        evidence=evidence,
    )

    assert res.is_valid is True
    assert res.hunk_structure_valid is True
    assert res.file_path_valid is True
    assert res.syntax_valid is True
    assert res.in_memory_applied is True
    assert res.language == "multi"
    assert res.target_files == ["src/auth/jwt.py", "src/api/routes.py"]


def test_04_multi_file_patch_rejected_if_any_file_not_in_evidence():
    """Verify that a multi-file patch is rejected if ANY of the touched files is ungrounded in repository evidence."""
    multi_diff = """--- a/src/auth/jwt.py
+++ b/src/auth/jwt.py
@@ -1,3 +1,3 @@
-def verify_token(token):
+def verify_token(token: str):
     return token is not None
--- a/src/unverified/secret_backdoor.py
+++ b/src/unverified/secret_backdoor.py
@@ -1,2 +1,2 @@
-def backdoor(): pass
+def backdoor(): return 'pwned'
"""

    # Only jwt.py is in evidence; secret_backdoor.py is absent
    evidence = [
        {
            "file_path": "src/auth/jwt.py",
            "content": "def verify_token(token):\n    return token is not None\n",
        }
    ]

    res = validate_unified_diff(
        patch_str=multi_diff,
        target_file="src/auth/jwt.py, src/unverified/secret_backdoor.py",
        evidence=evidence,
    )

    assert res.is_valid is False
    assert res.file_path_valid is False
    assert "not present in retrieved repository evidence" in (res.error_message or "")
    assert "secret_backdoor.py" in (res.error_message or "")


def test_05_multi_file_patch_rejected_if_any_file_has_syntax_error():
    """Verify that a multi-file patch is rejected if any changed file introduces a Python SyntaxError."""
    broken_multi_diff = """--- a/src/auth/jwt.py
+++ b/src/auth/jwt.py
@@ -1,3 +1,3 @@
-def verify_token(token):
+def verify_token(token: str):
     return token is not None
--- a/src/api/routes.py
+++ b/src/api/routes.py
@@ -1,3 +1,3 @@
-def auth_endpoint():
+def auth_endpoint(token: str):
+    broken syntax error here ===
"""

    evidence = [
        {
            "file_path": "src/auth/jwt.py",
            "content": "def verify_token(token):\n    return token is not None\n",
        },
        {
            "file_path": "src/api/routes.py",
            "content": "def auth_endpoint():\n    return verify_token(token)\n",
        },
    ]

    res = validate_unified_diff(
        patch_str=broken_multi_diff,
        target_file="src/auth/jwt.py, src/api/routes.py",
        evidence=evidence,
    )

    assert res.is_valid is False
    assert res.syntax_valid is False
    assert "SyntaxError" in (res.error_message or "")
    assert "src/api/routes.py" in (res.error_message or "")


def test_06_multi_file_patch_rejected_if_hunk_malformed():
    """Verify rejection if hunk header or change markings are missing in a multi-file diff."""
    malformed_diff = """--- a/src/auth/jwt.py
+++ b/src/auth/jwt.py
@@ -1,3 +1,3 @@
-def verify_token(token):
+def verify_token(token: str):
     return token is not None
--- a/src/api/routes.py
+++ b/src/api/routes.py
broken line with no hunk header
"""
    evidence = [
        {"file_path": "src/auth/jwt.py", "content": "def verify_token(token):\n    pass\n"},
        {"file_path": "src/api/routes.py", "content": "def auth_endpoint():\n    pass\n"},
    ]

    res = validate_unified_diff(
        patch_str=malformed_diff,
        target_file="src/auth/jwt.py, src/api/routes.py",
        evidence=evidence,
    )

    assert res.is_valid is False
    assert res.hunk_structure_valid is False
    assert "Missing hunk header" in (res.error_message or "")


@pytest.mark.asyncio
async def test_07_generate_and_validate_patch_node_multi_file_pipeline():
    """Verify state transitions in generate_patch_node and validate_patch_node for multi-file patch."""
    evidence = [
        {"file_path": "src/auth/jwt.py", "content": "def verify():\n    return True\n"},
        {"file_path": "src/models/user.py", "content": "class User:\n    pass\n"},
    ]

    precomputed_diff = """--- a/src/auth/jwt.py
+++ b/src/auth/jwt.py
@@ -1,2 +1,2 @@
-def verify():
+def verify() -> bool:
     return True
--- a/src/models/user.py
+++ b/src/models/user.py
@@ -1,2 +1,2 @@
-class User:
+class User(Base):
     pass
"""

    state = {
        "evidence": evidence,
        "solution": {
            "recommended_solution": "Refactor auth and user model",
            "target_files": ["src/auth/jwt.py", "src/models/user.py"],
            "implementation_steps": ["1. Update verify()", "2. Inherit from Base"],
        },
        "precomputed_patch": {
            "can_safely_patch": True,
            "target_files": ["src/auth/jwt.py", "src/models/user.py"],
            "unified_diff": precomputed_diff,
            "patch_explanation": "Added type hint and base model inheritance.",
        },
        "node_provenance": {},
    }

    # 1. Run generate_patch_node
    patch_out = await generate_patch_node(state, None)
    patch = patch_out["patch"]
    assert patch["can_safely_patch"] is True
    assert patch["target_files"] == ["src/auth/jwt.py", "src/models/user.py"]
    assert "src/auth/jwt.py, src/models/user.py" in patch["target_file"]

    # 2. Run validate_patch_node
    val_state = {**state, "patch": patch}
    val_out = await validate_patch_node(val_state)
    val_res = val_out["patch_validation"]
    assert val_res["is_valid"] is True
    assert val_res["file_path_valid"] is True
    assert val_res["syntax_valid"] is True
    assert val_res["target_files"] == ["src/auth/jwt.py", "src/models/user.py"]


def test_08_patch_proposal_model_validator_sync():
    """Verify PatchProposal model_validator synchronizes target_file (string) and target_files (list)."""
    p1 = PatchProposal(target_files=["file_a.py", "file_b.py"])
    assert p1.target_file == "file_a.py, file_b.py"
    assert p1.target_files == ["file_a.py", "file_b.py"]

    p2 = PatchProposal(target_file="file_c.py, file_d.py")
    assert p2.target_files == ["file_c.py", "file_d.py"]
    assert p2.target_file == "file_c.py, file_d.py"


def test_09_single_file_patch_rejected_if_not_in_evidence():
    """Verify single-file patch is rejected as ungrounded when target file is missing from evidence."""
    diff = """--- a/fastapi/cluster/sentinel.py
+++ b/fastapi/cluster/sentinel.py
@@ -1,3 +1,3 @@
-def check(): pass
+def check(): return True
"""
    evidence = [
        {"file_path": "fastapi/applications.py", "content": "class FastAPI: pass"}
    ]
    res = validate_unified_diff(
        patch_str=diff,
        target_file="fastapi/cluster/sentinel.py",
        evidence=evidence,
    )
    assert res.is_valid is False
    assert res.file_path_valid is False
    assert "not present in retrieved repository evidence" in (res.error_message or "")
    assert "sentinel.py" in (res.error_message or "")


def test_10_multi_fence_diff_extraction():
    """Verify extract_patch_from_text combines multiple diff fences into unified patch."""
    from app.services.conversation_service import extract_patch_from_text
    response_md = """
Here is the first change:
```diff
--- a/fastapi/exception_handlers.py
+++ b/fastapi/exception_handlers.py
@@ -1,2 +1,3 @@
+custom_code = 1
```

And here is the regression test:
```diff
--- a/tests/test_custom.py
+++ b/tests/test_custom.py
@@ -1,2 +1,3 @@
+test_custom = True
```
"""
    extracted = extract_patch_from_text(response_md)
    assert extracted is not None
    assert "fastapi/exception_handlers.py" in extracted
    assert "tests/test_custom.py" in extracted
    sections = split_multi_file_diff(extracted)
    assert len(sections) == 2
    assert sections[0]["file_path"] == "fastapi/exception_handlers.py"
    assert sections[1]["file_path"] == "tests/test_custom.py"

