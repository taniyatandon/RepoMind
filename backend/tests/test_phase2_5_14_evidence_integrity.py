import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.agents.issue_solver.graph import (
    build_issue_solver_graph,
    route_after_evidence_analysis,
    route_after_evidence_validation,
)
from app.agents.issue_solver.nodes import (
    _format_evidence_context,
    analyze_evidence_node,
    validate_evidence_node,
)
from app.agents.issue_solver.patch_validator import (
    ParsedHunk,
    PatchValidationError,
    TargetFileBaseline,
    _parse_unified_diff_hunks,
    _resolve_hunk_terminators,
    apply_hunks_in_memory,
    parse_bytes_to_line_records,
    reconstruct_target_file_baseline,
    validate_unified_diff,
)
from app.agents.issue_solver.schemas import CodeCitation
from app.services.github_client import GitHubClient, compute_git_blob_sha
from app.services.llm_service import LLMService


# ==============================================================================
# 1. Unified Diff Coordinates, Hunk Headers, and Boundary Validations
# ==============================================================================

def test_unified_diff_ordinary_modification_coordinates():
    baseline = "line1\nline2\nline3\nline4\nline5\n"
    diff = """--- a/test.py
+++ b/test.py
@@ -2,2 +2,2 @@
-line2
-line3
+line2_mod
+line3_mod
"""
    result = apply_hunks_in_memory(baseline, diff)
    assert result == "line1\nline2_mod\nline3_mod\nline4\nline5\n"


def test_unified_diff_deletion_only_coordinates():
    # old_count = 2, new_count = 0. expected_new_start = old_start + cumulative_delta - 1 = 2 + 0 - 1 = 1
    baseline = "line1\nline2\nline3\nline4\nline5\n"
    diff = """--- a/test.py
+++ b/test.py
@@ -2,2 +1,0 @@
-line2
-line3
"""
    result = apply_hunks_in_memory(baseline, diff)
    assert result == "line1\nline4\nline5\n"


def test_unified_diff_pure_insertion_coordinates():
    # old_count = 0, new_count = 2. expected_new_start = old_start + cumulative_delta + 1 = 2 + 0 + 1 = 3
    baseline = "line1\nline2\nline3\n"
    diff = """--- a/test.py
+++ b/test.py
@@ -2,0 +3,2 @@
+insertA
+insertB
"""
    result = apply_hunks_in_memory(baseline, diff)
    assert result == "line1\nline2\ninsertA\ninsertB\nline3\n"


def test_unified_diff_invalid_new_start_coordinate_rejected():
    baseline = "line1\nline2\nline3\n"
    # Incorrect new_start = 5 instead of 3
    diff = """--- a/test.py
+++ b/test.py
@@ -2,0 +5,2 @@
+insertA
+insertB
"""
    with pytest.raises(PatchValidationError, match="invalid_new_start_coordinate"):
        apply_hunks_in_memory(baseline, diff)


def test_unified_diff_zero_zero_count_hunk_rejected():
    diff_lines = ["@@ -0,0 +0,0 @@", "--- a/f", "+++ b/f"]
    with pytest.raises(PatchValidationError, match="zero_zero_count_hunk"):
        _parse_unified_diff_hunks(diff_lines)


def test_unified_diff_adjacent_modifying_hunks_accepted():
    baseline = "l1\nl2\nl3\nl4\nl5\nl6\n"
    # Hunk 1 affects lines 2-3 (old_start=2, old_count=2, end=3)
    # Hunk 2 affects lines 4-5 (old_start=4, old_count=2, adjacent: 4 >= 3 + 1)
    diff = """--- a/test.py
+++ b/test.py
@@ -2,2 +2,2 @@
-l2
-l3
+l2_mod
+l3_mod
@@ -4,2 +4,2 @@
-l4
-l5
+l4_mod
+l5_mod
"""
    result = apply_hunks_in_memory(baseline, diff)
    assert result == "l1\nl2_mod\nl3_mod\nl4_mod\nl5_mod\nl6\n"


def test_unified_diff_overlapping_modifying_hunks_rejected():
    baseline = "l1\nl2\nl3\nl4\nl5\nl6\n"
    # Hunk 1 affects 2-4 (end=4). Hunk 2 starts at 3 (< 4) -> overlap!
    diff = """--- a/test.py
+++ b/test.py
@@ -2,3 +2,3 @@
-l2
-l3
-l4
+l2_m
+l3_m
+l4_m
@@ -3,2 +3,2 @@
-l3
-l4
+l3_m2
+l4_m2
"""
    with pytest.raises(PatchValidationError, match="overlapping_hunk_ranges"):
        apply_hunks_in_memory(baseline, diff)


def test_unified_diff_duplicate_insertion_boundary_rejected():
    baseline = "l1\nl2\nl3\n"
    diff = """--- a/test.py
+++ b/test.py
@@ -1,0 +2,1 @@
+ins1
@@ -1,0 +3,1 @@
+ins2
"""
    with pytest.raises(PatchValidationError, match="duplicate_insertion_boundary"):
        apply_hunks_in_memory(baseline, diff)


def test_unified_diff_insertion_inside_modifying_hunk_rejected():
    baseline = "l1\nl2\nl3\nl4\nl5\n"
    # Hunk 1 modifies lines 2..4. Hunk 2 attempts insertion after line 2 (inside hunk 1)
    diff = """--- a/test.py
+++ b/test.py
@@ -2,3 +2,3 @@
-l2
-l3
-l4
+l2_m
+l3_m
+l4_m
@@ -2,0 +3,1 @@
+inside
"""
    with pytest.raises(PatchValidationError, match="insertion_inside_modifying_hunk"):
        apply_hunks_in_memory(baseline, diff)


# ==============================================================================
# 2. Four Clarified Insertion Coordinate Cases
# ==============================================================================

def test_pure_insertion_before_line_1():
    # old_start == 0 represents file-start insertion
    baseline = "alpha\r\nbeta\r\n"
    diff = """--- a/test.py
+++ b/test.py
@@ -0,0 +1,2 @@
+pre1
+pre2
"""
    result = apply_hunks_in_memory(baseline, diff)
    assert result.encode("utf-8") == b"pre1\r\npre2\r\nalpha\r\nbeta\r\n"


def test_pure_insertion_between_lines_1_and_2():
    # old_start == 1 represents insertion between line 1 and line 2
    baseline = "alpha\r\nbeta\r\n"
    diff = """--- a/test.py
+++ b/test.py
@@ -1,0 +2,1 @@
+between
"""
    result = apply_hunks_in_memory(baseline, diff)
    assert result.encode("utf-8") == b"alpha\r\nbetween\r\nbeta\r\n"


def test_pure_insertion_at_eof():
    # old_start == len(baseline) represents strict EOF insertion
    baseline = "alpha\nbeta\n"
    diff = """--- a/test.py
+++ b/test.py
@@ -2,0 +3,1 @@
+appended
"""
    result = apply_hunks_in_memory(baseline, diff)
    assert result.encode("utf-8") == b"alpha\nbeta\nappended\n"


def test_insertion_coordinate_out_of_range_rejected():
    baseline = "alpha\nbeta\n"
    # Baseline has 2 lines; old_start = 5 is out of range
    diff = """--- a/test.py
+++ b/test.py
@@ -5,0 +6,1 @@
+out_of_range
"""
    with pytest.raises(PatchValidationError, match="insertion_coordinate_out_of_range"):
        apply_hunks_in_memory(baseline, diff)


# ==============================================================================
# 3. Exact Line-Ending Preservation & Deterministic Terminator Policy
# ==============================================================================

def test_exact_line_ending_preservation_mixed_line_endings():
    # Line 1: CRLF, Line 2: LF, Line 3: unterminated
    raw_bytes = b"header\r\ntarget\nfooter"
    text, records = parse_bytes_to_line_records(raw_bytes)
    assert records[0] == ("header", "\r\n")
    assert records[1] == ("target", "\n")
    assert records[2] == ("footer", "")

    # Replace Line 2: Rule 1 dictates replacement inherits line 2's terminator ("\n")
    diff = """--- a/test.py
+++ b/test.py
@@ -2,1 +2,1 @@
-target
+replacement
"""
    result = apply_hunks_in_memory(text, diff)
    assert result.encode("utf-8") == b"header\r\nreplacement\nfooter"


def test_pure_insertion_conflicting_boundary_terminators_rejected():
    # Line 1 is CRLF, Line 2 is LF -> boundary between them is ambiguous
    raw_bytes = b"line1\r\nline2\n"
    text, _ = parse_bytes_to_line_records(raw_bytes)

    diff = """--- a/test.py
+++ b/test.py
@@ -1,0 +2,1 @@
+inserted
"""
    with pytest.raises(PatchValidationError, match="ambiguous_line_ending_context"):
        apply_hunks_in_memory(text, diff)


def test_pure_insertion_eof_unterminated_rejected():
    # Baseline line 2 has no newline; pure insertion after it cannot anchor cleanly
    raw_bytes = b"line1\nline2"
    text, _ = parse_bytes_to_line_records(raw_bytes)

    diff = """--- a/test.py
+++ b/test.py
@@ -2,0 +3,1 @@
+appended
"""
    with pytest.raises(PatchValidationError, match="invalid_eof_insertion_anchor"):
        apply_hunks_in_memory(text, diff)


# ==============================================================================
# 4. Independent Old-Side and New-Side EOF No-Newline Marker Validation
# ==============================================================================

def test_unified_diff_eof_replacement_both_no_newline():
    # Baseline line 3 lacks trailing newline
    raw_bytes = b"line1\nline2\nold_last"
    text, records = parse_bytes_to_line_records(raw_bytes)
    assert records[-1][1] == ""

    # Diff replaces line 3. Old side has no-newline marker, followed by addition with no-newline marker
    diff = r"""--- a/test.py
+++ b/test.py
@@ -3,1 +3,1 @@
-old_last
\ No newline at end of file
+new_last
\ No newline at end of file
"""
    result = apply_hunks_in_memory(text, diff)
    assert result.encode("utf-8") == b"line1\nline2\nnew_last"


def test_unified_diff_invalid_no_newline_marker_non_eof_rejected():
    baseline = "line1\nline2\nline3\n"
    # Marker placed after line 1 which is not EOF
    diff = r"""--- a/test.py
+++ b/test.py
@@ -1,1 +1,1 @@
-line1
\ No newline at end of file
+line1_new
"""
    with pytest.raises(PatchValidationError, match="invalid_no_newline_marker"):
        apply_hunks_in_memory(baseline, diff)


# ==============================================================================
# 5. Baseline Retrieval & Verification (GitHub Tier 1 vs. DB Tier 2)
# ==============================================================================

def test_compute_git_blob_sha():
    content = b"print('hello world')\n"
    expected = hashlib.sha1(f"blob {len(content)}\x00".encode("ascii") + content).hexdigest()
    assert compute_git_blob_sha(content) == expected


@pytest.mark.asyncio
async def test_reconstruct_target_file_baseline_github_authoritative():
    gh_mock = MagicMock(spec=GitHubClient)
    content = b"def add(a, b):\n    return a + b\n"
    actual_sha = compute_git_blob_sha(content)
    gh_mock.get_file_content_bytes = AsyncMock(return_value=(content, None))

    tree_entries = [{"path": "math.py", "sha": actual_sha}]
    baseline = await reconstruct_target_file_baseline(
        owner="testowner",
        repo="testrepo",
        file_path="math.py",
        commit_sha="c0ffee",
        tree_entries=tree_entries,
        github_client=gh_mock,
    )
    assert baseline.is_complete is True
    assert baseline.retrieval_tier == "github_authoritative"
    assert baseline.blob_sha == actual_sha
    assert len(baseline.line_records) == 2


@pytest.mark.asyncio
async def test_reconstruct_target_file_baseline_blob_sha_mismatch():
    gh_mock = MagicMock(spec=GitHubClient)
    content = b"tampered content\n"
    gh_mock.get_file_content_bytes = AsyncMock(return_value=(content, None))

    tree_entries = [{"path": "math.py", "sha": "expected_valid_sha_1234567890abcdef"}]
    baseline = await reconstruct_target_file_baseline(
        owner="testowner",
        repo="testrepo",
        file_path="math.py",
        commit_sha="c0ffee",
        tree_entries=tree_entries,
        github_client=gh_mock,
    )
    assert baseline.is_complete is False
    assert "blob_sha_mismatch" in baseline.rejection_reason


@pytest.mark.asyncio
async def test_all_db_baselines_rejected_for_patching_due_to_unprovable_fidelity():
    db_chunks = [{"file_path": "app/main.py", "content": "normalized content", "start_line": 1}]
    baseline = await reconstruct_target_file_baseline(
        owner="",
        repo="",
        file_path="app/main.py",
        github_client=None,
        db_chunks=db_chunks,
    )
    assert baseline.is_complete is False
    assert baseline.retrieval_tier == "db_chunk_unverified"
    assert baseline.rejection_reason == "unverified_db_chunk_fidelity"


@pytest.mark.asyncio
async def test_github_truncated_tree_flagging():
    gh = GitHubClient(token=None)
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.is_error = False
        mock_resp.json.return_value = {
            "sha": "tree_sha_123",
            "truncated": True,
            "tree": [{"path": "file1.py", "sha": "sha1"}],
        }
        mock_get.return_value = mock_resp

        result = await gh.get_repository_tree_with_metadata("owner", "repo")
        assert result["truncated"] is True
        assert len(result["tree"]) == 1


# ==============================================================================
# 6. Claim-Level Citation Evaluation & Grounding Gates
# ==============================================================================

@pytest.mark.asyncio
async def test_claim_citation_mixed_validity_reevaluation():
    evidence = [
        {
            "id": 1,
            "file_path": "app/leak.py",
            "start_line": 40,
            "end_line": 60,
            "content": "def run():\n    sock = socket.socket()\n    # missing sock.close()\n",
            "repository_id": 1,
        }
    ]
    root_cause = {
        "failure_mechanism": "Socket resource leak in run() function",
        "supporting_citations": [
            # Citation 1: Invalid (outside retrieved chunk range)
            {"file_path": "app/leak.py", "start_line": 900, "end_line": 950, "snippet": ""},
            # Citation 2: Valid (inside retrieved chunk)
            {"file_path": "app/leak.py", "start_line": 40, "end_line": 50, "snippet": "sock = socket.socket()"},
        ],
        "is_confirmed": False,
    }
    state = {
        "evidence": evidence,
        "root_cause": root_cause,
        "repository_id": 1,
        "unknowns": [],
    }

    result = await validate_evidence_node(state)
    val = result["evidence_validation"]

    # Citation 1 was marked invalid and recorded in unknowns
    assert len(result["unknowns"]) == 1
    assert result["unknowns"][0]["reason"] == "lines_outside_retrieved_chunk"

    # Claim re-evaluated with Citation 2: supported!
    assert len(val["confirmed_citations"]) == 1
    assert val["is_sufficient"] is True
    assert val["grounding_status"] == "PARTIAL"
    assert result["root_cause"]["is_confirmed"] is True

    # Routing gate: routes to generate_solution
    next_node = route_after_evidence_validation({"evidence_validation": val})
    assert next_node == "generate_solution"


def test_routing_ungrounded_bypasses_solution_and_patch():
    val = {
        "is_sufficient": False,
        "grounding_status": "UNGROUNDED",
        "confirmed_citations": [],
    }
    next_node = route_after_evidence_validation({"evidence_validation": val})
    assert next_node == "insufficient_evidence_handler"


# ==============================================================================
# 7. Evidence Context Budgeting & Multi-Hop Execution
# ==============================================================================

def test_evidence_context_budget_and_per_file_caps():
    chunks = [
        {"file_path": "big_file.py", "start_line": i * 50 + 1, "end_line": (i + 1) * 50, "content": "x" * 1800}
        for i in range(5)
    ]
    formatted = _format_evidence_context(chunks, max_total_chars=16000, max_per_file_ratio=0.40)
    assert len(formatted) <= 16000
    assert "per-file budget of 6400 chars reached" in formatted


def test_evidence_context_hop_reservation():
    chunks = [
        {"file_path": f"file_{i}.py", "start_line": 1, "end_line": 20, "content": "a" * 1800}
        for i in range(7)
    ]
    # In Hop 1, 35% is reserved -> effective total is 16000 * 0.65 = 10400 chars
    formatted = _format_evidence_context(chunks, max_total_chars=16000, hop_reservation_ratio=0.35)
    assert len(formatted) <= 11000
    assert "preserve global context budget (10400 chars)" in formatted


@pytest.mark.asyncio
async def test_analyze_evidence_hop_3_deterministic_rule_stop():
    state = {
        "understanding": {"problem_description": "issue"},
        "evidence": [{"file_path": "a.py", "content": "code"}],
        "retrieval_hop_count": 3,
        "node_provenance": {},
        "provider_info": {"steps": {}},
    }
    llm = MagicMock(spec=LLMService)
    res = await analyze_evidence_node(state, llm)
    # Provenance must be rule, and no LLM call made
    assert res["node_provenance"]["analyze_evidence"] == "rule"
    assert res["evidence_analysis"]["confirmed_facts"] == []
    llm.generate.assert_not_called()


def test_multi_hop_zero_new_evidence_terminates_without_hop_3():
    # If new_chunks_retrieved_in_last_hop == 0, stop multi-hop immediately
    state = {
        "evidence_analysis": {"is_sufficient": False, "recommended_next_queries": ["query1"]},
        "retrieval_hop_count": 2,
        "retrieval_history": [],
        "new_chunks_retrieved_in_last_hop": 0,
    }
    next_node = route_after_evidence_analysis(state)
    assert next_node == "investigate_root_cause"


# ==============================================================================
# 8. Pre-Transmission LLM Request Size Enforcement (20,000 Chars)
# ==============================================================================

@pytest.mark.asyncio
async def test_exact_ollama_and_gemini_request_size_enforcement_pre_transmission():
    llm = LLMService()
    oversized_prompt = "x" * 21000

    # Ollama call directly raises ValueError before sending HTTP request
    with pytest.raises(ValueError, match="exceeds maximum provider threshold of 20000 characters"):
        await llm._call_ollama(prompt=oversized_prompt, system_prompt=None, temperature=0.0)

    # Gemini call directly raises ValueError before sending HTTP request
    with pytest.raises(ValueError, match="exceeds maximum provider threshold of 20000 characters"):
        await llm._call_gemini(prompt=oversized_prompt, system_prompt=None, temperature=0.0)
