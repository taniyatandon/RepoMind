"""
Focused regression tests for morluto/rea#7590 triage and test-generation fixes:
1. TypeScript ESM `.js` references also resolve `.ts`/`.tsx` candidate paths.
2. Language-agnostic relevance guard rejects unrelated ADB/`ENOTDIR` tests when triaging Ghidra/MCS-96.
3. generate_tests_node withholds unrelated test code and retains specifications when target evidence is absent.
4. finalize_output_node keeps affected_components empty instead of blaming unrelated ADB chunks.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.issue_solver.nodes import (
    extract_targeted_search_targets,
    finalize_output_node,
    generate_tests_node,
)
from app.agents.issue_solver.symbol_verifier import (
    diagnosis_reports_missing_context,
    filter_relevant_affected_paths,
    verify_test_relevance_to_issue,
)
from app.database import Base
from app.models.issue import Issue
from app.models.repository import Repository
from app.services.llm_service import LLMResponse


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)


def test_extract_targeted_search_targets_adds_ts_variants_for_js_imports():
    paths, _ = extract_targeted_search_targets(
        title="[Design] Admit Intel MCS-96 raw-binary targets",
        body="Check `domain/rawBinary.js` and `ghidra/GhidraRawBinaryLanguage.js`.",
        technical_terms=["mcs96"],
        suspected_components=["ghidra/GhidraProvider.js"],
    )
    assert "domain/rawBinary.js" in paths
    assert "domain/rawBinary.ts" in paths
    assert "ghidra/GhidraRawBinaryLanguage.ts" in paths


def test_verify_test_relevance_rejects_unrelated_adb_test_for_mcs96():
    issue_text = (
        "[Design] Admit Intel MCS-96 (80C196) raw-binary targets in the Ghidra lane\n"
        "domain/rawBinary.js ghidra/GhidraRawBinaryLanguage.js MCS96:LE:16:default mcs96 6502"
    )
    understanding = {
        "technical_terms": ["mcs96", "MCS96:LE:16:default", "GhidraProvider"],
        "suspected_components": ["domain/rawBinary.js", "ghidra/GhidraRawBinaryLanguage.js"],
    }
    root_cause = {
        "category": "feature_request",
        "failure_mechanism": "The provided context contains source code exclusively related to ADB operations.",
        "is_confirmed": False,
    }
    adb_evidence = [
        {"file_path": "src/adb/AdbCommand.ts", "content": "export async function runAdbCapture() {}"}
    ]
    unrelated_adb_test = (
        "import { runAdbCapture } from './AdbCommand';\n"
        "it('handles ENOTDIR', async () => { await runAdbCapture('list_adb_devices'); });"
    )
    ok, errs = verify_test_relevance_to_issue(
        unrelated_adb_test, issue_text, understanding, root_cause, adb_evidence
    )
    assert ok is False
    assert any("unrelated" in e.lower() for e in errs)

    relevant_mcs96_test = (
        "import { admitRawBinary } from './rawBinary.js';\n"
        "it('admits mcs96 up to 0xffff', () => { expect(admitRawBinary({ architecture: 'mcs96' }).ok).toBe(true); });"
    )
    ok2, errs2 = verify_test_relevance_to_issue(
        relevant_mcs96_test, issue_text, understanding, root_cause, adb_evidence
    )
    assert ok2 is True
    assert errs2 == []


@pytest.mark.asyncio
async def test_generate_tests_and_finalize_withhold_unrelated_adb_test_and_components(db_session):
    repo = Repository(
        github_repo_id=75901,
        full_name="morluto/rea",
        owner="morluto",
        name="rea",
        language="TypeScript",
        html_url="https://github.com/morluto/rea",
    )
    db_session.add(repo)
    db_session.flush()
    issue = Issue(
        repository_id=repo.id,
        github_issue_id=759010,
        issue_number=7590,
        title="[Design] Admit Intel MCS-96 (80C196) raw-binary targets in the Ghidra lane",
        body="Admit `mcs96` mapped to `MCS96:LE:16:default` in `domain/rawBinary.js` and `ghidra/GhidraRawBinaryLanguage.js`.",
        state="open",
        labels=[],
        html_url="https://github.com/morluto/rea/issues/7590",
    )
    db_session.add(issue)
    db_session.commit()

    adb_evidence = [
        {"file_path": "src/adb/AdbCommand.ts", "repository_id": repo.id, "content": "export function runAdbCapture() {}"}
    ]
    understanding = {
        "problem_description": "Feature request to admit mcs96 in rawBinary and GhidraRawBinaryLanguage.",
        "technical_terms": ["mcs96", "MCS96:LE:16:default", "GhidraProvider"],
        "suspected_components": ["domain/rawBinary.js", "ghidra/GhidraRawBinaryLanguage.js"],
    }
    root_cause = {
        "category": "feature_request",
        "priority": "P3_LOW",
        "confidence": 0.4,
        "failure_mechanism": "The provided context contains source code exclusively related to ADB operations; Ghidra and raw-binary files are missing from the retrieved context.",
        "supporting_citations": [],
        "uncertainties": ["Ghidra and rawBinary files not present in retrieved chunks."],
        "is_confirmed": False,
    }

    class _IrrelevantAdbTestLLM:
        async def generate(self, prompt, **kwargs):
            return LLMResponse(
                content="{}",
                parsed_json={
                    "test_framework": "vitest",
                    "test_scenarios": ["Admit mcs96 in rawBinary.ts and map to MCS96:LE:16:default"],
                    "regression_cases": ["Reject unsupported format or Windows P0 mcs96"],
                    "suggested_test_code": "import { runAdbCapture } from './AdbCommand';\nexpect(runAdbCapture).toBeDefined();",
                },
                provider="gemini",
                model="gemini-3.5-flash-lite",
                latency_seconds=0.05,
                attempts=[],
            )

    test_out = await generate_tests_node(
        {
            "repository_id": repo.id,
            "title": issue.title,
            "body": issue.body,
            "understanding": understanding,
            "root_cause": root_cause,
            "patch": {"target_file": None, "patch_explanation": "Design enhancement only"},
            "evidence": adb_evidence,
            "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai", "solution": "ai"},
            "provider_info": {
                "steps": {
                    "analyze_evidence": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
                    "investigate_root_cause": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
                    "generate_solution": {"status": "ai_generated", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
                }
            },
            "trace_id": "t_7590_adb_guard",
        },
        _IrrelevantAdbTestLLM(),
        db=db_session,
    )
    assert test_out["test_plan"]["suggested_test_code"] is None
    assert test_out["node_provenance"]["test_plan"] == "fallback"
    assert test_out["test_plan"].get("validation_notes")
    assert "Admit mcs96" in test_out["test_plan"]["test_scenarios"][0]

    finalized = await finalize_output_node(
        {
            "issue_id": issue.id,
            "repository_id": repo.id,
            "issue_number": 7590,
            "title": issue.title,
            "body": issue.body,
            "understanding": understanding,
            "root_cause": root_cause,
            "solution": {"recommended_solution": "Evaluate POSIX-only MCS-96 raw-binary admission.", "implementation_steps": ["1. Inspect rawBinary.ts"]},
            "patch": {"can_safely_patch": False, "unified_diff": None},
            "test_plan": test_out["test_plan"],
            "evidence_validation": {"is_sufficient": False, "grounding_status": "UNGROUNDED", "confirmed_citations": [], "ungrounded_citations": []},
            "patch_validation": {"is_valid": False, "error_message": "Feature design request"},
            "evidence": adb_evidence,
            "node_provenance": test_out["node_provenance"],
            "provider_info": test_out["provider_info"],
            "trace_id": "t_7590_adb_guard",
        },
        db_session,
    )
    fa = finalized["final_analysis"]
    assert fa["affected_components"] == []
    assert fa["verification_test_code"] is None
    assert fa["field_provenance"]["verification_test_code"] == "unavailable"
    assert fa["provider_info"]["summary"]["artifact_providers"]["verification_test"] is None
    assert fa["provider_info"]["summary"]["artifact_attribution"]["verification_test"]["deterministic_fallback"] is True


@pytest.mark.asyncio
async def test_affected_components_reject_cited_unrelated_jadx_when_missing_context_phrased(db_session):
    """
    Reproduces the exact live #7590 E2E failure mode:
    - LLM states Ghidra raw-binary admission files are 'not present in the retrieved source snippet range'
    - LLM also cites src/android/JadxSession.ts from noisy Android/JADX chunks
    -> finalize_output_node must return affected_components == [].
    """
    repo = Repository(
        github_repo_id=75902,
        full_name="morluto/rea",
        owner="morluto",
        name="rea",
        language="TypeScript",
        html_url="https://github.com/morluto/rea",
    )
    db_session.add(repo)
    db_session.flush()
    issue = Issue(
        repository_id=repo.id,
        github_issue_id=759020,
        issue_number=7590,
        title="[Design] Admit Intel MCS-96 (80C196) raw-binary targets in the Ghidra lane",
        body="Admit `mcs96` mapped to `MCS96:LE:16:default` in `domain/rawBinary.js` and `ghidra/GhidraProvider.js`.",
        state="open",
        labels=[],
        html_url="https://github.com/morluto/rea/issues/7590",
    )
    db_session.add(issue)
    db_session.commit()

    jadx_evidence = [
        {
            "file_path": "src/android/JadxSession.ts",
            "repository_id": repo.id,
            "start_line": 201,
            "end_line": 260,
            "content": "export class JadxSession { async close() { return this.cleanup(); } }",
        },
        {
            "file_path": "src/adb/AdbCommand.ts",
            "repository_id": repo.id,
            "start_line": 151,
            "end_line": 210,
            "content": "export async function runAdbCapture() { return { ok: true }; }",
        },
    ]
    understanding = {
        "problem_description": "Admit mcs96 raw-binary targets into the Ghidra lane.",
        "technical_terms": ["mcs96", "MCS96:LE:16:default", "GhidraProvider"],
        "suspected_components": ["domain/rawBinary.js", "ghidra/GhidraProvider.js"],
    }
    root_cause = {
        "category": "feature_request",
        "priority": "P3_LOW",
        "confidence": 0.5,
        "failure_mechanism": (
            "The user is requesting a new capability to admit Intel MCS-96 raw-binary targets into the Ghidra lane. "
            "As the retrieved code context primarily covers Android/JADX session management (`src/android/JadxSession.ts`), "
            "the specific Ghidra raw-binary architecture admission list and profile definitions for raw binaries "
            "are not present in the retrieved source snippet range."
        ),
        "uncertainties": ["Retrieved source code files are restricted to Android/JADX components and do not contain Ghidra raw-binary architecture admission lists."],
        "is_confirmed": True,
    }

    assert diagnosis_reports_missing_context(root_cause) is True

    finalized = await finalize_output_node(
        {
            "issue_id": issue.id,
            "repository_id": repo.id,
            "issue_number": 7590,
            "title": issue.title,
            "body": issue.body,
            "understanding": understanding,
            "root_cause": root_cause,
            "solution": {"recommended_solution": "Evaluate MCS-96 raw-binary admission.", "implementation_steps": ["1. Locate rawBinary.ts"]},
            "patch": {"can_safely_patch": False, "unified_diff": None},
            "test_plan": {"test_framework": "vitest", "suggested_test_code": None},
            "evidence_validation": {
                "is_sufficient": True,
                "grounding_status": "VERIFIED",
                "confirmed_citations": [{"file_path": "src/android/JadxSession.ts", "start_line": 201, "end_line": 260}],
                "ungrounded_citations": [],
            },
            "patch_validation": {"is_valid": False, "error_message": "Design request"},
            "evidence": jadx_evidence,
            "node_provenance": {"understand_issue": "ai", "analyze_evidence": "ai", "root_cause": "ai", "solution": "ai"},
            "provider_info": {},
            "trace_id": "t_7590_jadx_reject",
        },
        db_session,
    )
    fa = finalized["final_analysis"]
    assert fa["affected_components"] == []
    assert fa["issue_facts"]  # reporter claims preserved
    assert fa["repository_evidence"] == jadx_evidence  # retrieved evidence record preserved


def test_affected_components_retains_relevant_ghidra_and_rejects_noise_and_absent_paths():
    issue_text = (
        "[Design] Admit Intel MCS-96 (80C196) raw-binary targets in the Ghidra lane\n"
        "domain/rawBinary.js ghidra/GhidraRawBinaryLanguage.js ghidra/GhidraProvider.js mcs96 6502"
    )
    understanding = {
        "technical_terms": ["mcs96", "MCS96:LE:16:default", "6502"],
        "suspected_components": ["src/domain/rawBinary.ts", "src/ghidra/GhidraProvider.ts"],
    }

    # Case 2: Relevant Ghidra + rawBinary evidence present alongside noisy JadxSession -> keep only relevant
    mixed_evidence = [
        {"file_path": "src/android/JadxSession.ts", "content": "export class JadxSession { close() {} }"},
        {"file_path": "src/ghidra/GhidraProvider.ts", "content": "const GHIDRA_ARCHITECTURES = { '6502': true, '8051': true };"},
        {"file_path": "src/domain/rawBinary.ts", "content": "export const BINARY_ARCHITECTURES = ['6502', '8051'];"},
    ]
    kept = filter_relevant_affected_paths(
        candidate_paths=["src/android/JadxSession.ts", "src/ghidra/GhidraProvider.ts", "src/domain/rawBinary.ts"],
        issue_text=issue_text,
        understanding=understanding,
        root_cause={"category": "feature_request", "failure_mechanism": "MCS-96 is omitted from BINARY_ARCHITECTURES and GHIDRA_ARCHITECTURES."},
        evidence=mixed_evidence,
        has_confirmed_citations=True,
    )
    assert kept == ["src/ghidra/GhidraProvider.ts", "src/domain/rawBinary.ts"]

    # Case 3: LLM explicitly states a cited path is absent from the retrieved source range -> rejected
    absent_rejected = filter_relevant_affected_paths(
        candidate_paths=["src/ghidra/GhidraRawBinaryLanguage.ts", "src/ghidra/GhidraProvider.ts"],
        issue_text=issue_text,
        understanding=understanding,
        root_cause={
            "category": "feature_request",
            "failure_mechanism": "src/ghidra/GhidraRawBinaryLanguage.ts is absent from the retrieved source snippet range, whereas GhidraProvider.ts was inspected.",
        },
        evidence=mixed_evidence + [
            {"file_path": "src/ghidra/GhidraRawBinaryLanguage.ts", "content": "export const placeholder = 1;"}
        ],
        has_confirmed_citations=True,
    )
    assert "src/ghidra/GhidraRawBinaryLanguage.ts" not in absent_rejected
    assert "src/ghidra/GhidraProvider.ts" in absent_rejected

    # Case 4: Unavailable evidence -> empty affected components
    assert filter_relevant_affected_paths(
        candidate_paths=[],
        issue_text=issue_text,
        understanding=understanding,
        root_cause={"category": "feature_request", "failure_mechanism": "Implementation files unavailable."},
        evidence=[],
        has_confirmed_citations=False,
    ) == []

    # Case 5: Valid component cited even when not in initial retrieval pool (empty evidence in unit state) is NOT stripped without missing-ctx claim
    assert filter_relevant_affected_paths(
        candidate_paths=["src/ghidra/GhidraProvider.ts"],
        issue_text=issue_text,
        understanding=understanding,
        root_cause={"category": "bug", "failure_mechanism": "Null guard missing in GhidraProvider."},
        evidence=[],
        has_confirmed_citations=True,
    ) == ["src/ghidra/GhidraProvider.ts"]
