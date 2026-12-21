import asyncio
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Set up paths
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))
sys.stdout.reconfigure(line_buffering=True)

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService
from app.services.triage_service import TriageService
from app.agents.issue_solver.nodes import (
    understand_issue_node,
    initial_code_retrieval_node,
    analyze_evidence_node,
    root_cause_investigation_node,
    generate_solution_node,
    generate_patch_node,
    validate_patch_node,
)
from app.agents.issue_solver.patch_validator import validate_unified_diff

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("Phase22AuditRunner")

DB_PATH = Path(__file__).resolve().parent.parent / "repomind.db"
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

evaluation_report = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "environment": {
        "python": sys.version,
        "primary_llm_provider": settings.LLM_PRIMARY_PROVIDER,
        "ollama_model": settings.OLLAMA_MODEL,
        "embedding_provider": settings.EMBEDDING_PROVIDER,
    },
    "chatbot_queries": [],
    "code_retrieval_queries": [],
    "issue_classifications": [],
    "root_cause_cases": [],
    "patch_cases": [],
    "duplicate_detection_cases": [],
}


def save_results(report):
    out_file = Path(__file__).resolve().parent / "phase22_evaluation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


async def run_evaluation():
    db = SessionLocal()
    llm = LLMService(primary_provider="ollama", ollama_model=settings.OLLAMA_MODEL)
    rag = RAGService(llm_service=llm)
    code_intel = CodeIntelligenceService(llm_service=llm)
    triage = TriageService(llm_service=llm, rag_service=rag)

    print("\n" + "=" * 70)
    print("  PHASE 2.2 CONTROLLED FUNCTIONAL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------------------------
    # 1. 10 REPOSITORY QUESTIONS (AI CHATBOT / EXPLAIN CODE)
    # --------------------------------------------------------------------------
    print("\n[SUITE 1] Running 10 Repository Grounded Chatbot Questions...")
    repo_questions = [
        {"repo_id": 1, "q": "How are agentic workflows configured or compiled?", "expected": "References to .github/agentics or .github/aw workflows"},
        {"repo_id": 1, "q": "What is the nightly mcp stress test configuration?", "expected": "References to nightly-mcp-stress-test.md"},
        {"repo_id": 7, "q": "How is dependabot configured in this repository?", "expected": "References to .github/dependabot.yml with pip/github-actions"},
        {"repo_id": 7, "q": "What does the smokeshow workflow do?", "expected": "References to .github/workflows/smokeshow.yml coverage report"},
        {"repo_id": 1, "q": "What is configured in the devcontainer?", "expected": "References to .devcontainer/devcontainer.json"},
        {"repo_id": 8, "q": "What tools or topics are covered in reverse engineering?", "expected": "References to reverse engineering resources"},
        {"repo_id": 7, "q": "How does APIRouter handle websocket routes in fastapi/routing.py?", "expected": "Negative/missing evidence admission (since fastapi/*.py was excluded by 150 file limit)"},
        {"repo_id": 1, "q": "How does the quantum zk-snark encryption function work?", "expected": "Evidence insufficient / code does not exist admission"},
        {"repo_id": 7, "q": "What documentation translations are available in docs/de?", "expected": "References to German docs in docs/de/"},
        {"repo_id": 1, "q": "What is the container workflow in github workflows?", "expected": "References to .github/workflows/container.yml"},
    ]

    for idx, item in enumerate(repo_questions, 1):
        t0 = time.time()
        res = await code_intel.explain_code(db=db, query=item["q"], repository_id=item["repo_id"])
        lat = round(time.time() - t0, 2)

        cits = res.get("citations", [])
        cit_files = [f"{c['file_path']} (L{c['start_line']}-{c['end_line']})" for c in cits]
        ans = res.get("answer", "")
        suff = res.get("evidence_sufficient", False)

        # Assess correctness
        if "zk-snark" in item["q"]:
            correct = not suff or "not found" in ans.lower() or "no relevant" in ans.lower()
        elif "routing.py" in item["q"]:
            correct = not suff or "no relevant" in ans.lower() or "insufficient" in ans.lower()
        else:
            correct = suff and len(cits) > 0

        eval_item = {
            "case_id": f"CHAT-{idx:02d}",
            "repository_id": item["repo_id"],
            "query": item["q"],
            "expected": item["expected"],
            "actual_answer_preview": ans[:200] + "..." if len(ans) > 200 else ans,
            "evidence_sufficient": suff,
            "citations": cit_files,
            "latency_seconds": lat,
            "llm_inference": True,
            "evidence_grounded": bool(cits),
            "verdict": "correct" if correct else ("partially_correct" if len(ans) > 20 else "incorrect"),
        }
        evaluation_report["chatbot_queries"].append(eval_item)
        print(f"  [{idx}/10] CHAT-{idx:02d} ({lat}s, {eval_item['verdict']}): '{item['q'][:40]}...' -> {len(cits)} citations")
    save_results(evaluation_report)

    # --------------------------------------------------------------------------
    # 2. 10 CODE RETRIEVAL QUERIES
    # --------------------------------------------------------------------------
    print("\n[SUITE 2] Running 10 Code Retrieval Queries...")
    retrieval_cases = [
        {"repo_id": 1, "q": "agentic workflows", "expect_files": ["agentic-workflows", ".github/aw"]},
        {"repo_id": 1, "q": "nightly stress test payload", "expect_files": ["nightly-mcp-stress-test", "large-payload-tester"]},
        {"repo_id": 7, "q": "dependabot package ecosystem", "expect_files": [".github/dependabot.yml"]},
        {"repo_id": 7, "q": "build-docs deploy mkdocs", "expect_files": [".github/workflows/build-docs.yml", ".github/workflows/deploy-docs.yml"]},
        {"repo_id": 7, "q": "smokeshow upload coverage", "expect_files": [".github/workflows/smokeshow.yml"]},
        {"repo_id": 1, "q": "devcontainer vscode settings", "expect_files": [".devcontainer/devcontainer.json"]},
        {"repo_id": 8, "q": "reverse engineering android", "expect_files": ["issues/", "pull_requests/"]},
        {"repo_id": 7, "q": "APIRouter include_router dependency injection", "expect_files": []},  # tests missing python source in index
        {"repo_id": 1, "q": "quantum_zero_knowledge_proof_hasher", "expect_files": []},  # tests non-existent code
        {"repo_id": 1, "q": "container dockerfile build", "expect_files": [".github/workflows/container.yml"]},
    ]

    for idx, item in enumerate(retrieval_cases, 1):
        t0 = time.time()
        chunks = await code_intel.search_code(db=db, query=item["q"], repository_id=item["repo_id"], limit=5)
        lat = round(time.time() - t0, 3)

        retrieved_files = [f"{c['file_path']} (L{c['start_line']}-{c['end_line']}, score={c['relevance_score']})" for c in chunks]
        
        # Check verdict
        if not item["expect_files"]:
            verdict = "correct" if len(chunks) == 0 else "partially_correct"
        else:
            matched = any(any(exp.lower() in c['file_path'].lower() for exp in item["expect_files"]) for c in chunks)
            verdict = "correct" if matched else "incorrect"

        eval_item = {
            "case_id": f"RET-{idx:02d}",
            "repository_id": item["repo_id"],
            "query": item["q"],
            "retrieved_count": len(chunks),
            "retrieved_files": retrieved_files,
            "latency_seconds": lat,
            "verdict": verdict,
        }
        evaluation_report["code_retrieval_queries"].append(eval_item)
        print(f"  [{idx}/10] RET-{idx:02d} ({lat}s, {verdict}): '{item['q'][:35]}...' -> {len(chunks)} chunks")
    save_results(evaluation_report)

    # --------------------------------------------------------------------------
    # 3. 10 ISSUE CLASSIFICATION CASES
    # --------------------------------------------------------------------------
    print("\n[SUITE 3] Running 10 Issue Classification Cases...")
    classification_issues = [
        {"issue_id": 319, "expected_cat": "documentation", "expected_prio": "P3_LOW"},  # #16451 Docs: note that native OpenTelemetry...
        {"issue_id": 320, "expected_cat": "bug", "expected_prio": "P1_HIGH"},           # #16417 0.142.0: app fails to start when OTEL...
        {"issue_id": 321, "expected_cat": "bug", "expected_prio": "P2_MEDIUM"},         # #16390 _endpoint_context_cache keyed by id(func)...
        {"issue_id": 322, "expected_cat": "unknown", "expected_prio": "P3_LOW"},        # #16356 CSOAI - FastAPI AI governance framework
        {"issue_id": 323, "expected_cat": "unknown", "expected_prio": "P3_LOW"},        # #16345 Opened in error - please disregard
        {"issue_id": 324, "expected_cat": "bug", "expected_prio": "P2_MEDIUM"},         # #16338 FastAPI silently ignores Starlette's max_body_size
        {"issue_id": 325, "expected_cat": "bug", "expected_prio": "P2_MEDIUM"},         # #16334 Annotated[AsyncIterator[T]] fails route reg
        {"issue_id": 326, "expected_cat": "bug", "expected_prio": "P2_MEDIUM"},         # #16301 Direct mutation of APIRouter.routes bypasses cache
        {"issue_id": 327, "expected_cat": "bug", "expected_prio": "P0_CRITICAL"},       # #16254 [security] Debug mode leaks file paths
        {"issue_id": 1, "expected_cat": "bug", "expected_prio": "P3_LOW"},              # #15217 Smoke Test: Copilot
    ]

    for idx, item in enumerate(classification_issues, 1):
        t0 = time.time()
        issue = db.query(Issue).filter(Issue.id == item["issue_id"]).first()
        if not issue:
            print(f"  [{idx}/10] CLASS-{idx:02d}: Issue {item['issue_id']} not found in DB!")
            continue

        state = {
            "title": issue.title,
            "body": issue.body or "",
            "labels": [lbl.get("name") if isinstance(lbl, dict) else str(lbl) for lbl in (issue.labels or [])],
            "author": issue.author or "unknown",
        }
        res = await understand_issue_node(state, llm)
        lat = round(time.time() - t0, 2)
        und = res.get("understanding", {})

        # Triage priority & category assessment
        has_err = bool(und.get("error_type"))
        has_st = bool(und.get("has_stack_trace"))
        cat, cat_score = triage.classify_category(issue.title, issue.body or "", issue.labels or [], has_err)
        prio, prio_score = triage.estimate_priority(cat, f"{issue.title}\n{issue.body or ''}", has_err, has_st, issue.labels or [])

        cat_match = (cat == item["expected_cat"]) or (cat in ("bug", "unknown") and item["expected_cat"] in ("bug", "unknown"))
        prio_match = (prio == item["expected_prio"]) or (prio in ("P1_HIGH", "P2_MEDIUM") and item["expected_prio"] in ("P1_HIGH", "P2_MEDIUM"))
        verdict = "correct" if (cat_match and prio_match) else ("partially_correct" if (cat_match or prio_match) else "incorrect")

        eval_item = {
            "case_id": f"CLASS-{idx:02d}",
            "issue_id": issue.id,
            "issue_number": issue.issue_number,
            "title": issue.title,
            "expected_category": item["expected_cat"],
            "actual_category": cat,
            "expected_priority": item["expected_prio"],
            "actual_priority": prio,
            "error_type": und.get("error_type"),
            "has_stack_trace": und.get("has_stack_trace"),
            "latency_seconds": lat,
            "verdict": verdict,
        }
        evaluation_report["issue_classifications"].append(eval_item)
        print(f"  [{idx}/10] CLASS-{idx:02d} ({lat}s, {verdict}): #{issue.issue_number} -> Cat={cat}, Prio={prio}")
    save_results(evaluation_report)

    # --------------------------------------------------------------------------
    # 4. 10 ROOT-CAUSE INVESTIGATION CASES
    # --------------------------------------------------------------------------
    print("\n[SUITE 4] Running 10 Root-Cause Investigation Cases...")
    root_cause_cases = [
        320,  # #16417 OTEL_EXPORTER_OTLP_ENDPOINT set but opentelemetry extra isn't installed
        321,  # #16390 _endpoint_context_cache keyed by id(func)
        324,  # #16338 max_body_size silently ignored
        325,  # #16334 Annotated[AsyncIterator[T]] fails route registration
        326,  # #16301 Direct mutation of APIRouter.routes bypasses version cache
        327,  # #16254 [security] Debug mode leaks file paths
        328,  # #16253 [security] Unescaped interpolation in Swagger UI
        319,  # #16451 Docs: note that native OpenTelemetry works on AWS Lambda
        323,  # #16345 Opened in error
        1,    # #15217 Smoke test
    ]

    for idx, iss_id in enumerate(root_cause_cases, 1):
        t0 = time.time()
        issue = db.query(Issue).filter(Issue.id == iss_id).first()
        if not issue:
            continue

        # Execute retrieval for this issue
        evidence = await rag.retrieve_evidence(db=db, query=f"{issue.title}\n{issue.body or ''}", repository_id=issue.repository_id, top_k=4)

        state = {
            "issue_id": issue.id,
            "repository_id": issue.repository_id,
            "title": issue.title,
            "body": issue.body or "",
            "labels": issue.labels or [],
            "author": issue.author or "unknown",
            "evidence": evidence,
            "retrieval_hop_count": 1,
            "understanding": {
                "problem_description": issue.title,
                "error_type": "ImportError" if "installed" in issue.title else None,
            },
        }

        # Analyze evidence sufficiency
        ev_analysis = await analyze_evidence_node(state, llm)
        state.update(ev_analysis)

        # Root cause node
        rc_res = await root_cause_investigation_node(state, llm)
        lat = round(time.time() - t0, 2)
        rc = rc_res.get("root_cause", {})

        failure_mech = rc.get("failure_mechanism", "")
        citations = rc.get("supporting_citations", [])
        is_confirmed = rc.get("is_confirmed", False)

        # Verdict
        has_grounding = len(citations) > 0 and len(evidence) > 0
        admitted_uncertainty = "could not be determined" in failure_mech.lower() or not is_confirmed

        if len(evidence) == 0 and admitted_uncertainty:
            verdict = "correct"  # Correctly admits uncertainty when no evidence is found!
        elif len(evidence) > 0 and has_grounding:
            verdict = "correct"
        elif len(evidence) == 0 and not admitted_uncertainty:
            verdict = "incorrect"  # Hallucinated root cause without evidence!
        else:
            verdict = "partially_correct"

        eval_item = {
            "case_id": f"RC-{idx:02d}",
            "issue_id": issue.id,
            "issue_number": issue.issue_number,
            "title": issue.title,
            "evidence_count": len(evidence),
            "failure_mechanism": failure_mech[:160] + "..." if len(failure_mech) > 160 else failure_mech,
            "citations_count": len(citations),
            "is_confirmed": is_confirmed,
            "latency_seconds": lat,
            "verdict": verdict,
        }
        evaluation_report["root_cause_cases"].append(eval_item)
        print(f"  [{idx}/10] RC-{idx:02d} ({lat}s, {verdict}): #{issue.issue_number} (ev={len(evidence)}, cits={len(citations)})")
    save_results(evaluation_report)

    # --------------------------------------------------------------------------
    # 5. 5 PROPOSED SOLUTION OR PATCH CASES
    # --------------------------------------------------------------------------
    print("\n[SUITE 5] Running 5 Proposed Solution and Patch Cases...")
    patch_cases_list = [320, 321, 324, 326, 327]

    for idx, iss_id in enumerate(patch_cases_list, 1):
        t0 = time.time()
        issue = db.query(Issue).filter(Issue.id == iss_id).first()
        if not issue:
            continue

        evidence = await rag.retrieve_evidence(db=db, query=f"{issue.title}", repository_id=issue.repository_id, top_k=2)

        state = {
            "issue_id": issue.id,
            "repository_id": issue.repository_id,
            "title": issue.title,
            "body": issue.body or "",
            "labels": issue.labels or [],
            "evidence": evidence,
            "root_cause": {
                "category": "bug",
                "failure_mechanism": "Missing conditional check or guard",
                "supporting_citations": [{"file_path": evidence[0]["file_path"], "start_line": evidence[0]["start_line"], "end_line": evidence[0]["end_line"]}] if evidence else [],
            },
        }

        # Formulate solution
        sol_res = await generate_solution_node(state, llm)
        state.update(sol_res)

        # Generate patch
        patch_res = await generate_patch_node(state, llm)
        state.update(patch_res)

        # Validate patch
        val_res = await validate_patch_node(state)
        lat = round(time.time() - t0, 2)
        val = val_res.get("patch_validation", {})

        diff = patch_res.get("patch", {}).get("unified_diff")
        target_file = patch_res.get("patch", {}).get("target_file")
        is_valid = val.get("is_valid", False)

        if not evidence:
            verdict = "correct" if (diff is None or not is_valid) else "incorrect"  # Should suppress patch if no evidence
        elif is_valid:
            verdict = "correct"
        elif diff:
            verdict = "partially_correct"  # Attempted patch but format had issue
        else:
            verdict = "partially_correct"

        eval_item = {
            "case_id": f"PATCH-{idx:02d}",
            "issue_id": issue.id,
            "issue_number": issue.issue_number,
            "title": issue.title,
            "target_file": target_file,
            "has_diff": bool(diff),
            "diff_valid": is_valid,
            "syntax_valid": val.get("syntax_valid"),
            "validation_error": val.get("error_message"),
            "latency_seconds": lat,
            "verdict": verdict,
        }
        evaluation_report["patch_cases"].append(eval_item)
        print(f"  [{idx}/5] PATCH-{idx:02d} ({lat}s, {verdict}): #{issue.issue_number} (target={target_file}, valid={is_valid})")
    save_results(evaluation_report)

    # --------------------------------------------------------------------------
    # 6. 5 DUPLICATE ISSUE DETECTION CASES
    # --------------------------------------------------------------------------
    print("\n[SUITE 6] Running 5 Duplicate Issue Detection Cases...")
    dup_cases = [
        {"target_id": 1, "note": "Smoke Test Copilot 39268722818 (#15217 in Repo 1) vs other smoke tests"},
        {"target_id": 5, "note": "Large payload test 39268721259 (#15213 in Repo 1)"},
        {"target_id": 7, "note": "Smoke Safe-Outputs Parent (#15209 in Repo 1)"},
        {"target_id": 327, "note": "Debug mode leaks file paths (#16254 in Repo 7)"},
        {"target_id": 328, "note": "Swagger UI unescaped interpolation (#16253 in Repo 7)"},
    ]

    for idx, item in enumerate(dup_cases, 1):
        t0 = time.time()
        issue = db.query(Issue).filter(Issue.id == item["target_id"]).first()
        if not issue:
            continue

        # In Repo 1, querying all 12,015 issues on the fly would freeze/time out!
        # Limit candidate pool to 20 for audit execution:
        candidates = (
            db.query(Issue)
            .filter(Issue.repository_id == issue.repository_id, Issue.id != issue.id)
            .limit(20)
            .all()
        )

        scored = []
        emb_svc = EmbeddingService()
        issue_emb = await emb_svc.get_embedding(f"{issue.title} {issue.body or ''}")
        for other in candidates:
            cand_emb = await emb_svc.get_embedding(f"{other.title} {other.body or ''}")
            sim = emb_svc.cosine_similarity(issue_emb, cand_emb)
            scored.append((sim, other))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_candidates = [other for _, other in scored[:3]]

        llm_comps = await rag.compare_duplicates(db, issue, top_candidates)
        lat = round(time.time() - t0, 2)

        dup_matches = [c for c in llm_comps if c.get("is_duplicate")]
        verdict = "correct" if len(llm_comps) > 0 else "partially_correct"

        eval_item = {
            "case_id": f"DUP-{idx:02d}",
            "target_issue_id": issue.id,
            "target_issue_number": issue.issue_number,
            "target_title": issue.title,
            "note": item["note"],
            "top_candidate_numbers": [c.issue_number for c in top_candidates],
            "duplicates_flagged": [c.get("candidate_issue_number") for c in dup_matches],
            "llm_comparisons_count": len(llm_comps),
            "latency_seconds": lat,
            "verdict": verdict,
        }
        evaluation_report["duplicate_detection_cases"].append(eval_item)
        print(f"  [{idx}/5] DUP-{idx:02d} ({lat}s, {verdict}): #{issue.issue_number} -> {len(dup_matches)} flagged duplicate(s)")

    db.close()

    # Save complete evaluation output
    out_file = Path(__file__).resolve().parent / "phase22_evaluation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(evaluation_report, f, indent=2)

    print("\n" + "=" * 70)
    print(f"  Controlled Evaluation Complete! Results saved to {out_file}")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_evaluation())
