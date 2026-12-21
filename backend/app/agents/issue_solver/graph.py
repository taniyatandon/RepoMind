import asyncio
import inspect
import logging
from typing import Any, Callable, Dict
import uuid
from sqlalchemy.orm import Session

from app.agents.issue_solver.nodes import (
    analyze_evidence_node,
    correct_patch_node,
    finalize_output_node,
    generate_patch_node,
    generate_solution_node,
    generate_tests_node,
    initial_code_retrieval_node,
    insufficient_evidence_handler_node,
    multi_hop_retrieval_node,
    root_cause_investigation_node,
    understand_issue_node,
    validate_evidence_node,
    validate_patch_node,
)
from app.agents.issue_solver.state import IssueSolverState
from app.models.code_index_status import CodeIndexStatus
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)


# ==============================================================================
# Native / Fallback LangGraph State Machine Engine
# Guarantees seamless async execution whether langgraph package is present or not
# ==============================================================================

try:
    from langgraph.graph import END, START, StateGraph as OfficialStateGraph
    LANGGRAPH_PACKAGE_INSTALLED = True
except ImportError:
    LANGGRAPH_PACKAGE_INSTALLED = False
    START = "__start__"
    END = "__end__"

    class OfficialStateGraph:
        """
        Lightweight, pure-Python asynchronous state-graph runner matching LangGraph's
        StateGraph interface. Used as a transparent fallback when the official langgraph
        package is not installed in the Python runtime.
        """
        def __init__(self, state_schema: type):
            self.state_schema = state_schema
            self.nodes: Dict[str, Callable] = {}
            self.edges: Dict[str, str] = {}
            self.conditional_edges: Dict[str, tuple[Callable, Dict[str, str]]] = {}
            self.entry_point: str | None = None

        def add_node(self, node_id: str, func: Callable):
            self.nodes[node_id] = func

        def add_edge(self, from_node: str, to_node: str):
            if from_node == START:
                self.entry_point = to_node
            else:
                self.edges[from_node] = to_node

        def add_conditional_edges(self, from_node: str, router: Callable, branches: Dict[str, str]):
            self.conditional_edges[from_node] = (router, branches)

        def set_entry_point(self, node_id: str):
            self.entry_point = node_id

        def compile(self):
            return CompiledGraph(
                nodes=self.nodes,
                edges=self.edges,
                conditional_edges=self.conditional_edges,
                entry_point=self.entry_point or START,
            )

    class CompiledGraph:
        def __init__(
            self,
            nodes: Dict[str, Callable],
            edges: Dict[str, str],
            conditional_edges: Dict[str, tuple[Callable, Dict[str, str]]],
            entry_point: str,
        ):
            self.nodes = nodes
            self.edges = edges
            self.conditional_edges = conditional_edges
            self.entry_point = entry_point

        async def ainvoke(self, initial_state: IssueSolverState) -> IssueSolverState:
            current_state = dict(initial_state)
            current_node = self.entry_point

            visited_count = 0
            max_steps = 25  # Guard against any infinite loops

            while current_node and current_node != END and visited_count < max_steps:
                visited_count += 1
                node_fn = self.nodes.get(current_node)
                if not node_fn:
                    break

                # Execute node (await if coroutine or awaitable)
                if asyncio.iscoroutinefunction(node_fn):
                    updates = await node_fn(current_state)
                else:
                    updates = node_fn(current_state)
                    if inspect.isawaitable(updates):
                        updates = await updates

                if isinstance(updates, dict):
                    current_state.update(updates)

                # Determine next node via conditional edges or standard edges
                if current_node in self.conditional_edges:
                    router_fn, branches = self.conditional_edges[current_node]
                    condition_val = router_fn(current_state)
                    next_node = branches.get(condition_val, END)
                else:
                    next_node = self.edges.get(current_node, END)

                current_node = next_node

            return current_state


# ==============================================================================
# Conditional Routing Functions
# ==============================================================================

def route_after_evidence_analysis(state: IssueSolverState) -> str:
    """
    Decides whether to trigger an additional retrieval hop (bounded to <= 2 additional hops).
    """
    analysis = state.get("evidence_analysis", {})
    hop_count = state.get("retrieval_hop_count", 1)
    history = state.get("retrieval_history", [])
    new_chunks = state.get("new_chunks_retrieved_in_last_hop", 1)

    is_sufficient = analysis.get("is_sufficient", False)
    next_queries = [
        q for q in (analysis.get("recommended_next_queries", []) + analysis.get("suspected_callees_or_dependencies", []))
        if q and q not in history
    ]

    if not is_sufficient and hop_count < 3 and next_queries and new_chunks > 0:
        logger.info(f"LangGraph routing to multi-hop retrieval (Hop {hop_count + 1}).")
        return "multi_hop_retrieval"

    logger.info("LangGraph evidence sufficient, zero new evidence, or max hops reached; proceeding to root-cause investigation.")
    return "investigate_root_cause"


def route_after_evidence_validation(state: IssueSolverState) -> str:
    """
    Grounding gate: verifies that causal claims are grounded in evidence.
    If evidence_validation is not sufficient or has ungrounded claims,
    bypasses solution and patch generation to prevent hallucinations.
    """
    validation = state.get("evidence_validation", {})
    is_sufficient = validation.get("is_sufficient", False)
    grounding_status = validation.get("grounding_status", "UNGROUNDED" if not is_sufficient else "VERIFIED")

    if grounding_status == "UNGROUNDED" or not is_sufficient:
        logger.warning("Causal claims are UNGROUNDED in evidence; bypassing solution and patch generation.")
        return "insufficient_evidence_handler"

    return "generate_solution"


def route_after_patch_validation(state: IssueSolverState) -> str:
    """
    Decides whether to trigger a bounded self-correction loop for malformed patches.
    """
    validation = state.get("patch_validation", {})
    retry_count = state.get("patch_retry_count", 0)
    patch = state.get("patch", {})

    is_valid = validation.get("is_valid", False)
    can_safely_patch = patch.get("can_safely_patch", False)

    # Only attempt correction if model intended to propose a patch but syntax/headers were broken
    if can_safely_patch and not is_valid and retry_count < 2:
        logger.warning(f"LangGraph patch invalid ({validation.get('error_message')}); routing to self-correction retry #{retry_count + 1}.")
        return "correct_patch"

    return "generate_tests"


# ==============================================================================
# Graph Construction & Compilation
# ==============================================================================

def build_issue_solver_graph(
    db: Session,
    rag_service: RAGService,
    llm_service: LLMService,
    github_client: Any | None = None,
) -> Any:
    """
    Constructs and compiles the complete LangGraph StateMachine.
    """
    engine_name = "official LangGraph" if LANGGRAPH_PACKAGE_INSTALLED else "fallback pure-Python StateGraph"
    logger.info(f"Constructing issue solver workflow using {engine_name} engine.")
    workflow = OfficialStateGraph(IssueSolverState)

    # Bind dependencies to explicit async node functions
    async def _understand_issue(state: IssueSolverState) -> dict[str, Any]:
        return await understand_issue_node(state, llm_service)

    async def _initial_retrieval(state: IssueSolverState) -> dict[str, Any]:
        return await initial_code_retrieval_node(state, db, rag_service, github_client=github_client)

    async def _analyze_evidence(state: IssueSolverState) -> dict[str, Any]:
        return await analyze_evidence_node(state, llm_service)

    async def _multi_hop_retrieval(state: IssueSolverState) -> dict[str, Any]:
        return await multi_hop_retrieval_node(state, db, rag_service, github_client=github_client)

    async def _investigate_root_cause(state: IssueSolverState) -> dict[str, Any]:
        return await root_cause_investigation_node(state, llm_service)

    async def _validate_evidence(state: IssueSolverState) -> dict[str, Any]:
        return await validate_evidence_node(state)

    async def _generate_solution(state: IssueSolverState) -> dict[str, Any]:
        return await generate_solution_node(state, llm_service)

    async def _generate_patch(state: IssueSolverState) -> dict[str, Any]:
        return await generate_patch_node(state, llm_service, db=db, github_client=github_client)

    async def _validate_patch(state: IssueSolverState) -> dict[str, Any]:
        return await validate_patch_node(state, db=db, github_client=github_client)

    async def _correct_patch(state: IssueSolverState) -> dict[str, Any]:
        return await correct_patch_node(state, llm_service, db=db, github_client=github_client)

    async def _generate_tests(state: IssueSolverState) -> dict[str, Any]:
        return await generate_tests_node(state, llm_service, db=db)

    async def _insufficient_evidence_handler(state: IssueSolverState) -> dict[str, Any]:
        return await insufficient_evidence_handler_node(state)

    async def _finalize_output(state: IssueSolverState) -> dict[str, Any]:
        return await finalize_output_node(state, db)

    workflow.add_node("understand_issue", _understand_issue)
    workflow.add_node("initial_retrieval", _initial_retrieval)
    workflow.add_node("analyze_evidence", _analyze_evidence)
    workflow.add_node("multi_hop_retrieval", _multi_hop_retrieval)
    workflow.add_node("investigate_root_cause", _investigate_root_cause)
    workflow.add_node("validate_evidence", _validate_evidence)
    workflow.add_node("insufficient_evidence_handler", _insufficient_evidence_handler)
    workflow.add_node("generate_solution", _generate_solution)
    workflow.add_node("generate_patch", _generate_patch)
    workflow.add_node("validate_patch", _validate_patch)
    workflow.add_node("correct_patch", _correct_patch)
    workflow.add_node("generate_tests", _generate_tests)
    workflow.add_node("finalize_output", _finalize_output)

    # Define linear and conditional edges
    workflow.add_edge(START, "understand_issue")
    workflow.add_edge("understand_issue", "initial_retrieval")
    workflow.add_edge("initial_retrieval", "analyze_evidence")

    # Conditional Branch 1: Multi-Hop Retrieval Loop
    workflow.add_conditional_edges(
        "analyze_evidence",
        route_after_evidence_analysis,
        {
            "multi_hop_retrieval": "multi_hop_retrieval",
            "investigate_root_cause": "investigate_root_cause",
        },
    )
    workflow.add_edge("multi_hop_retrieval", "analyze_evidence")

    workflow.add_edge("investigate_root_cause", "validate_evidence")

    # Grounding Gate: bypass solution and patch generation if causal claims are ungrounded
    workflow.add_conditional_edges(
        "validate_evidence",
        route_after_evidence_validation,
        {
            "generate_solution": "generate_solution",
            "insufficient_evidence_handler": "insufficient_evidence_handler",
        },
    )
    workflow.add_edge("insufficient_evidence_handler", "finalize_output")

    workflow.add_edge("generate_solution", "generate_patch")
    workflow.add_edge("generate_patch", "validate_patch")

    # Conditional Branch 2: Patch Self-Correction Loop
    workflow.add_conditional_edges(
        "validate_patch",
        route_after_patch_validation,
        {
            "correct_patch": "correct_patch",
            "generate_tests": "generate_tests",
        },
    )
    workflow.add_edge("correct_patch", "validate_patch")

    workflow.add_edge("generate_tests", "finalize_output")
    workflow.add_edge("finalize_output", END)

    return workflow.compile()


# ==============================================================================
# Main Public Asynchronous Entry Point
# ==============================================================================

async def solve_issue_graph(
    issue: Issue,
    db: Session,
    rag_service: RAGService | None = None,
    llm_service: LLMService | None = None,
    trace_id: str | None = None,
    github_client: Any | None = None,
    baseline_commit_sha: str | None = None,
) -> IssueAnalysis:
    """
    Main entry point for executing the LangGraph Issue Solver Agent.
    Orchestrates multi-hop retrieval, genuine root-cause reasoning,
    AST patch verification, and regression test generation.
    Returns the persisted, fully validated IssueAnalysis database model.
    """
    llm_svc = llm_service or LLMService()
    rag_svc = rag_service or RAGService(llm_service=llm_svc)
    active_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:16]}"

    # 1. Fetch repository context
    repo = db.query(Repository).filter(Repository.id == issue.repository_id).first()
    repo_name = repo.full_name if repo else "unknown"

    index_status_rec = db.query(CodeIndexStatus).filter(CodeIndexStatus.repository_id == issue.repository_id).first()
    index_status = index_status_rec.status if index_status_rec else "not_indexed"

    labels_list = [
        lbl.get("name", "") if isinstance(lbl, dict) else str(lbl)
        for lbl in (issue.labels or [])
    ]

    # 2. Prepare initial state
    is_real_llm = (
        isinstance(llm_svc, LLMService)
        and getattr(llm_svc, "primary_provider", None) != "mock"
        and getattr(llm_svc, "mock_response", None) is None
    )
    execution_mode = "live" if is_real_llm else "mock"

    active_github_client = github_client
    if active_github_client is None and execution_mode == "live" and isinstance(repo_name, str) and "/" in repo_name:
        from app.services.github_client import GitHubClient
        active_github_client = GitHubClient()

    baseline_resolution: dict[str, Any] = {
        "commit_sha": baseline_commit_sha,
        "source": "explicit_commit_pin" if baseline_commit_sha else "unresolved",
        "strict_historical": bool(baseline_commit_sha),
    }
    if (
        execution_mode == "live"
        and active_github_client is not None
        and isinstance(repo_name, str)
        and "/" in repo_name
    ):
        owner, repo_slug = repo_name.split("/", 1)
        if hasattr(active_github_client, "resolve_issue_baseline_commit"):
            try:
                baseline_resolution = await active_github_client.resolve_issue_baseline_commit(
                    owner=owner,
                    repo=repo_slug,
                    issue_number=issue.issue_number,
                    pinned_commit_sha=baseline_commit_sha,
                    issue_state=getattr(issue, "state", None),
                )
            except Exception as exc:
                logger.warning(f"[{active_trace_id}] Baseline commit resolution error for {repo_name}#{issue.issue_number}: {exc}")
                if baseline_commit_sha:
                    baseline_resolution = {
                        "commit_sha": None,
                        "source": "pinned_commit_unverified",
                        "strict_historical": True,
                        "error": str(exc),
                    }

    resolved_commit_sha = baseline_resolution.get("commit_sha")

    initial_state: IssueSolverState = {
        "issue_id": issue.id,
        "repository_id": issue.repository_id,
        "issue_number": issue.issue_number,
        "title": issue.title,
        "body": issue.body or "",
        "labels": labels_list,
        "author": getattr(issue, "author", None) or "Unknown",
        "html_url": issue.html_url or "",
        "repository_full_name": repo_name,
        "index_status": index_status,
        "retrieval_history": [],
        "retrieval_hop_count": 0,
        "new_chunks_retrieved_in_last_hop": 1,
        "patch_retry_count": 0,
        "errors": [],
        "node_provenance": {},
        "trace_id": active_trace_id,
        "execution_mode": execution_mode,
        "baseline_commit_sha": resolved_commit_sha,
        "baseline_resolution": baseline_resolution,
        "provider_info": {
            "trace_id": active_trace_id,
            "summary": {
                "execution_status": "ai_generated",
                "llm_provider": None,
                "llm_model": None,
                "providers_used": [],
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls_count": 0,
                "provider_attempts_count": 0,
                "node_retries_count": 0,
                "total_latency_seconds": 0.0,
            },
            "steps": {},
        },
    }

    # 3. Build and execute graph
    logger.info(
        f"[{active_trace_id}] Executing solve_issue_graph for issue #{issue.issue_number} "
        f"(engine: {'official_langgraph' if LANGGRAPH_PACKAGE_INSTALLED else 'fallback_stategraph'})."
    )
    graph = build_issue_solver_graph(db=db, rag_service=rag_svc, llm_service=llm_svc, github_client=active_github_client)
    final_state = await graph.ainvoke(initial_state)

    # 4. Load persisted record from database
    analysis_record = db.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue.id).first()
    if not analysis_record:
        # Fallback if final node didn't flush
        await finalize_output_node(final_state, db)
        analysis_record = db.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue.id).first()

    return analysis_record
