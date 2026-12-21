import copy
from datetime import datetime, timezone
import json
import logging
import re
import time
from typing import Any
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.agents.issue_solver.patch_validator import (
    TargetFileBaseline,
    compile_edits_to_unified_diff,
    normalize_unified_diff_newlines,
    reconstruct_target_file_baseline,
    split_multi_file_diff,
    validate_unified_diff,
)
from app.agents.issue_solver.symbol_verifier import (
    build_repository_symbol_index,
    verify_generated_python_test,
    verify_test_against_issue_duplication,
    verify_test_relevance_to_issue,
    evidence_covers_issue_targets,
    diagnosis_reports_missing_context,
    filter_relevant_affected_paths,
    verify_text_symbol_references,
)
from app.agents.issue_solver.prompts import (
    EVIDENCE_ANALYSIS_SYSTEM,
    EVIDENCE_ANALYSIS_TEMPLATE,
    ISSUE_UNDERSTANDING_SYSTEM,
    ISSUE_UNDERSTANDING_TEMPLATE,
    PATCH_CORRECTION_TEMPLATE,
    PATCH_GENERATION_SYSTEM,
    PATCH_GENERATION_TEMPLATE,
    ROOT_CAUSE_SYSTEM,
    ROOT_CAUSE_TEMPLATE,
    SOLUTION_PLAN_SYSTEM,
    SOLUTION_PLAN_TEMPLATE,
    VERIFICATION_TEST_SYSTEM,
    VERIFICATION_TEST_TEMPLATE,
)
from app.agents.issue_solver.schemas import (
    CodeCitation,
    EvidenceAnalysisResult,
    GraphInvestigationResult,
    IssueUnderstanding,
    PatchProposal,
    PatchValidationResult,
    RootCauseAnalysis,
    SolutionPlan,
    VerificationTestPlan,
)
from app.agents.issue_solver.state import IssueSolverState
from app.models.action_recommendation import ActionRecommendation
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.services.github_client import GitHubClient
from app.services.llm_service import (
    LLMService,
    LLMServiceError,
    categorize_and_sanitize_error,
    extract_json_from_text,
    sanitize_error_message,
)
from app.services.rag_service import RAGService, deduplicate_evidence_chunks, evidence_priority_key
from app.services.triage_service import TriageService

logger = logging.getLogger(__name__)


def record_workflow_step(
    provider_info: dict[str, Any],
    step_name: str,
    status: str,
    step_attempts: list[dict[str, Any]] | None = None,
    final_resp: Any | None = None,
    error: str | None = None,
    error_category: str | None = None,
) -> dict[str, Any]:
    """
    Records an executed or skipped workflow step in the provider_info structure.
    Mutates and returns provider_info with detailed step provenance, wall-clock latency,
    and provider attempt latencies.
    """
    if "steps" not in provider_info:
        provider_info["steps"] = {}

    attempts = list(step_attempts or [])

    if final_resp and not attempts:
        prov_attempts = [
            a.model_dump() if hasattr(a, "model_dump") else a
            for a in getattr(final_resp, "attempts", [])
        ]
        attempts = [{
            "node_attempt": 1,
            "status": status,
            "provider": getattr(final_resp, "provider", None),
            "model": getattr(final_resp, "model", None),
            "latency_seconds": getattr(final_resp, "latency_seconds", 0.0),
            "provider_failover": getattr(final_resp, "provider_failover", False),
            "fallback_used": getattr(final_resp, "fallback_used", False),
            "provider_attempts": prov_attempts,
        }]

    logical_calls = len(attempts)
    node_retries = max(0, len(attempts) - 1)

    provider_attempts_count = 0
    total_step_latency = 0.0
    total_provider_latency = 0.0
    step_prompt_tokens = 0
    step_completion_tokens = 0
    step_total_tokens = 0
    has_token_usage = False
    step_request_chars = int(getattr(final_resp, "request_chars", 0) or 0) if final_resp else 0

    for a in attempts:
        p_att = a.get("provider_attempts") or []
        p_lat = sum(float(p.get("latency_seconds") or 0.0) for p in p_att)
        total_provider_latency += p_lat

        call_lat = float(a.get("latency_seconds") or 0.0)
        # If call_lat is missing or 0 but provider attempts recorded durations, fall back to provider sum
        if call_lat == 0.0 and p_lat > 0.0:
            call_lat = p_lat
            a["latency_seconds"] = round(call_lat, 3)
        total_step_latency += call_lat

        if a.get("total_tokens") is not None or a.get("prompt_tokens") is not None:
            has_token_usage = True
            step_prompt_tokens += int(a.get("prompt_tokens") or 0)
            step_completion_tokens += int(a.get("completion_tokens") or 0)
            step_total_tokens += int(a.get("total_tokens") or (int(a.get("prompt_tokens") or 0) + int(a.get("completion_tokens") or 0)))

        provider_attempts_count += max(1, len(p_att)) if a.get("status") in ("ai_generated", "failed") else len(p_att)

    if final_resp is not None and not has_token_usage:
        fp_tok = getattr(final_resp, "prompt_tokens", None)
        fc_tok = getattr(final_resp, "completion_tokens", None)
        ft_tok = getattr(final_resp, "total_tokens", None)
        if fp_tok is not None or fc_tok is not None or ft_tok is not None:
            has_token_usage = True
            step_prompt_tokens = int(fp_tok or 0)
            step_completion_tokens = int(fc_tok or 0)
            step_total_tokens = int(ft_tok if ft_tok is not None else (step_prompt_tokens + step_completion_tokens))

    provider = getattr(final_resp, "provider", None) if final_resp else None
    model = getattr(final_resp, "model", None) if final_resp else None
    if not provider and attempts:
        for a in reversed(attempts):
            if a.get("provider"):
                provider = a.get("provider")
                model = a.get("model")
                break

    provider_failover = bool(getattr(final_resp, "provider_failover", False)) if final_resp else False
    if any(a.get("provider_failover") for a in attempts):
        provider_failover = True

    fallback_used = bool(getattr(final_resp, "fallback_used", False)) if final_resp else (status == "deterministic_fallback")
    if any(a.get("fallback_used") for a in attempts):
        fallback_used = True

    step_err = error
    step_cat = error_category
    if not step_err and attempts:
        for a in reversed(attempts):
            if a.get("error"):
                step_err = a.get("error")
                step_cat = a.get("error_category")
                break

    if step_err:
        sanitized_error, cat = categorize_and_sanitize_error(msg=step_err)
        step_cat = step_cat or cat
    else:
        sanitized_error = None
        step_cat = None

    provider_info["steps"][step_name] = {
        "status": status,
        "provider": provider,
        "model": model,
        "provider_failover": provider_failover,
        "fallback_used": fallback_used,
        "logical_calls": logical_calls,
        "provider_attempts": provider_attempts_count,
        "node_retries": node_retries,
        "latency_seconds": round(total_step_latency, 3),
        "provider_latency_seconds": round(total_provider_latency, 3),
        "prompt_tokens": step_prompt_tokens if has_token_usage else None,
        "completion_tokens": step_completion_tokens if has_token_usage else None,
        "total_tokens": step_total_tokens if has_token_usage else None,
        "request_chars": step_request_chars,
        "error": sanitized_error,
        "error_category": step_cat,
        "attempts": attempts,
    }
    return provider_info


def compile_telemetry_summary(
    provider_info: dict[str, Any] | None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """
    Compiles full execution summary across all workflow steps.
    Ensures accurate counters, mixed-provider detection, failover flags,
    and standard execution_status classification.
    """
    info = copy.deepcopy(provider_info or {})
    steps = info.get("steps", {})

    all_workflow_steps = [
        "understand_issue",
        "analyze_evidence",
        "investigate_root_cause",
        "generate_solution",
        "generate_patch",
        "correct_patch",
        "generate_tests",
    ]

    for s_name in all_workflow_steps:
        if s_name not in steps:
            steps[s_name] = {
                "status": "skipped",
                "provider": None,
                "model": None,
                "provider_failover": False,
                "fallback_used": False,
                "logical_calls": 0,
                "provider_attempts": 0,
                "node_retries": 0,
                "latency_seconds": 0.0,
                "provider_latency_seconds": 0.0,
                "error": None,
                "error_category": None,
                "attempts": [],
            }

    info["steps"] = steps

    total_logical_calls = sum(int(s.get("logical_calls", 0)) for s in steps.values())
    total_provider_attempts = sum(int(s.get("provider_attempts", 0)) for s in steps.values())
    total_node_retries = sum(int(s.get("node_retries", 0)) for s in steps.values())
    total_latency = round(sum(float(s.get("latency_seconds", 0.0)) for s in steps.values()), 3)
    total_provider_latency = round(sum(float(s.get("provider_latency_seconds", 0.0)) for s in steps.values()), 3)
    total_prompt_tokens = sum(int(s.get("prompt_tokens") or 0) for s in steps.values())
    total_completion_tokens = sum(int(s.get("completion_tokens") or 0) for s in steps.values())
    total_tokens = sum(int(s.get("total_tokens") or 0) for s in steps.values())
    total_request_chars = sum(int(s.get("request_chars") or 0) for s in steps.values())

    active_steps = [s for s in steps.values() if s.get("status") != "skipped"]

    providers_used = sorted(list({
        s["provider"] for s in active_steps
        if s.get("provider") and s.get("status") == "ai_generated"
    }))
    models_used = sorted(list({
        s["model"] for s in active_steps
        if s.get("model") and s.get("status") == "ai_generated"
    }))

    provider_failover = any(s.get("provider_failover") for s in active_steps)
    fallback_used = any(s.get("fallback_used") or s.get("status") == "deterministic_fallback" for s in active_steps)

    if len(providers_used) == 1:
        overall_provider = providers_used[0]
    elif len(providers_used) > 1:
        overall_provider = "mixed"
    else:
        overall_provider = None

    if len(models_used) == 1:
        overall_model = models_used[0]
    elif len(models_used) > 1:
        overall_model = "mixed"
    else:
        overall_model = None

    executed_steps = [s for s in steps.values() if s.get("status") not in ("skipped", None)]
    has_ai = any(s.get("status") == "ai_generated" for s in executed_steps)
    has_fallback = any(s.get("status") == "deterministic_fallback" for s in executed_steps)
    has_failed = any(s.get("status") == "failed" for s in executed_steps)

    if not executed_steps:
        execution_status = "skipped"
    elif has_ai and not has_fallback and not has_failed:
        execution_status = "ai_generated"
    elif has_ai and (has_fallback or has_failed):
        execution_status = "partial_fallback"
    elif not has_ai and has_fallback:
        execution_status = "deterministic_fallback"
    elif has_failed:
        execution_status = "failed"
    else:
        execution_status = "ai_generated"

    active_trace_id = trace_id or info.get("trace_id")

    def _artifact_provider(step_name: str) -> dict[str, Any] | None:
        step_data = steps.get(step_name)
        if not step_data or step_data.get("status") != "ai_generated" or not step_data.get("provider"):
            return None
        return {
            "provider": step_data.get("provider"),
            "model": step_data.get("model"),
            "provider_failover": bool(step_data.get("provider_failover", False)),
            "fallback_used": bool(step_data.get("fallback_used", False)),
        }

    def _artifact_attribution(step_name: str, alt_step: str | None = None) -> dict[str, Any]:
        step_data = steps.get(step_name) or (steps.get(alt_step) if alt_step else None)
        if not step_data:
            return {
                "status": "not_executed",
                "provider": None,
                "model": None,
                "provider_failover": False,
                "fallback_used": False,
                "deterministic_fallback": False,
                "error_category": None,
            }
        step_status = step_data.get("status")
        return {
            "status": step_status,
            "provider": step_data.get("provider"),
            "model": step_data.get("model"),
            "provider_failover": bool(step_data.get("provider_failover", False)),
            "fallback_used": bool(step_data.get("fallback_used", False)),
            "deterministic_fallback": step_status == "deterministic_fallback",
            "error_category": step_data.get("error_category"),
        }

    artifact_providers = {
        "evidence_analysis": _artifact_provider("analyze_evidence"),
        "diagnosis": _artifact_provider("investigate_root_cause"),
        "solution": _artifact_provider("generate_solution"),
        "patch": _artifact_provider("correct_patch") or _artifact_provider("generate_patch"),
        "verification_test": _artifact_provider("generate_tests"),
    }
    artifact_attribution = {
        "evidence_analysis": _artifact_attribution("analyze_evidence"),
        "diagnosis": _artifact_attribution("investigate_root_cause"),
        "solution": _artifact_attribution("generate_solution"),
        "patch": _artifact_attribution("correct_patch", "generate_patch"),
        "verification_test": _artifact_attribution("generate_tests"),
    }

    summary = {
        "execution_status": execution_status,
        "llm_provider": overall_provider,
        "llm_model": overall_model,
        "providers_used": providers_used,
        "provider_failover": provider_failover,
        "fallback_used": fallback_used,
        "artifact_providers": artifact_providers,
        "artifact_attribution": artifact_attribution,
        "logical_calls_count": total_logical_calls,
        "provider_attempts_count": total_provider_attempts,
        "node_retries_count": total_node_retries,
        "total_latency_seconds": total_latency,
        "total_provider_latency_seconds": total_provider_latency,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "total_request_chars": total_request_chars,
    }

    info["trace_id"] = active_trace_id
    info["summary"] = summary
    return info


def _should_attempt_json_repair_retry(exc: Exception) -> bool:
    """Only retry 1-shot JSON repair on malformed/invalid outputs, not exhausted LLMService failover."""
    return not isinstance(exc, LLMServiceError)


MAX_PROVIDER_REQUEST_CHARS = 20000
PROMPT_SAFETY_MARGIN_CHARS = 500
EFFECTIVE_MAX_REQUEST_CHARS = MAX_PROVIDER_REQUEST_CHARS - PROMPT_SAFETY_MARGIN_CHARS


def _cap_prompt_text(text: str | None, max_chars: int, label: str = "content") -> str:
    """Truncates verbose fields cleanly while preserving a notice."""
    raw = text or ""
    if len(raw) <= max_chars:
        return raw
    notice = f"\n... [{label} truncated to fit request budget]"
    keep = max(0, max_chars - len(notice))
    return raw[:keep].rstrip() + notice


def _format_evidence_context(
    evidence_chunks: list[dict[str, Any]],
    max_chars_per_chunk: int = 2800,
    max_lines_per_chunk: int = 60,
    max_total_chars: int = 16000,
    max_per_file_ratio: float = 0.45,
    hop_reservation_ratio: float = 0.0,
    excluded_out: list[dict[str, Any]] | None = None,
) -> str:
    """
    Formats evidence chunks into clean numbered citation blocks with strict bounded context budgeting.
    Enforces:
    - Priority-ordered allocation so stack-trace, exact-path, and high-score chunks are budgeted first.
    - Exact global evidence budget (including separators and omission notices).
    - 40% maximum budget per individual file.
    - Hop 2 reservation (e.g. 35% reserved for multi-hop expansion).
    - Neutral truncation notices and exclusion logging without relaxing prompt budgets.
    """
    if not evidence_chunks:
        return "No relevant repository source code or documentation evidence found."

    effective_max_total = max(200, int(max_total_chars * (1.0 - hop_reservation_ratio)))
    max_per_file_chars = max(500, int(max_total_chars * max_per_file_ratio))

    prioritized_chunks = [
        item for _, item in sorted(
            enumerate(evidence_chunks),
            key=lambda pair: evidence_priority_key(pair[1], pair[0]),
        )
    ]

    blocks: list[str] = []
    running_chars = 0
    file_char_counts: dict[str, int] = {}

    def _try_append_block(block_text: str) -> bool:
        nonlocal running_chars
        sep_len = 2 if blocks else 0
        if running_chars + sep_len + len(block_text) <= effective_max_total:
            blocks.append(block_text)
            running_chars += sep_len + len(block_text)
            return True
        return False

    def _record_excluded(idx_num: int, fp: str, s_ln: Any, e_ln: Any, reason: str) -> None:
        logger.debug(
            f"Excluded evidence [{idx_num}] {fp} (L{s_ln}-L{e_ln}) from prompt budget ({effective_max_total} chars): {reason}"
        )
        if excluded_out is not None:
            excluded_out.append({
                "index": idx_num,
                "file_path": fp,
                "start_line": s_ln,
                "end_line": e_ln,
                "reason": reason,
            })

    for i, c in enumerate(prioritized_chunks, 1):
        file_path = c.get("file_path", "unknown")
        start_line = c.get("start_line", 0)
        end_line = c.get("end_line", 0)
        raw_content = (c.get("content") or "").strip()

        current_file_chars = file_char_counts.get(file_path, 0)
        remaining_file_budget = max_per_file_chars - current_file_chars

        if remaining_file_budget <= 0:
            summary_notice = (
                f"NOTE — Omitted block {file_path} (L{start_line}-L{end_line}): "
                f"NOT SHOWN in prompt (per-file budget of {max_per_file_chars} chars reached for '{file_path}'); "
                f"DO NOT CITE OR FABRICATE SNIPPETS for this range."
            )
            _try_append_block(summary_notice)
            _record_excluded(i, file_path, start_line, end_line, "per_file_budget_reached")
            continue

        lines = raw_content.splitlines()
        is_truncated = False
        trunc_reason = []

        if len(lines) > max_lines_per_chunk:
            lines = lines[:max_lines_per_chunk]
            is_truncated = True
            trunc_reason.append(f"capped at {max_lines_per_chunk} lines")

        truncated_content = "\n".join(lines)
        effective_chunk_cap = min(max_chars_per_chunk, remaining_file_budget)

        if len(truncated_content) > effective_chunk_cap:
            truncated_content = truncated_content[:effective_chunk_cap].rstrip()
            is_truncated = True
            trunc_reason.append(f"capped at {effective_chunk_cap} characters")

        if is_truncated:
            trunc_notice = f"\n... [Truncated: {', '.join(trunc_reason)}; original range L{start_line}-L{end_line}]"
            truncated_content += trunc_notice

        block_str = f"[{i}] {file_path} (L{start_line}-L{end_line}):\n```\n{truncated_content}\n```"
        sep_len = 2 if blocks else 0

        if running_chars + sep_len + len(block_str) > effective_max_total and blocks:
            summary_notice = (
                f"NOTE — Omitted block {file_path} (L{start_line}-L{end_line}): "
                f"NOT SHOWN in prompt to preserve global context budget ({effective_max_total} chars); "
                f"DO NOT CITE OR FABRICATE SNIPPETS for this range."
            )
            _try_append_block(summary_notice)
            _record_excluded(i, file_path, start_line, end_line, "global_context_budget_exhausted")
        else:
            if not _try_append_block(block_str):
                # First block alone exceeded effective_max_total: trim it cleanly to fit
                header = f"[{i}] {file_path} (L{start_line}-L{end_line}):\n```\n"
                footer = f"\n... [Truncated: capped to budget; original range L{start_line}-L{end_line}]\n```"
                allowed_body = max(60, effective_max_total - len(header) - len(footer))
                trimmed = header + truncated_content[:allowed_body].rstrip() + footer
                blocks.append(trimmed[:effective_max_total])
                running_chars = len(blocks[0])
            file_char_counts[file_path] = current_file_chars + len(truncated_content)

    return "\n\n".join(blocks)


def _budget_evidence_for_prompt(
    evidence: list[dict[str, Any]],
    system_prompt: str | None,
    fixed_prompt_chars: int,
    hop_reservation_ratio: float = 0.0,
    max_evidence_cap: int = 16000,
) -> str:
    """
    Computes dynamic evidence budget so that:
        len(system_prompt) + fixed_prompt_chars + len(formatted_evidence) <= EFFECTIVE_MAX_REQUEST_CHARS
    while preserving a 500-char safety margin under the 20,000-char provider limit.
    """
    sys_len = len(system_prompt or "")
    remaining = EFFECTIVE_MAX_REQUEST_CHARS - sys_len - fixed_prompt_chars
    # If hop_reservation_ratio > 0, _format_evidence_context multiplies max_total_chars by (1 - ratio)
    # so we can pass up to remaining / (1 - ratio) capped at max_evidence_cap
    if hop_reservation_ratio > 0.0 and hop_reservation_ratio < 1.0:
        max_total_chars = min(max_evidence_cap, max(400, int(remaining / (1.0 - hop_reservation_ratio))))
    else:
        max_total_chars = min(max_evidence_cap, max(400, remaining))
    formatted = _format_evidence_context(
        evidence,
        max_total_chars=max_total_chars,
        hop_reservation_ratio=hop_reservation_ratio,
    )
    if len(formatted) > max(200, remaining):
        formatted = _format_evidence_context(
            evidence,
            max_total_chars=max(200, remaining),
            hop_reservation_ratio=0.0,
        )
    return formatted


def _fit_retry_prompt(
    retry_prompt: str,
    system_prompt: str | None,
    max_total: int = EFFECTIVE_MAX_REQUEST_CHARS,
) -> str:
    """Ensures retry prompts never breach the provider request ceiling."""
    sys_len = len(system_prompt or "")
    allowed_prompt = max(400, max_total - sys_len)
    if len(retry_prompt) <= allowed_prompt:
        return retry_prompt
    marker = "\nYour previous response caused an error:"
    idx = retry_prompt.rfind(marker)
    if idx != -1:
        suffix = retry_prompt[idx:]
        if len(suffix) > 450:
            suffix = suffix[:450] + " Ensure valid JSON."
        body_allowed = max(200, allowed_prompt - len(suffix) - 40)
        return retry_prompt[:body_allowed].rstrip() + "\n... [Context trimmed for retry]" + suffix
    return retry_prompt[:allowed_prompt]


_CORE_CODE_EXTENSIONS = {
    ".py", ".go", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp", ".rb", ".php",
}
_LOW_SIGNAL_EXTENSIONS = {".yml", ".yaml", ".toml", ".ini", ".cfg", ".txt", ".lock"}


def _score_chunk_for_issue(
    file_path: str,
    content: str,
    candidate_symbols: list[str],
    technical_terms: list[str],
    query_text: str,
    exact_target_paths: set[str] | None = None,
    stack_trace_lines: dict[str, list[int]] | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
) -> float:
    """
    Scores a candidate chunk by stack-trace line overlap, exact repo-relative path match,
    symbol definitions/references, keyword overlap, and code density so exact targets
    and bug-relevant lines always beat generic example files or noise.
    """
    text = content or ""
    lower_text = text.lower()
    norm_path = (file_path or "").replace("\\", "/").strip().lstrip("/")
    lower_path = norm_path.lower()
    score = 0.0

    # 0. Exact repo-relative path & stack-trace line overlap boost
    exact_set = {p.replace("\\", "/").strip().lstrip("/").lower() for p in (exact_target_paths or set()) if p}
    is_exact_target = lower_path in exact_set
    if is_exact_target:
        score += 18.0
    elif exact_set and any(lower_path.endswith("/" + ep) for ep in exact_set):
        if any(seg in lower_path for seg in ("examples/", "example/", "docs/", "fixtures/", "sample/")):
            score -= 10.0

    has_trace_overlap = False
    if stack_trace_lines:
        st_lns = stack_trace_lines.get(norm_path) or stack_trace_lines.get(lower_path) or []
        if st_lns:
            score += 8.0
            if start_line is not None and end_line is not None:
                if any(start_line <= ln <= end_line for ln in st_lns):
                    score += 25.0
                    has_trace_overlap = True

    # 1. Symbol definition and exact symbol matches
    symbol_hit = False
    for sym in candidate_symbols:
        if not sym or len(sym) < 2:
            continue
        sym_l = sym.lower()
        for prefix in (f"def {sym_l}", f"class {sym_l}", f"func {sym_l}", f"fn {sym_l}", f"function {sym_l}"):
            if prefix in lower_text:
                score += 12.0
                symbol_hit = True
                break
        if sym in text:
            score += 4.0
            symbol_hit = True
        elif sym_l in lower_text:
            score += 2.0
            symbol_hit = True

    # 2. Technical term and query token matches
    for term in technical_terms:
        if term and len(term) >= 3 and term.lower() in lower_text:
            score += 3.0

    query_tokens = [
        tok for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", (query_text or "").lower())
        if tok not in {"the", "and", "for", "with", "that", "this", "from", "when", "what", "does", "not", "error", "issue", "bug"}
    ]
    seen_tokens: set[str] = set()
    for tok in query_tokens:
        if tok in seen_tokens:
            continue
        seen_tokens.add(tok)
        if tok in lower_text:
            score += 1.5
        if tok in lower_path:
            score += 1.0

    # 3. Prefer executable implementation over docstring/import-heavy filler, unless stack trace/doc query
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if non_empty_lines:
        is_doc_query = any(
            dq in (query_text or "").lower()
            for dq in ("documentation", "readme", "docstring", "markdown", ".md", ".rst")
        )
        import_or_comment = 0
        docstring_lines = 0
        executable_lines = 0
        in_docstring = False
        doc_delim = ""

        for ln in non_empty_lines:
            if in_docstring:
                docstring_lines += 1
                if doc_delim in ln:
                    # Handle closing delimiter on a separate line (or trailing text)
                    if ln.count(doc_delim) % 2 == 1:
                        in_docstring = False
                        doc_delim = ""
                continue

            if ln.startswith(('"""', "'''")):
                docstring_lines += 1
                delim = '"""' if ln.startswith('"""') else "'''"
                # Single-line docstring has matching delimiter on the same line
                if ln.count(delim) == 1:
                    in_docstring = True
                    doc_delim = delim
                continue

            if ln.startswith(("import ", "from ", "#", "//", "/*", "*")):
                import_or_comment += 1
            else:
                executable_lines += 1

        doc_or_comment_ratio = (import_or_comment + docstring_lines) / len(non_empty_lines)
        if not is_doc_query and doc_or_comment_ratio > 0.60 and executable_lines < 6 and not has_trace_overlap:
            score -= 7.5
        elif executable_lines >= 8 and any(
            kw in lower_text for kw in ("def ", "class ", "func ", "async def ", "function ", "try:", "except", "raise ", "return ")
        ):
            score += 3.0

    # 4. Slight preference for core code extensions over workflow/meta configs
    if any(lower_path.endswith(ext) for ext in _CORE_CODE_EXTENSIONS):
        score += 1.5
    elif any(lower_path.endswith(ext) for ext in _LOW_SIGNAL_EXTENSIONS) or "changelog" in lower_path:
        score -= 4.0

    return round(score, 4)


# ==============================================================================
# Node 1: Issue Understanding Node
# ==============================================================================

_PLACEHOLDER_SUSPECTED_TERMS = frozenset({
    "path/to/suspected_file.py",
    "module_name",
    "function_name",
    "parameter_name",
    "suspected_file.py",
})


def _build_issue_understanding(parsed: dict[str, Any], title: str) -> IssueUnderstanding:
    """Normalizes parsed JSON into IssueUnderstanding and strips template placeholders."""
    raw_terms = parsed.get("technical_terms") or []
    raw_components = parsed.get("suspected_components") or []
    clean_terms = [
        t.strip() for t in raw_terms
        if isinstance(t, str) and t.strip() and t.strip() not in _PLACEHOLDER_SUSPECTED_TERMS
    ]
    clean_components = [
        c.strip() for c in raw_components
        if isinstance(c, str) and c.strip() and c.strip() not in _PLACEHOLDER_SUSPECTED_TERMS
    ]
    desc = (parsed.get("problem_description") or "").strip() or (title or "Issue report")
    return IssueUnderstanding(
        problem_description=desc,
        expected_behavior=parsed.get("expected_behavior"),
        actual_behavior=parsed.get("actual_behavior"),
        error_message=parsed.get("error_message"),
        error_type=parsed.get("error_type"),
        has_stack_trace=bool(parsed.get("has_stack_trace")),
        stack_trace=parsed.get("stack_trace"),
        reproduction_steps=parsed.get("reproduction_steps", []) or [],
        technical_terms=clean_terms,
        suspected_components=clean_components,
        missing_diagnostic_info=parsed.get("missing_diagnostic_info", []) or [],
        is_ambiguous=bool(parsed.get("is_ambiguous")),
    )


async def understand_issue_node(state: IssueSolverState, llm_service: LLMService) -> dict[str, Any]:
    """
    Extracts semantic structure from the issue description without 600-character truncation.
    Preserves stack traces, error messages, and reproduction steps.
    """
    title = _cap_prompt_text(state.get("title", ""), 400, "issue title")
    raw_body = (state.get("body", "") or "").strip() or "No description provided."
    labels = state.get("labels", [])
    author = _cap_prompt_text(state.get("author", "unknown"), 120, "author")
    trace_id = state.get("trace_id")
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    step_attempts: list[dict[str, Any]] = []

    fixed_shell = ISSUE_UNDERSTANDING_TEMPLATE.format(
        title=title,
        labels=json.dumps(labels),
        author=author,
        body="",
    )
    allowed_body_chars = max(
        500,
        EFFECTIVE_MAX_REQUEST_CHARS - len(ISSUE_UNDERSTANDING_SYSTEM) - len(fixed_shell),
    )
    body = _cap_prompt_text(raw_body, allowed_body_chars, "issue description")

    prompt = ISSUE_UNDERSTANDING_TEMPLATE.format(
        title=title,
        labels=json.dumps(labels),
        author=author,
        body=body,
    )

    node_provenance = dict(state.get("node_provenance") or {})
    understanding = None
    final_resp = None

    call_start_1 = time.perf_counter()
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt=ISSUE_UNDERSTANDING_SYSTEM,
            temperature=0.0,
            response_format="json",
            trace_id=trace_id,
        )
        call_lat_1 = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start_1, 3)
        parsed = resp.parsed_json
        if not parsed or not isinstance(parsed, dict) or (
            not parsed.get("problem_description")
            and "expected_behavior" not in parsed
            and not parsed.get("technical_terms")
        ):
            raise ValueError(f"Issue understanding LLM returned invalid or empty JSON: {resp.content[:150]}")

        step_attempts.append({
            "node_attempt": 1,
            "status": "ai_generated",
            "provider": resp.provider,
            "model": resp.model,
            "latency_seconds": round(call_lat_1, 3),
            "provider_failover": resp.provider_failover,
            "fallback_used": resp.fallback_used,
            "provider_attempts": [a.model_dump() for a in resp.attempts],
        })
        final_resp = resp
        understanding = _build_issue_understanding(parsed, title)
        node_provenance["understand_issue"] = "ai"
        record_workflow_step(
            provider_info,
            step_name="understand_issue",
            status="ai_generated",
            step_attempts=step_attempts,
            final_resp=resp,
        )
    except Exception as exc:
        call_lat_1 = getattr(exc, "latency_seconds", None) or round(time.perf_counter() - call_start_1, 3)
        safe_err, cat = categorize_and_sanitize_error(exc)
        step_attempts.append({
            "node_attempt": 1,
            "status": "failed",
            "latency_seconds": round(call_lat_1, 3),
            "error": safe_err,
            "error_category": cat,
            "provider_attempts": [a.model_dump() for a in getattr(exc, "attempts", [])] if hasattr(exc, "attempts") else [],
        })
        if not _should_attempt_json_repair_retry(exc):
            logger.warning(f"[{trace_id}] LLM issue understanding unavailable ({safe_err}); skipping duplicate retry and using deterministic fallback.")
            record_workflow_step(
                provider_info,
                step_name="understand_issue",
                status="deterministic_fallback",
                step_attempts=step_attempts,
                error=safe_err,
                error_category=cat,
            )
            understanding = None
        else:
            logger.warning(f"[{trace_id}] LLM issue understanding failed ({safe_err}); attempting bounded 1-shot retry.")
            call_start_2 = time.perf_counter()
            try:
                retry_prompt = _fit_retry_prompt(
                    f"{prompt}\n\nYour previous response caused an error: {exc}. "
                    "Ensure all list fields are arrays of strings and return ONLY a valid JSON object matching the schema.",
                    ISSUE_UNDERSTANDING_SYSTEM,
                )
                resp = await llm_service.generate(
                    prompt=retry_prompt,
                    system_prompt=ISSUE_UNDERSTANDING_SYSTEM,
                    temperature=0.0,
                    response_format="json",
                    trace_id=trace_id,
                )
                call_lat_2 = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start_2, 3)
                parsed = resp.parsed_json
                if not parsed or not isinstance(parsed, dict) or (
                    not parsed.get("problem_description")
                    and "expected_behavior" not in parsed
                    and not parsed.get("technical_terms")
                ):
                    raise ValueError(f"Issue understanding retry returned invalid or empty JSON: {resp.content[:150]}")

                step_attempts.append({
                    "node_attempt": 2,
                    "status": "ai_generated",
                    "provider": resp.provider,
                    "model": resp.model,
                    "latency_seconds": round(call_lat_2, 3),
                    "provider_failover": resp.provider_failover,
                    "fallback_used": resp.fallback_used,
                    "provider_attempts": [a.model_dump() for a in resp.attempts],
                })
                final_resp = resp
                understanding = _build_issue_understanding(parsed, title)
                node_provenance["understand_issue"] = "ai"
                record_workflow_step(
                    provider_info,
                    step_name="understand_issue",
                    status="ai_generated",
                    step_attempts=step_attempts,
                    final_resp=resp,
                )
            except Exception as retry_exc:
                call_lat_2 = getattr(retry_exc, "latency_seconds", None) or round(time.perf_counter() - call_start_2, 3)
                safe_retry_err, retry_cat = categorize_and_sanitize_error(retry_exc)
                logger.warning(f"[{trace_id}] 1-shot retry failed ({safe_retry_err}); falling back to deterministic signal extractor.")
                step_attempts.append({
                    "node_attempt": 2,
                    "status": "failed",
                    "latency_seconds": round(call_lat_2, 3),
                    "error": safe_retry_err,
                    "error_category": retry_cat,
                    "provider_attempts": [a.model_dump() for a in getattr(retry_exc, "attempts", [])] if hasattr(retry_exc, "attempts") else [],
                })
                record_workflow_step(
                    provider_info,
                    step_name="understand_issue",
                    status="deterministic_fallback",
                    step_attempts=step_attempts,
                    error=safe_retry_err,
                    error_category=retry_cat,
                )
                understanding = None

    if understanding is None:
        node_provenance["understand_issue"] = "fallback"
        triage_svc = TriageService()
        signals = triage_svc.extract_evidence_signals(title, body)
        has_st, extracted_tb = triage_svc.extract_stack_trace(f"{title}\n\n{body}")
        error_type = triage_svc.extract_error_type(f"{title}\n\n{body}")
        repro = triage_svc.has_reproduction_steps(body)
        comps = triage_svc.extract_mentioned_paths(f"{title}\n\n{body}")

        understanding = IssueUnderstanding(
            problem_description=title,
            expected_behavior="; ".join(signals.get("expected_behavior", {}).get("excerpts", [])) or None,
            actual_behavior="; ".join(signals.get("observed_results", {}).get("excerpts", [])) or None,
            error_message=error_type,
            error_type=error_type,
            has_stack_trace=has_st,
            stack_trace=extracted_tb,
            reproduction_steps=["Reported reproduction steps detected"] if repro else [],
            technical_terms=[t for t in title.split() if len(t) >= 4],
            suspected_components=comps,
            missing_diagnostic_info=[],
            is_ambiguous=not (has_st or error_type or repro or body.strip()),
        )

    return {
        "understanding": understanding.model_dump(),
        "node_provenance": node_provenance,
        "provider_info": provider_info,
    }


def extract_stack_trace_signals(text: str) -> dict[str, Any]:
    """
    Extracts structured stack-trace evidence signals from issue titles, bodies, and tracebacks:
    - `file_lines`: normalized repository-relative file path -> sorted line numbers referenced
    - `imported_symbols`: imported module/symbol names cited in ImportError/AttributeError/trace frames
    - `exceptions`: exception class names cited in tracebacks or error messages
    """
    raw_text = text or ""
    file_lines: dict[str, list[int]] = {}
    imported_symbols: list[str] = []
    exceptions: list[str] = []

    def _norm_st_path(p: str) -> str:
        np = p.replace("\\", "/").strip().strip("'\"`")
        if np.startswith("./"):
            np = np[2:]
        if np.startswith("a/") or np.startswith("b/"):
            np = np[2:]
        return np.lstrip("/")

    def _is_external_pkg_path(np: str) -> bool:
        low = np.lower()
        return (
            "site-packages/" in low
            or "dist-packages/" in low
            or "/usr/lib/" in low
            or "appdata/local/programs/python" in low
            or (len(np) >= 2 and np[1] == ":")
        )

    def _add_file_line(raw_fp: str, line_str: str | None) -> None:
        np = _norm_st_path(raw_fp)
        if not np or _is_external_pkg_path(np):
            return
        bucket = file_lines.setdefault(np, [])
        if line_str and line_str.isdigit():
            ln = int(line_str)
            if ln > 0 and ln not in bucket:
                bucket.append(ln)

    # 1. Python traceback frames: File "path/to/file.py", line 19
    for fp, ln in re.findall(r'File\s+"([^"]+\.(?:py|pyi))"\s*,\s*line\s+(\d+)', raw_text):
        _add_file_line(fp, ln)

    # 2. Pytest / compiler / Go / TS / JS / Rust file:line references (e.g. tests/test_cli.py:14:)
    code_exts = "py|pyi|ts|tsx|js|jsx|mjs|cjs|go|rs|java|rb|c|cpp|h|cs|kt|scala"
    for fp, ln in re.findall(
        rf"(?:^|[\s(`'\"])((?:[\w.-]+[/\\])+[\w.-]+\.(?:{code_exts})):(\d+)",
        raw_text,
        flags=re.MULTILINE,
    ):
        _add_file_line(fp, ln)

    # 3. Imported / attribute / missing symbols
    for sym, mod in re.findall(
        r"cannot\s+import\s+name\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s+from\s+['\"]([A-Za-z0-9_.]+)['\"]",
        raw_text,
        flags=re.IGNORECASE,
    ):
        imported_symbols.append(sym)
        for part in mod.split("."):
            if len(part) >= 3 and not part.startswith("_"):
                imported_symbols.append(part)

    for mod, names in re.findall(
        r"from\s+([A-Za-z0-9_.]+)\s+import\s+([A-Za-z0-9_,\s]+)",
        raw_text,
    ):
        for n in names.split(","):
            clean_n = n.strip()
            if clean_n and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", clean_n):
                imported_symbols.append(clean_n)
        for part in mod.split("."):
            if len(part) >= 3 and not part.startswith("_"):
                imported_symbols.append(part)

    for mod, attr in re.findall(
        r"module\s+['\"]([A-Za-z0-9_.]+)['\"]\s+has\s+no\s+attribute\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
        raw_text,
        flags=re.IGNORECASE,
    ):
        imported_symbols.append(attr)
        for part in mod.split("."):
            if len(part) >= 3 and not part.startswith("_"):
                imported_symbols.append(part)

    # 4. Exception / Error class names
    for exc_name in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Fault|Panic|Warning))\b", raw_text):
        exceptions.append(exc_name)

    return {
        "file_lines": file_lines,
        "imported_symbols": list(dict.fromkeys(imported_symbols)),
        "exceptions": list(dict.fromkeys(exceptions)),
    }


def extract_targeted_search_targets(
    title: str,
    body: str,
    technical_terms: list[str],
    suspected_components: list[str],
) -> tuple[list[str], list[str]]:
    """
    Extracts targeted candidate file paths/module names and code symbols (functions, classes)
    from issue title, body, stack traces, and extracted understanding for targeted SQL retrieval.
    Generic across all repositories and programming languages.
    """
    candidate_paths: list[str] = []
    candidate_symbols: list[str] = []

    full_text = f"{title}\n\n{body}"
    st_signals = extract_stack_trace_signals(full_text)
    known_file_exts = (".py", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".rb", ".php", ".cs", ".scala", ".kt")

    # 0. Stack-trace referenced files, imported symbols, and exception names take highest priority
    for st_fp in st_signals["file_lines"].keys():
        candidate_paths.append(st_fp)
    candidate_symbols.extend(st_signals["imported_symbols"])
    candidate_symbols.extend(st_signals["exceptions"])

    # 1. From suspected components: extract paths and dotted module paths
    for comp in suspected_components:
        if not comp or not isinstance(comp, str):
            continue
        cleaned = comp.strip().strip("'\"`").replace("\\", "/")
        if not cleaned:
            continue
        candidate_paths.append(cleaned)
        # If dotted module path like foo.bar.baz (and NOT a filename extension like conftest.py), convert to path
        if (
            "." in cleaned
            and "/" not in cleaned
            and not cleaned.lower().endswith(known_file_exts)
        ):
            candidate_paths.append(cleaned.replace(".", "/"))
            candidate_paths.append(cleaned.replace(".", "/") + ".py")

    # 2. Extract file paths mentioned in title + body
    path_matches = re.findall(
        r"(?:[\w.-]+[/\\])+[\w.-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|c|cpp|h|rb|php|cs|scala|kt)",
        full_text,
    )
    for pm in path_matches:
        norm_pm = pm.strip().strip("'\"`").replace("\\", "/")
        candidate_paths.append(norm_pm)
        if norm_pm.endswith((".js", ".jsx", ".mjs")):
            stem = norm_pm.rsplit(".", 1)[0]
            candidate_paths.append(f"{stem}.ts")
            candidate_paths.append(f"{stem}.tsx")

    # 3. Extract identifiers in backticks: e.g. `open_url`, `monkeypatch.notset`, etc.
    backtick_ids = re.findall(r"`([a-zA-Z_][a-zA-Z0-9_./-]*)`", full_text)
    for bid in backtick_ids:
        if "/" in bid or bid.lower().endswith(known_file_exts):
            if "/" in bid:
                norm_bid = bid.replace("\\", "/").strip().lstrip("/")
                candidate_paths.append(norm_bid)
                if norm_bid.endswith((".js", ".jsx", ".mjs")):
                    stem = norm_bid.rsplit(".", 1)[0]
                    candidate_paths.append(f"{stem}.ts")
                    candidate_paths.append(f"{stem}.tsx")
            continue
        if "." in bid:
            parts = bid.split(".")
            for part in parts:
                if len(part) >= 3 and not part.isdigit():
                    candidate_symbols.append(part)
            candidate_paths.append(bid.replace(".", "/"))
        elif len(bid) >= 3 and not bid.isdigit():
            candidate_symbols.append(bid)

    # 3b. Extract dotted symbols, callables, dunders, and CamelCase/snake_case code tokens (even un-backticked)
    for dotted in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b", full_text):
        if "/" in dotted or dotted.lower().endswith(known_file_exts):
            continue
        for part in dotted.split("."):
            if len(part) >= 3 and not part.isdigit():
                candidate_symbols.append(part)

    for sym_tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(", full_text):
        candidate_symbols.append(sym_tok)

    for code_tok in re.findall(r"\b((?:__[A-Za-z0-9_]+__)|(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)|(?:[a-z]+_[a-z0-9_]+))\b", full_text):
        if len(code_tok) >= 3 and not code_tok.lower().endswith(known_file_exts):
            candidate_symbols.append(code_tok)

    # 4. From technical terms
    stop_words = {
        "this", "that", "these", "those", "have", "from", "into", "could", "would",
        "about", "with", "true", "false", "none", "null", "undefined", "error", "errors",
        "test", "tests", "issue", "problem", "failure", "return", "returns", "raising",
        "without", "closing", "response", "request", "accept", "actual", "expected",
        "repo", "repomind", "code", "file", "line", "lines", "step", "steps",
    }
    for term in technical_terms:
        if not term or not isinstance(term, str):
            continue
        clean_t = re.sub(r"[^\w./-]", "", term).strip()
        if len(clean_t) >= 3 and clean_t.lower() not in stop_words and not clean_t.isdigit():
            if "/" in clean_t or clean_t.lower().endswith(known_file_exts):
                if "/" in clean_t:
                    candidate_paths.append(clean_t.replace("\\", "/").lstrip("/"))
            elif "." in clean_t:
                parts = clean_t.split(".")
                for p in parts:
                    if len(p) >= 3 and p.lower() not in stop_words:
                        candidate_symbols.append(p)
            else:
                candidate_symbols.append(clean_t)

    return list(dict.fromkeys(candidate_paths)), list(dict.fromkeys(candidate_symbols))


# ==============================================================================
# Node 2: Initial Code Retrieval Node
# ==============================================================================

async def _align_chunks_to_historical_commit(
    collected_chunks: list[dict[str, Any]],
    candidate_paths: list[str],
    state: IssueSolverState,
    github_client: Any | None,
    candidate_symbols: list[str],
    terms: list[str],
    query_context: str,
    stack_trace_lines: dict[str, list[int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, TargetFileBaseline]]:
    """
    When running against a pinned historical commit / PR pre-fix baseline, ensures retrieved
    source chunks reflect that exact commit rather than stale or post-fix DB index entries,
    and fetches historical files missing from DB due to indexing caps.
    """
    existing_baselines: dict[str, TargetFileBaseline] = {}
    for k, v in (state.get("target_baselines") or {}).items():
        if isinstance(v, TargetFileBaseline):
            existing_baselines[normalize_file_path(k)] = v
        elif isinstance(v, dict):
            try:
                existing_baselines[normalize_file_path(k)] = TargetFileBaseline(**v)
            except Exception:
                pass

    repo_name = state.get("repository_full_name") or ""
    repo_id = state.get("repository_id")
    res_info = state.get("baseline_resolution") or {}
    pinned_sha = res_info.get("commit_sha") or state.get("baseline_commit_sha")
    strict_hist = bool(res_info.get("strict_historical"))

    if (
        github_client is None
        or state.get("execution_mode") == "mock"
        or not isinstance(repo_name, str)
        or "/" not in repo_name
        or not pinned_sha
        or not strict_hist
        or not hasattr(github_client, "get_repository_tree_with_metadata")
    ):
        return collected_chunks, existing_baselines

    owner, repo = repo_name.split("/", 1)
    try:
        tree_meta = await github_client.get_repository_tree_with_metadata(owner, repo, default_branch=pinned_sha)
    except Exception as exc:
        logger.warning(f"Historical tree lookup at {pinned_sha[:8]} failed for {repo_name}: {exc}")
        return collected_chunks, existing_baselines

    if not isinstance(tree_meta, dict) or tree_meta.get("truncated"):
        return collected_chunks, existing_baselines

    tree_entries = tree_meta.get("tree") or []
    tree_paths = {
        e.get("path", "").replace("\\", "/").lstrip("/")
        for e in tree_entries
        if e.get("type") == "blob" and e.get("path")
    }

    exact_target_set = {normalize_file_path(cp) for cp in candidate_paths if cp}
    st_lines_norm = {
        normalize_file_path(k): v
        for k, v in (stack_trace_lines or {}).items()
        if k
    }

    # Select up to 6 candidate source files (exact repo-relative paths and stack-trace files first)
    target_paths_to_check: list[str] = []
    for cp in candidate_paths[:6]:
        norm_cp = normalize_file_path(cp)
        if norm_cp in tree_paths:
            if norm_cp not in target_paths_to_check:
                target_paths_to_check.append(norm_cp)
        else:
            suffix = sorted(
                [tp for tp in tree_paths if tp.endswith("/" + norm_cp) or tp == norm_cp],
                key=lambda p: (
                    1 if any(seg in p.lower() for seg in ("examples/", "docs/", "fixtures/")) else 0,
                    p.count("/"),
                    p,
                ),
            )
            if len(suffix) == 1 and suffix[0] not in target_paths_to_check:
                target_paths_to_check.append(suffix[0])

    for ch in collected_chunks:
        fp = normalize_file_path(ch.get("file_path"))
        if fp in tree_paths and fp not in target_paths_to_check:
            target_paths_to_check.append(fp)
        if len(target_paths_to_check) >= 6:
            break

    if not target_paths_to_check:
        return collected_chunks, existing_baselines

    updated_chunks = list(collected_chunks)
    for norm_fp in target_paths_to_check:
        if norm_fp not in existing_baselines:
            tb = await reconstruct_target_file_baseline(
                owner=owner,
                repo=repo,
                file_path=norm_fp,
                commit_sha=pinned_sha,
                tree_entries=tree_entries,
                github_client=github_client,
                db_chunks=[],
            )
            existing_baselines[norm_fp] = tb
        else:
            tb = existing_baselines[norm_fp]

        if not tb.is_complete or not tb.line_records:
            continue

        db_for_file = [c for c in updated_chunks if normalize_file_path(c.get("file_path")) == norm_fp]
        is_exact = norm_fp in exact_target_set
        is_st_file = norm_fp in st_lines_norm

        # Ensure metadata retains exact/stack-trace/commit flags even if DB chunk already matches verbatim
        needs_replacement = not db_for_file or any(
            (c.get("content") or "").strip() not in tb.content
            for c in db_for_file
            if (c.get("content") or "").strip()
        )
        if not needs_replacement:
            for c in db_for_file:
                meta = c.setdefault("metadata", {})
                meta["commit_sha"] = pinned_sha
                if is_exact:
                    meta["exact_path_match"] = True
                if is_st_file and any(
                    int(c.get("start_line") or 0) <= ln <= int(c.get("end_line") or 0)
                    for ln in st_lines_norm.get(norm_fp, [])
                ):
                    meta["stack_trace_match"] = True
            continue

        updated_chunks = [c for c in updated_chunks if normalize_file_path(c.get("file_path")) != norm_fp]
        total_lines = len(tb.line_records)
        hist_chunks: list[dict[str, Any]] = []
        step = 50
        window = 60
        for s_idx in range(0, total_lines, step):
            e_idx = min(total_lines, s_idx + window)
            body = "\n".join(rec[0] for rec in tb.line_records[s_idx:e_idx])
            if not body.strip():
                continue
            sc = _score_chunk_for_issue(
                norm_fp,
                body,
                candidate_symbols,
                terms,
                query_context,
                exact_target_paths=exact_target_set,
                stack_trace_lines=st_lines_norm,
                start_line=s_idx + 1,
                end_line=e_idx,
            )
            ext_lang_map = {
                ".py": "python",
                ".go": "go",
                ".ts": "typescript",
                ".tsx": "typescript",
                ".js": "javascript",
                ".jsx": "javascript",
                ".mjs": "javascript",
                ".cjs": "javascript",
                ".rs": "rust",
                ".java": "java",
                ".rb": "ruby",
            }
            dot_idx = norm_fp.rfind(".")
            ext = norm_fp[dot_idx:].lower() if dot_idx != -1 else ""
            lang = ext_lang_map.get(ext, "text")
            st_overlap = is_st_file and any(
                (s_idx + 1) <= ln <= e_idx
                for ln in st_lines_norm.get(norm_fp, [])
            )
            hist_chunks.append({
                "id": None,
                "file_path": norm_fp,
                "start_line": s_idx + 1,
                "end_line": e_idx,
                "language": lang,
                "repository_name": repo_name,
                "repository_id": repo_id,
                "source_type": "code",
                "content": body,
                "relevance_score": sc,
                "metadata": {
                    "file_path": norm_fp,
                    "source_type": "code",
                    "repository_id": repo_id,
                    "commit_sha": pinned_sha,
                    "exact_path_match": is_exact,
                    "stack_trace_match": st_overlap,
                },
            })
            if e_idx >= total_lines:
                break

        hist_chunks.sort(key=lambda ch: (ch["relevance_score"], -ch["start_line"]), reverse=True)
        for rank_idx, hc in enumerate(hist_chunks[:4]):
            base_score = 0.998 if hc["metadata"].get("stack_trace_match") else 0.995
            hc["relevance_score"] = round(base_score - (rank_idx * 0.004), 4)
            updated_chunks.append(hc)

    return updated_chunks, existing_baselines


def _fetch_ranked_path_chunks(
    db: Session,
    repo_id: int,
    repo_name: str | None,
    clean_fpath: str,
    candidate_symbols: list[str],
    terms: list[str],
    query_context: str,
    stack_trace_lines: dict[str, list[int]] | None = None,
    top_n: int = 4,
    base_score: float = 0.99,
) -> list[dict[str, Any]]:
    """
    Retrieves code chunks prioritizing exact repository-relative file paths before
    falling back to suffix matches, preventing nested example/doc files from displacing exact targets.
    """
    norm_clean = normalize_file_path(clean_fpath)
    st_lines_norm = {
        normalize_file_path(k): v
        for k, v in (stack_trace_lines or {}).items()
        if k
    }

    exact_matches = (
        db.query(CodeChunk)
        .filter(
            CodeChunk.repository_id == repo_id,
            CodeChunk.source_type == "code",
            or_(
                CodeChunk.file_path == norm_clean,
                CodeChunk.file_path == norm_clean.replace("/", "\\"),
            ),
        )
        .order_by(CodeChunk.start_line.asc())
        .limit(250)
        .all()
    )
    used_exact = bool(exact_matches)
    candidates = exact_matches

    if not candidates:
        candidates = (
            db.query(CodeChunk)
            .filter(
                CodeChunk.repository_id == repo_id,
                CodeChunk.source_type == "code",
                or_(
                    CodeChunk.file_path.ilike(f"%/{norm_clean}"),
                    CodeChunk.file_path.endswith(f"/{norm_clean}"),
                    CodeChunk.file_path.endswith(norm_clean),
                ),
            )
            .order_by(CodeChunk.start_line.asc())
            .limit(40)
            .all()
        )

    if not candidates:
        return []

    exact_set = {norm_clean} if used_exact else set()
    ranked = sorted(
        candidates,
        key=lambda pm: (
            _score_chunk_for_issue(
                pm.file_path,
                pm.content,
                candidate_symbols,
                terms,
                query_context,
                exact_target_paths=exact_set,
                stack_trace_lines=st_lines_norm,
                start_line=pm.start_line,
                end_line=pm.end_line,
            ),
            -normalize_file_path(pm.file_path).count("/"),
            -pm.start_line,
        ),
        reverse=True,
    )[:top_n]

    out: list[dict[str, Any]] = []
    for rank_idx, pm in enumerate(ranked):
        pm_norm = normalize_file_path(pm.file_path)
        st_overlap = pm_norm in st_lines_norm and any(
            int(pm.start_line or 0) <= ln <= int(pm.end_line or 0)
            for ln in st_lines_norm.get(pm_norm, [])
        )
        effective_base = min(0.996, base_score + (0.004 if st_overlap else 0.0)) if used_exact else min(0.88, base_score - 0.11)
        out.append({
            "id": pm.id,
            "file_path": pm.file_path,
            "start_line": pm.start_line,
            "end_line": pm.end_line,
            "language": pm.language,
            "repository_name": repo_name,
            "repository_id": repo_id,
            "content": pm.content,
            "relevance_score": round(effective_base - (rank_idx * 0.004), 4),
            "metadata": {
                "file_path": pm.file_path,
                "source_type": "code",
                "repository_id": repo_id,
                "exact_path_match": used_exact and pm_norm == norm_clean,
                "stack_trace_match": st_overlap,
            },
        })
    return out


def _is_test_file_path(file_path: str | None) -> bool:
    """Returns True when a normalized repository path belongs to a test file or directory."""
    norm = (file_path or "").replace("\\", "/").strip().lstrip("/").lower()
    if not norm:
        return False
    parts = norm.split("/")
    fname = parts[-1]
    return (
        "tests" in parts[:-1]
        or "test" in parts[:-1]
        or fname.startswith("test_")
        or fname.endswith("_test.py")
    )


async def initial_code_retrieval_node(
    state: IssueSolverState,
    db: Session,
    rag_service: RAGService,
    github_client: Any | None = None,
) -> dict[str, Any]:
    """
    Executes targeted multi-pass retrieval prioritizing direct symbol definitions
    and file path matches, followed by code-only hybrid semantic retrieval.
    Guarantees that markdown issue documents do not displace actual source code.
    """
    repo_id = state.get("repository_id")
    repo_name = state.get("repository_full_name")
    understanding = state.get("understanding", {})

    terms = understanding.get("technical_terms", [])
    components = understanding.get("suspected_components", [])
    error_type = understanding.get("error_type")
    prob_summary = understanding.get("problem_description", state.get("title", ""))

    full_issue_text = f"{state.get('title', '')}\n\n{state.get('body', '')}\n\n{understanding.get('stack_trace') or ''}"
    st_signals = extract_stack_trace_signals(full_issue_text)
    st_lines = st_signals["file_lines"]

    candidate_paths, candidate_symbols = extract_targeted_search_targets(
        title=state.get("title", ""),
        body=state.get("body", "") + ("\n\n" + str(understanding.get("stack_trace")) if understanding.get("stack_trace") else ""),
        technical_terms=terms,
        suspected_components=components,
    )

    collected_chunks: list[dict[str, Any]] = []
    query_context = f"{state.get('title', '')} {prob_summary} {' '.join(terms)}"

    # 1. Exact-first targeted file path matches (implementation & stack-trace files first;
    # non-stack-trace test paths are bounded so they do not crowd out core source implementation).
    if repo_id is not None and db is not None:
        ordered_paths = sorted(
            candidate_paths[:6],
            key=lambda p: (
                0
                if (
                    not _is_test_file_path(p)
                    or p in st_lines
                    or p.lower() in st_lines
                )
                else 1
            ),
        )
        for fpath in ordered_paths:
            is_non_trace_test = (
                _is_test_file_path(fpath)
                and fpath not in st_lines
                and fpath.lower() not in st_lines
            )
            collected_chunks.extend(
                _fetch_ranked_path_chunks(
                    db=db,
                    repo_id=repo_id,
                    repo_name=repo_name,
                    clean_fpath=fpath,
                    candidate_symbols=candidate_symbols,
                    terms=terms,
                    query_context=query_context,
                    stack_trace_lines=st_lines,
                    top_n=2 if is_non_trace_test else 4,
                    base_score=0.90 if is_non_trace_test else 0.99,
                )
            )

        # 2. Targeted symbol definitions across programming languages
        for sym in candidate_symbols[:6]:
            definition_filters = [
                CodeChunk.content.ilike(f"%def {sym}%"),
                CodeChunk.content.ilike(f"%class {sym}%"),
                CodeChunk.content.ilike(f"%func {sym}%"),
                CodeChunk.content.ilike(f"%fn {sym}%"),
                CodeChunk.content.ilike(f"%function {sym}%"),
                CodeChunk.content.ilike(f"%const {sym}%"),
            ]
            sym_matches = (
                db.query(CodeChunk)
                .filter(
                    CodeChunk.repository_id == repo_id,
                    CodeChunk.source_type == "code",
                    or_(*definition_filters),
                )
                .order_by(CodeChunk.start_line.asc())
                .limit(12)
                .all()
            )
            ranked_sym_matches = sorted(
                sym_matches,
                key=lambda sm: (
                    _score_chunk_for_issue(
                        sm.file_path,
                        sm.content,
                        candidate_symbols,
                        terms,
                        query_context,
                    )
                    - (
                        8.0
                        if _is_test_file_path(sm.file_path)
                        and sm.file_path not in st_lines
                        and sm.file_path.lower() not in st_lines
                        else 0.0
                    ),
                    -sm.start_line,
                ),
                reverse=True,
            )[:3]
            for sm_idx, sm in enumerate(ranked_sym_matches):
                is_sym_non_trace_test = (
                    _is_test_file_path(sm.file_path)
                    and sm.file_path not in st_lines
                    and sm.file_path.lower() not in st_lines
                )
                sym_score = (0.86 if is_sym_non_trace_test else 0.96) - (sm_idx * 0.01)
                collected_chunks.append({
                    "id": sm.id,
                    "file_path": sm.file_path,
                    "start_line": sm.start_line,
                    "end_line": sm.end_line,
                    "language": sm.language,
                    "repository_name": repo_name,
                    "repository_id": repo_id,
                    "content": sm.content,
                    "relevance_score": sym_score,
                    "metadata": {
                        "file_path": sm.file_path,
                        "source_type": "code",
                        "repository_id": repo_id,
                    },
                })

    # 3. Hybrid vector / FTS retrieval strictly for code chunks with increased capacity
    query_parts = [prob_summary]
    if error_type:
        query_parts.append(error_type)
    if components:
        query_parts.extend(components[:2])
    if terms:
        query_parts.extend(terms[:4])
    primary_query = " ".join(query_parts)

    rag_chunks = await rag_service.retrieve_evidence(
        db=db,
        query=primary_query,
        repository_id=repo_id,
        top_k=12,
        threshold=0.15,
        source_types=["code"],
    )
    if rag_chunks:
        issue_mentions_meta = any(
            ext in (state.get("title", "") + " " + (state.get("body", "") or "")).lower()
            for ext in (".yml", ".yaml", "github/workflows", "changelog")
        )
        for rc in rag_chunks:
            fp = (rc.get("file_path") or "").replace("\\", "/").lower()
            if not issue_mentions_meta and (
                fp.endswith((".yml", ".yaml"))
                or ".github/workflows/" in fp
                or "changelog" in fp
            ):
                rc["relevance_score"] = max(0.05, float(rc.get("relevance_score", 0.5)) - 0.25)
        collected_chunks.extend(rag_chunks)

    collected_chunks, aligned_baselines = await _align_chunks_to_historical_commit(
        collected_chunks=collected_chunks,
        candidate_paths=candidate_paths,
        state=state,
        github_client=github_client,
        candidate_symbols=candidate_symbols,
        terms=terms,
        query_context=query_context,
        stack_trace_lines=st_lines,
    )

    # Ensure metadata['source_type'] and top-level 'source_type' are consistent
    for item in collected_chunks:
        st = item.get("source_type") or "code"
        item["source_type"] = st
        if "metadata" not in item or not isinstance(item["metadata"], dict):
            item["metadata"] = {}
        item["metadata"].setdefault("source_type", st)

    # 4. Deduplicate and cap at 12 evidence chunks
    merged_evidence = deduplicate_evidence_chunks(collected_chunks, limit=12)

    out: dict[str, Any] = {
        "evidence": merged_evidence,
        "retrieval_history": [primary_query],
        "retrieval_hop_count": 1,
    }
    if aligned_baselines:
        out["target_baselines"] = aligned_baselines
    return out


# ==============================================================================
# Node 3: Evidence Analysis Node
# ==============================================================================

async def analyze_evidence_node(state: IssueSolverState, llm_service: LLMService) -> dict[str, Any]:
    """
    Analyzes whether retrieved code covers the failure path or whether
    related callees/dependencies should be retrieved in a bounded second hop.
    """
    understanding = state.get("understanding", {})
    evidence = state.get("evidence", [])
    hop_count = state.get("retrieval_hop_count", 1)
    node_provenance = dict(state.get("node_provenance") or {})
    trace_id = state.get("trace_id")
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    step_attempts: list[dict[str, Any]] = []

    # 1. Deterministic fast-path: Empty evidence
    if not evidence:
        node_provenance["analyze_evidence"] = "ai"
        if "analyze_evidence" not in provider_info.get("steps", {}):
            record_workflow_step(
                provider_info,
                step_name="analyze_evidence",
                status="deterministic_fallback",
                error="No repository evidence chunks available for analysis",
            )
        return {
            "evidence_analysis": EvidenceAnalysisResult(
                is_sufficient=False,
                confirmed_facts=["Initial retrieval returned no matching repository code chunks."],
                unverified_hypotheses=[],
                missing_evidence_details=["Repository code chunks are missing for the reported failure path."],
                suspected_callees_or_dependencies=[c for c in understanding.get("suspected_components", []) if c][:2],
                recommended_next_queries=[t for t in understanding.get("technical_terms", []) if len(t) >= 3][:2],
            ).model_dump(),
            "node_provenance": node_provenance,
            "provider_info": provider_info,
        }

    # 2. If already at max hops (3 hops), apply deterministic rule stop without erasing prior AI provenance
    if hop_count >= 3:
        if node_provenance.get("analyze_evidence") != "ai":
            node_provenance["analyze_evidence"] = "rule"
        return {
            "evidence_analysis": EvidenceAnalysisResult(
                is_sufficient=bool(evidence),
                confirmed_facts=[],
                suspected_callees_or_dependencies=[],
                recommended_next_queries=[],
            ).model_dump(),
            "node_provenance": node_provenance,
            "provider_info": provider_info,
        }

    # Evaluate Hop 1 (with 35% reservation) or Hop 2 (with full budget) with the LLM
    hop_reservation = 0.35 if hop_count == 1 else 0.0
    problem_desc = _cap_prompt_text(
        understanding.get("problem_description", state.get("title", "")),
        1800,
        "problem description",
    )
    error_info = _cap_prompt_text(
        f"{understanding.get('error_type') or 'None'}: {understanding.get('error_message') or 'None'}",
        1000,
        "error details",
    )
    fixed_shell = EVIDENCE_ANALYSIS_TEMPLATE.format(
        problem_description=problem_desc,
        error_info=error_info,
        evidence_count=len(evidence),
        evidence_context="",
    )
    evidence_ctx = _budget_evidence_for_prompt(
        evidence,
        system_prompt=EVIDENCE_ANALYSIS_SYSTEM,
        fixed_prompt_chars=len(fixed_shell),
        hop_reservation_ratio=hop_reservation,
    )

    prompt = EVIDENCE_ANALYSIS_TEMPLATE.format(
        problem_description=problem_desc,
        error_info=error_info,
        evidence_count=len(evidence),
        evidence_context=evidence_ctx,
    )

    result = None
    final_resp = None
    call_start_1 = time.perf_counter()
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt=EVIDENCE_ANALYSIS_SYSTEM,
            temperature=0.0,
            response_format="json",
            trace_id=trace_id,
        )
        call_lat_1 = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start_1, 3)
        parsed = resp.parsed_json
        if not parsed or not isinstance(parsed, dict):
            raise ValueError(f"Evidence analysis LLM returned invalid or empty JSON: {resp.content[:150]}")
        step_attempts.append({
            "node_attempt": 1,
            "status": "ai_generated",
            "provider": resp.provider,
            "model": resp.model,
            "latency_seconds": round(call_lat_1, 3),
            "provider_failover": resp.provider_failover,
            "fallback_used": resp.fallback_used,
            "provider_attempts": [a.model_dump() for a in resp.attempts],
        })
        final_resp = resp
        result = EvidenceAnalysisResult(
            is_sufficient=bool(parsed.get("is_sufficient", False)),
            confirmed_facts=parsed.get("confirmed_facts", []),
            unverified_hypotheses=parsed.get("unverified_hypotheses", []),
            missing_evidence_details=parsed.get("missing_evidence_details", []),
            suspected_callees_or_dependencies=parsed.get("suspected_callees_or_dependencies", []),
            recommended_next_queries=parsed.get("recommended_next_queries", []),
        )
        node_provenance["analyze_evidence"] = "ai"
        record_workflow_step(
            provider_info,
            step_name="analyze_evidence",
            status="ai_generated",
            step_attempts=step_attempts,
            final_resp=resp,
        )
    except Exception as exc:
        call_lat_1 = getattr(exc, "latency_seconds", None) or round(time.perf_counter() - call_start_1, 3)
        safe_err, cat = categorize_and_sanitize_error(exc)
        step_attempts.append({
            "node_attempt": 1,
            "status": "failed",
            "latency_seconds": round(call_lat_1, 3),
            "error": safe_err,
            "error_category": cat,
            "provider_attempts": [a.model_dump() for a in getattr(exc, "attempts", [])] if hasattr(exc, "attempts") else [],
        })
        if not _should_attempt_json_repair_retry(exc):
            logger.warning(f"[{trace_id}] Evidence analysis LLM unavailable ({safe_err}); skipping duplicate retry and using fallback.")
            record_workflow_step(
                provider_info,
                step_name="analyze_evidence",
                status="deterministic_fallback",
                step_attempts=step_attempts,
                error=safe_err,
                error_category=cat,
            )
            result = None
        else:
            logger.warning(f"[{trace_id}] Evidence analysis LLM call failed ({safe_err}); attempting bounded 1-shot retry.")
            call_start_2 = time.perf_counter()
            try:
                retry_prompt = _fit_retry_prompt(
                    f"{prompt}\n\nYour previous response caused an error: {exc}. "
                    "Ensure all list fields are arrays of strings and return ONLY valid JSON.",
                    EVIDENCE_ANALYSIS_SYSTEM,
                )
                resp = await llm_service.generate(
                    prompt=retry_prompt,
                    system_prompt=EVIDENCE_ANALYSIS_SYSTEM,
                    temperature=0.0,
                    response_format="json",
                    trace_id=trace_id,
                )
                call_lat_2 = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start_2, 3)
                parsed = resp.parsed_json
                if not parsed or not isinstance(parsed, dict):
                    raise ValueError(f"Evidence analysis retry returned invalid or empty JSON: {resp.content[:150]}")
                step_attempts.append({
                    "node_attempt": 2,
                    "status": "ai_generated",
                    "provider": resp.provider,
                    "model": resp.model,
                    "latency_seconds": round(call_lat_2, 3),
                    "provider_failover": resp.provider_failover,
                    "fallback_used": resp.fallback_used,
                    "provider_attempts": [a.model_dump() for a in resp.attempts],
                })
                final_resp = resp
                result = EvidenceAnalysisResult(
                    is_sufficient=bool(parsed.get("is_sufficient", False)),
                    confirmed_facts=parsed.get("confirmed_facts", []),
                    unverified_hypotheses=parsed.get("unverified_hypotheses", []),
                    missing_evidence_details=parsed.get("missing_evidence_details", []),
                    suspected_callees_or_dependencies=parsed.get("suspected_callees_or_dependencies", []),
                    recommended_next_queries=parsed.get("recommended_next_queries", []),
                )
                node_provenance["analyze_evidence"] = "ai"
                record_workflow_step(
                    provider_info,
                    step_name="analyze_evidence",
                    status="ai_generated",
                    step_attempts=step_attempts,
                    final_resp=resp,
                )
            except Exception as retry_exc:
                call_lat_2 = getattr(retry_exc, "latency_seconds", None) or round(time.perf_counter() - call_start_2, 3)
                safe_retry_err, retry_cat = categorize_and_sanitize_error(retry_exc)
                logger.warning(f"[{trace_id}] Evidence analysis 1-shot retry failed ({safe_retry_err}); using fallback.")
                step_attempts.append({
                    "node_attempt": 2,
                    "status": "failed",
                    "latency_seconds": round(call_lat_2, 3),
                    "error": safe_retry_err,
                    "error_category": retry_cat,
                    "provider_attempts": [a.model_dump() for a in getattr(retry_exc, "attempts", [])] if hasattr(retry_exc, "attempts") else [],
                })
                record_workflow_step(
                    provider_info,
                    step_name="analyze_evidence",
                    status="deterministic_fallback",
                    step_attempts=step_attempts,
                    error=safe_retry_err,
                    error_category=retry_cat,
                )
                result = None

    if result is None:
        node_provenance["analyze_evidence"] = "fallback"
        # Bounded fallback: do NOT prematurely claim evidence is sufficient
        result = EvidenceAnalysisResult(
            is_sufficient=False,
            confirmed_facts=["Fallback: analyzed evidence using direct chunks."],
            recommended_next_queries=[t for t in understanding.get("technical_terms", []) if len(t) >= 3][:2],
        )

    return {
        "evidence_analysis": result.model_dump(),
        "node_provenance": node_provenance,
        "provider_info": provider_info,
    }


# ==============================================================================
# Node 4: Multi-Hop Retrieval Node
# ==============================================================================

async def multi_hop_retrieval_node(
    state: IssueSolverState,
    db: Session,
    rag_service: RAGService,
    github_client: Any | None = None,
) -> dict[str, Any]:
    """
    Executes a bounded second or third retrieval hop for discovered callees/dependencies.
    Filters out already-executed queries and deduplicates newly retrieved chunks.
    """
    repo_id = state.get("repository_id")
    analysis = state.get("evidence_analysis", {})
    history = list(state.get("retrieval_history", []))
    current_evidence = list(state.get("evidence", []))
    hop_count = state.get("retrieval_hop_count", 1)

    next_queries = [
        q for q in (analysis.get("recommended_next_queries", []) + analysis.get("suspected_callees_or_dependencies", []))
        if q and q not in history
    ]

    understanding = state.get("understanding") or {}
    issue_terms = [t for t in (understanding.get("technical_terms") or []) if isinstance(t, str) and t]
    _, issue_syms = extract_targeted_search_targets(
        title=state.get("title", ""),
        body=state.get("body", ""),
        technical_terms=issue_terms,
        suspected_components=list(understanding.get("suspected_components") or []),
    )
    callee_terms = [c for c in (analysis.get("suspected_callees_or_dependencies") or []) if isinstance(c, str) and c]
    _, callee_syms = extract_targeted_search_targets(
        title=" ".join(callee_terms),
        body="",
        technical_terms=callee_terms,
        suspected_components=[],
    )

    newly_retrieved: list[dict[str, Any]] = []
    repo_name = state.get("repository_full_name")
    for query in next_queries[:2]:  # Limit to 2 additional queries per hop
        history.append(query)

        # Check if query targets a specific file or symbol
        t_paths, t_syms = extract_targeted_search_targets(
            title=query,
            body="",
            technical_terms=issue_terms,
            suspected_components=[],
        )
        merged_hop_syms = list(dict.fromkeys([*t_syms, *callee_syms, *issue_syms]))
        hop_st_lines = extract_stack_trace_signals(query)["file_lines"]
        hop_query_ctx = f"{query} {state.get('title', '')} {' '.join(callee_terms[:3])}"
        if repo_id is not None and db is not None:
            for fpath in t_paths[:2]:
                is_hop_test = _is_test_file_path(fpath) and fpath not in hop_st_lines
                newly_retrieved.extend(
                    _fetch_ranked_path_chunks(
                        db=db,
                        repo_id=repo_id,
                        repo_name=repo_name,
                        clean_fpath=fpath,
                        candidate_symbols=merged_hop_syms,
                        terms=issue_terms,
                        query_context=hop_query_ctx,
                        stack_trace_lines=hop_st_lines,
                        top_n=2 if is_hop_test else 5,
                        base_score=0.88 if is_hop_test else 0.95,
                    )
                )

        chunks = await rag_service.retrieve_evidence(
            db=db,
            query=query,
            repository_id=repo_id,
            top_k=4,
            threshold=0.15,
            source_types=["code"],
        )
        newly_retrieved.extend(chunks)

    # Merge and conservatively deduplicate evidence up to 14 chunks
    hop_paths: list[str] = []
    hop_syms: list[str] = []
    for q in next_queries[:2]:
        tp, ts = extract_targeted_search_targets(title=q, body="", technical_terms=[], suspected_components=[])
        hop_paths.extend(tp)
        hop_syms.extend(ts)

    hop_st_lines = extract_stack_trace_signals(
        f"{state.get('issue_body', '')}\n" + "\n".join(next_queries[:2])
    )["file_lines"]
    aligned_newly, aligned_baselines = await _align_chunks_to_historical_commit(
        collected_chunks=newly_retrieved,
        candidate_paths=hop_paths,
        state=state,
        github_client=github_client,
        candidate_symbols=hop_syms,
        terms=list((state.get("understanding") or {}).get("technical_terms") or []),
        query_context=" ".join(next_queries[:2]),
        stack_trace_lines=hop_st_lines,
    )

    existing_keys = {
        (
            (c.get("file_path") or "").replace("\\", "/"),
            int(c.get("start_line") or 0),
            int(c.get("end_line") or 0),
        )
        for c in current_evidence
    }
    combined = current_evidence + aligned_newly
    for item in combined:
        st = item.get("source_type") or "code"
        item["source_type"] = st
        if "metadata" not in item or not isinstance(item["metadata"], dict):
            item["metadata"] = {}
        item["metadata"].setdefault("source_type", st)
    merged_evidence = deduplicate_evidence_chunks(combined, limit=14)
    new_chunks_count = sum(
        1
        for item in merged_evidence
        if (
            (item.get("file_path") or "").replace("\\", "/"),
            int(item.get("start_line") or 0),
            int(item.get("end_line") or 0),
        ) not in existing_keys
    )

    out: dict[str, Any] = {
        "evidence": merged_evidence,
        "retrieval_history": history,
        "retrieval_hop_count": hop_count + 1,
        "new_chunks_retrieved_in_last_hop": new_chunks_count,
    }
    if aligned_baselines:
        out["target_baselines"] = aligned_baselines
    return out


# ==============================================================================
# Node 5: Root-Cause Investigation Node
# ==============================================================================

async def root_cause_investigation_node(
    state: IssueSolverState,
    llm_service: LLMService,
) -> dict[str, Any]:
    """
    Performs genuine LLM-based root-cause reasoning grounded in retrieved code.
    Connects the failure mechanism to concrete source evidence.
    """
    understanding = state.get("understanding", {})
    evidence = state.get("evidence", [])
    node_provenance = dict(state.get("node_provenance") or {})
    trace_id = state.get("trace_id")
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    step_attempts: list[dict[str, Any]] = []

    title_capped = _cap_prompt_text(state.get("title", ""), 400, "issue title")
    problem_desc = _cap_prompt_text(
        understanding.get("problem_description", state.get("title", "")),
        1800,
        "problem description",
    )
    actual_behavior = _cap_prompt_text(
        understanding.get("actual_behavior") or "Not explicitly stated",
        1000,
        "actual behavior",
    )
    expected_behavior = _cap_prompt_text(
        understanding.get("expected_behavior") or "Not explicitly stated",
        1000,
        "expected behavior",
    )
    error_info = _cap_prompt_text(
        f"{understanding.get('error_type') or 'None'}: {understanding.get('error_message') or 'None'}",
        1000,
        "error details",
    )
    fixed_shell = ROOT_CAUSE_TEMPLATE.format(
        issue_number=state.get("issue_number", 0),
        title=title_capped,
        problem_description=problem_desc,
        actual_behavior=actual_behavior,
        expected_behavior=expected_behavior,
        error_info=error_info,
        evidence_context="",
    )
    evidence_ctx = _budget_evidence_for_prompt(
        evidence,
        system_prompt=ROOT_CAUSE_SYSTEM,
        fixed_prompt_chars=len(fixed_shell),
    )

    prompt = ROOT_CAUSE_TEMPLATE.format(
        issue_number=state.get("issue_number", 0),
        title=title_capped,
        problem_description=problem_desc,
        actual_behavior=actual_behavior,
        expected_behavior=expected_behavior,
        error_info=error_info,
        evidence_context=evidence_ctx,
    )

    root_cause = None
    final_resp = None
    call_start_1 = time.perf_counter()
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt=ROOT_CAUSE_SYSTEM,
            temperature=0.1,
            response_format="json",
            trace_id=trace_id,
        )
        call_lat_1 = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start_1, 3)
        parsed = resp.parsed_json
        if not parsed or not isinstance(parsed, dict) or not (parsed.get("category") and parsed.get("priority")):
            raise ValueError(f"Root cause LLM returned invalid or empty JSON: {resp.content[:150]}")

        citations = [
            CodeCitation(**c) for c in parsed.get("supporting_citations", []) if isinstance(c, dict)
        ]
        mechanism = (
            parsed.get("failure_mechanism")
            or parsed.get("root_cause")
            or parsed.get("root_cause_hypothesis")
            or parsed.get("explanation")
            or "Failure mechanism could not be determined."
        )
        step_attempts.append({
            "node_attempt": 1,
            "status": "ai_generated",
            "provider": resp.provider,
            "model": resp.model,
            "latency_seconds": round(call_lat_1, 3),
            "provider_failover": resp.provider_failover,
            "fallback_used": resp.fallback_used,
            "provider_attempts": [a.model_dump() for a in resp.attempts],
        })
        final_resp = resp
        root_cause = RootCauseAnalysis(
            category=parsed.get("category", "bug"),
            priority=parsed.get("priority", "P2_MEDIUM"),
            priority_rationale=parsed.get("priority_rationale", "Provisional based on reported impact"),
            confidence=float(parsed.get("confidence", 0.85)),
            failure_mechanism=mechanism,
            code_path=parsed.get("code_path"),
            supporting_citations=citations,
            alternative_explanations=parsed.get("alternative_explanations", []),
            uncertainties=parsed.get("uncertainties", []),
            is_confirmed=bool(parsed.get("is_confirmed", False)),
        )
        node_provenance["root_cause"] = "ai"
        record_workflow_step(
            provider_info,
            step_name="investigate_root_cause",
            status="ai_generated",
            step_attempts=step_attempts,
            final_resp=resp,
        )
        logger.info(f"[{trace_id}] Root cause analyzed: {mechanism[:120]}")
    except Exception as exc:
        call_lat_1 = getattr(exc, "latency_seconds", None) or round(time.perf_counter() - call_start_1, 3)
        safe_err, cat = categorize_and_sanitize_error(exc)
        step_attempts.append({
            "node_attempt": 1,
            "status": "failed",
            "latency_seconds": round(call_lat_1, 3),
            "error": safe_err,
            "error_category": cat,
            "provider_attempts": [a.model_dump() for a in getattr(exc, "attempts", [])] if hasattr(exc, "attempts") else [],
        })
        if not _should_attempt_json_repair_retry(exc):
            logger.warning(f"[{trace_id}] Root cause investigation LLM unavailable ({safe_err}); skipping duplicate retry and using fallback analysis.")
            record_workflow_step(
                provider_info,
                step_name="investigate_root_cause",
                status="deterministic_fallback",
                step_attempts=step_attempts,
                error=safe_err,
                error_category=cat,
            )
            root_cause = None
        else:
            logger.warning(f"[{trace_id}] Root cause investigation LLM call failed ({safe_err}); attempting bounded 1-shot retry.")
            call_start_2 = time.perf_counter()
            try:
                retry_prompt = _fit_retry_prompt(
                    f"{prompt}\n\nYour previous response caused an error: {exc}. "
                    "Ensure valid JSON schema with exact priority (P0_CRITICAL, P1_HIGH, P2_MEDIUM, P3_LOW) and valid category.",
                    ROOT_CAUSE_SYSTEM,
                )
                resp = await llm_service.generate(
                    prompt=retry_prompt,
                    system_prompt=ROOT_CAUSE_SYSTEM,
                    temperature=0.1,
                    response_format="json",
                    trace_id=trace_id,
                )
                call_lat_2 = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start_2, 3)
                parsed = resp.parsed_json
                if not parsed or not isinstance(parsed, dict) or not (parsed.get("category") and parsed.get("priority")):
                    raise ValueError(f"Root cause retry returned invalid or empty JSON: {resp.content[:150]}")

                citations = [
                    CodeCitation(**c) for c in parsed.get("supporting_citations", []) if isinstance(c, dict)
                ]
                mechanism = (
                    parsed.get("failure_mechanism")
                    or parsed.get("root_cause")
                    or parsed.get("root_cause_hypothesis")
                    or parsed.get("explanation")
                    or "Failure mechanism could not be determined."
                )
                step_attempts.append({
                    "node_attempt": 2,
                    "status": "ai_generated",
                    "provider": resp.provider,
                    "model": resp.model,
                    "latency_seconds": round(call_lat_2, 3),
                    "provider_failover": resp.provider_failover,
                    "fallback_used": resp.fallback_used,
                    "provider_attempts": [a.model_dump() for a in resp.attempts],
                })
                final_resp = resp
                root_cause = RootCauseAnalysis(
                    category=parsed.get("category", "bug"),
                    priority=parsed.get("priority", "P2_MEDIUM"),
                    priority_rationale=parsed.get("priority_rationale", "Provisional based on reported impact"),
                    confidence=float(parsed.get("confidence", 0.85)),
                    failure_mechanism=mechanism,
                    code_path=parsed.get("code_path"),
                    supporting_citations=citations,
                    alternative_explanations=parsed.get("alternative_explanations", []),
                    uncertainties=parsed.get("uncertainties", []),
                    is_confirmed=bool(parsed.get("is_confirmed", False)),
                )
                node_provenance["root_cause"] = "ai"
                record_workflow_step(
                    provider_info,
                    step_name="investigate_root_cause",
                    status="ai_generated",
                    step_attempts=step_attempts,
                    final_resp=resp,
                )
            except Exception as retry_exc:
                call_lat_2 = getattr(retry_exc, "latency_seconds", None) or round(time.perf_counter() - call_start_2, 3)
                safe_retry_err, retry_cat = categorize_and_sanitize_error(retry_exc)
                logger.warning(f"[{trace_id}] Root cause 1-shot retry failed ({safe_retry_err}); using fallback analysis.")
                step_attempts.append({
                    "node_attempt": 2,
                    "status": "failed",
                    "latency_seconds": round(call_lat_2, 3),
                    "error": safe_retry_err,
                    "error_category": retry_cat,
                    "provider_attempts": [a.model_dump() for a in getattr(retry_exc, "attempts", [])] if hasattr(retry_exc, "attempts") else [],
                })
                record_workflow_step(
                    provider_info,
                    step_name="investigate_root_cause",
                    status="deterministic_fallback",
                    step_attempts=step_attempts,
                    error=safe_retry_err,
                    error_category=retry_cat,
                )
                root_cause = None

    if root_cause is None:
        node_provenance["root_cause"] = "fallback"
        triage_svc = TriageService()
        error_type = understanding.get("error_type")
        signals = triage_svc.extract_evidence_signals(state.get("title", ""), state.get("body", ""))
        category, cat_score = triage_svc.classify_category(
            state.get("title", ""), state.get("body", ""), state.get("labels", []), bool(error_type), signals
        )
        priority, pri_score = triage_svc.estimate_priority(
            category, f"{state.get('title')}\n{state.get('body')}", bool(error_type), False, state.get("labels", []), signals
        )
        mechanism = triage_svc._root_cause_hypothesis(category, error_type, f"{state.get('title')}\n{state.get('body')}", evidence)

        root_cause = RootCauseAnalysis(
            category=category,
            priority=priority,
            priority_rationale=triage_svc.priority_rationale(priority, state.get("labels", []), state.get("title", ""), category),
            confidence=round((cat_score + pri_score) / 2, 2),
            failure_mechanism=mechanism,
            code_path=None,
            supporting_citations=[],
            alternative_explanations=[],
            uncertainties=["Analysis generated using deterministic signal fallback."],
            is_confirmed=False,
        )

    return {
        "root_cause": root_cause.model_dump(),
        "node_provenance": node_provenance,
        "provider_info": provider_info,
    }


# ==============================================================================
# Node 6: Evidence Validation Node & Helpers
# ==============================================================================

def normalize_file_path(path: str | None) -> str:
    """Normalizes relative or absolute file paths for consistent comparison."""
    if not path:
        return ""
    clean = str(path).strip().replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean.lstrip("/")


def normalize_snippet_text(text: str) -> str:
    """Normalizes snippet lines by trimming per-line whitespace and stripping blank lines."""
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(l for l in lines if l)


def snippet_tokens(text: str) -> list[str]:
    """Tokenizes code text while standardizing single/double quotes."""
    text = text.replace("'", '"')
    return re.findall(r"\w+|[^\w\s]", text)


def is_token_subsequence(sub: list[str], full: list[str]) -> bool:
    """Checks whether token list sub appears contiguously in token list full."""
    n, m = len(sub), len(full)
    if n == 0:
        return True
    if n > m:
        return False
    for i in range(m - n + 1):
        if full[i : i + n] == sub:
            return True
    return False


def verify_citation_snippet(snippet: str | None, chunk_content: str | None) -> bool:
    """
    Verifies that a citation snippet genuinely derives from chunk content.
    Multi-tier strategy:
    1. Exact verbatim match.
    2. Line-trimmed normalized match.
    3. Contiguous whitespace-collapsed match.
    4. Token-level contiguous subsequence match.
    Rejects fabricated or unrelated code.
    """
    if not snippet or not snippet.strip():
        return True
    clean_snip = snippet.strip()
    clean_chunk = (chunk_content or "").strip()
    if not clean_chunk:
        return False

    # 1. Exact verbatim substring
    if clean_snip in clean_chunk:
        return True

    # 2. Line-trimmed normalized substring
    norm_snip = normalize_snippet_text(clean_snip)
    norm_chunk = normalize_snippet_text(clean_chunk)
    if norm_snip and norm_snip in norm_chunk:
        return True

    # 3. Contiguous whitespace-collapsed substring
    collapsed_snip = " ".join(clean_snip.split())
    collapsed_chunk = " ".join(clean_chunk.split())
    if collapsed_snip and collapsed_snip in collapsed_chunk:
        return True

    # 4. Token-level contiguous subsequence match
    sub_toks = snippet_tokens(clean_snip)
    full_toks = snippet_tokens(clean_chunk)
    if is_token_subsequence(sub_toks, full_toks):
        return True

    # 5. Strip optional `<lineno> | ` formatting prefixes if the LLM copied numbered lines
    unnumbered_lines = [re.sub(r"^\s*\d+\s*\|\s?", "", ln) for ln in clean_snip.splitlines()]
    unnumbered_snip = "\n".join(unnumbered_lines).strip()
    if unnumbered_snip and unnumbered_snip != clean_snip:
        if unnumbered_snip in clean_chunk:
            return True
        norm_unnumbered = normalize_snippet_text(unnumbered_snip)
        if norm_unnumbered and norm_unnumbered in norm_chunk:
            return True
        if is_token_subsequence(snippet_tokens(unnumbered_snip), full_toks):
            return True

    return False


def validate_single_citation(
    cit: dict[str, Any],
    evidence: list[dict[str, Any]],
    target_repo_id: int | None = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """
    Validates a single CodeCitation against retrieved repository evidence.
    Returns: (is_valid: bool, rejection_reason: str | None, citation_record: dict)
    """
    cit_copy = dict(cit)
    raw_path = cit.get("file_path")
    if not raw_path or not str(raw_path).strip():
        cit_copy["is_verified"] = False
        cit_copy["rejection_reason"] = "missing_file_path"
        return False, "missing_file_path", cit_copy

    norm_path = normalize_file_path(str(raw_path))
    cit_copy["file_path"] = norm_path

    # Check empty evidence
    if not evidence:
        cit_copy["is_verified"] = False
        cit_copy["rejection_reason"] = "no_evidence_available"
        return False, "no_evidence_available", cit_copy

    # 1. Repository identity scoping
    scoped_chunks = []
    other_repo_chunks = []
    for c in evidence:
        c_repo = c.get("repository_id")
        c_path = normalize_file_path(c.get("file_path"))
        if target_repo_id is not None and c_repo is not None and c_repo != target_repo_id:
            if c_path == norm_path:
                other_repo_chunks.append(c)
        else:
            scoped_chunks.append(c)

    # 2. Source file existence
    matching_chunks = [
        c for c in scoped_chunks if normalize_file_path(c.get("file_path")) == norm_path
    ]

    if not matching_chunks:
        cit_copy["is_verified"] = False
        if other_repo_chunks:
            cit_copy["rejection_reason"] = "wrong_repository"
            return False, "wrong_repository", cit_copy
        cit_copy["rejection_reason"] = "file_not_found"
        return False, "file_not_found", cit_copy

    # 3. Line number validation
    raw_start = cit.get("start_line")
    raw_end = cit.get("end_line")
    try:
        start_line = int(raw_start)  # type: ignore
        end_line = int(raw_end)  # type: ignore
    except (ValueError, TypeError):
        cit_copy["is_verified"] = False
        cit_copy["rejection_reason"] = "invalid_line_numbers"
        return False, "invalid_line_numbers", cit_copy

    if start_line <= 0 or end_line <= 0:
        cit_copy["is_verified"] = False
        cit_copy["rejection_reason"] = "invalid_line_numbers"
        return False, "invalid_line_numbers", cit_copy

    if start_line > end_line:
        cit_copy["is_verified"] = False
        cit_copy["rejection_reason"] = "reversed_line_range"
        return False, "reversed_line_range", cit_copy

    cit_copy["start_line"] = start_line
    cit_copy["end_line"] = end_line

    # 4. Line range overlap with actual retrieved chunk(s)
    overlapping_chunks = []
    for chunk in matching_chunks:
        c_start = chunk.get("start_line")
        c_end = chunk.get("end_line")
        if c_start is not None and c_end is not None:
            try:
                cs = int(c_start)
                ce = int(c_end)
                if max(start_line, cs) <= min(end_line, ce):
                    overlapping_chunks.append(chunk)
            except (ValueError, TypeError):
                continue
        else:
            overlapping_chunks.append(chunk)

    if not overlapping_chunks:
        cit_copy["is_verified"] = False
        cit_copy["rejection_reason"] = "lines_outside_retrieved_chunk"
        return False, "lines_outside_retrieved_chunk", cit_copy

    # 5. Snippet verification
    raw_snippet = cit.get("snippet")
    if raw_snippet and str(raw_snippet).strip():
        snip_str = str(raw_snippet).strip()
        matched = False
        for chunk in overlapping_chunks:
            chunk_content = chunk.get("content") or chunk.get("snippet") or ""
            if verify_citation_snippet(snip_str, chunk_content):
                matched = True
                break
        if not matched:
            cit_copy["is_verified"] = False
            cit_copy["rejection_reason"] = "snippet_mismatch"
            return False, "snippet_mismatch", cit_copy

    cit_copy["is_verified"] = True
    cit_copy["rejection_reason"] = None
    return True, None, cit_copy


async def validate_evidence_node(state: IssueSolverState) -> dict[str, Any]:
    """
    Validates that file paths, line ranges, and code snippets cited in the root cause
    actually exist in the retrieved evidence for the target repository.
    Enforces claim-level independent citation evaluation and re-evaluation against valid evidence:
    - Validates each reference independently.
    - Excludes invalid references and records them in unknowns.
    - Re-evaluates claims using remaining valid references (SUPPORTED if direct causal evidence remains).
    - Prevents ungrounded or contradictory claims from proceeding to solution and patch generation.
    """
    evidence = state.get("evidence", [])
    root_cause = dict(state.get("root_cause") or {})
    citations = root_cause.get("supporting_citations", [])
    repo_id = state.get("repository_id")
    unknowns = list(state.get("unknowns") or [])

    confirmed_citations: list[dict[str, Any]] = []
    ungrounded_citations: list[dict[str, Any]] = []

    for cit in citations:
        if isinstance(cit, dict):
            cit_dict = cit
        elif hasattr(cit, "model_dump"):
            cit_dict = cit.model_dump()
        else:
            cit_dict = dict(cit)

        is_valid, reason, validated_cit = validate_single_citation(
            cit=cit_dict,
            evidence=evidence,
            target_repo_id=repo_id,
        )
        if is_valid:
            confirmed_citations.append(validated_cit)
        else:
            ungrounded_citations.append(validated_cit)
            unknowns.append({
                "file_path": validated_cit.get("file_path"),
                "start_line": validated_cit.get("start_line"),
                "end_line": validated_cit.get("end_line"),
                "reason": reason,
            })

    # Claim re-evaluation using remaining valid references
    has_hallucinations = bool(ungrounded_citations)
    has_valid_citations = bool(confirmed_citations)
    has_non_test_evidence = any(
        not _is_test_file_path(c.get("file_path")) for c in evidence
    )
    has_non_test_confirmed = any(
        not _is_test_file_path(c.get("file_path")) for c in confirmed_citations
    )
    has_non_test_ungrounded = any(
        not _is_test_file_path(c.get("file_path")) for c in ungrounded_citations
    )

    uncertainties = list(root_cause.get("uncertainties") or [])
    if has_valid_citations and not has_non_test_confirmed and has_non_test_ungrounded and has_non_test_evidence:
        # All implementation source citations failed while only test-file citations remained.
        grounding_status = "UNGROUNDED"
        is_sufficient = False
        only_test_note = (
            "Confirmed citations only reference test files; the implementation source citations failed "
            "validation so the causal mechanism in source code remains unverified."
        )
        if only_test_note not in uncertainties:
            uncertainties.append(only_test_note)
    elif has_valid_citations:
        # If remaining valid citations directly ground the causal failure mechanism,
        # the claim is supported (PARTIAL if some citations were invalid, VERIFIED if all valid)
        grounding_status = "PARTIAL" if has_hallucinations else "VERIFIED"
        is_sufficient = True
    else:
        # Zero valid citations remain: claim is completely ungrounded
        grounding_status = "UNGROUNDED"
        is_sufficient = False

    updated_root_cause = dict(root_cause)
    updated_root_cause["is_confirmed"] = is_sufficient
    updated_root_cause["supporting_citations"] = confirmed_citations

    for ungrounded in ungrounded_citations:
        path = ungrounded.get("file_path", "unknown")
        reason = ungrounded.get("rejection_reason", "unverified")
        note = f"Citation in '{path}' could not be verified in repository evidence ({reason})."
        if note not in uncertainties:
            uncertainties.append(note)
    updated_root_cause["uncertainties"] = uncertainties

    evidence_validation = {
        "is_sufficient": is_sufficient,
        "grounding_status": grounding_status,
        "has_hallucinations": has_hallucinations,
        "confirmed_citations": confirmed_citations,
        "ungrounded_citations": ungrounded_citations,
        "rejection_reasons": [c.get("rejection_reason") for c in ungrounded_citations],
    }

    return {
        "evidence_validation": evidence_validation,
        "root_cause": updated_root_cause,
        "unknowns": unknowns,
    }


async def insufficient_evidence_handler_node(state: IssueSolverState) -> dict[str, Any]:
    """
    Safely bypasses patch and test generation when causal claims
    are ungrounded in evidence, while still providing concrete investigation steps.
    """
    node_provenance = dict(state.get("node_provenance") or {})
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    understanding = state.get("understanding") or {}
    evidence = state.get("evidence") or []
    validation = state.get("evidence_validation") or {}

    candidate_paths: list[str] = []
    for item in validation.get("ungrounded_citations", []) + list(evidence):
        fp = normalize_file_path(item.get("file_path"))
        if fp and not _is_test_file_path(fp) and fp not in candidate_paths:
            candidate_paths.append(fp)
    for comp in understanding.get("suspected_components") or []:
        if isinstance(comp, str) and ("/" in comp or comp.endswith(".py")):
            norm_comp = normalize_file_path(comp)
            if norm_comp and norm_comp not in candidate_paths:
                candidate_paths.append(norm_comp)

    primary_target = candidate_paths[0] if candidate_paths else None
    missing_reasons = [
        f"{normalize_file_path(u.get('file_path'))}: {u.get('rejection_reason', 'unverified')}"
        for u in (validation.get("ungrounded_citations") or [])
        if u.get("file_path")
    ]
    next_steps = [
        (
            f"1. Inspect `{primary_target}` directly around the reported failure path because current citations were unverified."
            if primary_target
            else "1. Retrieve and inspect the implementation source files on the reported failure path."
        ),
        (
            f"2. Resolve unverified evidence gaps ({'; '.join(missing_reasons[:3])}) before drafting a patch."
            if missing_reasons
            else "2. Reproduce the reported issue locally using minimal reproduction steps to confirm exact failing calls."
        ),
        "3. Re-run triage or propose code changes only after confirming exact failing lines in retrieved source.",
    ]

    solution = SolutionPlan(
        recommended_solution="Solution generation suppressed due to ungrounded or contradictory evidence.",
        rationale="Causal diagnosis lacks verified evidence in the target repository; concrete investigation steps are provided instead of a speculative fix.",
        target_files=candidate_paths[:3],
        implementation_steps=next_steps,
        potential_side_effects=[],
        uncertainties=["Cannot safely propose code changes without verified evidence grounding."],
    ).model_dump()

    patch = PatchProposal(
        target_file=None,
        target_files=[],
        unified_diff=None,
        patch_explanation="No patch generated: diagnosis is ungrounded in repository evidence.",
        can_safely_patch=False,
        safety_reason="Ungrounded causal claims suppressed downstream patch generation.",
    ).model_dump()

    test_plan = VerificationTestPlan(
        test_framework="pytest",
        test_scenarios=[],
        regression_cases=[],
        suggested_test_code=None,
        was_executed=False,
    ).model_dump()

    node_provenance["solution"] = "rule"
    node_provenance["patch"] = "rule"
    node_provenance["test_plan"] = "rule"

    record_workflow_step(
        provider_info,
        step_name="generate_solution",
        status="deterministic_fallback",
        error="Causal claims ungrounded in evidence: solution generation bypassed",
    )
    record_workflow_step(
        provider_info,
        step_name="generate_patch",
        status="deterministic_fallback",
        error="Causal claims ungrounded in evidence: patch generation bypassed",
    )

    return {
        "solution": solution,
        "patch": patch,
        "test_plan": test_plan,
        "suppress_ungrounded_components": True,
        "node_provenance": node_provenance,
        "provider_info": provider_info,
    }


# ==============================================================================
# Node 7: Solution Generation Node
# ==============================================================================

async def generate_solution_node(state: IssueSolverState, llm_service: LLMService) -> dict[str, Any]:
    """
    Generates an architectural remediation plan and step-by-step guidance.
    """
    root_cause = state.get("root_cause", {})
    evidence = state.get("evidence", [])
    node_provenance = dict(state.get("node_provenance") or {})
    trace_id = state.get("trace_id")
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    step_attempts: list[dict[str, Any]] = []

    title_capped = _cap_prompt_text(state.get("title", ""), 400, "issue title")
    failure_mechanism = _cap_prompt_text(
        root_cause.get("failure_mechanism", "Unspecified failure mechanism"),
        2500,
        "failure mechanism",
    )
    fixed_shell = SOLUTION_PLAN_TEMPLATE.format(
        issue_number=state.get("issue_number", 0),
        title=title_capped,
        failure_mechanism=failure_mechanism,
        evidence_context="",
    )
    evidence_ctx = _budget_evidence_for_prompt(
        evidence,
        system_prompt=SOLUTION_PLAN_SYSTEM,
        fixed_prompt_chars=len(fixed_shell),
    )

    prompt = SOLUTION_PLAN_TEMPLATE.format(
        issue_number=state.get("issue_number", 0),
        title=title_capped,
        failure_mechanism=failure_mechanism,
        evidence_context=evidence_ctx,
    )

    call_start = time.perf_counter()
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt=SOLUTION_PLAN_SYSTEM,
            temperature=0.1,
            response_format="json",
            trace_id=trace_id,
        )
        call_lat = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        parsed = resp.parsed_json
        if not parsed or not isinstance(parsed, dict) or not parsed.get("recommended_solution"):
            raise ValueError(f"Solution planning LLM returned invalid or empty JSON: {resp.content[:150]}")
        step_attempts.append({
            "node_attempt": 1,
            "status": "ai_generated",
            "provider": resp.provider,
            "model": resp.model,
            "latency_seconds": round(call_lat, 3),
            "provider_failover": resp.provider_failover,
            "fallback_used": resp.fallback_used,
            "provider_attempts": [a.model_dump() for a in resp.attempts],
        })
        solution = SolutionPlan(
            recommended_solution=parsed.get("recommended_solution", "Address the diagnosed failure mechanism in the target code path"),
            rationale=parsed.get("rationale", "Minimally invasive remediation grounded in verified evidence"),
            target_files=parsed.get("target_files", []),
            implementation_steps=parsed.get("implementation_steps", []),
            potential_side_effects=parsed.get("potential_side_effects", []),
            uncertainties=parsed.get("uncertainties", []),
        )
        node_provenance["solution"] = "ai"
        record_workflow_step(
            provider_info,
            step_name="generate_solution",
            status="ai_generated",
            step_attempts=step_attempts,
            final_resp=resp,
        )

        updates: dict[str, Any] = {
            "solution": solution.model_dump(),
            "node_provenance": node_provenance,
            "provider_info": provider_info,
        }
        precomputed_patch = parsed.get("proposed_patch")
        if precomputed_patch and isinstance(precomputed_patch, dict):
            updates["precomputed_patch"] = precomputed_patch
        return updates
    except Exception as exc:
        call_lat = getattr(exc, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        safe_err, cat = categorize_and_sanitize_error(exc)
        logger.warning(f"[{trace_id}] Solution planning LLM call failed ({safe_err}); using fallback template.")
        step_attempts.append({
            "node_attempt": 1,
            "status": "failed",
            "latency_seconds": round(call_lat, 3),
            "error": safe_err,
            "error_category": cat,
            "provider_attempts": [a.model_dump() for a in getattr(exc, "attempts", [])] if hasattr(exc, "attempts") else [],
        })
        record_workflow_step(
            provider_info,
            step_name="generate_solution",
            status="deterministic_fallback",
            step_attempts=step_attempts,
            error=safe_err,
            error_category=cat,
        )
        first_file = evidence[0]["file_path"] if evidence else None
        solution = SolutionPlan(
            recommended_solution="Inspect failing code path and verify root cause before modifying behavior",
            rationale="Grounded in repository evidence",
            target_files=[first_file] if first_file else [],
            implementation_steps=[
                f"1. Review source code in `{first_file}`" if first_file else "1. Identify the failing code path",
                "2. Reproduce the reported defect using the provided reproduction details",
                "3. Apply targeted fix and verify with regression tests",
            ],
            potential_side_effects=[],
            uncertainties=["Formulated via deterministic fallback"],
        )
        node_provenance["solution"] = "fallback"

    return {
        "solution": solution.model_dump(),
        "node_provenance": node_provenance,
        "provider_info": provider_info,
    }


# ==============================================================================
# Node 8: Patch Generation Node
# ==============================================================================

def verify_hunk_grounding_in_chunks(
    p_file: str,
    diff_text: str | None,
    evidence: list[dict[str, Any]],
) -> bool:
    """
    Verifies that the proposed hunk modifications are grounded in actual retrieved
    chunk content, ensuring a filename match alone is not accepted as sufficient grounding.
    """
    if not diff_text or not diff_text.strip():
        return True
    norm_p = p_file.replace("\\", "/").lstrip("/")
    chunks = [
        c for c in evidence
        if c.get("file_path") and (
            norm_p in c.get("file_path").replace("\\", "/").lstrip("/") or
            c.get("file_path").replace("\\", "/").lstrip("/") in norm_p
        )
    ]
    if not chunks:
        return False
    combined_content = "\n".join(c.get("content", "") for c in chunks)
    if not combined_content.strip():
        return False

    # Extract removed lines and context lines from the diff
    removals: list[str] = []
    in_hunk = False
    for line in diff_text.splitlines():
        if line.startswith("@@"):
            in_hunk = True
            continue
        if in_hunk:
            if line.startswith("-") and not line.startswith("---"):
                removals.append(line[1:].strip())
            elif line.startswith("+++"):
                continue

    # If the patch removes lines, those removed lines must exist in the retrieved chunk content
    if removals:
        non_empty_removals = [r for r in removals if len(r) >= 3]
        if non_empty_removals:
            found_any = any(r in combined_content for r in non_empty_removals)
            if not found_any:
                return False

    return True


async def _resolve_target_baselines(
    target_files: list[str],
    state: IssueSolverState,
    evidence: list[dict[str, Any]],
    github_client: Any | None = None,
) -> tuple[dict[str, TargetFileBaseline], bool]:
    """
    Reconstructs authoritative TargetFileBaseline objects via GitHubClient + commit/tree SHA verification
    when running with a live GitHub client, preserving cached baselines already in state.
    Returns (baselines_by_normalized_path, tree_truncated).
    """
    raw_existing = state.get("target_baselines") or {}
    baselines: dict[str, TargetFileBaseline] = {}
    for k, v in raw_existing.items():
        if isinstance(v, TargetFileBaseline):
            baselines[normalize_file_path(k)] = v
        elif isinstance(v, dict):
            try:
                baselines[normalize_file_path(k)] = TargetFileBaseline(**v)
            except Exception:
                pass

    repo_name = state.get("repository_full_name") or ""
    should_use_github = (
        github_client is not None
        and isinstance(repo_name, str)
        and "/" in repo_name
        and state.get("execution_mode") != "mock"
    )
    if not should_use_github:
        return baselines, False

    missing_paths = [
        normalize_file_path(tf)
        for tf in target_files
        if tf and normalize_file_path(tf) not in baselines
    ]
    if not missing_paths:
        return baselines, False

    res_info = state.get("baseline_resolution") or {}
    strict_historical = bool(res_info.get("strict_historical"))
    pinned_sha = res_info.get("commit_sha") or state.get("baseline_commit_sha")

    if strict_historical and not pinned_sha:
        err_reason = res_info.get("error") or "historical_commit_unverified"
        for norm_path in missing_paths:
            baselines[norm_path] = TargetFileBaseline(
                file_path=norm_path,
                content="",
                bytes_content=b"",
                line_records=[],
                is_complete=False,
                retrieval_tier="unverified_historical_commit",
                commit_sha=None,
                blob_sha=None,
                rejection_reason=err_reason,
            )
        return baselines, False

    owner, repo = repo_name.split("/", 1)
    tree_entries: list[dict[str, Any]] | None = None
    commit_sha: str | None = pinned_sha
    tree_truncated = False
    tree_ref = pinned_sha or "main"

    if hasattr(github_client, "get_repository_tree_with_metadata"):
        try:
            tree_meta = await github_client.get_repository_tree_with_metadata(owner, repo, default_branch=tree_ref)
            if isinstance(tree_meta, dict):
                tree_truncated = bool(tree_meta.get("truncated", False))
                tree_entries = tree_meta.get("tree")
                commit_sha = pinned_sha or tree_meta.get("sha")
            elif strict_historical:
                for norm_path in missing_paths:
                    baselines[norm_path] = TargetFileBaseline(
                        file_path=norm_path,
                        content="",
                        bytes_content=b"",
                        line_records=[],
                        is_complete=False,
                        retrieval_tier="unverified_historical_commit",
                        commit_sha=pinned_sha,
                        blob_sha=None,
                        rejection_reason="historical_tree_unavailable",
                    )
                return baselines, False
        except Exception as exc:
            logger.warning(f"GitHub tree metadata fetch failed for {repo_name}@{tree_ref}: {exc}")
            if strict_historical:
                for norm_path in missing_paths:
                    baselines[norm_path] = TargetFileBaseline(
                        file_path=norm_path,
                        content="",
                        bytes_content=b"",
                        line_records=[],
                        is_complete=False,
                        retrieval_tier="unverified_historical_commit",
                        commit_sha=pinned_sha,
                        blob_sha=None,
                        rejection_reason=f"historical_tree_fetch_failed: {exc}",
                    )
                return baselines, False

    for norm_path in missing_paths:
        if tree_truncated:
            baselines[norm_path] = TargetFileBaseline(
                file_path=norm_path,
                content="",
                bytes_content=b"",
                line_records=[],
                is_complete=False,
                retrieval_tier="github_truncated_tree",
                commit_sha=commit_sha,
                blob_sha=None,
                rejection_reason="repository_tree_truncated",
            )
            continue

        tb = await reconstruct_target_file_baseline(
            owner=owner,
            repo=repo,
            file_path=norm_path,
            commit_sha=commit_sha,
            tree_entries=tree_entries,
            github_client=github_client,
            db_chunks=evidence,
        )

        # Reject silent DB-vs-HEAD drift when running unpinned on repository HEAD
        if tb.is_complete and not strict_historical and evidence:
            db_for_file = [
                c for c in evidence
                if c.get("id") is not None
                and c.get("file_path")
                and (norm_path in normalize_file_path(c.get("file_path")) or normalize_file_path(c.get("file_path")) in norm_path)
                and (c.get("content") or "").strip()
            ]
            if db_for_file and not any((c.get("content") or "").strip() in tb.content for c in db_for_file):
                tb = TargetFileBaseline(
                    file_path=norm_path,
                    content="",
                    bytes_content=b"",
                    line_records=[],
                    is_complete=False,
                    retrieval_tier="head_db_drift",
                    commit_sha=tb.commit_sha,
                    blob_sha=tb.blob_sha,
                    rejection_reason="db_chunks_diverged_from_repository_head",
                )

        baselines[norm_path] = tb

    return baselines, tree_truncated


def _build_patch_source_context(
    target_files: list[str],
    evidence: list[dict[str, Any]],
    root_cause: dict[str, Any] | None,
    baselines: dict[str, TargetFileBaseline],
    solution: dict[str, Any] | None = None,
    max_chars: int = 12500,
    extra_focus_lines: list[int] | None = None,
) -> str:
    """
    Builds targeted, line-numbered source context for patch generation and self-correction.
    Prefers authoritative full-file baselines focused around cited/relevant line ranges and
    solution-referenced symbol definitions, falling back to ranked evidence chunks.
    """
    if not target_files:
        return ""

    citations = (root_cause or {}).get("supporting_citations") or []
    sol_text = " ".join(
        [str((solution or {}).get("recommended_solution") or ""), str((root_cause or {}).get("code_path") or "")]
        + [str(s) for s in ((solution or {}).get("implementation_steps") or [])]
    )
    sol_symbols = list(dict.fromkeys(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\b", sol_text)))
    sol_symbols = [s for s in sol_symbols if s not in {"True", "False", "None", "self", "return", "class", "function", "method", "file", "lines"}][:12]

    sections: list[str] = []
    per_file_budget = max(1500, max_chars // max(1, len(target_files)))

    for tf in target_files:
        norm_tf = normalize_file_path(tf)
        tb = baselines.get(norm_tf)
        matching_chunks = [
            c for c in evidence
            if c.get("file_path") and (
                norm_tf in normalize_file_path(c.get("file_path"))
                or normalize_file_path(c.get("file_path")) in norm_tf
            )
        ]

        if tb is not None and tb.is_complete and tb.line_records:
            total_lines = len(tb.line_records)
            windows: list[tuple[int, int]] = []

            for cit in citations:
                if isinstance(cit, dict) and cit.get("file_path"):
                    if norm_tf in normalize_file_path(cit.get("file_path")) or normalize_file_path(cit.get("file_path")) in norm_tf:
                        s_ln = max(1, int(cit.get("line_start") or 1) - 18)
                        e_ln = min(total_lines, int(cit.get("line_end") or cit.get("line_start") or s_ln) + 25)
                        windows.append((s_ln, e_ln))

            for ch in matching_chunks[:5]:
                s_ln = max(1, int(ch.get("start_line") or 1) - 12)
                e_ln = min(total_lines, int(ch.get("end_line") or s_ln) + 18)
                windows.append((s_ln, e_ln))

            for focus_ln in (extra_focus_lines or [])[:4]:
                if 1 <= focus_ln <= total_lines:
                    windows.append((max(1, focus_ln - 20), min(total_lines, focus_ln + 35)))

            # Locate referenced symbols inside the baseline file for architectural visibility
            if total_lines > 140 and sol_symbols:
                decl_prefixes = (
                    "def ",
                    "async def ",
                    "class ",
                    "func ",
                    "function ",
                    "export function ",
                    "export async function ",
                    "export class ",
                    "export const ",
                    "const ",
                    "fn ",
                    "pub fn ",
                    "pub async fn ",
                    "impl ",
                )
                for ln_idx, (line_str, _) in enumerate(tb.line_records, 1):
                    stripped = line_str.lstrip()
                    if stripped.startswith(decl_prefixes) and any(
                        stripped.startswith((f"{pfx}{sym}", "func (")) and sym in stripped
                        for pfx in decl_prefixes
                        for sym in sol_symbols
                    ):
                        windows.append((max(1, ln_idx - 5), min(total_lines, ln_idx + 45)))
                        if len(windows) >= 12:
                            break

            if not windows or total_lines <= 160:
                windows = [(1, min(total_lines, 180))]

            # Merge overlapping intervals
            windows.sort()
            merged_windows: list[list[int]] = []
            for ws, we in windows:
                if merged_windows and ws <= merged_windows[-1][1] + 5:
                    merged_windows[-1][1] = max(merged_windows[-1][1], we)
                else:
                    merged_windows.append([ws, we])

            rendered_lines: list[str] = ["# Copy lines verbatim WITHOUT `<lineno> | ` prefixes when writing edits or diffs."]
            used_chars = len(rendered_lines[0]) + 1
            for ws, we in merged_windows:
                header_line = f"# Lines {ws}-{we} of {tf}"
                if used_chars + len(header_line) + 1 > per_file_budget:
                    break
                rendered_lines.append(header_line)
                used_chars += len(header_line) + 1
                for ln in range(ws, we + 1):
                    text_ln = tb.line_records[ln - 1][0]
                    formatted_ln = f"{ln:4d} | {text_ln}"
                    if used_chars + len(formatted_ln) + 1 > per_file_budget:
                        break
                    rendered_lines.append(formatted_ln)
                    used_chars += len(formatted_ln) + 1
            file_body = "\n".join(rendered_lines)
            if len(target_files) > 1:
                sections.append(f"### Target File: {tf}\n```\n{file_body}\n```")
            else:
                sections.append(file_body)
        else:
            # Sort non-authoritative chunks by score descending so implementation chunks beat L1 headers
            sorted_chunks = sorted(
                matching_chunks,
                key=lambda ch: float(ch.get("relevance_score", 0.5)),
                reverse=True,
            )
            chunk_parts: list[str] = []
            used_chars = 0
            for ch in sorted_chunks[:4]:
                s_ln = ch.get("start_line", 1)
                e_ln = ch.get("end_line", s_ln)
                body = (ch.get("content") or "").strip()
                if not body:
                    continue
                block = f"# Lines {s_ln}-{e_ln}\n{body}"
                if chunk_parts and used_chars + len(block) + 2 > per_file_budget:
                    break
                chunk_parts.append(block[:per_file_budget])
                used_chars += len(block) + 2
            combined_body = "\n\n".join(chunk_parts) if chunk_parts else ""
            if len(target_files) > 1:
                sections.append(f"### Target File: {tf}\n```\n{combined_body}\n```")
            else:
                sections.append(combined_body)

    return _cap_prompt_text("\n\n".join(sections), max_chars, "source snippet")


def _grounding_evidence_for_files(
    target_files: list[str],
    evidence: list[dict[str, Any]],
    baselines: dict[str, TargetFileBaseline],
) -> list[dict[str, Any]]:
    """Includes authoritative baseline contents when verifying hunk context."""
    augmented = list(evidence)
    for tf in target_files:
        norm_tf = normalize_file_path(tf)
        tb = baselines.get(norm_tf)
        if tb is not None and tb.is_complete and tb.content:
            augmented.append({"file_path": tf, "content": tb.content})
    return augmented


def _build_proposal_from_parsed_patch(
    parsed: dict[str, Any],
    default_targets: list[str],
    prompt_target: str,
    evidence: list[dict[str, Any]],
    baselines: dict[str, TargetFileBaseline],
    default_can_safely: bool = False,
) -> PatchProposal:
    """
    Normalizes LLM patch output (supporting structured `edits` compilation or raw `unified_diff`)
    and enforces grounding checks without weakening strict validation.
    """
    can_safely = bool(parsed.get("can_safely_patch", default_can_safely))
    raw_edits = parsed.get("edits") if isinstance(parsed.get("edits"), list) else []
    p_diff = normalize_unified_diff_newlines(parsed.get("unified_diff")) if can_safely else None
    safety_reason = parsed.get("safety_reason")

    if can_safely and raw_edits and baselines:
        compiled_diff, compiled_files, compile_err = compile_edits_to_unified_diff(
            target_baselines=baselines,
            edits=raw_edits,
            default_target_file=default_targets[0] if len(default_targets) == 1 else None,
        )
        if compiled_diff:
            return PatchProposal(
                target_file=", ".join(compiled_files) if compiled_files else prompt_target,
                target_files=compiled_files or default_targets,
                unified_diff=compiled_diff,
                edits=raw_edits,
                patch_explanation=parsed.get("patch_explanation") or "Targeted code fix compiled against authoritative baseline.",
                can_safely_patch=True,
                safety_reason=None,
            )
        elif not p_diff and compile_err:
            return PatchProposal(
                target_file=prompt_target or (", ".join(default_targets) if default_targets else None),
                target_files=default_targets,
                unified_diff=None,
                edits=raw_edits,
                patch_explanation=parsed.get("patch_explanation") or "Structured edit compilation failed; awaiting correction.",
                can_safely_patch=True,
                safety_reason=f"edit_compile_error: {compile_err}",
            )

    p_sections = split_multi_file_diff(p_diff) if p_diff else []
    final_files = [s["file_path"] for s in p_sections] if len(p_sections) > 1 else default_targets
    if can_safely and p_diff:
        grounding_src = _grounding_evidence_for_files(final_files, evidence, baselines)
        hunks_grounded = all(
            verify_hunk_grounding_in_chunks(f, p_diff, grounding_src)
            for f in final_files
        )
        if not hunks_grounded:
            can_safely = False
            p_diff = None
    elif can_safely and not p_diff:
        can_safely = False

    return PatchProposal(
        target_file=", ".join(final_files) if final_files else prompt_target,
        target_files=final_files,
        unified_diff=p_diff,
        edits=raw_edits if raw_edits else [],
        patch_explanation=parsed.get("patch_explanation") or "Targeted code fix grounded in retrieved evidence.",
        can_safely_patch=can_safely,
        safety_reason=safety_reason,
    )


async def generate_patch_node(
    state: IssueSolverState,
    llm_service: LLMService,
    db: Session | None = None,
    github_client: Any | None = None,
) -> dict[str, Any]:
    """
    Generates a unified diff patch based strictly on verified source chunks.
    If evidence is missing, safely suppresses patch creation without hallucinating.
    Reuses precomputed patch from consolidated solution generation when verified.
    Supports on-demand retrieval of target files identified by the solution node.
    """
    repo_id = state.get("repository_id")
    repo_name = state.get("repository_full_name")
    evidence = list(state.get("evidence", []))
    solution = state.get("solution", {})
    node_provenance = dict(state.get("node_provenance") or {})
    precomputed = state.get("precomputed_patch")
    trace_id = state.get("trace_id")
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    step_attempts: list[dict[str, Any]] = []

    target_files = solution.get("target_files", [])
    if isinstance(target_files, str):
        target_files = [f.strip() for f in target_files.split(",") if f.strip()]
    target_file = target_files[0] if target_files else (evidence[0]["file_path"] if evidence else None)

    # Collect candidate target files from solution and precomputed patch
    candidate_targets: list[str] = []
    if target_files:
        candidate_targets.extend(target_files)
    if target_file and target_file not in candidate_targets:
        candidate_targets.append(target_file)
    if precomputed and isinstance(precomputed, dict):
        p_targs = precomputed.get("target_files")
        if isinstance(p_targs, list):
            candidate_targets.extend([str(f).strip() for f in p_targs if f])
        elif precomputed.get("target_file"):
            candidate_targets.extend([f.strip() for f in str(precomputed.get("target_file")).split(",") if f.strip()])
    candidate_targets = list(dict.fromkeys(candidate_targets))

    # On-demand target file retrieval: if solution identified valid target files not yet in evidence,
    # retrieve their indexed source chunks with strict repository isolation and source_type='code'.
    if db is not None and repo_id is not None and candidate_targets:
        for ct in candidate_targets:
            norm_ct = ct.replace("\\", "/").strip().lstrip("/")
            if norm_ct.startswith("a/") or norm_ct.startswith("b/"):
                norm_ct = norm_ct[2:]

            already_in_evidence = any(
                c.get("file_path") and (
                    norm_ct in c.get("file_path").replace("\\", "/").lstrip("/") or
                    c.get("file_path").replace("\\", "/").lstrip("/") in norm_ct
                )
                for c in evidence
            )
            if not already_in_evidence:
                fetched_chunks = (
                    db.query(CodeChunk)
                    .filter(
                        CodeChunk.repository_id == repo_id,
                        CodeChunk.source_type == "code",
                        or_(
                            CodeChunk.file_path == norm_ct,
                            CodeChunk.file_path.ilike(f"%{norm_ct}"),
                            CodeChunk.file_path.endswith(norm_ct),
                        ),
                    )
                    .order_by(CodeChunk.start_line.asc())
                    .limit(6)
                    .all()
                )
                for fc in fetched_chunks:
                    evidence.append({
                        "id": fc.id,
                        "file_path": fc.file_path,
                        "start_line": fc.start_line,
                        "end_line": fc.end_line,
                        "language": fc.language,
                        "repository_name": repo_name,
                        "repository_id": repo_id,
                        "content": fc.content,
                        "relevance_score": 0.99,
                        "metadata": {
                            "file_path": fc.file_path,
                            "source_type": "code",
                            "repository_id": repo_id,
                        },
                    })
        state["evidence"] = evidence

    # Update target_file and target_files after on-demand retrieval if needed
    if not target_files and candidate_targets:
        target_files = candidate_targets
    if not target_file and candidate_targets:
        target_file = candidate_targets[0]

    # 1. Fast-path: Reuse verified precomputed patch from consolidated solution node
    if precomputed and isinstance(precomputed, dict) and precomputed.get("can_safely_patch") is not None:
        p_target = precomputed.get("target_file") or target_file
        p_diff = normalize_unified_diff_newlines(precomputed.get("unified_diff"))

        # Identify all files affected by the precomputed patch
        p_sections = split_multi_file_diff(p_diff) if p_diff else []
        if len(p_sections) > 1:
            p_files = [s["file_path"] for s in p_sections]
        elif precomputed.get("target_files"):
            p_files = precomputed.get("target_files")
        elif p_target:
            p_files = [f.strip() for f in p_target.split(",") if f.strip()]
        else:
            p_files = []

        all_files_grounded = bool(p_files) and all(
            any(
                c.get("file_path") and (
                    f.replace("\\", "/").lstrip("/") in c.get("file_path").replace("\\", "/").lstrip("/") or
                    c.get("file_path").replace("\\", "/").lstrip("/") in f.replace("\\", "/").lstrip("/")
                )
                for c in evidence
            )
            for f in p_files
        )
        hunks_context_valid = all_files_grounded and all(
            verify_hunk_grounding_in_chunks(f, p_diff, evidence)
            for f in p_files
        )

        baselines: dict[str, TargetFileBaseline] = {}
        tree_truncated = False
        if precomputed.get("can_safely_patch") and p_files and all_files_grounded:
            baselines, tree_truncated = await _resolve_target_baselines(
                p_files,
                state,
                evidence,
                github_client=github_client,
            )
            if baselines:
                grounding_src = _grounding_evidence_for_files(p_files, evidence, baselines)
                hunks_context_valid = all(
                    verify_hunk_grounding_in_chunks(f, p_diff, grounding_src)
                    for f in p_files
                )

        if precomputed.get("can_safely_patch") and tree_truncated:
            patch = PatchProposal(
                target_file=None,
                target_files=[],
                unified_diff=None,
                patch_explanation="Patch generation suppressed: GitHub repository tree is truncated and authoritative full-file verification cannot be guaranteed.",
                can_safely_patch=False,
                safety_reason="repository_tree_truncated",
            )
            node_provenance["patch"] = "ai"
            record_workflow_step(
                provider_info,
                step_name="generate_patch",
                status="deterministic_fallback",
                error="repository_tree_truncated",
            )
            return {
                "patch": patch.model_dump(),
                "patch_retry_count": 0,
                "target_baselines": baselines,
                "node_provenance": node_provenance,
                "provider_info": provider_info,
            }
        elif precomputed.get("can_safely_patch") and (not p_files or not all_files_grounded):
            logger.warning(f"Precomputed patch targeted files {p_files} not all grounded in evidence; falling back to standalone generation.")
        elif precomputed.get("can_safely_patch") and not hunks_context_valid:
            logger.warning(f"Precomputed patch hunk context not found in evidence chunks; falling back to standalone generation.")
        elif precomputed.get("can_safely_patch") and not p_diff:
            logger.warning("Precomputed patch claimed safe patching but omitted unified_diff; falling back to standalone generation.")
        else:
            patch = PatchProposal(
                target_file=", ".join(p_files) if p_files else p_target,
                target_files=p_files,
                unified_diff=p_diff if precomputed.get("can_safely_patch") else None,
                patch_explanation=precomputed.get("patch_explanation") or "Targeted code fix grounded in retrieved evidence.",
                can_safely_patch=bool(precomputed.get("can_safely_patch", False)),
                safety_reason=precomputed.get("safety_reason"),
            )
            node_provenance["patch"] = "ai"
            record_workflow_step(
                provider_info,
                step_name="generate_patch",
                status="ai_generated",
            )
            sol_step = (provider_info.get("steps") or {}).get("generate_solution") or {}
            if sol_step.get("provider"):
                gp_step = provider_info["steps"]["generate_patch"]
                gp_step["provider"] = sol_step.get("provider")
                gp_step["model"] = sol_step.get("model")
                gp_step["provider_failover"] = bool(sol_step.get("provider_failover", False))
                gp_step["fallback_used"] = bool(sol_step.get("fallback_used", False))
            return {
                "patch": patch.model_dump(),
                "patch_retry_count": 0,
                "target_baselines": baselines,
                "node_provenance": node_provenance,
                "provider_info": provider_info,
            }

    # 2. Find matching baseline source for the target files
    active_targets = target_files if target_files else ([target_file] if target_file else [])
    grounded_targets = [
        tf for tf in active_targets
        if any(
            c.get("file_path") and (
                tf.replace("\\", "/").lstrip("/") in c.get("file_path").replace("\\", "/").lstrip("/") or
                c.get("file_path").replace("\\", "/").lstrip("/") in tf.replace("\\", "/").lstrip("/")
            )
            for c in evidence
        )
    ]

    # If no chunk matches or target files are unverified, refuse to generate blind patch
    if not grounded_targets or len(grounded_targets) < len(active_targets):
        unverified = [tf for tf in active_targets if tf not in grounded_targets]
        patch = PatchProposal(
            target_file=None,
            target_files=[],
            unified_diff=None,
            patch_explanation=(
                "No verified patch was generated. A safe change requires confirming the failing code path "
                "against repository source and the issue's environment; the report does not contain verified patch context."
            ),
            can_safely_patch=False,
            safety_reason=f"Target files absent from verified repository evidence: {unverified or 'no target file'}",
        )
        node_provenance["patch"] = "ai"
        record_workflow_step(
            provider_info,
            step_name="generate_patch",
            status="deterministic_fallback",
            error=f"Target files absent from verified repository evidence: {unverified or 'no target file'}",
        )
        return {
            "patch": patch.model_dump(),
            "patch_retry_count": 0,
            "node_provenance": node_provenance,
            "provider_info": provider_info,
        }

    # Reconstruct authoritative full-file baselines when live GitHub client is available
    baselines, tree_truncated = await _resolve_target_baselines(
        grounded_targets,
        state,
        evidence,
        github_client=github_client,
    )
    if tree_truncated or (baselines and any(not baselines.get(normalize_file_path(tf), TargetFileBaseline(tf, "", b"", [], False, "none")).is_complete for tf in grounded_targets)):
        incomplete_reasons = [
            f"{tf}: {baselines[normalize_file_path(tf)].rejection_reason}"
            for tf in grounded_targets
            if normalize_file_path(tf) in baselines and not baselines[normalize_file_path(tf)].is_complete
        ]
        patch = PatchProposal(
            target_file=None,
            target_files=[],
            unified_diff=None,
            patch_explanation=(
                "No verified patch was generated because authoritative full-file baseline reconstruction "
                f"could not be confirmed ({'; '.join(incomplete_reasons) or 'incomplete baseline'})."
            ),
            can_safely_patch=False,
            safety_reason="; ".join(incomplete_reasons) or "incomplete_baseline",
        )
        node_provenance["patch"] = "ai"
        record_workflow_step(
            provider_info,
            step_name="generate_patch",
            status="deterministic_fallback",
            error=patch.safety_reason,
        )
        return {
            "patch": patch.model_dump(),
            "patch_retry_count": 0,
            "target_baselines": baselines,
            "node_provenance": node_provenance,
            "provider_info": provider_info,
        }

    prompt_target = ", ".join(grounded_targets)
    impl_steps = _cap_prompt_text("\n".join(solution.get("implementation_steps", [])), 3000, "implementation steps")
    fixed_shell = PATCH_GENERATION_TEMPLATE.format(
        target_file=prompt_target,
        source_snippet="",
        implementation_steps=impl_steps or "Implement defensive validation.",
    )
    snippet_budget = max(
        1000,
        EFFECTIVE_MAX_REQUEST_CHARS - len(PATCH_GENERATION_SYSTEM) - len(fixed_shell),
    )
    source_snippet = _build_patch_source_context(
        grounded_targets,
        evidence,
        state.get("root_cause"),
        baselines,
        solution=solution,
        max_chars=min(13500, snippet_budget),
    )

    prompt = PATCH_GENERATION_TEMPLATE.format(
        target_file=prompt_target,
        source_snippet=source_snippet,
        implementation_steps=impl_steps or "Implement defensive validation.",
    )

    call_start = time.perf_counter()
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt=PATCH_GENERATION_SYSTEM,
            temperature=0.0,
            response_format="json",
            trace_id=trace_id,
        )
        call_lat = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        parsed = resp.parsed_json
        if not parsed or not isinstance(parsed, dict):
            raise ValueError(f"Patch generation LLM returned invalid or empty JSON: {resp.content[:150]}")
        step_attempts.append({
            "node_attempt": 1,
            "status": "ai_generated",
            "provider": resp.provider,
            "model": resp.model,
            "latency_seconds": round(call_lat, 3),
            "provider_failover": resp.provider_failover,
            "fallback_used": resp.fallback_used,
            "provider_attempts": [a.model_dump() for a in resp.attempts],
        })
        patch = _build_proposal_from_parsed_patch(
            parsed=parsed,
            default_targets=grounded_targets,
            prompt_target=prompt_target,
            evidence=evidence,
            baselines=baselines,
            default_can_safely=False,
        )
        node_provenance["patch"] = "ai"
        record_workflow_step(
            provider_info,
            step_name="generate_patch",
            status="ai_generated",
            step_attempts=step_attempts,
            final_resp=resp,
        )
    except Exception as exc:
        call_lat = getattr(exc, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        safe_err, cat = categorize_and_sanitize_error(exc)
        logger.warning(f"[{trace_id}] Patch generation LLM call failed ({safe_err}); suppressing patch.")
        step_attempts.append({
            "node_attempt": 1,
            "status": "failed",
            "latency_seconds": round(call_lat, 3),
            "error": safe_err,
            "error_category": cat,
            "provider_attempts": [a.model_dump() for a in getattr(exc, "attempts", [])] if hasattr(exc, "attempts") else [],
        })
        record_workflow_step(
            provider_info,
            step_name="generate_patch",
            status="deterministic_fallback",
            step_attempts=step_attempts,
            error=safe_err,
            error_category=cat,
        )
        patch = PatchProposal(
            target_file=prompt_target,
            target_files=grounded_targets,
            unified_diff=None,
            patch_explanation=(
                "No verified patch was generated. A safe change requires confirming the failing code path "
                "against repository source and the issue's environment."
            ),
            can_safely_patch=False,
            safety_reason=f"LLM patch generation unavailable: {exc}",
        )
        node_provenance["patch"] = "fallback"

    return {
        "patch": patch.model_dump(),
        "patch_retry_count": 0,
        "target_baselines": baselines,
        "node_provenance": node_provenance,
        "provider_info": provider_info,
    }


# ==============================================================================
# Node 9: Patch Validation Node
# ==============================================================================

async def validate_patch_node(
    state: IssueSolverState,
    db: Session | None = None,
    github_client: Any | None = None,
) -> dict[str, Any]:
    """
    Performs non-destructive in-memory validation of patch syntax, file path,
    evidence grounding, and Python AST parsing without modifying local files or pushing changes.
    Supports single-file and multi-file patches, preferring authoritative GitHub full-file baselines.
    """
    patch = state.get("patch", {})
    evidence = state.get("evidence", [])

    diff_str = patch.get("unified_diff")
    target_file = patch.get("target_file")
    target_files = patch.get("target_files", [])

    if not patch.get("can_safely_patch") or not diff_str:
        if patch.get("can_safely_patch") and str(patch.get("safety_reason") or "").startswith("edit_compile_error:"):
            return {
                "patch_validation": PatchValidationResult(
                    is_valid=False,
                    hunk_structure_valid=False,
                    file_path_valid=True,
                    syntax_valid=False,
                    error_message=patch.get("safety_reason"),
                    in_memory_applied=False,
                    language="text",
                    target_files=target_files or ([target_file] if target_file else []),
                ).model_dump()
            }
        return {
            "patch_validation": PatchValidationResult(
                is_valid=True,  # Absence of patch when context is missing is safe & valid
                hunk_structure_valid=False,
                file_path_valid=True,
                syntax_valid=True,
                error_message=None,
                in_memory_applied=False,
                language="text",
                target_files=target_files or ([target_file] if target_file else []),
            ).model_dump()
        }

    p_sections = split_multi_file_diff(diff_str) if diff_str else []
    patch_file_paths = list(
        dict.fromkeys(
            [s["file_path"] for s in p_sections if s.get("file_path")]
            + [tf for tf in target_files if tf]
            + ([f.strip() for f in target_file.split(",") if f.strip()] if target_file else [])
        )
    )

    baselines, tree_truncated = await _resolve_target_baselines(
        patch_file_paths,
        state,
        evidence,
        github_client=github_client,
    )
    if tree_truncated:
        return {
            "patch_validation": PatchValidationResult(
                is_valid=False,
                hunk_structure_valid=False,
                file_path_valid=True,
                syntax_valid=False,
                error_message="Repository tree is truncated on GitHub; authoritative full-file verification cannot be guaranteed.",
                in_memory_applied=False,
                language="text",
                target_files=patch_file_paths,
            ).model_dump(),
            "target_baselines": baselines,
        }

    primary_target = target_files[0] if target_files else target_file
    matching_chunk = next((c for c in evidence if c.get("file_path") == primary_target), None) if primary_target else None
    baseline_source = matching_chunk.get("content") if matching_chunk else None

    validation_result = validate_unified_diff(
        patch_str=diff_str,
        target_file=target_file,
        baseline_source=baseline_source,
        evidence=evidence,
        target_baselines=baselines if baselines else None,
    )

    result: dict[str, Any] = {"patch_validation": validation_result.model_dump()}
    if baselines:
        result["target_baselines"] = baselines
    return result


# ==============================================================================
# Node 10: Patch Self-Correction Node
# ==============================================================================

async def correct_patch_node(
    state: IssueSolverState,
    llm_service: LLMService,
    db: Session | None = None,
    github_client: Any | None = None,
) -> dict[str, Any]:
    """
    Feeds validation errors back to the LLM for bounded self-correction (max 2 retries).
    """
    patch = state.get("patch", {})
    validation = state.get("patch_validation", {})
    evidence = state.get("evidence", [])
    retry_count = state.get("patch_retry_count", 0)

    target_file = patch.get("target_file")
    target_files = patch.get("target_files", [])
    if isinstance(target_files, str):
        target_files = [f.strip() for f in target_files.split(",") if f.strip()]
    if not target_files and target_file:
        target_files = [f.strip() for f in target_file.split(",") if f.strip()]

    baselines, _ = await _resolve_target_baselines(
        target_files,
        state,
        evidence,
        github_client=github_client,
    )

    trace_id = state.get("trace_id")
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    step_attempts: list[dict[str, Any]] = []

    raw_diff_text = patch.get("unified_diff") or ""
    raw_val_err = validation.get("error_message") or "Invalid unified diff format"
    has_complete_baseline = any(tb.is_complete for tb in baselines.values())
    diff_format_errors = (
        "hunk_line_count_mismatch",
        "misplaced_or_unanchored_hunk",
        "invalid_diff_line_prefix",
        "empty_hunk",
        "malformed_hunk_header",
    )
    if has_complete_baseline and any(err_tok in raw_val_err for err_tok in diff_format_errors):
        raw_val_err = (
            f"{raw_val_err}\n"
            "IMPORTANT: Do NOT manually count @@ hunk headers or return unified_diff when "
            "Baseline Source Lines are shown. Return ONLY exact verbatim `edits` (copied "
            "without `<lineno> | ` prefixes) and set `unified_diff` to null."
        )
    hunk_focus_lines = [int(m) for m in re.findall(r"@@\s*-(\d+)", raw_diff_text)]

    val_err = _cap_prompt_text(
        raw_val_err,
        1200,
        "validation error",
    )
    malformed_patch = _cap_prompt_text(raw_diff_text, 3500, "malformed patch")
    fixed_shell = PATCH_CORRECTION_TEMPLATE.format(
        validation_error=val_err,
        target_file=target_file or "",
        source_snippet="",
        malformed_patch=malformed_patch,
    )
    snippet_budget = max(
        1000,
        EFFECTIVE_MAX_REQUEST_CHARS - len(PATCH_GENERATION_SYSTEM) - len(fixed_shell),
    )
    source_snippet = _build_patch_source_context(
        target_files,
        evidence,
        state.get("root_cause"),
        baselines,
        solution=state.get("solution"),
        max_chars=min(12500, snippet_budget),
        extra_focus_lines=hunk_focus_lines,
    )

    prompt = PATCH_CORRECTION_TEMPLATE.format(
        validation_error=val_err,
        target_file=target_file or "",
        source_snippet=source_snippet,
        malformed_patch=malformed_patch,
    )

    call_start = time.perf_counter()
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt=PATCH_GENERATION_SYSTEM,
            temperature=0.0,
            response_format="json",
            trace_id=trace_id,
        )
        call_lat = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        parsed = resp.parsed_json or {}
        step_attempts.append({
            "node_attempt": 1,
            "status": "ai_generated",
            "provider": resp.provider,
            "model": resp.model,
            "latency_seconds": round(call_lat, 3),
            "provider_failover": resp.provider_failover,
            "fallback_used": resp.fallback_used,
            "provider_attempts": [a.model_dump() for a in resp.attempts],
        })
        corrected_patch = _build_proposal_from_parsed_patch(
            parsed=parsed,
            default_targets=target_files,
            prompt_target=target_file or "",
            evidence=evidence,
            baselines=baselines,
            default_can_safely=True,
        )
        record_workflow_step(
            provider_info,
            step_name="correct_patch",
            status="ai_generated",
            step_attempts=step_attempts,
            final_resp=resp,
        )
    except Exception as exc:
        call_lat = getattr(exc, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        safe_err, cat = categorize_and_sanitize_error(exc)
        logger.warning(f"[{trace_id}] Patch self-correction LLM call failed ({safe_err}); keeping previous patch.")
        step_attempts.append({
            "node_attempt": 1,
            "status": "failed",
            "latency_seconds": round(call_lat, 3),
            "error": safe_err,
            "error_category": cat,
            "provider_attempts": [a.model_dump() for a in getattr(exc, "attempts", [])] if hasattr(exc, "attempts") else [],
        })
        record_workflow_step(
            provider_info,
            step_name="correct_patch",
            status="failed",
            step_attempts=step_attempts,
            error=safe_err,
            error_category=cat,
        )
        corrected_patch = PatchProposal(**patch)

    return {
        "patch": corrected_patch.model_dump(),
        "patch_retry_count": retry_count + 1,
        "provider_info": provider_info,
    }


# ==============================================================================
# Node 11: Verification Test Generation Node
# ==============================================================================

def _detect_test_language_and_framework(
    target_file: str | None,
    target_files: list[str] | None,
    evidence: list[dict[str, Any]] | None,
) -> tuple[str, str]:
    """Infers primary language and idiomatic test framework from target file paths or evidence."""
    candidates: list[str] = []
    if target_files:
        candidates.extend([f for f in target_files if f])
    if target_file:
        candidates.extend([f.strip() for f in str(target_file).split(",") if f.strip()])
    if evidence:
        candidates.extend([str(c.get("file_path")) for c in evidence if c.get("file_path")])

    ext_map = [
        ((".go",), ("Go", "go test")),
        ((".ts", ".tsx"), ("TypeScript", "vitest")),
        ((".js", ".jsx", ".mjs", ".cjs"), ("JavaScript", "jest")),
        ((".rs",), ("Rust", "cargo test")),
        ((".java",), ("Java", "junit")),
        ((".rb",), ("Ruby", "rspec")),
        ((".py",), ("Python", "pytest")),
    ]
    for path in candidates:
        lp = path.strip().lower()
        for exts, pair in ext_map:
            if lp.endswith(exts):
                return pair
    return "Python", "pytest"


async def generate_tests_node(
    state: IssueSolverState,
    llm_service: LLMService,
    db: Session | None = None,
) -> dict[str, Any]:
    """
    Generates targeted automated regression tests grounded in repository evidence and
    verified public APIs, validating Python syntax and repository imports/attributes
    before presenting tests.
    """
    understanding = state.get("understanding", {})
    root_cause = state.get("root_cause", {})
    patch = state.get("patch", {})
    evidence = state.get("evidence", [])
    node_provenance = dict(state.get("node_provenance") or {})
    trace_id = state.get("trace_id")
    provider_info = copy.deepcopy(state.get("provider_info") or {})
    step_attempts: list[dict[str, Any]] = []

    target_language, detected_framework = _detect_test_language_and_framework(
        patch.get("target_file"),
        patch.get("target_files"),
        evidence,
    )

    symbol_index = build_repository_symbol_index(
        db=db,
        repository_id=state.get("repository_id"),
        evidence=evidence,
        baselines=state.get("target_baselines"),
    )
    focus_files: list[str] = []
    if patch.get("target_files"):
        focus_files.extend(patch.get("target_files") or [])
    if patch.get("target_file"):
        focus_files.extend([f.strip() for f in str(patch.get("target_file")).split(",") if f.strip()])
    for cit in (root_cause.get("supporting_citations") or []):
        if isinstance(cit, dict) and cit.get("file_path"):
            focus_files.append(cit["file_path"])

    api_summary = symbol_index.summarize_public_api(focus_files=focus_files, max_chars=1600) or (
        "No static Python symbol summary available; stick strictly to imports visible in code snippets."
    )

    fixed_cap = 2200
    prob_txt = _cap_prompt_text(
        understanding.get("problem_description", state.get("title", "")),
        fixed_cap,
        "problem description",
    )
    mech_txt = _cap_prompt_text(
        root_cause.get("failure_mechanism", "Unspecified failure mechanism"),
        fixed_cap,
        "failure mechanism",
    )
    expl_txt = _cap_prompt_text(
        patch.get("patch_explanation") or "Proposed fix",
        fixed_cap,
        "patch explanation",
    )
    target_lbl = patch.get("target_file") or (", ".join(focus_files[:2]) if focus_files else "Affected component")

    fixed_shell = VERIFICATION_TEST_TEMPLATE.format(
        problem_description=prob_txt,
        failure_mechanism=mech_txt,
        target_file=target_lbl,
        language=target_language,
        test_framework=detected_framework,
        patch_explanation=expl_txt,
        api_context=api_summary,
        evidence_context="",
    )
    evidence_ctx = _budget_evidence_for_prompt(
        evidence,
        system_prompt=VERIFICATION_TEST_SYSTEM,
        fixed_prompt_chars=len(fixed_shell),
        max_evidence_cap=7500,
    )
    prompt = VERIFICATION_TEST_TEMPLATE.format(
        problem_description=prob_txt,
        failure_mechanism=mech_txt,
        target_file=target_lbl,
        language=target_language,
        test_framework=detected_framework,
        patch_explanation=expl_txt,
        api_context=api_summary,
        evidence_context=evidence_ctx,
    )

    test_validation_notes: list[str] = []
    call_start = time.perf_counter()
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt=VERIFICATION_TEST_SYSTEM,
            temperature=0.1,
            response_format="json",
            trace_id=trace_id,
        )
        call_lat = getattr(resp, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        parsed = resp.parsed_json or {}
        test_code = (
            parsed.get("suggested_test_code")
            or parsed.get("test_code")
            or parsed.get("pytest_code")
            or parsed.get("code")
        )
        step_attempts.append({
            "node_attempt": 1,
            "status": "ai_generated",
            "provider": resp.provider,
            "model": resp.model,
            "latency_seconds": round(call_lat, 3),
            "provider_failover": resp.provider_failover,
            "fallback_used": resp.fallback_used,
            "provider_attempts": [a.model_dump() for a in resp.attempts],
        })

        final_resp = resp
        issue_full_text = f"{state.get('title', '')}\n\n{state.get('body', '')}"
        if isinstance(test_code, str) and test_code.strip():
            lang_errs: list[str] = []
            dup_errs: list[str] = []
            if target_language == "Python":
                _, lang_errs = verify_generated_python_test(test_code, symbol_index)
                _, dup_errs = verify_test_against_issue_duplication(
                    test_code, issue_full_text, evidence
                )
            _, rel_errs = verify_test_relevance_to_issue(
                test_code, issue_full_text, understanding, root_cause, evidence
            )
            combined_errs = list(dict.fromkeys(lang_errs + dup_errs + rel_errs))
            ev_covers_targets = evidence_covers_issue_targets(
                issue_full_text, understanding, evidence
            )
            missing_target_evidence = (
                not ev_covers_targets
                and (
                    root_cause.get("is_confirmed") is False
                    or root_cause.get("category") in ("feature_request", "enhancement", "question", "documentation")
                    or diagnosis_reports_missing_context(root_cause, state.get("evidence_analysis"))
                )
            )
            if combined_errs and rel_errs and missing_target_evidence:
                logger.warning(
                    f"[{trace_id}] Generated verification test is unrelated to issue and target evidence is missing ({rel_errs}); withholding test code and returning test specifications."
                )
                test_code = None
                test_validation_notes = [
                    "Executable test code withheld because retrieved repository evidence did not cover the issue's target files and generated code referenced unrelated components; issue-specific test specifications should be used instead."
                ]
            elif combined_errs:
                logger.warning(
                    f"[{trace_id}] Generated verification test failed static/relevance validation ({combined_errs}); attempting 1 bounded repair."
                )
                repair_prompt = _fit_retry_prompt(
                    f"{prompt}\n\nYour previous suggested_test_code failed validation:\n"
                    + "\n".join(f"- {e}" for e in combined_errs[:6])
                    + "\nRewrite using ONLY verified imports/symbols relevant to this specific issue "
                    "(do NOT test unrelated subsystems, do NOT duplicate an already-passing test), "
                    "or set suggested_test_code to null if target source evidence is missing.",
                    VERIFICATION_TEST_SYSTEM,
                )
                retry_start = time.perf_counter()
                try:
                    retry_resp = await llm_service.generate(
                        prompt=repair_prompt,
                        system_prompt=VERIFICATION_TEST_SYSTEM,
                        temperature=0.0,
                        response_format="json",
                        trace_id=trace_id,
                    )
                    retry_lat = getattr(retry_resp, "latency_seconds", None) or round(time.perf_counter() - retry_start, 3)
                    retry_parsed = retry_resp.parsed_json or {}
                    retry_code = (
                        retry_parsed.get("suggested_test_code")
                        or retry_parsed.get("test_code")
                        or retry_parsed.get("pytest_code")
                        or retry_parsed.get("code")
                    )
                    step_attempts.append({
                        "node_attempt": 2,
                        "status": "ai_generated",
                        "provider": retry_resp.provider,
                        "model": retry_resp.model,
                        "latency_seconds": round(retry_lat, 3),
                        "provider_failover": retry_resp.provider_failover,
                        "fallback_used": retry_resp.fallback_used,
                        "provider_attempts": [a.model_dump() for a in retry_resp.attempts],
                    })
                    final_resp = retry_resp
                    retry_lang_errs: list[str] = []
                    retry_dup_errs: list[str] = []
                    if isinstance(retry_code, str) and retry_code.strip():
                        if target_language == "Python":
                            _, retry_lang_errs = verify_generated_python_test(retry_code, symbol_index)
                            _, retry_dup_errs = verify_test_against_issue_duplication(
                                retry_code, issue_full_text, evidence
                            )
                        _, retry_rel_errs = verify_test_relevance_to_issue(
                            retry_code, issue_full_text, understanding, root_cause, evidence
                        )
                        all_retry_errs = list(dict.fromkeys(retry_lang_errs + retry_dup_errs + retry_rel_errs))
                    else:
                        retry_code = None
                        all_retry_errs = []

                    if retry_code and not all_retry_errs:
                        parsed = retry_parsed
                        test_code = retry_code
                    else:
                        if retry_parsed.get("test_scenarios"):
                            parsed["test_scenarios"] = retry_parsed["test_scenarios"]
                        if retry_parsed.get("regression_cases"):
                            parsed["regression_cases"] = retry_parsed["regression_cases"]
                        test_code = None
                        test_validation_notes = [
                            (
                                f"Generated regression test withheld after validation failed: {'; '.join(all_retry_errs[:4])}"
                                if all_retry_errs
                                else "Executable regression test code omitted because target repository evidence was insufficient; returning test specifications."
                            )
                        ]
                except Exception as retry_exc:
                    retry_lat = getattr(retry_exc, "latency_seconds", None) or round(time.perf_counter() - retry_start, 3)
                    safe_re, re_cat = categorize_and_sanitize_error(retry_exc)
                    step_attempts.append({
                        "node_attempt": 2,
                        "status": "failed",
                        "latency_seconds": round(retry_lat, 3),
                        "error": safe_re,
                        "error_category": re_cat,
                        "provider_attempts": [a.model_dump() for a in getattr(retry_exc, "attempts", [])] if hasattr(retry_exc, "attempts") else [],
                    })
                    test_code = None
                    test_validation_notes = [
                        f"Generated regression test withheld due to validation errors ({'; '.join(combined_errs[:3])}) and failed repair ({safe_re})."
                    ]

        if root_cause.get("is_confirmed") is False and test_code:
            test_validation_notes.append(
                "Generated regression test relies on unverified root-cause assumptions because full implementation evidence was incomplete."
            )

        test_plan = VerificationTestPlan(
            test_framework=parsed.get("test_framework") or detected_framework,
            test_scenarios=parsed.get("test_scenarios", ["Verify reproducing input executes without error"]),
            regression_cases=parsed.get("regression_cases", ["Verify legacy inputs retain backwards compatibility"]),
            suggested_test_code=test_code,
            was_executed=False,  # Strictly false: suggested test code is not run automatically
        )
        node_provenance["test_plan"] = "ai" if test_code else "fallback"
        record_workflow_step(
            provider_info,
            step_name="generate_tests",
            status="ai_generated" if test_code else "deterministic_fallback",
            step_attempts=step_attempts,
            final_resp=final_resp if test_code else None,
            error=test_validation_notes[0] if test_validation_notes else None,
        )
    except Exception as exc:
        call_lat = getattr(exc, "latency_seconds", None) or round(time.perf_counter() - call_start, 3)
        safe_err, cat = categorize_and_sanitize_error(exc)
        logger.warning(f"[{trace_id}] Verification test generation LLM call failed ({safe_err}); using fallback.")
        step_attempts.append({
            "node_attempt": 1,
            "status": "failed",
            "latency_seconds": round(call_lat, 3),
            "error": safe_err,
            "error_category": cat,
            "provider_attempts": [a.model_dump() for a in getattr(exc, "attempts", [])] if hasattr(exc, "attempts") else [],
        })
        record_workflow_step(
            provider_info,
            step_name="generate_tests",
            status="deterministic_fallback",
            step_attempts=step_attempts,
            error=safe_err,
            error_category=cat,
        )
        test_plan = VerificationTestPlan(
            test_framework=detected_framework,
            test_scenarios=["Reproduce reported input on candidate code path"],
            regression_cases=["Verify existing unit tests pass"],
            suggested_test_code=None,
            was_executed=False,
        )
        node_provenance["test_plan"] = "fallback"

    out_plan = test_plan.model_dump()
    if test_validation_notes:
        out_plan["validation_notes"] = test_validation_notes
    return {
        "test_plan": out_plan,
        "node_provenance": node_provenance,
        "provider_info": provider_info,
    }


# ==============================================================================
# Node 12: Final Output & Persistence Node
# ==============================================================================

async def finalize_output_node(state: IssueSolverState, db: Session) -> dict[str, Any]:
    """
    Compiles the complete investigation result, updates the database models
    (IssueAnalysis and ActionRecommendation), and guarantees backward-compatible API shapes.
    """
    issue_id = state.get("issue_id")
    root_cause = state.get("root_cause", {})
    understanding = state.get("understanding", {})
    solution = state.get("solution", {})
    patch = state.get("patch", {})
    patch_val = state.get("patch_validation", {})
    test_plan = state.get("test_plan", {})
    evidence = state.get("evidence", [])
    validation = state.get("evidence_validation", {})

    now = datetime.now(timezone.utc)
    repo_id = state.get("repository_id")

    # Affected components: extract file paths ONLY from confirmed citations or verified repository evidence,
    # strictly excluding ungrounded or fabricated file paths
    confirmed_cits = validation.get("confirmed_citations", [])
    ungrounded_paths = {
        normalize_file_path(c.get("file_path"))
        for c in validation.get("ungrounded_citations", [])
        if c.get("file_path")
    }

    # Enforce strict patch validation gate early so non-defect triage checks can reference patch_accepted
    has_candidate_patch = bool(patch.get("can_safely_patch")) and bool(patch.get("unified_diff"))
    patch_validation_passed = bool(patch_val.get("is_valid")) if patch_val else True
    patch_accepted = has_candidate_patch and patch_validation_passed

    diag_lower = " ".join(
        [
            str(understanding.get("summary") or ""),
            str(root_cause.get("root_cause") or ""),
            str(patch.get("safety_reason") or ""),
        ]
    ).lower()
    explicit_non_defect = (
        not patch_accepted
        and not has_candidate_patch
        and understanding.get("category") in ("question", "documentation")
        and any(
            marker in diag_lower
            for marker in (
                "no software failure",
                "no software defect",
                "no bug exists",
                "not a software bug",
                "opened accidentally",
            )
        )
    )

    if state.get("suppress_ungrounded_components") or explicit_non_defect:
        affected_files = []
    elif confirmed_cits:
        raw_affected = [
            normalize_file_path(c.get("file_path"))
            for c in confirmed_cits
            if c.get("file_path")
        ]
        affected_files = filter_relevant_affected_paths(
            candidate_paths=raw_affected,
            issue_text=f"{state.get('title', '')}\n\n{state.get('body', '') or ''}",
            understanding=understanding,
            root_cause=root_cause,
            evidence=evidence,
            evidence_analysis=state.get("evidence_analysis"),
            has_confirmed_citations=True,
            patch_accepted=patch_accepted,
        )
    else:
        # If no citations were confirmed, fall back to repository evidence chunks,
        # strictly excluding paths that were rejected as nonexistent or from another repository
        unverified_file_paths = {
            normalize_file_path(c.get("file_path"))
            for c in validation.get("ungrounded_citations", [])
            if c.get("rejection_reason") in ("file_not_found", "wrong_repository", "no_evidence_available")
        }
        raw_affected = [
            normalize_file_path(e.get("file_path"))
            for e in evidence
            if e.get("file_path")
            and (e.get("repository_id") is None or e.get("repository_id") == repo_id)
            and normalize_file_path(e.get("file_path")) not in unverified_file_paths
        ]
        affected_files = filter_relevant_affected_paths(
            candidate_paths=raw_affected,
            issue_text=f"{state.get('title', '')}\n\n{state.get('body', '') or ''}",
            understanding=understanding,
            root_cause=root_cause,
            evidence=evidence,
            evidence_analysis=state.get("evidence_analysis"),
            has_confirmed_citations=False,
            patch_accepted=patch_accepted,
        )

    # Scoped repository evidence: filter out any chunk not belonging to the repository under investigation
    scoped_evidence = [
        e for e in evidence
        if e.get("repository_id") is None or e.get("repository_id") == repo_id
    ]

    # Strictly exclude unvalidated or rejected patches from final output
    patch_rejection_note: str | None = None
    if has_candidate_patch and not patch_validation_passed:
        err_msg = patch_val.get("error_message") or "Patch failed strict baseline/syntax validation."
        patch_rejection_note = f"Proposed patch withheld after failing strict validation: {err_msg}"

    # Format patch explanation with structured implementation steps header
    steps = solution.get("implementation_steps", [])
    steps_formatted = "\n".join(f"{i+1}. {s}" if not s.strip().startswith(tuple("0123456789")) else s for i, s in enumerate(steps))
    expl = patch.get("patch_explanation") or solution.get("rationale") or "Targeted fix grounded in repository evidence."
    if patch_rejection_note:
        expl = f"{patch_rejection_note}\n\n{expl}"
    if steps:
        full_explanation = f"### Implementation Steps:\n{steps_formatted}\n\n### Design & Rationale:\n{expl}"
    else:
        full_explanation = expl

    # Index status tracking
    repo_id = state.get("repository_id")
    from app.models.code_index_status import CodeIndexStatus
    index_status_rec = db.query(CodeIndexStatus).filter(CodeIndexStatus.repository_id == repo_id).first()
    idx_state = index_status_rec.status if index_status_rec else "not_indexed"
    idx_at = index_status_rec.last_indexed_at if index_status_rec else None

    # Generate structured ActionRecommendations
    category = root_cause.get("category", "bug")
    priority = root_cause.get("priority", "P2_MEDIUM")
    triage_svc = TriageService()
    issue_body = state.get("body", "") or ""

    recommendations = []
    if category == "documentation":
        recommendations = triage_svc._recommendations(
            category="documentation",
            error_type=understanding.get("error_type"),
            has_repro=bool(understanding.get("reproduction_steps")),
            evidence=evidence,
            issue_text=f"{state.get('title', '')}\n\n{issue_body}",
            index_status=idx_state,
            priority=priority,
            priority_basis=root_cause.get("priority_rationale", ""),
        )
    else:
        if priority in ("P0_CRITICAL", "P1_HIGH"):
            recommendations.append({
                "action_type": "triage_label",
                "action_title": "Escalate using reported impact",
                "rationale": root_cause.get("priority_rationale", "High priority based on reported impact"),
                "severity": "critical" if priority == "P0_CRITICAL" else "high",
            })

        if patch_accepted and patch.get("target_file"):
            recommendations.append({
                "action_type": "fix",
                "action_title": f"Review proposed patch in `{patch.get('target_file')}`",
                "rationale": expl,
                "severity": "medium",
            })

        if test_plan.get("suggested_test_code"):
            recommendations.append({
                "action_type": "test",
                "action_title": "Execute verification regression test",
                "rationale": "Verify that suggested test reproduces defect and validates remediation",
                "severity": "medium",
            })

        if not recommendations:
            recommendations = triage_svc._recommendations(
                category=category,
                error_type=understanding.get("error_type"),
                has_repro=bool(understanding.get("reproduction_steps")),
                evidence=evidence,
                issue_text=f"{state.get('title', '')}\n\n{issue_body}",
                index_status=idx_state,
                priority=priority,
                priority_basis=root_cause.get("priority_rationale", ""),
            ) or [{
                "action_type": "investigate",
                "action_title": "Inspect repository source on failing path",
                "rationale": "Verify implementation context against reported behavior",
                "severity": "info",
            }]

    # Provenance tracking (Field-level and overarching)
    node_prov = dict(state.get("node_provenance") or {})
    rc_is_ai = node_prov.get("root_cause") == "ai"
    ae_is_ai = node_prov.get("analyze_evidence") == "ai"
    sol_is_ai = node_prov.get("solution") == "ai"
    patch_is_ai = node_prov.get("patch") == "ai"
    test_is_ai = node_prov.get("test_plan") == "ai"

    field_provenance = {
        "category": "ai_validated" if rc_is_ai else "deterministic_fallback",
        "priority": "ai_validated" if rc_is_ai else "deterministic_fallback",
        "priority_rationale": "ai_validated" if rc_is_ai else "deterministic_fallback",
        "root_cause": "ai_validated" if rc_is_ai else "deterministic_fallback",
        "evidence_analysis": "ai_validated" if ae_is_ai else "deterministic_fallback",
        "recommended_solution": "ai_validated" if sol_is_ai else ("deterministic_fallback" if recommendations else "unavailable"),
        "proposed_code_patch": (
            "ai_validated"
            if (patch_accepted and patch_is_ai)
            else ("deterministic_fallback" if patch_accepted else "unavailable")
        ),
        "verification_test_code": (
            "ai_validated"
            if (test_plan.get("suggested_test_code") and test_is_ai)
            else ("deterministic_fallback" if test_plan.get("suggested_test_code") else "unavailable")
        ),
    }

    # Overarching triage_source:
    # A triage run CANNOT claim to be AI-generated if root_cause (category, priority, hypothesis) was from fallback!
    if rc_is_ai:
        key_nodes = ["understand_issue", "analyze_evidence", "root_cause"]
        ai_count = sum(1 for k in key_nodes if node_prov.get(k) == "ai")
        triage_source = "ai_langgraph" if ai_count == len(key_nodes) else "partial_fallback"
    else:
        triage_source = "deterministic_fallback"

    # Compile execution telemetry summary across all workflow steps
    active_trace_id = state.get("trace_id")
    compiled_provider_info = compile_telemetry_summary(
        state.get("provider_info", {}),
        trace_id=active_trace_id,
    )
    summary = compiled_provider_info.get("summary", {})
    artifact_providers = summary.get("artifact_providers") or {}
    artifact_attribution = summary.get("artifact_attribution") or {}
    if not patch_accepted:
        artifact_providers["patch"] = None
        if isinstance(artifact_attribution.get("patch"), dict):
            artifact_attribution["patch"] = {
                **artifact_attribution["patch"],
                "accepted": False,
                "status": (
                    "rejected"
                    if patch_rejection_note
                    else (
                        "suppressed"
                        if artifact_attribution["patch"].get("status") in (None, "not_executed", "deterministic_fallback")
                        else artifact_attribution["patch"].get("status")
                    )
                ),
            }
    elif not artifact_providers.get("patch") and artifact_providers.get("solution"):
        artifact_providers["patch"] = artifact_providers.get("solution")
        if isinstance(artifact_attribution.get("solution"), dict):
            artifact_attribution["patch"] = {
                **artifact_attribution["solution"],
                "accepted": True,
            }
    elif isinstance(artifact_attribution.get("patch"), dict):
        artifact_attribution["patch"]["accepted"] = True

    summary["artifact_providers"] = artifact_providers
    summary["artifact_attribution"] = artifact_attribution
    if state.get("baseline_resolution"):
        summary["baseline_resolution"] = state.get("baseline_resolution")

    logger.info(
        f"[{active_trace_id}] Finalizing diagnosis for issue #{state.get('issue_number')} "
        f"(status: {summary.get('execution_status')}, provider: {summary.get('llm_provider')}, "
        f"model: {summary.get('llm_model')}, calls: {summary.get('logical_calls_count')}, "
        f"attempts: {summary.get('provider_attempts_count')}, retries: {summary.get('node_retries_count')})."
    )

    symbol_index = build_repository_symbol_index(
        db=db,
        repository_id=repo_id,
        evidence=evidence,
        baselines=state.get("target_baselines"),
    )
    symbol_notes = verify_text_symbol_references(
        f"{root_cause.get('failure_mechanism', '')}\n{full_explanation}",
        symbol_index,
    )
    test_val_notes = list(test_plan.get("validation_notes") or [])
    merged_assumptions = list(root_cause.get("uncertainties") or [])
    for extra_note in (
        ([patch_rejection_note] if patch_rejection_note else [])
        + [
            f"Citation in '{u.get('file_path')}' could not be verified in repository evidence ({u.get('rejection_reason', 'unverified')})."
            for u in validation.get("ungrounded_citations", [])
        ]
        + symbol_notes
        + test_val_notes
    ):
        if extra_note and extra_note not in merged_assumptions:
            merged_assumptions.append(extra_note)
    if not merged_assumptions:
        merged_assumptions = [
            "RepoMind has not run the issue's reproduction or independently verified its reported behavior."
        ]

    raw_hypothesis = root_cause.get("failure_mechanism", "Failure mechanism under investigation.")
    grounding_unverified = (
        root_cause.get("is_confirmed") is False
        or validation.get("grounding_status") == "UNGROUNDED"
    )
    if grounding_unverified and raw_hypothesis and not any(
        marker in raw_hypothesis.lower()
        for marker in ("unverified", "does not establish", "insufficient", "author-reported")
    ):
        final_hypothesis = (
            "Unverified hypothesis (insufficient grounded source evidence): "
            + raw_hypothesis
        )
    else:
        final_hypothesis = raw_hypothesis

    # Prepare IssueAnalysis dictionary
    analysis_values = {
        "category": category,
        "priority": priority,
        "confidence": float(root_cause.get("confidence", 0.85)),
        "model_version": "repomind-langgraph-v2.1.2",
        "triage_source": triage_source,
        "field_provenance": field_provenance,
        "trace_id": active_trace_id or summary.get("trace_id"),
        "llm_provider": summary.get("llm_provider"),
        "llm_model": summary.get("llm_model"),
        "provider_failover": bool(summary.get("provider_failover", False)),
        "fallback_used": bool(summary.get("fallback_used", False)),
        "execution_status": summary.get("execution_status", "ai_generated"),
        "provider_info": compiled_provider_info,
        "root_cause_hypothesis": final_hypothesis,
        "error_type": understanding.get("error_type"),
        "stack_trace_detected": bool(understanding.get("has_stack_trace")),
        "reproduction_steps_detected": bool(understanding.get("reproduction_steps")),
        "extracted_stack_trace": understanding.get("stack_trace"),
        "affected_components": affected_files,
        "issue_facts": [
            {"kind": "github_issue", "label": f"Issue #{state.get('issue_number')}", "value": state.get("title")},
            {"kind": "reporter_claim", "label": "Reported Problem", "value": understanding.get("problem_description", state.get("title"))},
        ] + triage_svc._reported_context_facts(issue_body),
        "repository_evidence": scoped_evidence,
        "assumptions": merged_assumptions,
        "priority_rationale": root_cause.get("priority_rationale", "Impact rating evaluated from evidence"),
        "repository_index_status": idx_state,
        "repository_indexed_at": idx_at,
        "source_content_digest": TriageService.issue_content_digest(state.get("title", ""), state.get("body", "")),
        "fix_target_file": patch.get("target_file") if patch_accepted else None,
        "proposed_code_patch": patch.get("unified_diff") if patch_accepted else None,
        "verification_test_code": test_plan.get("suggested_test_code"),
        "patch_explanation": full_explanation,
        "analyzed_at": now,
    }

    # Persist or update in database
    analysis_rec = db.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue_id).first()
    if analysis_rec:
        for k, v in analysis_values.items():
            setattr(analysis_rec, k, v)
    else:
        analysis_rec = IssueAnalysis(issue_id=issue_id, **analysis_values)
        db.add(analysis_rec)
    db.flush()

    # Persist action recommendations
    db.query(ActionRecommendation).filter(ActionRecommendation.issue_id == issue_id).delete()
    for rec in recommendations:
        db.add(ActionRecommendation(
            issue_id=issue_id,
            action_type=rec["action_type"],
            action_title=rec["action_title"],
            rationale=rec["rationale"],
            severity=rec["severity"],
            created_at=now,
        ))
    db.commit()
    db.refresh(analysis_rec)

    final_result = GraphInvestigationResult(
        issue_id=issue_id,
        category=analysis_values["category"],
        priority=analysis_values["priority"],
        confidence=analysis_values["confidence"],
        model_version=analysis_values["model_version"],
        triage_source=triage_source,
        field_provenance=field_provenance,
        root_cause_hypothesis=analysis_values["root_cause_hypothesis"],
        error_type=analysis_values["error_type"],
        stack_trace_detected=analysis_values["stack_trace_detected"],
        reproduction_steps_detected=analysis_values["reproduction_steps_detected"],
        extracted_stack_trace=analysis_values["extracted_stack_trace"],
        affected_components=affected_files,
        issue_facts=analysis_values["issue_facts"],
        repository_evidence=evidence,
        assumptions=analysis_values["assumptions"],
        priority_rationale=analysis_values["priority_rationale"],
        repository_index_status=analysis_values["repository_index_status"],
        repository_indexed_at=analysis_values["repository_indexed_at"],
        fix_target_file=analysis_values["fix_target_file"],
        proposed_code_patch=analysis_values["proposed_code_patch"],
        verification_test_code=analysis_values["verification_test_code"],
        patch_explanation=analysis_values["patch_explanation"],
        solution_summary=expl,
        implementation_steps=steps,
        retrieval_hops=state.get("retrieval_hop_count", 1),
        evidence_sufficiency=validation.get("is_sufficient", False),
        patch_validation=PatchValidationResult(**patch_val) if patch_val else None,
        test_plan=VerificationTestPlan(**test_plan) if test_plan else None,
        investigation_status="completed" if validation.get("is_sufficient") else "insufficient_evidence",
        trace_id=active_trace_id or summary.get("trace_id"),
        provider_info=compiled_provider_info,
        analyzed_at=now,
    )

    return {
        "final_analysis": final_result.model_dump(),
        "status": "completed",
    }
