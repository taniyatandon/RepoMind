from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import logging
import math
import re
import threading
import time
from typing import Any, Sequence

from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

# Stopwords ignored for lexical matching and query term scoring
CHAT_STOP_WORDS = frozenset({
    "a", "about", "across", "after", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "between", "both", "but", "by",
    "can", "change", "code", "could", "current",
    "describe", "detail", "details", "did", "do", "does", "done", "during",
    "each", "explain",
    "file", "files", "find", "fix", "for", "from", "function", "functions",
    "get", "give", "go",
    "had", "handle", "handled", "handles", "has", "have", "having", "here", "how",
    "i", "if", "implement", "implemented", "implementation", "in", "info", "information",
    "into", "is", "it", "its",
    "just",
    "know",
    "line", "lines", "list", "logic",
    "make", "manage", "many", "may", "me", "mechanism", "method", "methods", "more", "most",
    "need", "new", "no", "not", "now",
    "of", "on", "only", "or", "other", "our", "out", "over", "overview",
    "part", "please", "project", "provide",
    "question",
    "repo", "repository", "return", "run",
    "see", "service", "should", "show", "small", "smallest", "so", "some", "source", "step", "structure", "such", "system",
    "tell", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "to", "trace",
    "under", "up", "use", "used", "using", "usually",
    "verify", "via",
    "was", "way", "we", "were", "what", "when", "where", "which", "while", "who", "why", "will", "with", "work", "works", "would",
    "you", "your",
})

# Generic ambiguous words that frequently appear in unrelated domains (e.g. "engine session", "client config")
AMBIGUOUS_CONCEPT_TERMS = frozenset({
    "session", "sessions", "user", "users", "client", "clients", "config", "configuration",
    "token", "tokens", "key", "keys", "provider", "providers", "handler", "handlers",
    "process", "data", "state", "status", "context", "metadata", "manager", "service",
    "validate", "validation", "check", "security", "access", "identity",
})

# Concept lexicon for intent-aware expansion and conceptual coverage checks
DOMAIN_CONCEPT_GROUPS: dict[str, dict[str, Any]] = {
    "authentication": {
        "strong": frozenset({
            "authenticate", "authenticate_user", "oauth", "oauth2",
            "oauth2passwordbearer", "jwt", "jsonwebtoken", "argon2", "bcrypt", "passlib",
            "pbkdf2", "login", "signin", "signup", "password", "passwd", "hash_password",
            "check_password", "get_current_user", "verify_password", "create_access_token",
            "verify_token", "decode_jwt", "bearer", "passport", "nextauth", "auth0",
            "clerk", "cognito", "keycloak", "saml", "oidc", "basicauth",
            "credentials_exception", "auth_middleware",
        }),
        "supporting": frozenset({
            "auth", "authentication", "authenticator", "authorize", "authorization",
            "register", "registration", "credentials", "credential", "principal",
            "whoami", "unauthenticated", "unauthorized", "401", "403",
        }),
        "expansions": ["authenticate", "login", "jwt", "oauth", "password", "credentials", "verify_token", "get_current_user"],
    },
    "session_management": {
        "strong": frozenset({
            "express-session", "session_store", "sessionstore", "session_id", "sessionid",
            "sessionmiddleware", "cookie-session", "set_cookie", "set-cookie", "httponly",
            "refresh_token", "refreshtoken", "revoke_token", "invalidate_session",
            "destroy_session", "logout", "signout", "create_session", "get_session",
            "session_cookie", "csrf", "redis_session", "jwt_expiration", "access_token_expire",
        }),
        "supporting": frozenset({
            "cookie", "cookies", "session", "sessions", "invalidate", "revoke", "expire",
            "expiration", "ttl", "logout", "refresh",
        }),
        "expansions": ["cookie", "refresh_token", "logout", "invalidate", "session_store", "expire", "jwt"],
    },
    "database": {
        "strong": frozenset({
            "sqlalchemy", "declarative_base", "sessionmaker", "sessionlocal", "alembic",
            "migration", "migrations", "sqlite", "postgres", "postgresql", "psycopg2",
            "prisma", "typeorm", "sequelize", "mongoose", "knex", "drizzle", "pymongo",
            "foreignkey", "column", "primary_key", "create_all", "autocommit", "create_engine",
        }),
        "supporting": frozenset({
            "database", "db", "orm", "model", "models", "schema", "table", "tables",
            "query", "persist", "persistence", "repository", "crud", "commit", "rollback",
        }),
        "expansions": ["sqlalchemy", "model", "schema", "migration", "database", "query", "commit"],
    },
    "error_handling": {
        "strong": frozenset({
            "exception_handler", "exception_handlers", "httpexception", "requestvalidationerror",
            "jsonable_encoder", "status_code", "traceback", "try_catch", "error_boundary",
            "onerror", "fallback", "circuit_breaker",
        }),
        "supporting": frozenset({
            "error", "errors", "exception", "exceptions", "raise", "catch", "except",
            "retry", "timeout", "fail", "failure", "422", "500", "status",
        }),
        "expansions": ["exception", "handler", "status_code", "fallback", "retry", "timeout"],
    },
    "architecture": {
        "strong": frozenset({
            "fastapi", "apiversion", "include_router", "apirouter", "create_app",
            "uvicorn", "middleware", "lifespan", "entrypoint", "router", "controllers",
        }),
        "supporting": frozenset({
            "architecture", "component", "components", "module", "modules", "pipeline",
            "workflow", "overview", "structure", "layer", "layers", "service", "services",
        }),
        "expansions": ["router", "service", "main", "app", "middleware"],
    },
    "execution_flow": {
        "strong": frozenset({
            "dispatch", "middleware", "endpoint", "route_handler", "request_handler",
            "solve_dependencies", "get_request_handler", "lifecycle", "pipeline",
        }),
        "supporting": frozenset({
            "flow", "request", "response", "endpoint", "route", "handler", "call",
            "trace", "sequence", "step", "invoke",
        }),
        "expansions": ["handler", "route", "dispatch", "request", "response"],
    },
    "security_secrets": {
        "strong": frozenset({
            "secret_key", "jwt_secret_key", "api_key", "apikey", "hmac", "sha256",
            "encrypt", "decrypt", "cryptography", "fernet", "redact", "sanitize",
            "authorization", "bearer", "getenv", "os.environ", "pydantic_settings",
        }),
        "supporting": frozenset({
            "secret", "secrets", "credential", "credentials", "env", "token", "signature",
            "security", "key", "keys", "private_key",
        }),
        "expansions": ["secret_key", "api_key", "credential", "env", "encrypt", "sanitize"],
    },
    "dependencies": {
        "strong": frozenset({
            "depends", "inject", "provider", "importer", "import", "caller", "callee",
        }),
        "supporting": frozenset({
            "depend", "depends", "dependency", "dependencies", "consumer", "caller", "impact", "break",
        }),
        "expansions": ["import", "depends", "caller", "service"],
    },
}

QUESTION_TRIGGERS: dict[str, tuple[str, ...]] = {
    "authentication": ("authentication", "authenticate", "auth", "login", "sign in", "signup", "register", "oauth", "jwt", "password"),
    "session_management": ("session", "sessions", "cookie", "cookies", "logout", "invalidate", "refresh token", "token expiration"),
    "database": ("database", "migration", "migrations", "model", "models", "persisted", "persistence", "orm", "schema", "sql"),
    "error_handling": ("error handling", "exception", "exceptions", "failures handled", "retry", "fallback", "status code", "500", "422"),
    "change_impact": ("what might break", "break if", "impact", "blast radius", "affected if"),
    "dependencies": ("depend on", "depends on", "dependencies", "dependents", "consumers"),
    "cross_file_tracing": ("complete flow", "end to end", "end-to-end", "from api route to", "trace"),
    "execution_flow": ("what happens when", "execution flow", "request flow", "lifecycle", "when called"),
    "security": ("secret", "secrets", "credential", "credentials", "api key", "encryption", "security"),
    "architecture": ("architecture", "main components", "overview", "structure", "how does this repo work"),
    "code_explanation": ("how this function works", "how does", "explain", "what does"),
}

ANAPHORIC_FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|this|that|these|those|they|them|theirs|same|above|previous|former|latter)\b",
    re.IGNORECASE,
)

TEST_PATH_PATTERN = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|specs|fixtures?|mocks?)/|\.(?:test|spec)\.[a-z0-9]+$",
    re.IGNORECASE,
)

COMMENT_OR_STRING_LINE_PATTERN = re.compile(r"^\s*(?:#|//|/\*|\*|\*/|\"\"\"|''')")


@dataclass
class QueryAnalysis:
    original_query: str
    processed_query: str
    expanded_query: str
    question_category: str
    explicit_files: list[str]
    explicit_symbols: list[str]
    lexical_terms: list[str]
    concept_names: list[str]
    concept_strong_terms: set[str]
    concept_supporting_terms: set[str]
    expansion_terms: list[str]
    is_follow_up: bool
    is_solution: bool
    is_test: bool
    is_architecture: bool
    is_complex_implementation: bool
    required_aspects: list[str]


@dataclass(frozen=True, slots=True)
class QueryRouteDecision:
    route: str  # "general_ai" | "repo_grounded" | "hybrid"
    reason: str
    has_repo_intent: bool
    has_general_intent: bool
    needs_repo_onboarding: bool = False


@dataclass
class EvidenceValidationResult:
    status: str  # "sufficient" | "partial" | "contradictory" | "insufficient"
    selected_chunks: list[dict[str, Any]]
    rejected_chunks: list[dict[str, Any]]
    covered_aspects: list[str]
    missing_aspects: list[str]
    contradictions: list[str]
    reason: str
    top_score: float


@dataclass(frozen=True, slots=True)
class ChatTelemetryEvent:
    timestamp: float
    conversation_id: int
    repository_id: int | None
    original_query: str
    processed_query: str
    question_category: str
    retrieval_channels: tuple[str, ...]
    candidate_counts: dict[str, int]
    top_scores: list[float]
    selected_count: int
    rejected_count: int
    rejected_reasons: dict[str, int]
    context_tokens_est: int
    evidence_status: str
    insufficient_evidence: bool
    response_mode: str
    provider_attempts: list[dict[str, Any]]
    provider_failover: bool
    citation_valid_count: int
    citation_dropped_count: int
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float


class ChatTelemetryRecorder:
    """Thread-safe bounded telemetry recorder for chatbot RAG quality and reliability diagnostics."""

    def __init__(self, max_events: int = 200):
        self._lock = threading.Lock()
        self._events: deque[ChatTelemetryEvent] = deque(maxlen=max(10, int(max_events)))

    def reset(self) -> None:
        with self._lock:
            self._events.clear()

    def record(self, event: ChatTelemetryEvent) -> None:
        with self._lock:
            self._events.append(event)
        logger.info(
            "chat_rag_telemetry conv=%d repo=%s cat=%s channels=%s candidates=%s selected=%d rejected=%d "
            "status=%s mode=%s insufficient=%s failover=%s cites_ok=%d cites_dropped=%d "
            "tokens_est=%d retrieval_ms=%.1f gen_ms=%.1f total_ms=%.1f",
            event.conversation_id,
            event.repository_id,
            event.question_category,
            ",".join(event.retrieval_channels) or "none",
            event.candidate_counts,
            event.selected_count,
            event.rejected_count,
            event.evidence_status,
            event.response_mode,
            event.insufficient_evidence,
            event.provider_failover,
            event.citation_valid_count,
            event.citation_dropped_count,
            event.context_tokens_est,
            event.retrieval_latency_ms,
            event.generation_latency_ms,
            event.total_latency_ms,
        )

    def recent_events(self, limit: int = 20) -> list[ChatTelemetryEvent]:
        with self._lock:
            return list(self._events)[-max(1, int(limit)):]


_CHAT_TELEMETRY = ChatTelemetryRecorder()


def get_chat_telemetry() -> ChatTelemetryRecorder:
    return _CHAT_TELEMETRY


def reset_chat_telemetry() -> None:
    _CHAT_TELEMETRY.reset()


def is_test_file_path(file_path: str | None) -> bool:
    norm = (file_path or "").replace("\\", "/").strip()
    return bool(TEST_PATH_PATTERN.search(norm))


def extract_strict_code_symbols(text: str) -> list[str]:
    """
    Extracts genuine code identifier candidates (snake_case, camelCase, PascalCase,
    UPPER_CASE constants, backticked identifiers, or direct function calls) rather than
    treating ordinary English prose words like 'user', 'session', or 'implemented' as symbols.
    """
    candidates: list[str] = []

    # 1. Backticked code tokens like `session_store` or `AuthService` (excluding paths)
    for bt in re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,})`", text):
        if bt.lower() not in CHAT_STOP_WORDS:
            candidates.append(bt)

    # 2. Direct function call patterns: foo(...)
    for fn in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(", text):
        if fn.lower() not in CHAT_STOP_WORDS:
            candidates.append(fn)

    # 3. Code-cased identifiers in free text (snake_case, camelCase, PascalCase, UPPER_SNAKE)
    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text):
        if tok.lower() in CHAT_STOP_WORDS:
            continue
        has_underscore = "_" in tok
        has_internal_upper = bool(re.search(r"[a-z][A-Z]", tok))
        # Genuine PascalCase requires at least two capitalized segments (e.g. JadxProvider, UserSession),
        # so ordinary sentence-initial words ("Turn", "Authentication", "Database") are not treated as symbols.
        is_pascal = bool(re.match(r"^[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*$", tok))
        is_upper_const = bool(re.match(r"^[A-Z][A-Z0-9_]{2,}$", tok)) and ("_" in tok or len(tok) >= 3)
        if has_underscore or has_internal_upper or is_pascal or is_upper_const:
            candidates.append(tok)

    return list(dict.fromkeys(candidates))


def detect_question_category(query: str) -> str:
    lower = query.lower()
    # Multi-category precedence so specific tracing/flow/change-impact intents take precedence over broad nouns
    ordered_categories = (
        "cross_file_tracing",
        "change_impact",
        "dependencies",
        "execution_flow",
        "authentication",
        "session_management",
        "database",
        "error_handling",
        "security",
        "architecture",
        "code_explanation",
    )
    for cat in ordered_categories:
        triggers = QUESTION_TRIGGERS.get(cat, ())
        if any(re.search(rf"\b{re.escape(t)}\b", lower) for t in triggers):
            return cat
    return "general"


def is_contextual_follow_up(current_query: str, prior_messages: list[Any]) -> bool:
    """
    Determines whether the user message depends on prior dialogue turns (e.g. contains pronouns
    like 'it'/'that', or is a short fragment without explicit files/symbols/standalone concepts)
    versus introducing a self-contained new question.
    """
    if not prior_messages:
        return False
    clean = current_query.strip()
    lower = clean.lower()
    words = re.findall(r"[A-Za-z0-9_]+", lower)

    # Explicit pronoun / reference back to prior turn
    if ANAPHORIC_FOLLOWUP_PATTERN.search(clean) and not _has_self_contained_subject(clean):
        return True

    # Very short fragment (e.g. "how about errors?", "where is it stored?", "fix it")
    if len(words) <= 6 and not _has_self_contained_subject(clean):
        return True

    # Explicit "what happens next", "and validation?", etc.
    if lower.startswith(("and ", "what about ", "how about ", "also ", "why does it", "where is it")):
        return True

    return False


def _has_self_contained_subject(query: str) -> bool:
    lower = query.lower()
    non_stop = [
        w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", lower)
        if w not in CHAT_STOP_WORDS and w not in {"it", "this", "that", "those", "they"}
    ]
    # A full multi-concept question with >= 3 content words (or explicit file/code symbol) stands alone
    has_file = bool(re.search(r"(?:[\w.-]+[/\\])*[\w.-]+\.(?:py|js|ts|tsx|jsx|go|rs|java)", query))
    has_symbol = bool(extract_strict_code_symbols(query))
    return has_file or has_symbol or len(non_stop) >= 3


def analyze_chat_query(
    query: str,
    prior_messages: list[Any] | None = None,
    *,
    is_solution: bool = False,
    is_test: bool = False,
    is_architecture: bool = False,
) -> QueryAnalysis:
    """
    Performs intent-aware query analysis while preserving the original user question,
    filtering generic prose stopwords, selectively inheriting conversation history ONLY for
    genuine follow-ups, and generating bounded concept expansions.
    """
    clean_q = (query or "").strip()
    prior_msgs = prior_messages or []
    follow_up = is_contextual_follow_up(clean_q, prior_msgs)

    explicit_files = [
        m for m in re.findall(r"(?:[\w.-]+[/\\])*[\w.-]+\.(?:py|js|ts|tsx|jsx|json|yaml|yml|md|go|rs|java|sql)", clean_q)
        if not m.startswith("...")
    ]
    explicit_symbols = extract_strict_code_symbols(clean_q)

    # Inherit prior symbols/files ONLY when this turn is genuinely a follow-up
    dialogue_terms: list[str] = []
    if follow_up and prior_msgs:
        for pm in prior_msgs[-4:]:
            pm_content = getattr(pm, "content", "") or ""
            p_files = [
                m for m in re.findall(r"(?:[\w.-]+[/\\])*[\w.-]+\.(?:py|js|ts|tsx|jsx|go|rs|sql)", pm_content)
                if not m.startswith("...")
            ]
            for pf in p_files:
                if pf not in explicit_files:
                    explicit_files.append(pf)
            for ps in extract_strict_code_symbols(pm_content):
                if ps not in explicit_symbols:
                    explicit_symbols.append(ps)
                if ps not in dialogue_terms:
                    dialogue_terms.append(ps)

    question_category = detect_question_category(clean_q)
    raw_words = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+", clean_q)]
    lexical_terms = [
        w for w in raw_words
        if len(w) >= 2 and w not in CHAT_STOP_WORDS
    ]
    # Add sub-tokens from strict symbols (e.g. request_validation -> validation)
    for sym in explicit_symbols:
        for part in re.split(r"_|(?=[A-Z])", sym):
            pl = part.lower().strip()
            if len(pl) >= 3 and pl not in CHAT_STOP_WORDS and pl not in lexical_terms:
                lexical_terms.append(pl)
    lexical_terms = list(dict.fromkeys(lexical_terms))

    # Identify active software concepts from question text
    lower_q = clean_q.lower()
    active_concepts: list[str] = []
    concept_strong: set[str] = set()
    concept_supporting: set[str] = set()
    expansion_terms: list[str] = []

    for cname, spec in DOMAIN_CONCEPT_GROUPS.items():
        all_group_terms = spec["strong"] | spec["supporting"]
        if any(
            re.search(rf"\b{re.escape(term)}\b", lower_q)
            for term in all_group_terms
        ):
            active_concepts.append(cname)
            concept_strong |= spec["strong"]
            concept_supporting |= spec["supporting"]
            for exp in spec["expansions"]:
                if exp not in lexical_terms and exp not in expansion_terms:
                    expansion_terms.append(exp)

    # Required aspects for multi-aspect questions (detects partial vs complete coverage)
    required_aspects: list[str] = []
    if "authentication" in active_concepts:
        required_aspects.append("authentication")
    if "session_management" in active_concepts:
        required_aspects.append("session_management")
    if "database" in active_concepts:
        required_aspects.append("database")
    if "error_handling" in active_concepts:
        required_aspects.append("error_handling")
    if "security_secrets" in active_concepts and "authentication" not in required_aspects:
        required_aspects.append("security_secrets")
    if not required_aspects and lexical_terms:
        required_aspects.append(question_category)

    processed_parts = list(dict.fromkeys(lexical_terms + explicit_symbols[:4]))
    if follow_up and dialogue_terms:
        processed_parts.extend([t for t in dialogue_terms[:4] if t not in processed_parts])
    processed_query = " ".join(processed_parts) if processed_parts else clean_q

    # Bounded expansion (avoid blindly diluting with too many terms)
    exp_slice = expansion_terms[:6]
    expanded_query = f"{clean_q} {' '.join(exp_slice)}".strip() if exp_slice else clean_q
    if follow_up and dialogue_terms:
        expanded_query = f"{expanded_query} {' '.join(dialogue_terms[:4])}".strip()

    is_complex_impl = (
        not is_solution
        and (
            question_category in {
                "authentication", "session_management", "architecture",
                "execution_flow", "database", "error_handling", "cross_file_tracing",
            }
            or len(required_aspects) >= 2
            or "how " in lower_q
            or "trace " in lower_q
        )
    )

    return QueryAnalysis(
        original_query=clean_q,
        processed_query=processed_query,
        expanded_query=expanded_query,
        question_category=question_category,
        explicit_files=explicit_files[:6],
        explicit_symbols=explicit_symbols[:8],
        lexical_terms=lexical_terms[:16],
        concept_names=active_concepts,
        concept_strong_terms=concept_strong,
        concept_supporting_terms=concept_supporting,
        expansion_terms=exp_slice,
        is_follow_up=follow_up,
        is_solution=is_solution,
        is_test=is_test,
        is_architecture=is_architecture or question_category == "architecture",
        is_complex_implementation=is_complex_impl,
        required_aspects=required_aspects,
    )


def _split_code_lines_into_code_vs_comment(content: str) -> tuple[str, str]:
    """Separates executable/structural code lines from comment-only lines."""
    code_lines: list[str] = []
    comment_lines: list[str] = []
    for raw_line in (content or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if COMMENT_OR_STRING_LINE_PATTERN.match(stripped):
            comment_lines.append(stripped)
        else:
            code_lines.append(raw_line)
    return "\n".join(code_lines), "\n".join(comment_lines)


def _aspect_evidence_in_chunk(
    chunk: dict[str, Any],
    aspect: str,
) -> tuple[int, int, bool]:
    """
    Returns `(strong_hits, supporting_hits, code_only_hit)` for a specific required aspect
    within a single code chunk.
    """
    group = DOMAIN_CONCEPT_GROUPS.get(aspect)
    if not group:
        return 0, 0, False

    content = chunk.get("content") or ""
    fpath = (chunk.get("file_path") or "").replace("\\", "/").lower()
    code_text, _comment_text = _split_code_lines_into_code_vs_comment(content)
    code_tokens = set(re.findall(r"[a-zA-Z0-9_]+", f"{code_text} {fpath}".lower()))
    all_tokens = set(re.findall(r"[a-zA-Z0-9_]+", f"{content} {fpath}".lower()))

    # Split snake_case & camelCase identifiers inside code lines so verifyJwtToken -> verify, jwt, token
    expanded_code_tokens = set(code_tokens)
    for tok in list(code_tokens):
        for part in re.split(r"_", tok):
            if len(part) >= 2:
                expanded_code_tokens.add(part)
    # Also scan camelCase on raw code_text
    for raw_tok in re.findall(r"[A-Za-z][A-Za-z0-9]+", code_text):
        for cp in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)", raw_tok):
            if len(cp) >= 2:
                expanded_code_tokens.add(cp.lower())

    strong_code_hits = len(group["strong"] & expanded_code_tokens)
    supporting_code_hits = len(group["supporting"] & expanded_code_tokens)
    return strong_code_hits, supporting_code_hits, strong_code_hits > 0 or supporting_code_hits > 0


def extract_called_or_imported_symbols(chunks: list[dict[str, Any]], limit: int = 8) -> list[str]:
    """
    Extracts candidate callee/helper/imported symbol names referenced inside retrieved code
    chunks so 1-hop cross-file resolution can fetch complementary callee definitions.
    """
    symbols: list[str] = []
    skip = {
        "print", "len", "str", "int", "float", "bool", "dict", "list", "set", "tuple",
        "range", "enumerate", "isinstance", "getattr", "setattr", "super", "type", "open",
        "ValueError", "TypeError", "KeyError", "RuntimeError", "HTTPException", "Exception",
        "JSONResponse", "Response", "Request", "Depends", "Query", "Field", "Path", "Body",
        "console", "Promise", "Error", "Object", "Array", "String", "Number", "Boolean", "Math",
    }
    for ch in chunks[:4]:
        code_text, _ = _split_code_lines_into_code_vs_comment(ch.get("content") or "")
        # Call expressions foo(...) or await foo(...)
        for sym in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\s*\(", code_text):
            if sym not in skip and sym.lower() not in CHAT_STOP_WORDS and sym not in symbols:
                symbols.append(sym)
        # Relative / local imports: from ... import X, Y  OR  import { X, Y } from "./..."
        for imp_group in re.findall(r"from\s+\S+\s+import\s+([A-Za-z0-9_,\s]+)", code_text):
            for sym in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\b", imp_group):
                if sym not in skip and sym not in symbols:
                    symbols.append(sym)
        for ts_group in re.findall(r"import\s+(?:type\s+)?\{([^}]+)\}\s+from\s+[\"']\.\.?/", code_text):
            for sym in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\b", ts_group):
                if sym not in skip and sym not in symbols:
                    symbols.append(sym)
    return symbols[:limit]


def score_candidate_multi_signal(
    candidate: dict[str, Any],
    analysis: QueryAnalysis,
    query_embedding: list[float] | None = None,
    embedding_service: EmbeddingService | None = None,
) -> dict[str, Any]:
    """
    Computes multi-signal evidence quality scores for a single candidate chunk:
    - semantic_score: cosine similarity when compatible embedding vector exists (or upstream Qdrant score)
    - lexical_score: stopword-filtered query token overlap in executable code & path
    - concept_coverage: fraction of query domain concepts backed by non-trivial code matches
    - path_symbol_score: exact file path / real symbol definition alignment
    - specificity_penalty: penalizes test files (unless requested), comment-only hits, and
      ambiguous single-word false positives (e.g. 'session' without auth/cookie/store/db context)
    """
    content = candidate.get("content") or ""
    file_path = (candidate.get("file_path") or "").replace("\\", "/")
    file_lower = file_path.lower()
    code_text, _ = _split_code_lines_into_code_vs_comment(content)

    # 1. Semantic similarity (either Qdrant MiniLM score from channel or 128D cosine)
    emb_vec = candidate.get("embedding")
    raw_up_sim = float(candidate.get("raw_vector_sim") or 0.0)
    is_high_upstream_general = (
        not analysis.concept_names
        and not analysis.explicit_symbols
        and not analysis.explicit_files
        and candidate.get("channel") == "rag_hybrid"
        and raw_up_sim >= 0.70
    )
    if candidate.get("channel") == "qdrant":
        semantic_score = float(candidate.get("relevance_score") or 0.0)
    elif embedding_service is not None and query_embedding is not None and emb_vec:
        semantic_score = EmbeddingService.cosine_similarity(query_embedding, emb_vec)
    elif is_high_upstream_general:
        semantic_score = min(1.0, raw_up_sim)
    else:
        semantic_score = min(1.0, raw_up_sim)

    # 2. Stopword-filtered lexical overlap against executable code & file path
    code_and_path = f"{code_text} {file_path}"
    raw_code_tokens = set(re.findall(r"[A-Za-z0-9_]+", code_and_path.lower()))
    expanded_code_tokens = set(raw_code_tokens)
    for raw_tok in re.findall(r"[A-Za-z][A-Za-z0-9_]+", code_and_path):
        for p in re.split(r"_|(?=[A-Z])", raw_tok):
            pl = p.lower().strip()
            if len(pl) >= 2:
                expanded_code_tokens.add(pl)

    # Meaningful lexical terms exclude overly generic domain-agnostic verbs/nouns
    specific_query_terms = [
        t for t in analysis.lexical_terms
        if t not in CHAT_STOP_WORDS and len(t) >= 2
    ]
    non_ambiguous_query_terms = [
        t for t in specific_query_terms
        if t not in AMBIGUOUS_CONCEPT_TERMS
    ]
    matched_specific = [t for t in specific_query_terms if t in expanded_code_tokens]
    matched_non_ambiguous = [t for t in non_ambiguous_query_terms if t in expanded_code_tokens]
    lexical_score = (len(matched_specific) / len(specific_query_terms)) if specific_query_terms else 0.0

    # 3. File path and strict code symbol alignment
    path_symbol_score = 0.0
    exact_file_hit = any(
        file_lower == ef.lower().lstrip("/") or file_lower.endswith("/" + ef.lower().lstrip("/")) or file_lower.endswith(ef.lower().lstrip("/"))
        for ef in analysis.explicit_files
    )
    if exact_file_hit:
        path_symbol_score += 0.45

    matched_symbols: list[str] = []
    symbol_is_definition = False
    for sym in analysis.explicit_symbols:
        if re.search(rf"\b{re.escape(sym)}\b", content):
            matched_symbols.append(sym)
            if re.search(
                rf"\b(?:def|async\s+def|class|function|const|let|var|func|fn|type|interface)\s+{re.escape(sym)}\b",
                content,
            ):
                symbol_is_definition = True

    if matched_symbols:
        path_symbol_score += 0.35 if symbol_is_definition else 0.22

    # Meaningful path token relevance (e.g. src/security.py, auth.py, oauth2.py, models.py)
    path_parts = set(re.findall(r"[a-z0-9]+", file_lower))
    path_term_hits = [t for t in (specific_query_terms + analysis.expansion_terms) if t in path_parts and len(t) >= 3]
    if path_term_hits:
        path_symbol_score += min(0.20, 0.10 * len(set(path_term_hits)))

    # 4. Concept & aspect coverage (guards against "engine session" matching auth questions!)
    aspect_strong_hits = 0
    aspect_supporting_hits = 0
    matched_aspects: list[str] = []
    weak_ambiguous_only = False
    relationship_match = bool(candidate.get("relationship_match"))

    if analysis.concept_names:
        for cname in analysis.concept_names:
            s_hits, sup_hits, in_code = _aspect_evidence_in_chunk(candidate, cname)
            aspect_strong_hits += s_hits
            aspect_supporting_hits += sup_hits
            if s_hits >= 1 or (sup_hits >= 2 and in_code):
                matched_aspects.append(cname)
        concept_coverage = min(1.0, len(matched_aspects) / max(1, len(analysis.concept_names)))
        # Detect ambiguous single-word matches like only "session" or "user" without strong auth/session constructs
        if aspect_strong_hits == 0 and aspect_supporting_hits <= 1 and not matched_symbols and not exact_file_hit and not relationship_match:
            weak_ambiguous_only = True
    else:
        concept_coverage = lexical_score

    # Check if matches exist only in comments/strings (no executable code signal)
    all_tokens_full = set(re.findall(r"[A-Za-z0-9_]+", f"{content} {file_path}".lower()))
    comment_only_match = False
    if not code_text.strip():
        comment_only_match = True
    elif not exact_file_hit and not matched_symbols and not relationship_match and aspect_strong_hits == 0 and not matched_non_ambiguous:
        if any(t in all_tokens_full for t in specific_query_terms) and not matched_specific:
            comment_only_match = True
    elif not exact_file_hit and not matched_symbols and not relationship_match and aspect_strong_hits == 0 and aspect_supporting_hits == 0:
        # Matched concept term (e.g. "authentication") ONLY inside comments/docstrings, zero executable tokens
        if any(t in all_tokens_full for t in analysis.concept_strong_terms):
            comment_only_match = True

    # 5. Penalties
    is_test = is_test_file_path(file_path)
    test_penalty = 0.25 if (is_test and not analysis.is_test and not exact_file_hit) else 0.0
    if comment_only_match:
        ambiguity_penalty = 0.30
    elif weak_ambiguous_only:
        ambiguity_penalty = 0.28
    else:
        ambiguity_penalty = 0.0

    # Check cross-domain negative signal for auth/session queries on non-auth files matching "session" once
    # (e.g. "probe java before starting a new engine session", "redacted credentials" test helper)
    is_redaction_only = bool(re.search(r"\bredact(?:ed|ion)?\w*credentials\b", content, re.IGNORECASE)) and aspect_strong_hits == 0
    if is_redaction_only and analysis.question_category in {"authentication", "session_management"}:
        ambiguity_penalty += 0.20

    # Weighted multi-signal score
    raw_score = (
        (0.28 * semantic_score)
        + (0.28 * lexical_score)
        + (0.26 * concept_coverage)
        + min(0.45, path_symbol_score)
        + (0.22 if relationship_match else 0.0)
        + min(0.16, 0.08 * aspect_strong_hits)
    )
    final_score = round(max(0.0, min(1.0, raw_score - test_penalty - ambiguity_penalty)), 4)

    # Strong evidence eligibility flag for rerank & validation
    is_meaningful_match = bool(
        exact_file_hit
        or matched_symbols
        or relationship_match
        or is_high_upstream_general
        or (aspect_strong_hits >= 1 and not is_test and not comment_only_match)
        or (len(matched_non_ambiguous) >= 2 and not comment_only_match and (not is_test or analysis.is_test))
        or (
            analysis.is_architecture
            and (
                bool(re.search(r"(?:main|app|server|index|__init__|router|core)\.", file_lower))
                or "import " in code_text
                or "from " in code_text
            )
            and semantic_score >= 0.10
        )
        or (analysis.is_test and is_test and (len(matched_specific) >= 1 or semantic_score >= 0.20))
    )

    signals = {
        "semantic_score": round(semantic_score, 4),
        "lexical_score": round(lexical_score, 4),
        "concept_coverage": round(concept_coverage, 4),
        "path_symbol_score": round(min(0.45, path_symbol_score), 4),
        "relationship_match": relationship_match,
        "aspect_strong_hits": aspect_strong_hits,
        "aspect_supporting_hits": aspect_supporting_hits,
        "matched_aspects": matched_aspects,
        "matched_symbols": matched_symbols,
        "matched_non_ambiguous": matched_non_ambiguous,
        "exact_file_hit": exact_file_hit,
        "is_test_file": is_test,
        "comment_only_match": comment_only_match,
        "weak_ambiguous_only": weak_ambiguous_only,
        "is_meaningful_match": is_meaningful_match,
    }
    enriched = dict(candidate)
    enriched["rerank_score"] = final_score
    enriched["relevance_score"] = final_score
    enriched["evidence_signals"] = signals
    return enriched


def detect_contradictions(chunks: list[dict[str, Any]], analysis: QueryAnalysis) -> list[str]:
    """
    Checks selected verified chunks for genuine conflicting configurations or behaviors
    (for example contradictory security/auth constants or conflicting error status codes).
    """
    if len(chunks) < 2:
        return []
    contradictions: list[str] = []

    # Check conflicting constant assignments for uppercase settings keys (e.g., JWT_ALGORITHM / AUTH_MODE)
    setting_values: dict[str, list[tuple[str, str]]] = {}
    for ch in chunks:
        fpath = ch.get("file_path") or ""
        for m in re.finditer(r"^\s*([A-Z][A-Z0-9_]{3,})\s*(?::\s*[^=\n]+)?=\s*([^\n#]+)", ch.get("content") or "", re.M):
            key = m.group(1).strip()
            val = m.group(2).strip().rstrip(",")
            if val and len(val) <= 60:
                setting_values.setdefault(key, []).append((val, fpath))

    for key, entries in setting_values.items():
        distinct_vals = list({v for v, _ in entries})
        distinct_files = list({fp for _, fp in entries})
        if len(distinct_vals) > 1 and len(distinct_files) > 1:
            contradictions.append(
                f"Conflicting values for `{key}` across {distinct_files[0]} ({distinct_vals[0]}) and {distinct_files[1]} ({distinct_vals[1]})."
            )

    # Check conflicting HTTP auth/validation error statuses when same concept handled in 2 places
    if analysis.question_category in {"authentication", "session_management", "error_handling"}:
        status_sources: dict[str, set[str]] = {}
        for ch in chunks:
            fpath = ch.get("file_path") or ""
            if is_test_file_path(fpath):
                continue
            for code_val in re.findall(r"\bstatus_code\s*=\s*(?:HTTP_)?(401|403|422|500)\b", ch.get("content") or ""):
                status_sources.setdefault(code_val, set()).add(fpath)
        if "401" in status_sources and "403" in status_sources and status_sources["401"] != status_sources["403"]:
            f401 = next(iter(status_sources["401"]))
            f403 = next(iter(status_sources["403"]))
            if "auth" in f401.lower() or "security" in f401.lower():
                contradictions.append(
                    f"Different auth rejection status codes observed: HTTP 401 in `{f401}` vs HTTP 403 in `{f403}`."
                )

    return contradictions[:3]


def validate_retrieved_evidence(
    reranked_candidates: list[dict[str, Any]],
    analysis: QueryAnalysis,
    *,
    repository_id: int | None = None,
    max_selected: int = 8,
    max_per_file: int = 3,
    token_budget_chars: int = 9600,
    min_score: float = 0.24,
) -> EvidenceValidationResult:
    """
    Validates retrieved & reranked chunks before LLM prompt assembly.
    Rejects irrelevant, duplicate, cross-repo, test-only (when unrequested), and ambiguous
    single-keyword matches, and classifies evidence as sufficient, partial, contradictory,
    or insufficient.
    """
    rejected: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []

    for item in reranked_candidates:
        fpath = (item.get("file_path") or "").replace("\\", "/")
        sig = item.get("evidence_signals") or {}
        score = float(item.get("rerank_score") or 0.0)

        # Repository isolation guard
        item_repo_id = item.get("repository_id")
        if repository_id is not None and item_repo_id is not None and item_repo_id != repository_id:
            rejected.append({
                "file_path": fpath,
                "start_line": item.get("start_line"),
                "end_line": item.get("end_line"),
                "score": score,
                "reason": "cross_repository_mismatch",
            })
            continue

        if sig.get("comment_only_match"):
            rejected.append({
                "file_path": fpath,
                "start_line": item.get("start_line"),
                "end_line": item.get("end_line"),
                "score": score,
                "reason": "comment_or_string_only",
            })
            continue

        if sig.get("weak_ambiguous_only"):
            rejected.append({
                "file_path": fpath,
                "start_line": item.get("start_line"),
                "end_line": item.get("end_line"),
                "score": score,
                "reason": "ambiguous_keyword_without_implementation_support",
            })
            continue

        if sig.get("is_test_file") and not analysis.is_test and not sig.get("exact_file_hit"):
            # Only exclude test files unless tests explicitly requested or matched directly
            if score < 0.35 or not sig.get("matched_symbols"):
                rejected.append({
                    "file_path": fpath,
                    "start_line": item.get("start_line"),
                    "end_line": item.get("end_line"),
                    "score": score,
                    "reason": "test_file_deprioritized_for_implementation_query",
                })
                continue

        if not sig.get("is_meaningful_match") and score < 0.38:
            rejected.append({
                "file_path": fpath,
                "start_line": item.get("start_line"),
                "end_line": item.get("end_line"),
                "score": score,
                "reason": "insufficient_code_relevance",
            })
            continue

        if score < min_score:
            rejected.append({
                "file_path": fpath,
                "start_line": item.get("start_line"),
                "end_line": item.get("end_line"),
                "score": score,
                "reason": f"below_relevance_threshold_{min_score}",
            })
            continue

        eligible.append(item)

    if not eligible:
        top_raw = float(reranked_candidates[0].get("rerank_score") or 0.0) if reranked_candidates else 0.0
        return EvidenceValidationResult(
            status="insufficient",
            selected_chunks=[],
            rejected_chunks=rejected,
            covered_aspects=[],
            missing_aspects=list(analysis.required_aspects),
            contradictions=[],
            reason="No retrieved chunks passed multi-signal relevance and implementation validation.",
            top_score=top_raw,
        )

    # Deduplicate overlapping line spans & duplicate content while enforcing per-file diversity & token budget
    eligible.sort(
        key=lambda x: (
            bool((x.get("evidence_signals") or {}).get("exact_file_hit")),
            bool((x.get("evidence_signals") or {}).get("matched_symbols")),
            float(x.get("rerank_score") or 0.0),
        ),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    seen_spans: list[tuple[int | None, str, int, int]] = []
    seen_hashes: set[tuple[int | None, str, str]] = set()
    file_counts: dict[tuple[int | None, str], int] = {}
    used_chars = 0

    for item in eligible:
        repo_key = item.get("repository_id")
        fpath = (item.get("file_path") or "").replace("\\", "/").strip()
        sline = int(item.get("start_line") or 0)
        eline = int(item.get("end_line") or sline)
        content = item.get("content") or ""
        score = float(item.get("rerank_score") or 0.0)

        chash = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()
        if (repo_key, fpath, chash) in seen_hashes:
            rejected.append({
                "file_path": fpath, "start_line": sline, "end_line": eline,
                "score": score, "reason": "duplicate_content",
            })
            continue

        # Skip heavily overlapping spans in same file (>=70% line overlap)
        overlaps = False
        for sr, sf, ss, se in seen_spans:
            if sr == repo_key and sf == fpath:
                inter = max(0, min(eline, se) - max(sline, ss) + 1)
                span_len = max(1, min(eline - sline + 1, se - ss + 1))
                if inter / span_len >= 0.70:
                    overlaps = True
                    break
        if overlaps:
            rejected.append({
                "file_path": fpath, "start_line": sline, "end_line": eline,
                "score": score, "reason": "overlapping_line_span",
            })
            continue

        cap = max_per_file + 1 if (item.get("evidence_signals") or {}).get("exact_file_hit") else max_per_file
        if file_counts.get((repo_key, fpath), 0) >= cap:
            rejected.append({
                "file_path": fpath, "start_line": sline, "end_line": eline,
                "score": score, "reason": "per_file_diversity_cap",
            })
            continue

        chunk_chars = min(len(content), 1400) + 120
        if selected and (used_chars + chunk_chars > token_budget_chars):
            rejected.append({
                "file_path": fpath, "start_line": sline, "end_line": eline,
                "score": score, "reason": "context_token_budget_reached",
            })
            continue

        seen_hashes.add((repo_key, fpath, chash))
        seen_spans.append((repo_key, fpath, sline, eline))
        file_counts[(repo_key, fpath)] = file_counts.get((repo_key, fpath), 0) + 1
        selected.append(item)
        used_chars += chunk_chars
        if len(selected) >= max_selected:
            break

    if not selected:
        return EvidenceValidationResult(
            status="insufficient",
            selected_chunks=[],
            rejected_chunks=rejected,
            covered_aspects=[],
            missing_aspects=list(analysis.required_aspects),
            contradictions=[],
            reason="All candidates filtered during deduplication/budgeting.",
            top_score=float(eligible[0].get("rerank_score") or 0.0),
        )

    # Determine aspect completeness across selected evidence
    covered_aspects: list[str] = []
    missing_aspects: list[str] = []
    for aspect in analysis.required_aspects:
        if aspect in DOMAIN_CONCEPT_GROUPS:
            has_aspect = any(
                aspect in ((c.get("evidence_signals") or {}).get("matched_aspects") or [])
                for c in selected
            )
            if has_aspect:
                covered_aspects.append(aspect)
            else:
                missing_aspects.append(aspect)
        else:
            covered_aspects.append(aspect)

    has_explicit_symbol_or_file = any(
        bool((c.get("evidence_signals") or {}).get("matched_symbols"))
        or bool((c.get("evidence_signals") or {}).get("exact_file_hit"))
        for c in selected
    )

    contradictions = detect_contradictions(selected, analysis)
    if contradictions:
        status = "contradictory"
        reason = "Conflicting implementation evidence detected across retrieved files."
    elif has_explicit_symbol_or_file:
        status = "sufficient"
        reason = "Retrieved code defines or references the requested symbol/file."
    elif missing_aspects and covered_aspects:
        status = "partial"
        reason = f"Evidence covers {', '.join(covered_aspects)}, but lacks verified code for {', '.join(missing_aspects)}."
    elif not covered_aspects and analysis.required_aspects and all(a in DOMAIN_CONCEPT_GROUPS for a in analysis.required_aspects):
        return EvidenceValidationResult(
            status="insufficient",
            selected_chunks=[],
            rejected_chunks=rejected,
            covered_aspects=[],
            missing_aspects=list(analysis.required_aspects),
            contradictions=[],
            reason="Retrieved code does not cover any requested domain aspect.",
            top_score=float(selected[0].get("rerank_score") or 0.0),
        )
    else:
        status = "sufficient"
        reason = "Validated code evidence supports the question."

    return EvidenceValidationResult(
        status=status,
        selected_chunks=selected,
        rejected_chunks=rejected,
        covered_aspects=covered_aspects,
        missing_aspects=missing_aspects,
        contradictions=contradictions,
        reason=reason,
        top_score=float(selected[0].get("rerank_score") or 0.0),
    )


def validate_citations(
    selected_chunks: list[dict[str, Any]],
    *,
    repository_id: int | None,
    repository_name: str | None,
) -> tuple[list[dict[str, Any]], int]:
    """
    Validates citation records against selected evidence chunks:
    - Repository ownership/scope match
    - Valid non-empty file_path and positive start_line <= end_line
    - Deduplication across exact (file_path, start_line, end_line)
    """
    valid: list[dict[str, Any]] = []
    dropped = 0
    seen: set[tuple[str, int, int]] = set()

    for c in selected_chunks:
        c_repo_id = c.get("repository_id")
        if repository_id is not None and c_repo_id is not None and c_repo_id != repository_id:
            dropped += 1
            continue

        fpath = (c.get("file_path") or "").replace("\\", "/").strip()
        if not fpath:
            dropped += 1
            continue

        try:
            sline = int(c.get("start_line") or 0)
            eline = int(c.get("end_line") or 0)
        except (TypeError, ValueError):
            dropped += 1
            continue

        if sline < 1 or eline < sline:
            dropped += 1
            continue

        content = c.get("content") or ""
        if not content.strip():
            dropped += 1
            continue

        key = (fpath, sline, eline)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)

        valid.append({
            "id": c.get("id"),
            "file_path": fpath,
            "start_line": sline,
            "end_line": eline,
            "language": c.get("language") or "text",
            "repository_id": c_repo_id if c_repo_id is not None else repository_id,
            "repository_name": c.get("repository_name") or repository_name,
            "relevance_score": round(float(c.get("rerank_score", c.get("relevance_score", 0.0)) or 0.0), 4),
            "snippet": content[:280] + ("..." if len(content) > 280 else ""),
            "matched_aspects": (c.get("evidence_signals") or {}).get("matched_aspects") or [],
        })

    return valid, dropped


def verify_answer_citations(
    answer_text: str,
    citations: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """
    Checks file path references in generated assistant text against verified retrieved citations.
    Flags or qualifies any ungrounded file reference so unsupported paths are never presented as verified.
    """
    if not answer_text or not citations:
        return answer_text, []

    valid_paths = {c["file_path"] for c in citations if c.get("file_path")}
    referenced_paths = re.findall(
        r"`((?:[\w.-]+/)*[\w.-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|sql|yml|yaml))(?::\d+(?:-\d+)?)?`",
        answer_text,
    )
    unverified: list[str] = []
    for rp in dict.fromkeys(referenced_paths):
        if not any(vp == rp or vp.endswith("/" + rp) or rp.endswith("/" + vp) for vp in valid_paths):
            unverified.append(rp)

    if unverified:
        note = (
            "\n\n> **Verification Notice:** References to unretrieved file(s) "
            f"({', '.join(f'`{p}`' for p in unverified[:5])}) could not be verified against retrieved repository evidence."
        )
        return answer_text.rstrip() + note, unverified
    return answer_text, []


def format_retrieval_only_fallback(
    analysis: QueryAnalysis,
    validation: EvidenceValidationResult,
    citations: list[dict[str, Any]],
    *,
    error_detail: str | None = None,
) -> tuple[str, str]:
    """
    Produces safe, honest responses when AI inference is unavailable (Cases A-F) without
    ever misrepresenting irrelevant evidence or claiming unverified complete implementations.
    Returns `(answer_text, response_mode)`.
    """
    if validation.status == "insufficient" or not citations:
        msg = (
            "I couldn't find sufficiently relevant code evidence in this repository to answer this question reliably."
        )
        if validation.missing_aspects:
            aspects_human = ", ".join(a.replace("_", " ") for a in validation.missing_aspects)
            msg += f"\n\nChecked repository code could not confirm implementation of: {aspects_human}."
        return msg, "insufficient_evidence"

    lines = [
        "**AI answer generation could not complete** (primary/fallback model providers are temporarily unavailable). "
        "Showing **retrieval-only** verified repository locations matching your question — full runtime behavior has not been synthesized:"
    ]
    if validation.missing_aspects:
        lines.append(
            f"\n**Partially covered aspects only** — missing evidence for: {', '.join(a.replace('_', ' ') for a in validation.missing_aspects)}."
        )
    if validation.contradictions:
        lines.append("\n**Conflicting evidence observed:** " + " ".join(validation.contradictions))

    lines.append("\n**Relevant retrieved files:**")
    for idx, cite in enumerate(citations[:6], 1):
        snippet_lines = [ln.strip() for ln in (cite.get("snippet") or "").splitlines() if ln.strip()]
        sig_preview = ""
        for ln in snippet_lines:
            if ln.startswith(("def ", "async def ", "class ", "export ", "function ", "const ", "router.", "@")):
                sig_preview = f" — `{ln[:90]}`"
                break
        lines.append(f"{idx}. `{cite['file_path']}` (lines {cite['start_line']}-{cite['end_line']}){sig_preview}")

    lines.append("\n*(Retrieval-only fallback: inspect the cited snippets below or retry when the AI model service is available.)*")
    return "\n".join(lines), "retrieval_only"


def format_insufficient_evidence_response(
    analysis: QueryAnalysis,
    validation: EvidenceValidationResult,
) -> str:
    """Deterministic insufficient-evidence response when retrieved code does not support the query."""
    aspects = validation.missing_aspects or analysis.required_aspects
    base = "I couldn't find sufficiently relevant code evidence in this repository to answer this question reliably."
    if aspects:
        human = ", ".join(a.replace("_", " ") for a in aspects)
        return (
            f"{base}\n\n"
            f"### Missing or Unverified Implementation\n"
            f"- No verified source files or implementations were found for **{human}** in the indexed code of this repository.\n"
            f"- Try checking whether this feature lives in another repository/service or ensure code indexing is up to date."
        )
    return base


def build_grounded_prompts(
    repo_full_name: str,
    analysis: QueryAnalysis,
    validation: EvidenceValidationResult,
    citations: list[dict[str, Any]],
    evidence_blocks: list[str],
    history_lines: list[str],
    *,
    is_multi_repo: bool = False,
) -> tuple[str, str]:
    """Constructs system and user prompts tailored to question category and evidence completeness."""
    if is_multi_repo:
        assistant_intro = (
            f"You are RepoMind's Multi-Repository Engineering Assistant across the user's indexed repositories ({repo_full_name}).\n"
            "Your role is to analyze, explain, and propose grounded solutions using strictly verified source code evidence from those repositories.\n\n"
        )
        scope_rule = (
            f"1. Cross-Repository Focus: Answer the user's actual question strictly using evidence from {repo_full_name}. "
            "Always attribute each finding to its specific repository and never conflate code from different repositories.\n"
        )
    else:
        assistant_intro = (
            f"You are RepoMind's Repository-Specific Engineering Assistant for '{repo_full_name}'.\n"
            "Your role is to analyze, explain, and propose grounded solutions for this repository using strictly verified source code evidence.\n\n"
        )
        scope_rule = f"1. Repository Focus: Answer the user's actual question strictly for '{repo_full_name}'.\n"

    system_prompt = (
        assistant_intro
        + "CORE OPERATIONAL RULES:\n"
        + scope_rule
        + "2. Strict Evidence Grounding: Base every technical claim STRICTLY on CURRENT RETRIEVED REPOSITORY EVIDENCE.\n"
        "   - NEVER fabricate classes, functions, endpoints, middleware, auth mechanisms, or database models.\n"
        "   - DO NOT treat past dialogue context as verified repository evidence.\n"
        "3. Exact Citations: Cite exact file paths and line ranges (e.g., `path/to/file.py:20-35`) close to each claim they support"
        + (" along with the repository name.\n" if is_multi_repo else ".\n")
        + "4. Epistemic Precision: Clearly distinguish Verified Facts (directly in code), Reasonable Inferences, and Unknowns / Missing Evidence.\n"
        "5. Execution & Cross-File Tracing: Only describe caller -> callee -> handler chains directly observed in retrieved code; do not assume imported modules are invoked without call-site evidence.\n"
        "6. Do NOT mention internal retrieval mechanisms, chunk IDs, or generic filler that could apply to any codebase."
    )

    if analysis.is_solution:
        system_prompt += (
            "\n\n=== PROPOSED SOLUTION INSTRUCTIONS ===\n"
            "The user has requested a solution, patch, or fix. Provide a complete Proposed Solution formatted with these 8 sections:\n"
            "1. Root Cause Summary: Evidence-grounded explanation with exact file and line citations.\n"
            "2. Target File(s): Exact repository file paths and line numbers requiring modification.\n"
            "3. Modification Rationale: Why each file must change and how it resolves the root cause.\n"
            "4. Unified Diff Patch: A syntactically valid unified diff (`--- a/<path>\\n+++ b/<path>\\n@@ -start,count +start,count @@\\n...`) grounded strictly in the retrieved code.\n"
            "5. Detailed Explanation & Side-Effect Assessment: Explanation of the changes and safety assessment.\n"
            "6. Regression Tests: Concrete test cases (test file, test function name, assertions) verifying the fix.\n"
            "7. Patch Validation Results: State AST validation status and syntax soundness of proposed changes.\n"
            "8. Limitations & Edge Cases: State any unverified edge cases or remaining unknowns.\n\n"
            "NOTE: If the retrieved repository evidence is insufficient to safely produce a valid code patch, explain exactly what evidence is missing instead of fabricating code."
        )
    elif analysis.is_complex_implementation:
        system_prompt += (
            "\n\n=== STRUCTURED IMPLEMENTATION EXPLANATION ===\n"
            "Explain what the actual retrieved code does. When relevant to the question, organize your response using these sections (omit sections not supported by or not applicable to the question):\n"
            "1. **How It Works**\n"
            "2. **Important Components**\n"
            "3. **Request or Execution Flow**\n"
            "4. **Data Persistence**\n"
            "5. **Security & Error Handling**\n"
            "6. **Relevant Source References**\n"
            "7. **Limitations & Unverified Behavior**"
        )

    if validation.status == "partial" and validation.missing_aspects:
        system_prompt += (
            "\n\n=== PARTIAL EVIDENCE CONSTRAINT ===\n"
            f"The retrieved evidence covers ONLY: {', '.join(validation.covered_aspects)}.\n"
            f"It does NOT verify: {', '.join(validation.missing_aspects)}.\n"
            "Answer ONLY the verified portion clearly, cite exact files/lines, and explicitly state which requested parts could not be verified from the repository."
        )
    elif validation.status == "contradictory" and validation.contradictions:
        system_prompt += (
            "\n\n=== CONTRADICTORY EVIDENCE CONSTRAINT ===\n"
            "Conflicting implementation evidence was detected across files:\n"
            + "\n".join(f"- {c}" for c in validation.contradictions)
            + "\nPresent both conflicting behaviors accurately with citations; do NOT invent a reconciliation."
        )

    evidence_section = (
        "=== CURRENT RETRIEVED REPOSITORY EVIDENCE ===\n"
        + ("\n\n".join(evidence_blocks) if evidence_blocks else "No direct code matches retrieved for this question.")
    )
    history_section = (
        "=== RECENT DIALOGUE CONTEXT (Reference Only) ===\n"
        + ("\n".join(history_lines) if history_lines else "None (starting new topic).")
    )
    user_prompt = (
        f"{evidence_section}\n\n"
        f"{history_section}\n\n"
        f"=== CURRENT USER QUESTION ===\n"
        f"{analysis.original_query}\n\n"
        f"Provide an accurate, repository-specific markdown answer grounded only in verified code."
    )
    return system_prompt, user_prompt


_TECH_ACRONYMS_AND_PROPER_NOUNS = frozenset({
    "JWT", "SQL", "NOSQL", "REST", "OOP", "API", "APIS", "HTTP", "HTTPS", "JSON", "YAML",
    "HTML", "CSS", "GIT", "GITHUB", "CLI", "SDK", "ORM", "CRUD", "RAG", "LLM", "AI", "ML",
    "CPU", "RAM", "GPU", "URL", "URI", "DOM", "XSS", "CSRF", "RBAC", "ACL", "TLS", "SSL",
    "TCP", "UDP", "DNS", "SSH", "AWS", "GCP", "TDD", "BDD", "SOLID", "ACID", "JWTs",
    "NoSQL", "JavaScript", "TypeScript", "GraphQL", "GitHub", "FastAPI", "MongoDB",
    "PostgreSQL", "MySQL", "SQLite", "PyTorch", "TensorFlow", "NextJS", "ReactJS",
})

_REPO_POSSESSIVE_PATTERN = re.compile(
    r"\b(?:my|our|this|the)\s+(?:project(?:'s)?|repo(?:sitory)?(?:'s)?|repositories|repos|"
    r"codebase(?:'s)?|app(?:lication)?(?:'s)?|backend(?:'s)?|frontend(?:'s)?|service(?:'s)?|"
    r"implementation)\b|\b(?:in|across|within|from|inside)\s+(?:my|our|this)\s+"
    r"(?:project|repo(?:sitory)?|codebase|app|code|endpoints?|routes?|handlers?|modules?|models?)\b"
    r"|\bmy\s+(?:repositories|repos|projects|endpoints|routes|handlers|modules|models)\b",
    re.IGNORECASE,
)

_REPO_LOOKUP_ACTION_PATTERN = re.compile(
    r"\b(?:where\s+is|find\s+the\s+(?:function|class|method|file|endpoint|route|model|module)|"
    r"which\s+(?:file|files|module|modules)|show\s+me\s+(?:the\s+)?(?:file|code|function)|"
    r"how\s+do\s+(?:two\s+)?modules\s+interact|analy[sz]e\s+(?:a\s+)?bug\s+in\s+(?:my|our|this)|"
    r"trace\s+(?:the\s+)?(?:flow|execution|request))\b",
    re.IGNORECASE,
)

_HYBRID_COMPARE_PATTERN = re.compile(
    r"\b(?:compare\s+(?:it\s+|that\s+|them\s+)?(?:with|to|against)|versus\s+(?:my|our|this)|"
    r"how\s+(?:my|our|this)\s+(?:project|repo(?:sitory)?|codebase|app|code)\s+(?:implements?|handles?|uses?|does)|"
    r"does\s+(?:my|our|this)\s+(?:project|repo(?:sitory)?|codebase|app)\s+(?:use|implement|follow|have|support)|"
    r"apply\s+(?:this|it|these)\s+to\s+(?:my|our|this))\b",
    re.IGNORECASE,
)

_CONCEPTUAL_FRAMING_PATTERN = re.compile(
    r"^\s*(?:what\s+(?:is|are)(?!\s+the\s+(?:smallest|minimum|best|exact)\s+(?:change|fix|diff|patch|bug|error|issue|root\s+cause))\b|"
    r"define\b|explain\b|describe\b|teach\s+me\b|compare\b|"
    r"what(?:'s|\s+is)\s+the\s+difference\s+between\b|difference\s+between\b|pros\s+and\s+cons\s+of\b|"
    r"when\s+should\s+(?:i|we|you)\s+use\b|why\s+use\b|help\s+me\s+understand\b|"
    r"give\s+(?:me\s+)?an?\s+example\s+of\b|show\s+(?:me\s+)?(?:a\s+|an\s+)?[\w\s-]{0,24}\bexamples?\b|how\s+do(?:es)?\s+(?:a\s+|an\s+)?[\w\s-]{2,36}\s+work\b)"
    r"|\b(?:vs\.?|versus)\b",
    re.IGNORECASE,
)

_DEFINITIONAL_GENERAL_PATTERN = re.compile(
    r"^\s*(?:what\s+(?:is|are)(?!\s+the\s+(?:smallest|minimum|best|exact)\s+(?:change|fix|diff|patch|bug|error|issue|root\s+cause))\b|"
    r"define\b|teach\s+me\b|what(?:'s|\s+is)\s+the\s+difference\s+between\b|difference\s+between\b|"
    r"pros\s+and\s+cons\s+of\b|when\s+should\s+(?:i|we|you)\s+use\b|help\s+me\s+understand\b|"
    r"explain\s+(?:what|why|how|the\s+difference|git\b|sql\b|nosql\b|oop\b|java\b|python\b|rest\b|jwt\b|http\b|docker\b|solid\b|software\b))",
    re.IGNORECASE,
)

_IMPL_TARGET_PATTERN = re.compile(
    r"\b(?:implemented|defined|registered|configured|persisted|stored|validated|handled|"
    r"created|invalidated|revoked|triggered|dispatched|serialized|authenticated|authorized|"
    r"database\s+models?|migrations?|api\s+endpoints?|execution\s+flow|entry\s+points?|cross-?file)\b",
    re.IGNORECASE,
)


def _extract_genuine_code_identifiers(query: str) -> list[str]:
    """Extracts project-specific code identifiers while ignoring generic acronyms/tech proper nouns."""
    candidates = extract_strict_code_symbols(query)
    genuine: list[str] = []
    has_backtick = set(re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,})`", query))
    for tok in candidates:
        if tok in _TECH_ACRONYMS_AND_PROPER_NOUNS or tok.upper() in _TECH_ACRONYMS_AND_PROPER_NOUNS:
            # Treat as code symbol only if explicitly backticked or snake_case with underscore
            if tok not in has_backtick and "_" not in tok:
                continue
        genuine.append(tok)
    return genuine


def _last_turn_route_context(prior_messages: Sequence[Any]) -> tuple[str | None, bool]:
    """Returns `(last_assistant_response_mode, had_citations)` from recent conversation history."""
    for pm in reversed(prior_messages):
        role = getattr(pm, "role", None)
        if role != "assistant":
            continue
        meta = getattr(pm, "message_metadata", None) or {}
        mode = meta.get("response_mode")
        cites = meta.get("citations") or []
        return mode, bool(cites)
    return None, False


def route_chat_query(
    query: str,
    analysis: QueryAnalysis,
    prior_messages: Sequence[Any] | None = None,
    *,
    has_selected_repo: bool = False,
    has_indexed_repos: bool = False,
    owned_repo_names: Sequence[str] = (),
) -> QueryRouteDecision:
    """
    Intelligently routes a user turn between:
    - `general_ai`: general programming/CS/technical/debugging guidance via Gemini directly
    - `repo_grounded`: codebase-specific RAG investigation with verified citations
    - `hybrid`: combined general technical explanation + strictly grounded repository comparison/analysis
    """
    clean_q = (query or "").strip()
    lower_q = clean_q.lower()
    prior_msgs = list(prior_messages or [])

    current_files = [
        m for m in re.findall(r"(?:[\w.-]+[/\\])*[\w.-]+\.(?:py|js|ts|tsx|jsx|json|yaml|yml|md|go|rs|java|sql)", clean_q)
        if not m.startswith("...")
    ]
    current_symbols = _extract_genuine_code_identifiers(clean_q)

    matched_repo_name = False
    for full_name in owned_repo_names:
        fn_lower = (full_name or "").lower().strip()
        if not fn_lower:
            continue
        slug = fn_lower.split("/")[-1]
        if fn_lower in lower_q or (len(slug) >= 3 and slug not in {"app", "api", "web", "src", "code", "repo"} and re.search(rf"\b{re.escape(slug)}\b", lower_q)):
            matched_repo_name = True
            break

    has_possessive_repo = bool(_REPO_POSSESSIVE_PATTERN.search(clean_q))
    has_lookup_action = bool(_REPO_LOOKUP_ACTION_PATTERN.search(clean_q))
    has_hybrid_compare = bool(_HYBRID_COMPARE_PATTERN.search(clean_q))
    has_conceptual_frame = bool(_CONCEPTUAL_FRAMING_PATTERN.search(clean_q))
    has_definitional_general = bool(_DEFINITIONAL_GENERAL_PATTERN.search(clean_q)) or bool(re.search(r"\b(?:vs\.?|versus)\b", lower_q))
    has_impl_target = bool(_IMPL_TARGET_PATTERN.search(clean_q))

    has_strong_repo_anchor = bool(
        has_possessive_repo
        or has_lookup_action
        or matched_repo_name
        or current_files
        or current_symbols
        or analysis.is_solution
        or analysis.is_test
    )

    pure_project_explain = bool(
        re.match(
            r"^\s*(?:explain|describe)\s+(?:how\s+)?(?:my|our|this|the)\s+(?:project(?:'s)?|repo(?:sitory)?(?:'s)?|codebase(?:'s)?|app(?:'s)?|backend(?:'s)?|frontend(?:'s)?)\b",
            lower_q,
        )
    )

    is_pure_conceptual = (
        (has_definitional_general or (has_conceptual_frame and not has_impl_target))
        and not has_strong_repo_anchor
        and not has_hybrid_compare
        and not (has_selected_repo and re.match(r"^\s*how\s+does\b", lower_q))
    )

    last_mode, last_had_cites = _last_turn_route_context(prior_msgs)
    has_anaphoric_pronoun = bool(ANAPHORIC_FOLLOWUP_PATTERN.search(clean_q))

    has_multi_clause_hybrid = bool(
        re.search(r"\b(?:and|then|also|plus)\b|[,;?]", clean_q, re.IGNORECASE)
        and re.match(
            r"^\s*(?:what\s+(?:is|are)|define|explain|describe|compare|how\s+do(?:es)?\s+(?!.*?\b(?:my|our|this)\s+(?:project|repo|codebase|app)\b))",
            lower_q,
        )
        and (has_possessive_repo or matched_repo_name)
    )

    # 1. Explicit Hybrid Comparison / Conceptual + Repo Application
    if (has_hybrid_compare or has_multi_clause_hybrid) and not pure_project_explain:
        return QueryRouteDecision(
            route="hybrid",
            reason="Query asks for general technical knowledge alongside repository comparison/application.",
            has_repo_intent=True,
            has_general_intent=True,
            needs_repo_onboarding=False,
        )

    # 2. Pure conceptual / definitional questions always route to general_ai (even when a repo is connected)
    if is_pure_conceptual and not (analysis.is_follow_up and has_anaphoric_pronoun and last_mode != "general_ai"):
        return QueryRouteDecision(
            route="general_ai",
            reason="General conceptual or software engineering question.",
            has_repo_intent=False,
            has_general_intent=True,
            needs_repo_onboarding=False,
        )

    # 3. Repository-Grounded Intent from explicit files, symbols, possessives, patches, or tests
    if has_strong_repo_anchor:
        return QueryRouteDecision(
            route="repo_grounded",
            reason="Query references project files, code identifiers, patches, or codebase behavior.",
            has_repo_intent=True,
            has_general_intent=False,
            needs_repo_onboarding=not has_indexed_repos,
        )

    # 4. Contextual follow-up inheritance (when user did not introduce a standalone new topic)
    if analysis.is_follow_up or (has_anaphoric_pronoun and last_mode == "general_ai"):
        if last_mode == "general_ai" and not has_impl_target:
            return QueryRouteDecision(
                route="general_ai",
                reason="Follow-up continues prior general AI conversation.",
                has_repo_intent=False,
                has_general_intent=True,
                needs_repo_onboarding=False,
            )
        if last_mode in {"ai_answer", "partial_answer", "contradictory_evidence", "hybrid_answer", "insufficient_evidence"} or last_had_cites:
            return QueryRouteDecision(
                route="repo_grounded",
                reason="Follow-up continues prior repository investigation.",
                has_repo_intent=True,
                has_general_intent=False,
                needs_repo_onboarding=not has_indexed_repos,
            )

    # 5. Repository-scoped engineering queries when a repository is explicitly selected or indexed
    has_unindexed_repo_clue = bool(
        has_impl_target
        or re.match(r"^\s*how\s+(?:does|is|are)\b", lower_q)
        or (
            re.search(r"\b(?:repository|repo|codebase|source\s+code)\b", lower_q)
            and not re.search(r"\b(?:general(?:ly)?|best\s+practices?)\b", lower_q)
        )
    )
    if has_selected_repo and (has_indexed_repos or has_unindexed_repo_clue):
        return QueryRouteDecision(
            route="repo_grounded",
            reason="Query is scoped to the selected repository.",
            has_repo_intent=True,
            has_general_intent=False,
            needs_repo_onboarding=not has_indexed_repos,
        )

    if has_indexed_repos and (has_impl_target or (analysis.concept_names and re.search(r"\bhow\s+(?:is|are)\b", lower_q))):
        return QueryRouteDecision(
            route="repo_grounded",
            reason="Implementation question across connected repositories.",
            has_repo_intent=True,
            has_general_intent=False,
            needs_repo_onboarding=False,
        )

    # 6. General AI Default
    return QueryRouteDecision(
        route="general_ai",
        reason="General programming, engineering, or conceptual question.",
        has_repo_intent=False,
        has_general_intent=True,
        needs_repo_onboarding=False,
    )


def format_no_repository_response(repo_name: str | None = None) -> str:
    """Friendly onboarding guidance when a user asks about their codebase without indexed repositories."""
    if repo_name:
        return (
            f"The repository **{repo_name}** is connected, but its source code has not been indexed yet.\n\n"
            "### Next Step\n"
            "1. Open **Repositories** in the top navigation bar.\n"
            f"2. Find **{repo_name}** and click **Index Code**.\n"
            "3. Once it shows **Indexed**, return here and ask your question again for file-and-line grounded answers.\n\n"
            "*(You can still ask me general programming, debugging, or architecture questions right away.)*"
        )
    return (
        "To inspect your actual project files, trace code paths, or cite exact line numbers, "
        "RepoMind needs a connected and indexed repository first.\n\n"
        "### How to Connect a Repository\n"
        "1. Open **Repositories** in the top navigation bar.\n"
        "2. Enter a public GitHub repository (for example `pallets/flask` or `owner/repo`) and click **Connect & Analyze**.\n"
        "3. Wait for sync to finish, and click **Index Code** on the repository card if it is not already marked **Indexed**.\n\n"
        "Once indexed, ask me anything about your codebase — or ask general programming, debugging, and architecture questions right now."
    )


def build_general_ai_prompts(
    *,
    query: str,
    history_lines: list[str],
    has_indexed_repos: bool = False,
    repo_scope_label: str | None = None,
) -> tuple[str, str]:
    """Constructs prompts for general software engineering, coding, debugging, and technical Q&A."""
    scope_note = (
        f"The user currently has repository context connected ({repo_scope_label}), "
        "but this question asks for general technical knowledge rather than inspecting their repository source code."
        if has_indexed_repos and repo_scope_label
        else "No repository retrieval was required for this question."
    )
    system_prompt = (
        "You are RepoMind AI, a senior software engineering and AI assistant.\n"
        f"{scope_note}\n\n"
        "GUIDELINES:\n"
        "1. Answer clearly, accurately, and naturally using clean Markdown (headings, bullet points, tables, and fenced code examples where helpful).\n"
        "2. Adapt depth and tone to the user's question; ask brief clarifying questions only when genuine ambiguity blocks a helpful answer.\n"
        "3. STRICT INTEGRITY: NEVER claim or imply that you read files from the user's private/local repository for this answer, and NEVER invent repository file paths, line numbers, or project symbols.\n"
        "4. If helpful and natural, you may mention once that connecting/selecting a repository enables codebase-specific inspection, without blocking or refusing the answer."
    )
    history_section = (
        "=== RECENT CONVERSATION HISTORY ===\n"
        + ("\n".join(history_lines) if history_lines else "None (new conversation).")
    )
    user_prompt = (
        f"{history_section}\n\n"
        f"=== CURRENT USER QUESTION ===\n"
        f"{query}\n\n"
        "Provide a helpful, well-structured Markdown response."
    )
    return system_prompt, user_prompt


def build_hybrid_prompts(
    *,
    repo_full_name: str,
    analysis: QueryAnalysis,
    validation: EvidenceValidationResult,
    evidence_blocks: list[str],
    history_lines: list[str],
    is_multi_repo: bool = False,
    no_indexed_repos: bool = False,
) -> tuple[str, str]:
    """
    Constructs prompts that combine General Software Engineering Knowledge with
    strictly verified Repository Evidence in clearly separated sections.
    """
    if no_indexed_repos:
        repo_rules = (
            "2. **In Your Repository**: State clearly under this heading that no repository is currently connected and indexed, "
            "so repository comparison could not inspect project source files yet. Tell the user how to connect and index a repository via **Repositories -> Connect & Analyze -> Index Code**. "
            "NEVER invent or guess repository files or code."
        )
    else:
        repo_scope_desc = (
            f"your connected repositories ({repo_full_name})" if is_multi_repo else f"`{repo_full_name}`"
        )
        repo_rules = (
            f"2. **In Your Repository ({repo_scope_desc})**: Summarize ONLY what is directly verified in CURRENT RETRIEVED REPOSITORY EVIDENCE, "
            "citing exact file paths and line ranges (e.g., `path/to/file.py:20-35`). "
            "If CURRENT RETRIEVED REPOSITORY EVIDENCE has no matching code for the requested topic, explicitly state that no matching implementation was found in the indexed repository — NEVER fabricate project code or citations."
        )

    system_prompt = (
        "You are RepoMind's Hybrid Engineering Assistant, combining deep software engineering expertise with verified repository code analysis.\n\n"
        "REQUIRED STRUCTURE & SEPARATION:\n"
        "1. **General Concepts & Best Practices**: Answer the conceptual/general portion clearly using standard software engineering knowledge, examples, and tradeoffs. Clearly keep this separate from repository claims.\n"
        f"{repo_rules}\n"
        "3. **Comparison & Practical Notes** *(when applicable)*: Compare the general concepts strictly against the verified repository findings (or clearly note what remains unverified).\n\n"
        "SAFETY RULES:\n"
        "- NEVER present general knowledge as verified facts about the user's codebase.\n"
        "- NEVER invent file paths, classes, functions, endpoints, or line numbers."
    )

    if validation.status == "partial" and validation.missing_aspects and not no_indexed_repos:
        system_prompt += (
            f"\n- Note that retrieved evidence covers ONLY: {', '.join(validation.covered_aspects)} "
            f"and does not verify: {', '.join(validation.missing_aspects)}."
        )

    evidence_section = (
        "=== CURRENT RETRIEVED REPOSITORY EVIDENCE ===\n"
        + (
            "No connected or indexed repository available."
            if no_indexed_repos
            else ("\n\n".join(evidence_blocks) if evidence_blocks else "No matching code evidence found in the indexed repository.")
        )
    )
    history_section = (
        "=== RECENT CONVERSATION HISTORY (Reference Only) ===\n"
        + ("\n".join(history_lines) if history_lines else "None (new conversation).")
    )
    user_prompt = (
        f"{evidence_section}\n\n"
        f"{history_section}\n\n"
        f"=== CURRENT USER QUESTION ===\n"
        f"{analysis.original_query}\n\n"
        "Provide a clear, well-structured Markdown answer separating General Concepts from Verified Repository Findings."
    )
    return system_prompt, user_prompt
