import asyncio
import json
import logging
import re
import time
from typing import Any, TypeVar
import httpx
from pydantic import BaseModel, Field
from app.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMServiceError(Exception):
    """Raised when LLM generation fails across configured providers."""
    def __init__(self, message: str, attempts: list[Any] | None = None, latency_seconds: float = 0.0):
        super().__init__(message)
        self.attempts = attempts or []
        self.latency_seconds = latency_seconds


def sanitize_error_message(msg: str | None) -> str | None:
    """Strips API keys, bearer tokens, and sensitive credentials from error messages."""
    if not msg:
        return msg
    # Redact common credential patterns (Google AI keys, GitHub PATs, Bearer tokens, query param keys)
    sanitized = re.sub(
        r"(AIza[0-9A-Za-z-_]+|AQ\.[0-9A-Za-z-_]+|ghp_[0-9A-Za-z]+|github_pat_[0-9A-Za-z_]+|bearer\s+[^\s,;]+|key=[^\s&,;]+|token=[^\s&,;]+|password=[^\s&,;]+)",
        "[REDACTED]",
        msg,
        flags=re.IGNORECASE,
    )
    return sanitized


def categorize_and_sanitize_error(
    exc: Exception | None = None,
    msg: str | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, str]:
    """
    Categorizes errors into safe, actionable diagnostic categories and ensures
    sanitized error messages are never empty:
    - 'timeout'
    - 'connection_failure'
    - 'dns_failure'
    - 'authentication_failure'
    - 'rate_limit'
    - 'model_not_found'
    - 'schema_validation_error'
    - 'unknown_error'

    Returns: (sanitized_error_message, error_category)
    """
    category = None
    raw_msg = ""

    if exc is not None:
        exc_type = type(exc).__name__
        raw_msg = str(exc).strip()

        if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)) or "Timeout" in exc_type:
            category = "timeout"
            if not raw_msg:
                raw_msg = f"Request timed out after {timeout_seconds}s" if timeout_seconds else "Request timed out"
        elif isinstance(exc, (ConnectionError, ConnectionRefusedError, ConnectionResetError, httpx.NetworkError)) or "Connect" in exc_type:
            if any(k in raw_msg.lower() for k in ("getaddrinfo", "name resolution", "11001", "nodename nor servname")):
                category = "dns_failure"
            else:
                category = "connection_failure"
            if not raw_msg:
                raw_msg = f"{exc_type}: failed to connect to host"
        elif isinstance(exc, (ValueError, TypeError)):
            if any(k in raw_msg.lower() for k in ("json", "schema", "parse", "validation")):
                category = "schema_validation_error"

        if not raw_msg:
            raw_msg = f"{exc_type}: operation failed"

    if not raw_msg and msg:
        raw_msg = str(msg).strip()

    lower = raw_msg.lower()
    if not category:
        if any(k in lower for k in ("getaddrinfo", "name resolution", "11001", "nodename nor servname")):
            category = "dns_failure"
        elif any(k in lower for k in ("timeout", "timed out", "deadline exceeded")):
            category = "timeout"
        elif any(k in lower for k in ("connection refused", "failed to connect", "connection error", "connecterror", "connection reset")):
            category = "connection_failure"
        elif any(k in lower for k in ("401", "403", "unauthorized", "forbidden", "api_key_invalid", "invalid api key", "permission denied")):
            category = "authentication_failure"
        elif any(k in lower for k in ("429", "rate limit", "quota exceeded", "resource_exhausted", "too many requests")):
            category = "rate_limit"
        elif any(k in lower for k in ("503", "service unavailable", "unavailable", "high demand", "overloaded", "502", "504")):
            category = "service_unavailable"
        elif any(k in lower for k in ("404", "model not found", "does not exist", "is not found for api version")):
            category = "model_not_found"
        elif any(k in lower for k in ("request size", "exceeds maximum provider threshold", "context length exceeded")):
            category = "request_size_exceeded"
        elif any(k in lower for k in ("json", "schema", "validation")):
            category = "schema_validation_error"
        else:
            category = "unknown_error"

    sanitized = sanitize_error_message(raw_msg)
    if not sanitized or not sanitized.strip():
        sanitized = f"{category.replace('_', ' ').capitalize()} encountered"

    return sanitized, category


def _extract_retry_delay_seconds(err_text: str) -> float | None:
    """Extracts retry delay hints (e.g. 'retryDelay': '14s' or 'retry in 14.5s') capped to 30s."""
    if not err_text:
        return None
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", err_text, re.IGNORECASE)
    if not m:
        m = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", err_text, re.IGNORECASE)
    if not m:
        return None
    try:
        delay = float(m.group(1))
        return min(max(delay, 0.5), 30.0)
    except ValueError:
        return None


_PERMANENT_ERROR_CATEGORIES = frozenset({
    "request_size_exceeded",
    "authentication_failure",
    "model_not_found",
})


class ProviderAttempt(BaseModel):
    provider: str
    model: str
    attempt_number: int
    status: str                 # "success" | "failed"
    latency_seconds: float = 0.0
    error: str | None = None
    error_category: str | None = None


class LLMResponse(BaseModel):
    content: str
    parsed_json: dict[str, Any] | None = None
    provider: str
    model: str
    fallback_used: bool = False
    provider_failover: bool = False
    latency_seconds: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    request_chars: int = 0
    attempts: list[ProviderAttempt] = Field(default_factory=list)


def _repair_json_text(candidate: str) -> str:
    """
    Repairs common minor LLM JSON syntax slips outside string literals:
    - Unquoted identifier keys after `{`, `,`, or newline (e.g. `type: "value"`)
    - Trailing commas before `}` or `]`
    """
    out: list[str] = []
    i = 0
    n = len(candidate)
    in_str = False
    escape = False
    expect_key = False

    while i < n:
        ch = candidate[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            expect_key = False
            out.append(ch)
            i += 1
            continue

        if ch in "{,":
            expect_key = True
            out.append(ch)
            i += 1
            continue

        if ch in "}]":
            expect_key = False
            # Strip trailing comma immediately preceding closing brace/bracket
            j = len(out) - 1
            while j >= 0 and out[j].isspace():
                j -= 1
            if j >= 0 and out[j] == ",":
                del out[j]
            out.append(ch)
            i += 1
            continue

        if ch.isspace():
            out.append(ch)
            i += 1
            continue

        if expect_key and (ch.isalpha() or ch == "_"):
            j = i
            while j < n and (candidate[j].isalnum() or candidate[j] == "_"):
                j += 1
            k = j
            while k < n and candidate[k].isspace():
                k += 1
            if k < n and candidate[k] == ":":
                ident = candidate[i:j]
                if ident not in ("true", "false", "null"):
                    out.append(f'"{ident}"')
                    expect_key = False
                    i = j
                    continue
            expect_key = False

        if ch == ":":
            expect_key = False
        elif ch == "[":
            expect_key = False

        out.append(ch)
        i += 1

    return "".join(out)


def _try_parse_json_candidate(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    for attempt_text in (raw, _repair_json_text(raw)):
        try:
            parsed = json.loads(attempt_text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def extract_json_from_text(text: str) -> dict[str, Any] | None:
    """Robustly extracts JSON objects from LLM responses even with markdown fencing, prose, or unquoted keys."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None

    direct = _try_parse_json_candidate(cleaned)
    if direct is not None:
        return direct

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        fenced = _try_parse_json_candidate(fence_match.group(1).strip())
        if fenced is not None:
            return fenced

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        sliced = _try_parse_json_candidate(cleaned[start : end + 1])
        if sliced is not None:
            return sliced

    return None


class LLMService:
    """
    Unified LLM service implementing Ollama as primary provider
    and Google Gemini as automatic fallback with bounded retries and strict grounding.
    """

    def __init__(
        self,
        primary_provider: str | None = None,
        fallback_provider: str | None = None,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        gemini_api_key: Any = ...,
        gemini_model: str | None = None,
        external_fallback_enabled: bool | None = None,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
        mock_response: str | None = None,
    ):
        self.primary_provider = (primary_provider or settings.LLM_PRIMARY_PROVIDER).lower()
        self.fallback_provider = (fallback_provider or settings.LLM_FALLBACK_PROVIDER).lower()
        self.ollama_base_url = ollama_base_url or settings.OLLAMA_BASE_URL
        self.ollama_model = ollama_model or settings.OLLAMA_MODEL
        self.gemini_api_key = settings.GEMINI_API_KEY if gemini_api_key is ... else gemini_api_key
        self.gemini_model = gemini_model or settings.GEMINI_MODEL
        self.external_fallback_enabled = (
            external_fallback_enabled
            if external_fallback_enabled is not None
            else settings.LLM_EXTERNAL_FALLBACK_ENABLED
        )
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else settings.LLM_TIMEOUT_SECONDS
        self.max_retries = max_retries if max_retries is not None else settings.LLM_MAX_RETRIES
        self.mock_response = mock_response

        self._ollama_client = None
        self._gemini_client = None
        self._last_call_usage: dict[str, int | None] = {}
        self._active_response_schema: type[Any] | None = None
        self._unavailable_providers_by_trace: dict[str, dict[str, float]] = {}

    def _get_ollama_client(self):
        if self._ollama_client is None:
            import ollama
            self._ollama_client = ollama.AsyncClient(host=self.ollama_base_url)
        return self._ollama_client

    def _get_langchain_ollama(self, temperature: float = 0.0, format: str | None = None):
        try:
            from langchain_ollama.chat_models import ChatOllama
            kwargs: dict[str, Any] = {
                "model": self.ollama_model,
                "base_url": self.ollama_base_url,
                "temperature": temperature,
            }
            if format:
                kwargs["format"] = format
            return ChatOllama(**kwargs)
        except Exception:
            return None

    def _get_gemini_client(self):
        if self._gemini_client is None and self.gemini_api_key:
            from google import genai
            from google.genai import types
            http_opts = types.HttpOptions(timeout=int(max(1, self.timeout_seconds) * 1000))
            self._gemini_client = genai.Client(api_key=self.gemini_api_key, http_options=http_opts)
        return self._gemini_client

    def _generate_mock_response(self, prompt: str, system_prompt: str | None = None) -> str:
        sys_p = (system_prompt or "").lower()
        prompt_lower = prompt.lower()

        if "analyzing a github issue" in sys_p or "issue_understanding" in sys_p:
            issue_text = prompt.split("Extract the technical context into this JSON schema:")[0]
            issue_lower = issue_text.lower()
            title_text = ""
            for line in issue_text.splitlines():
                if line.startswith("Title:"):
                    title_text = line.replace("Title:", "").strip()
                    break
            has_tb = "traceback (most recent call last):" in issue_lower
            error_type = None
            for err in ("keyerror", "zerodivisionerror", "typeerror", "valueerror", "attributeerror", "runtimeerror"):
                if err in issue_lower:
                    error_type = "ZeroDivisionError" if err == "zerodivisionerror" else err.capitalize()
                    if err == "keyerror":
                        error_type = "KeyError"
                    break
            repro = any(k in issue_lower for k in ("steps to reproduce", "how to reproduce", "reproduction steps", "to reproduce"))
            
            terms = []
            for word in re.findall(r"[a-zA-Z0-9_]{3,}", title_text or issue_text[:300]):
                if word.lower() not in ("title", "labels", "author", "body", "issue", "none", "true", "false", "http", "https"):
                    terms.append(word)
            paths = [p for p in re.findall(r"(?:[\w.-]+/)*[\w.-]+\.py", issue_text) if "path/to" not in p]
            
            return json.dumps({
                "problem_description": title_text or "Detected issue from report context",
                "expected_behavior": "Expected operation succeeds without error",
                "actual_behavior": "Encountered failure during execution",
                "error_message": f"{error_type}: 'user_id'" if error_type == "KeyError" else (error_type or None),
                "error_type": error_type,
                "has_stack_trace": has_tb,
                "stack_trace": "Traceback (most recent call last):\n  File 'app/security.py', line 45\n    user_id = payload['user_id']\nKeyError: 'user_id'" if has_tb else None,
                "reproduction_steps": ["1. Execute steps as reported"] if repro else [],
                "technical_terms": terms[:6],
                "suspected_components": list(dict.fromkeys(paths))[:3],
                "missing_diagnostic_info": [],
                "is_ambiguous": False,
            })

        if "codebase investigator" in sys_p:
            return json.dumps({
                "is_sufficient": True,
                "confirmed_facts": ["Retrieved evidence contains candidate failing line"],
                "unverified_hypotheses": [],
                "missing_evidence_details": [],
                "suspected_callees_or_dependencies": [],
                "recommended_next_queries": [],
            })

        if "architect" in sys_p or "solution" in sys_p:
            return json.dumps({
                "recommended_solution": "Inspect failing code path and apply defensive validation",
                "rationale": "Targeted remediation grounded in evidence",
                "target_files": ["app/security.py"] if "security.py" in prompt_lower else [],
                "implementation_steps": [
                    "1. Review source code in target file",
                    "2. Reproduce reported defect",
                    "3. Apply defensive fix and verify",
                ],
                "potential_side_effects": [],
                "uncertainties": [],
            })

        if "code patch" in sys_p:
            return json.dumps({
                "target_file": "app/security.py" if "security.py" in prompt_lower else None,
                "unified_diff": None,
                "patch_explanation": "Targeted code fix grounded in retrieved evidence.",
                "can_safely_patch": False,
                "safety_reason": "Automated patch generation suppressed in test mock mode.",
            })

        if "test" in sys_p or "qa" in sys_p:
            return json.dumps({
                "test_framework": "pytest",
                "test_scenarios": ["Verify failing input handled defensively without crash"],
                "regression_cases": ["Verify valid input returns expected result"],
                "suggested_test_code": None,
                "was_executed": False,
            })

        # Root cause analysis / Default
        title_text = ""
        for line in prompt.splitlines():
            if line.startswith("#") and ":" in line:
                title_text = line.split(":", 1)[1].strip()
                break
            if line.startswith("Title:"):
                title_text = line.replace("Title:", "").strip()
                break

        title_lower = title_text.lower()
        category = "bug"
        if any(w in title_lower for w in ("doc:", "docs:", "documentation", "doc change", "guide")) or '"docs"' in prompt_lower or "'docs'" in prompt_lower:
            category = "documentation"
        elif any(w in title_lower for w in ("feature", "enhancement")):
            category = "feature_request"

        # Check prompt for crash / critical signals
        if category == "documentation":
            priority = "P3_LOW"
        elif any(w in title_lower for w in ("crash", "critical", "security", "fatal", "uncaught", "outage", "keyerror")) or any(w in prompt_lower for w in ("uncaught keyerror", "server crash", "security bypass")):
            priority = "P0_CRITICAL"
        elif any(w in title_lower for w in ("blocks", "p1", "major")):
            priority = "P1_HIGH"
        elif "p3" in title_lower:
            priority = "P3_LOW"
        else:
            priority = "P2_MEDIUM"

        citations = []
        for cit_match in re.finditer(r"\[\d+\]\s+([\w./-]+)\s+\(L(\d+)-L(\d+)\):(?:\s*```(?:\w+)?\s*\n([\s\S]*?)```)?", prompt):
            file_path = cit_match.group(1)
            start_line = int(cit_match.group(2))
            end_line = int(cit_match.group(3))
            raw_snip = cit_match.group(4)
            snip = None
            if raw_snip and raw_snip.strip():
                snip = raw_snip.strip().splitlines()[0][:200]
            citations.append({
                "file_path": file_path,
                "start_line": start_line,
                "end_line": end_line,
                "snippet": snip,
                "relevance": 0.95,
            })

        failure_parts = []
        if "sockettimeouterror" in prompt_lower or "aiohttp" in prompt_lower:
            failure_parts.append("AttributeError: module aiohttp has no attribute SocketTimeoutError")
        elif "lambda" in prompt_lower or "opentelemetry" in prompt_lower or "mangum" in prompt_lower:
            failure_parts.append("Author-reported documentation context: note that native OpenTelemetry works on AWS Lambda (Mangum) and Grafana Cloud.")
            failure_parts.append("This is a request to clarify or change documentation; the report does not establish a runtime root cause or identify a verified documentation file.")
            failure_parts.append("Repository-verified findings: none available.")
        elif "keyerror" in prompt_lower:
            failure_parts.append("KeyError during token payload validation causes authentication crash")
        else:
            failure_parts.append("Reported behavior investigated against codebase context")

        return json.dumps({
            "category": category,
            "priority": priority,
            "priority_rationale": "Evaluated from reported failure scope and impact",
            "confidence": 0.95,
            "failure_mechanism": " ".join(failure_parts),
            "code_path": citations[0]["file_path"] if citations else None,
            "supporting_citations": citations,
            "alternative_explanations": [],
            "uncertainties": ["RepoMind has not run the issue's reproduction or independently verified its reported behavior."],
            "is_confirmed": bool(citations),
        })

    _PERSISTENT_FAILOVER_CATEGORIES = frozenset({
        "authentication_failure",
        "model_not_found",
        "dns_failure",
        "connection_failure",
        "rate_limit",
        "timeout",
    })

    _TRACE_CIRCUIT_TTL_SECONDS = 120.0

    def _mark_provider_unavailable(self, trace_id: str | None, provider: str) -> None:
        if not trace_id or not trace_id.strip():
            return
        key = trace_id.strip()
        if key not in self._unavailable_providers_by_trace and len(self._unavailable_providers_by_trace) >= 256:
            oldest = next(iter(self._unavailable_providers_by_trace))
            self._unavailable_providers_by_trace.pop(oldest, None)
        bucket = self._unavailable_providers_by_trace.setdefault(key, {})
        bucket[provider] = time.monotonic()

    def _is_provider_circuit_open(self, trace_id: str | None, provider: str) -> bool:
        if not trace_id or not trace_id.strip():
            return False
        key = trace_id.strip()
        bucket = self._unavailable_providers_by_trace.get(key)
        if not bucket:
            return False
        marked_at = bucket.get(provider)
        if marked_at is None:
            return False
        if (time.monotonic() - marked_at) > self._TRACE_CIRCUIT_TTL_SECONDS:
            bucket.pop(provider, None)
            if not bucket:
                self._unavailable_providers_by_trace.pop(key, None)
            return False
        return True

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        response_schema: type[T] | None = None,
        temperature: float = 0.1,
        response_format: str | None = None,
        trace_id: str | None = None,
    ) -> LLMResponse:
        """
        Executes generation with Google Gemini as primary and local Ollama as fallback
        (or explicit constructor override). Tracks every individual provider attempt and
        applies request-scoped short-circuiting so unavailable providers are not re-probed
        across every node in the same investigation.
        Raises LLMServiceError if both fail or if fallback is unavailable.
        """
        fmt = "json" if (response_schema is not None or response_format == "json") else None
        provider_attempts: list[ProviderAttempt] = []
        overall_start = time.perf_counter()
        tag = f"[{trace_id}] " if trace_id else ""

        # 0. Mock Provider / Mock Mode for automated tests
        if self.primary_provider == "mock" or self.mock_response is not None:
            content = self.mock_response or self._generate_mock_response(prompt, system_prompt)
            lat = round(time.perf_counter() - overall_start, 3)
            attempt_rec = ProviderAttempt(
                provider="mock",
                model="mock-llama3.2",
                attempt_number=1,
                status="success",
                latency_seconds=lat,
                error=None,
            )
            return LLMResponse(
                content=content,
                parsed_json=extract_json_from_text(content),
                provider="mock",
                model="mock-llama3.2",
                fallback_used=False,
                provider_failover=False,
                latency_seconds=lat,
                attempts=[attempt_rec],
            )

        # Enforce hard 20,000-char provider request ceiling before any provider invocation/retry/failover
        total_chars = len(prompt or "") + len(system_prompt or "")
        if total_chars > 20000:
            err_msg = f"Request size {total_chars} exceeds maximum provider threshold of 20000 characters."
            safe_err, cat = categorize_and_sanitize_error(ValueError(err_msg), timeout_seconds=self.timeout_seconds)
            provider_attempts.append(ProviderAttempt(
                provider=self.primary_provider,
                model=self.gemini_model if self.primary_provider == "gemini" else self.ollama_model,
                attempt_number=1,
                status="failed",
                latency_seconds=0.0,
                error=safe_err,
                error_category=cat,
            ))
            raise LLMServiceError(
                f"Request exceeds maximum provider threshold ({cat}): {safe_err}",
                attempts=provider_attempts,
                latency_seconds=round(time.perf_counter() - overall_start, 3),
            )

        ollama_error: str | None = None
        gemini_error: str | None = None

        async def _try_ollama(is_fallback: bool) -> LLMResponse | None:
            nonlocal ollama_error
            max_attempts = max(0, self.max_retries) + 1
            for attempt in range(max_attempts):
                attempt_start = time.perf_counter()
                self._last_call_usage = {}
                try:
                    res = await self._call_ollama(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        format=fmt,
                    )
                    attempt_lat = round(time.perf_counter() - attempt_start, 3)
                    usage = dict(self._last_call_usage or {})
                    provider_attempts.append(ProviderAttempt(
                        provider="ollama",
                        model=self.ollama_model,
                        attempt_number=attempt + 1,
                        status="success",
                        latency_seconds=attempt_lat,
                        error=None,
                    ))
                    total_lat = round(time.perf_counter() - overall_start, 3)
                    return LLMResponse(
                        content=res,
                        parsed_json=extract_json_from_text(res),
                        provider="ollama",
                        model=self.ollama_model,
                        fallback_used=is_fallback,
                        provider_failover=is_fallback,
                        latency_seconds=total_lat,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        total_tokens=usage.get("total_tokens"),
                        request_chars=total_chars,
                        attempts=provider_attempts,
                    )
                except Exception as e:
                    attempt_lat = round(time.perf_counter() - attempt_start, 3)
                    safe_err, cat = categorize_and_sanitize_error(e, timeout_seconds=self.timeout_seconds)
                    provider_attempts.append(ProviderAttempt(
                        provider="ollama",
                        model=self.ollama_model,
                        attempt_number=attempt + 1,
                        status="failed",
                        latency_seconds=attempt_lat,
                        error=safe_err,
                        error_category=cat,
                    ))
                    ollama_error = safe_err
                    role = "fallback" if is_fallback else "generation"
                    logger.warning(
                        f"{tag}Ollama {role} attempt {attempt + 1}/{max_attempts} failed ({cat}): {safe_err}"
                    )
                    if cat == "request_size_exceeded":
                        total_lat = round(time.perf_counter() - overall_start, 3)
                        raise LLMServiceError(
                            f"Request exceeds maximum provider threshold ({cat}): {safe_err}",
                            attempts=provider_attempts,
                            latency_seconds=total_lat,
                        )
                    if cat in _PERMANENT_ERROR_CATEGORIES:
                        break
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(0.5)
            return None

        async def _try_gemini(is_fallback: bool) -> LLMResponse | None:
            nonlocal gemini_error
            max_attempts = max(0, self.max_retries) + 1
            for attempt in range(max_attempts):
                attempt_start = time.perf_counter()
                self._last_call_usage = {}
                self._active_response_schema = response_schema
                try:
                    res = await self._call_gemini(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        format=fmt,
                    )
                    attempt_lat = round(time.perf_counter() - attempt_start, 3)
                    usage = dict(self._last_call_usage or {})
                    provider_attempts.append(ProviderAttempt(
                        provider="gemini",
                        model=self.gemini_model,
                        attempt_number=attempt + 1,
                        status="success",
                        latency_seconds=attempt_lat,
                        error=None,
                        error_category=None,
                    ))
                    total_lat = round(time.perf_counter() - overall_start, 3)
                    return LLMResponse(
                        content=res,
                        parsed_json=extract_json_from_text(res),
                        provider="gemini",
                        model=self.gemini_model,
                        fallback_used=is_fallback,
                        provider_failover=is_fallback,
                        latency_seconds=total_lat,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        total_tokens=usage.get("total_tokens"),
                        request_chars=total_chars,
                        attempts=provider_attempts,
                    )
                except Exception as e:
                    attempt_lat = round(time.perf_counter() - attempt_start, 3)
                    safe_err, cat = categorize_and_sanitize_error(e, timeout_seconds=self.timeout_seconds)
                    provider_attempts.append(ProviderAttempt(
                        provider="gemini",
                        model=self.gemini_model,
                        attempt_number=attempt + 1,
                        status="failed",
                        latency_seconds=attempt_lat,
                        error=safe_err,
                        error_category=cat,
                    ))
                    gemini_error = safe_err
                    role = "fallback" if is_fallback else "generation"
                    logger.warning(
                        f"{tag}Gemini {role} attempt {attempt + 1}/{max_attempts} failed ({cat}): {safe_err}"
                    )
                    if cat == "request_size_exceeded":
                        total_lat = round(time.perf_counter() - overall_start, 3)
                        raise LLMServiceError(
                            f"Request exceeds maximum provider threshold ({cat}): {safe_err}",
                            attempts=provider_attempts,
                            latency_seconds=total_lat,
                        )
                    if cat in _PERMANENT_ERROR_CATEGORIES:
                        break
                    if attempt + 1 < max_attempts:
                        backoff = 0.5
                        if cat == "rate_limit":
                            hinted = _extract_retry_delay_seconds(str(e))
                            backoff = (hinted + 0.5) if hinted is not None else 2.0
                        elif cat == "service_unavailable":
                            backoff = 1.5
                        await asyncio.sleep(backoff)
                finally:
                    self._active_response_schema = None
            return None

        # Dispatch cleanly based on configured primary provider
        if self.primary_provider == "gemini":
            if self.fallback_provider == "ollama" and self._is_provider_circuit_open(trace_id, "gemini"):
                logger.info(
                    f"{tag}Skipping unavailable primary provider Gemini ({self.gemini_model}); using Ollama fallback ({self.ollama_model})."
                )
                provider_attempts.append(ProviderAttempt(
                    provider="gemini",
                    model=self.gemini_model,
                    attempt_number=1,
                    status="failed",
                    latency_seconds=0.0,
                    error="Primary provider Gemini marked unavailable for this investigation; short-circuiting to Ollama fallback.",
                    error_category="circuit_open",
                ))
                ollama_resp = await _try_ollama(is_fallback=True)
                if ollama_resp is not None:
                    return ollama_resp
                total_lat = round(time.perf_counter() - overall_start, 3)
                raise LLMServiceError(
                    f"Primary provider (Gemini/{self.gemini_model}) unavailable (circuit open) and fallback provider "
                    f"(Ollama/{self.ollama_model}) failed: {ollama_error}",
                    attempts=provider_attempts,
                    latency_seconds=total_lat,
                )

            if not self.gemini_api_key:
                missing_err = f"Primary provider (Gemini/{self.gemini_model}) is unavailable because GEMINI_API_KEY is not configured."
                provider_attempts.append(ProviderAttempt(
                    provider="gemini",
                    model=self.gemini_model,
                    attempt_number=1,
                    status="failed",
                    latency_seconds=0.0,
                    error=missing_err,
                    error_category="authentication_failure",
                ))
                gemini_error = missing_err
                if self.fallback_provider == "ollama":
                    self._mark_provider_unavailable(trace_id, "gemini")
                    logger.info(f"{tag}{missing_err} Falling back to Ollama ({self.ollama_model}).")
                    ollama_resp = await _try_ollama(is_fallback=True)
                    if ollama_resp is not None:
                        return ollama_resp
                    total_lat = round(time.perf_counter() - overall_start, 3)
                    raise LLMServiceError(
                        f"Both primary provider (Gemini/{self.gemini_model}) and fallback provider "
                        f"(Ollama/{self.ollama_model}) failed.\n"
                        f"- Gemini Error: {gemini_error}\n"
                        f"- Ollama Error: {ollama_error}",
                        attempts=provider_attempts,
                        latency_seconds=total_lat,
                    )
                raise LLMServiceError(
                    missing_err,
                    attempts=provider_attempts,
                    latency_seconds=round(time.perf_counter() - overall_start, 3),
                )

            gemini_resp = await _try_gemini(is_fallback=False)
            if gemini_resp is not None:
                return gemini_resp

            if self.fallback_provider == "ollama":
                if any(
                    a.error_category in self._PERSISTENT_FAILOVER_CATEGORIES
                    for a in provider_attempts
                    if a.provider == "gemini"
                ):
                    self._mark_provider_unavailable(trace_id, "gemini")
                logger.info(
                    f"{tag}Gemini generation failed ({gemini_error}). Falling back to Ollama ({self.ollama_model})."
                )
                ollama_resp = await _try_ollama(is_fallback=True)
                if ollama_resp is not None:
                    return ollama_resp
                total_lat = round(time.perf_counter() - overall_start, 3)
                raise LLMServiceError(
                    f"Both primary provider (Gemini/{self.gemini_model}) and fallback provider "
                    f"(Ollama/{self.ollama_model}) failed.\n"
                    f"- Gemini Error: {gemini_error}\n"
                    f"- Ollama Error: {ollama_error}",
                    attempts=provider_attempts,
                    latency_seconds=total_lat,
                )

            total_lat = round(time.perf_counter() - overall_start, 3)
            raise LLMServiceError(
                f"Primary provider (Gemini/{self.gemini_model}) failed: {gemini_error}",
                attempts=provider_attempts,
                latency_seconds=total_lat,
            )

        # 1. Primary Attempt: Ollama (Local Llama)
        if self.primary_provider == "ollama":
            ollama_resp = await _try_ollama(is_fallback=False)
            if ollama_resp is not None:
                return ollama_resp

        # 2. Check if Fallback is Allowed and Configured
        if not self.external_fallback_enabled:
            total_lat = round(time.perf_counter() - overall_start, 3)
            raise LLMServiceError(
                f"Primary provider (Ollama/{self.ollama_model}) failed: {ollama_error}. "
                "External fallback to Gemini is disabled (LLM_EXTERNAL_FALLBACK_ENABLED=false).",
                attempts=provider_attempts,
                latency_seconds=total_lat,
            )

        if not self.gemini_api_key:
            total_lat = round(time.perf_counter() - overall_start, 3)
            raise LLMServiceError(
                f"Primary provider (Ollama/{self.ollama_model}) failed: {ollama_error}. "
                "Fallback to Gemini is unavailable because GEMINI_API_KEY is not configured.",
                attempts=provider_attempts,
                latency_seconds=total_lat,
            )

        # 3. Fallback Attempt: Google Gemini
        logger.info(
            f"{tag}Ollama generation failed ({ollama_error}). Falling back to Google Gemini ({self.gemini_model})."
        )
        gemini_resp = await _try_gemini(is_fallback=True)
        if gemini_resp is not None:
            return gemini_resp

        # 4. Both providers failed: clear, actionable, sanitized error
        total_lat = round(time.perf_counter() - overall_start, 3)
        raise LLMServiceError(
            f"Both primary provider (Ollama/{self.ollama_model}) and fallback provider "
            f"(Gemini/{self.gemini_model}) failed.\n"
            f"- Ollama Error: {ollama_error}\n"
            f"- Gemini Error: {gemini_error}",
            attempts=provider_attempts,
            latency_seconds=total_lat,
        )

    async def _call_ollama(
        self,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        format: str | None = None,
    ) -> str:
        """Invokes local Ollama using LangChain ChatOllama with fallback to official ollama client."""
        total_chars = len(prompt) + len(system_prompt or "")
        if total_chars > 20000:
            raise ValueError(f"Request size {total_chars} exceeds maximum provider threshold of 20000 characters.")

        # 1. Try LangChain ChatOllama integration
        chat_model = self._get_langchain_ollama(temperature, format=format)
        if chat_model is not None:
            try:
                from langchain_core.messages import HumanMessage, SystemMessage
                messages = []
                if system_prompt:
                    messages.append(SystemMessage(content=system_prompt))
                messages.append(HumanMessage(content=prompt))
                async with asyncio.timeout(self.timeout_seconds):
                    response = await chat_model.ainvoke(messages)
                    usage_meta = getattr(response, "usage_metadata", None) or {}
                    resp_meta = getattr(response, "response_metadata", None) or {}
                    p_tok = usage_meta.get("input_tokens") or resp_meta.get("prompt_eval_count")
                    c_tok = usage_meta.get("output_tokens") or resp_meta.get("eval_count")
                    t_tok = usage_meta.get("total_tokens") or (
                        (int(p_tok) + int(c_tok)) if p_tok is not None and c_tok is not None else None
                    )
                    self._last_call_usage = {
                        "prompt_tokens": int(p_tok) if p_tok is not None else None,
                        "completion_tokens": int(c_tok) if c_tok is not None else None,
                        "total_tokens": int(t_tok) if t_tok is not None else None,
                    }
                    return str(response.content).strip()
            except Exception as lc_err:
                logger.debug(f"LangChain ChatOllama failed, falling back to direct ollama client: {lc_err}")

        # 2. Fallback to direct async ollama client
        client = self._get_ollama_client()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        chat_kwargs: dict[str, Any] = {
            "model": self.ollama_model,
            "messages": messages,
            "options": {"temperature": temperature},
        }
        if format:
            chat_kwargs["format"] = format

        async with asyncio.timeout(self.timeout_seconds):
            response = await client.chat(**chat_kwargs)
            p_tok = response.get("prompt_eval_count") if isinstance(response, dict) else getattr(response, "prompt_eval_count", None)
            c_tok = response.get("eval_count") if isinstance(response, dict) else getattr(response, "eval_count", None)
            t_tok = (int(p_tok) + int(c_tok)) if p_tok is not None and c_tok is not None else None
            self._last_call_usage = {
                "prompt_tokens": int(p_tok) if p_tok is not None else None,
                "completion_tokens": int(c_tok) if c_tok is not None else None,
                "total_tokens": int(t_tok) if t_tok is not None else None,
            }
            return response["message"]["content"].strip()

    async def _call_gemini(
        self,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        format: str | None = None,
    ) -> str:
        """Invokes Google Gemini via official google.genai async SDK."""
        total_chars = len(prompt) + len(system_prompt or "")
        if total_chars > 20000:
            raise ValueError(f"Request size {total_chars} exceeds maximum provider threshold of 20000 characters.")

        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")

        client = self._get_gemini_client()
        if not client:
            raise ValueError("GEMINI_API_KEY is not configured.")

        from google.genai import types
        cfg_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_prompt:
            cfg_kwargs["system_instruction"] = system_prompt
        if format == "json" or getattr(self, "_active_response_schema", None) is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
        active_schema = getattr(self, "_active_response_schema", None)
        if active_schema is not None:
            cfg_kwargs["response_schema"] = active_schema

        cfg = types.GenerateContentConfig(**cfg_kwargs)

        async with asyncio.timeout(self.timeout_seconds):
            if hasattr(client, "aio") and getattr(client.aio, "models", None) is not None:
                resp = await client.aio.models.generate_content(
                    model=self.gemini_model,
                    contents=prompt,
                    config=cfg,
                )
            else:
                loop = asyncio.get_running_loop()
                resp = await loop.run_in_executor(
                    None,
                    lambda: client.models.generate_content(
                        model=self.gemini_model,
                        contents=prompt,
                        config=cfg,
                    ),
                )

            usage_meta = getattr(resp, "usage_metadata", None)
            if usage_meta is not None:
                p_tok = getattr(usage_meta, "prompt_token_count", None)
                c_tok = getattr(usage_meta, "candidates_token_count", None)
                t_tok = getattr(usage_meta, "total_token_count", None)
                self._last_call_usage = {
                    "prompt_tokens": int(p_tok) if p_tok is not None else None,
                    "completion_tokens": int(c_tok) if c_tok is not None else None,
                    "total_tokens": int(t_tok) if t_tok is not None else None,
                }
            return (getattr(resp, "text", None) or "").strip()
