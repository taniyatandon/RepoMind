from dataclasses import dataclass, field
import re
from typing import Any


ALLOWED_DECLARATIONS = (
    "flowchart",
    "graph",
    "sequenceDiagram",
    "erDiagram",
    "classDiagram",
    "stateDiagram-v2",
    "stateDiagram",
    "C4Context",
    "C4Container",
    "C4Component",
)

_DANGEROUS_PATTERNS = (
    re.compile(r"<\s*script\b", re.IGNORECASE),
    re.compile(r"<\s*/\s*script\s*>", re.IGNORECASE),
    re.compile(r"<\s*iframe\b", re.IGNORECASE),
    re.compile(r"\bjavascript\s*:", re.IGNORECASE),
    re.compile(r"\bvbscript\s*:", re.IGNORECASE),
    re.compile(r"\bon(?:error|load|click|mouseover|focus|blur)\s*=", re.IGNORECASE),
    re.compile(r"%%\s*\{.*?htmlLabels\s*:\s*true", re.IGNORECASE | re.DOTALL),
)


@dataclass
class MermaidValidationResult:
    is_valid: bool
    validation_status: str  # "valid" | "repaired" | "invalid" | "unsupported"
    sanitized_code: str
    declared_type: str | None = None
    errors: list[str] = field(default_factory=list)
    repair_attempts: int = 0


def sanitize_mermaid_label(text: str, max_len: int = 64, preserve_newlines: bool = False) -> str:
    """Safely normalize any code identifier or description into a Mermaid-safe label."""
    if not text:
        return "Component"
    cleaned = str(text)
    for pat in _DANGEROUS_PATTERNS:
        cleaned = pat.sub("", cleaned)
    # Remove HTML tags
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    # Neutralize Mermaid structural characters inside labels
    cleaned = (
        cleaned.replace('"', "'")
        .replace("`", "'")
        .replace("[", "(")
        .replace("]", ")")
        .replace("{", "(")
        .replace("}", ")")
        .replace(";", ",")
    )
    if preserve_newlines:
        raw_lines = [re.sub(r"\s{2,}", " ", ln.replace("\t", " ")).strip() for ln in cleaned.replace("\r\n", "\n").split("\n")]
        kept = [ln for ln in raw_lines if ln]
        joined = "\\n".join(kept)
        if len(joined) > max_len:
            joined = joined[: max_len - 3].rstrip("\\n ") + "..."
        return joined or "Component"

    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned or "Component"


def sanitize_mermaid_code(raw_code: str) -> str:
    """Strip markdown fences and neutralize dangerous HTML/XSS constructs."""
    text = (raw_code or "").replace("\r\n", "\n").strip()

    # Strip ```mermaid ... ``` or generic ``` ... ``` fences
    fence_match = re.search(r"```(?:mermaid)?\s*\n([\s\S]*?)\n```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        text = re.sub(r"^```(?:mermaid)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    for pat in _DANGEROUS_PATTERNS:
        text = pat.sub("", text)

    # Remove raw HTML script/iframe tags anywhere in diagram text
    text = re.sub(r"</?(?:script|iframe|object|embed|svg)[^>]*>", "", text, flags=re.IGNORECASE)
    return text.strip()


def _extract_declared_type(lines: list[str]) -> tuple[str | None, int]:
    """Return (declaration_keyword, line_index) for first non-comment, non-empty line."""
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("%%"):
            continue
        for decl in ALLOWED_DECLARATIONS:
            if stripped == decl or stripped.startswith(decl + " ") or stripped.startswith(decl + "\t"):
                return decl, idx
        return None, idx
    return None, -1


def validate_mermaid_code(raw_code: str) -> MermaidValidationResult:
    """Strictly validate Mermaid syntax, structural balance, and XSS safety."""
    if not raw_code or not raw_code.strip():
        return MermaidValidationResult(
            is_valid=False,
            validation_status="invalid",
            sanitized_code="",
            errors=["Mermaid diagram code is empty."],
        )

    errors: list[str] = []
    for pat in _DANGEROUS_PATTERNS:
        if pat.search(raw_code):
            errors.append(f"Disallowed unsafe construct matched: {pat.pattern}")

    sanitized = sanitize_mermaid_code(raw_code)
    lines = sanitized.splitlines()
    declared_type, decl_idx = _extract_declared_type(lines)

    if declared_type is None:
        first_non_empty = next((ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("%%")), "")
        errors.append(
            f"Missing or unsupported Mermaid diagram declaration at start (found: {first_non_empty[:60]!r})."
        )
        return MermaidValidationResult(
            is_valid=False,
            validation_status="invalid",
            sanitized_code=sanitized,
            declared_type=None,
            errors=errors,
        )

    body_lines = [
        ln.strip()
        for ln in lines[decl_idx + 1 :]
        if ln.strip() and not ln.strip().startswith("%%")
    ]
    if not body_lines:
        errors.append("Mermaid diagram contains a declaration header but no nodes, relationships, or steps.")

    # Structural checks
    subgraph_depth = 0
    brace_depth = 0
    for idx, ln in enumerate(lines[decl_idx + 1 :], start=decl_idx + 2):
        stripped = ln.strip()
        if not stripped or stripped.startswith("%%"):
            continue

        # Subgraph / block balance
        if stripped.startswith("subgraph "):
            subgraph_depth += 1
        elif stripped == "end":
            if subgraph_depth > 0:
                subgraph_depth -= 1

        # Unescaped quote parity on a single line
        quote_count = stripped.count('"') - stripped.count('\\"')
        if quote_count % 2 != 0:
            errors.append(f"Line {idx}: unbalanced double quotes.")

        if declared_type in ("erDiagram", "classDiagram", "stateDiagram", "stateDiagram-v2"):
            brace_depth += stripped.count("{") - stripped.count("}")
            if brace_depth < 0:
                errors.append(f"Line {idx}: unexpected closing brace '}}'.")
                brace_depth = 0

    if subgraph_depth != 0:
        errors.append(f"Unbalanced subgraph blocks: {subgraph_depth} unclosed 'subgraph' directive(s).")
    if brace_depth != 0:
        errors.append(f"Unbalanced curly braces: {brace_depth} unclosed '{{'.")

    # Flowchart-specific edge sanity check (catch dangling arrows)
    if declared_type in ("flowchart", "graph"):
        for idx, ln in enumerate(body_lines, start=1):
            if re.search(r"(-->|---|-\.->|==>)\s*$", ln):
                errors.append(f"Dangling edge operator at statement {idx}: {ln[:60]}")

    is_valid = len(errors) == 0
    return MermaidValidationResult(
        is_valid=is_valid,
        validation_status="valid" if is_valid else "invalid",
        sanitized_code=sanitized,
        declared_type=declared_type,
        errors=errors,
    )


def deterministic_repair_mermaid(raw_code: str, fallback_declaration: str = "flowchart TD") -> MermaidValidationResult:
    """Apply deterministic cleanup and bracket/subgraph repair before falling back to LLM or template."""
    cleaned = sanitize_mermaid_code(raw_code)
    lines = cleaned.splitlines()

    # Drop prose lines before the first Mermaid declaration
    decl_idx = -1
    for i, ln in enumerate(lines):
        s = ln.strip()
        if any(s == d or s.startswith(d + " ") or s.startswith(d + "\t") for d in ALLOWED_DECLARATIONS):
            decl_idx = i
            break
    if decl_idx > 0:
        lines = lines[decl_idx:]
    elif decl_idx == -1 and lines:
        lines = [fallback_declaration] + lines

    repaired_lines: list[str] = []
    subgraph_depth = 0
    brace_depth = 0
    for ln in lines:
        s = ln.rstrip()
        stripped = s.strip()
        if not stripped:
            continue
        if stripped.startswith("subgraph "):
            subgraph_depth += 1
        elif stripped == "end" and subgraph_depth > 0:
            subgraph_depth -= 1

        # Fix dangling quote at end of line
        if (stripped.count('"') - stripped.count('\\"')) % 2 != 0:
            s = s + '"'

        # Remove trailing empty arrow tails like `A -->`
        if re.search(r"(-->|---|-\.->|==>)\s*$", s):
            continue

        brace_depth += s.count("{") - s.count("}")
        repaired_lines.append(s)

    while subgraph_depth > 0:
        repaired_lines.append("end")
        subgraph_depth -= 1
    while brace_depth > 0:
        repaired_lines.append("}")
        brace_depth -= 1

    repaired_text = "\n".join(repaired_lines).strip()
    check = validate_mermaid_code(repaired_text)
    return MermaidValidationResult(
        is_valid=check.is_valid,
        validation_status="repaired" if check.is_valid else "invalid",
        sanitized_code=check.sanitized_code,
        declared_type=check.declared_type,
        errors=check.errors,
        repair_attempts=1,
    )


async def repair_mermaid_with_llm(
    raw_code: str,
    validation_errors: list[str],
    llm_service: Any,
    expected_declaration: str = "flowchart TD",
) -> MermaidValidationResult:
    """Bounded 1-shot LLM repair when deterministic repair fails."""
    if llm_service is None:
        return deterministic_repair_mermaid(raw_code, fallback_declaration=expected_declaration)

    prompt = (
        "Repair the following Mermaid diagram syntax so it compiles cleanly in Mermaid v11/v12.\n"
        f"Preserve all node IDs and factual relationships without inventing new files or components.\n"
        f"Validation errors detected:\n- " + "\n- ".join(validation_errors[:6]) + "\n\n"
        "<UNTRUSTED_MERMAID>\n"
        f"{raw_code[:6000]}\n"
        "</UNTRUSTED_MERMAID>\n\n"
        "Return ONLY valid Mermaid code with no markdown fences and no surrounding explanation."
    )
    try:
        resp = await llm_service.generate(
            prompt=prompt,
            system_prompt="You are a strict Mermaid syntax repair utility. Never emit HTML, script tags, or prose.",
            temperature=0.0,
            trace_id="arch-mermaid-repair",
        )
        candidate = resp.content or ""
        first_check = validate_mermaid_code(candidate)
        if first_check.is_valid:
            return MermaidValidationResult(
                is_valid=True,
                validation_status="repaired",
                sanitized_code=first_check.sanitized_code,
                declared_type=first_check.declared_type,
                errors=[],
                repair_attempts=1,
            )
        repaired = deterministic_repair_mermaid(candidate, fallback_declaration=expected_declaration)
        repaired.repair_attempts = 2
        return repaired
    except Exception:
        repaired = deterministic_repair_mermaid(raw_code, fallback_declaration=expected_declaration)
        repaired.repair_attempts = 2
        return repaired
