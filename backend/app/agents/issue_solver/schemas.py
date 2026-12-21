from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _coerce_string_list(v: Any) -> list[str]:
    """Coerces None, single strings, lists of dicts, or mixed types into list[str]."""
    if v is None:
        return []
    if isinstance(v, str):
        cleaned = v.strip()
        return [cleaned] if cleaned else []
    if isinstance(v, (list, tuple, set)):
        result = []
        for item in v:
            if item is None:
                continue
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    result.append(cleaned)
            elif isinstance(item, dict):
                val = (
                    item.get("query")
                    or item.get("symbol_query")
                    or item.get("symbol")
                    or item.get("name")
                    or item.get("value")
                    or item.get("path")
                    or (next(iter(item.values())) if item else "")
                )
                if val and str(val).strip():
                    result.append(str(val).strip())
            else:
                s = str(item).strip()
                if s:
                    result.append(s)
        return result
    s = str(v).strip()
    return [s] if s else []


def _coerce_optional_str(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return "\n".join(str(x) for x in v if x is not None)
    return str(v)


class IssueUnderstanding(BaseModel):
    """Structured extraction of the issue's semantic components."""
    problem_description: str = Field(..., description="Clear summary of the reported problem or request")
    expected_behavior: str | None = Field(default=None, description="What the user or system expected to happen")
    actual_behavior: str | None = Field(default=None, description="What actually occurred, including symptoms")
    error_message: str | None = Field(default=None, description="Extracted error message line or exception string")
    error_type: str | None = Field(default=None, description="Formal error class name (e.g. KeyError, TypeError)")
    has_stack_trace: bool = Field(default=False, description="True if a traceback frame was detected")
    stack_trace: str | None = Field(default=None, description="Extracted stack trace content")
    reproduction_steps: list[str] = Field(default_factory=list, description="Step-by-step reproduction instructions")
    technical_terms: list[str] = Field(default_factory=list, description="Extracted symbols, endpoints, function names")
    suspected_components: list[str] = Field(default_factory=list, description="Mentioned or implied file paths or modules")
    missing_diagnostic_info: list[str] = Field(default_factory=list, description="Information missing from the report")
    is_ambiguous: bool = Field(default=False, description="True if report lacks sufficient detail to diagnose")

    @field_validator("stack_trace", mode="before")
    @classmethod
    def validate_stack_trace(cls, v: Any) -> str | None:
        return _coerce_optional_str(v)

    @field_validator("reproduction_steps", "technical_terms", "suspected_components", "missing_diagnostic_info", mode="before")
    @classmethod
    def validate_string_lists(cls, v: Any) -> list[str]:
        return _coerce_string_list(v)

    model_config = ConfigDict(extra="ignore")


class CodeCitation(BaseModel):
    """Citation linking a diagnostic claim to exact repository source code."""
    file_path: str
    start_line: int
    end_line: int
    snippet: str | None = None
    relevance: float = 1.0

    model_config = ConfigDict(extra="ignore")


class EvidenceAnalysisResult(BaseModel):
    """Assessment of retrieved code coverage and multi-hop discovery."""
    is_sufficient: bool = Field(default=False, description="True if retrieved code covers the failing execution path")
    confirmed_facts: list[str] = Field(default_factory=list, description="Facts corroborated by repository code")
    unverified_hypotheses: list[str] = Field(default_factory=list, description="Plausible assumptions needing verification")
    missing_evidence_details: list[str] = Field(default_factory=list, description="What code paths or modules are missing")
    suspected_callees_or_dependencies: list[str] = Field(default_factory=list, description="Dependencies/callees to retrieve in next hop")
    recommended_next_queries: list[str] = Field(default_factory=list, description="Search queries for multi-hop retrieval")

    @field_validator("confirmed_facts", "unverified_hypotheses", "missing_evidence_details", "suspected_callees_or_dependencies", "recommended_next_queries", mode="before")
    @classmethod
    def validate_string_lists(cls, v: Any) -> list[str]:
        return _coerce_string_list(v)

    @field_validator("is_sufficient", mode="before")
    @classmethod
    def validate_is_sufficient(cls, v: Any) -> bool:
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return bool(v)

    model_config = ConfigDict(extra="ignore")


class RootCauseAnalysis(BaseModel):
    """Genuine LLM-grounded root-cause reasoning."""
    category: Literal["bug", "feature_request", "improvement", "question", "documentation"] = "bug"
    priority: Literal["P0_CRITICAL", "P1_HIGH", "P2_MEDIUM", "P3_LOW"] = "P2_MEDIUM"
    priority_rationale: str = Field(default="", description="Impact-based rationale for priority rating")
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    failure_mechanism: str = Field(..., description="Explanation of how the code produces the reported failure")
    code_path: str | None = Field(default=None, description="Sequence of functions or files involved in the failure")
    supporting_citations: list[CodeCitation] = Field(default_factory=list, description="Exact code citations")
    alternative_explanations: list[str] = Field(default_factory=list, description="Other plausible mechanisms")
    uncertainties: list[str] = Field(default_factory=list, description="Explicit unknowns or missing context")
    is_confirmed: bool = Field(default=False, description="True if root cause is verified by source evidence")

    @field_validator("category", mode="before")
    @classmethod
    def validate_category(cls, v: Any) -> str:
        if isinstance(v, str):
            clean = v.strip().lower().replace("-", "_").replace(" ", "_")
            if clean in ("bug", "feature_request", "improvement", "question", "documentation"):
                return clean
            if "bug" in clean:
                return "bug"
            if "feature" in clean or "enhancement" in clean:
                return "feature_request"
            if "improve" in clean:
                return "improvement"
            if "question" in clean:
                return "question"
            if "doc" in clean:
                return "documentation"
        return "bug"

    @field_validator("priority", mode="before")
    @classmethod
    def validate_priority(cls, v: Any) -> str:
        if isinstance(v, str):
            clean = v.strip().upper().replace("-", "_").replace(" ", "_")
            if clean in ("P0_CRITICAL", "P1_HIGH", "P2_MEDIUM", "P3_LOW"):
                return clean
            if "P0" in clean or "CRITICAL" in clean or "BLOCKER" in clean:
                return "P0_CRITICAL"
            if "P1" in clean or "HIGH" in clean or "MAJOR" in clean:
                return "P1_HIGH"
            if "P3" in clean or "LOW" in clean or "MINOR" in clean or "TRIVIAL" in clean:
                return "P3_LOW"
            if "P2" in clean or "MEDIUM" in clean:
                return "P2_MEDIUM"
        return "P2_MEDIUM"

    @field_validator("alternative_explanations", "uncertainties", mode="before")
    @classmethod
    def validate_string_lists(cls, v: Any) -> list[str]:
        return _coerce_string_list(v)

    model_config = ConfigDict(extra="ignore")


class SolutionPlan(BaseModel):
    """Architectural implementation and remediation plan."""
    recommended_solution: str = Field(..., description="High-level solution addressing the root cause")
    rationale: str = Field(default="", description="Why this solution is sound and minimally invasive")
    target_files: list[str] = Field(default_factory=list, description="Files required to be modified")
    implementation_steps: list[str] = Field(default_factory=list, description="Concrete step-by-step guidance")
    potential_side_effects: list[str] = Field(default_factory=list, description="Risks, regressions, or breaking changes")
    uncertainties: list[str] = Field(default_factory=list, description="Remaining unknowns before making changes")

    @field_validator("target_files", "implementation_steps", "potential_side_effects", "uncertainties", mode="before")
    @classmethod
    def validate_string_lists(cls, v: Any) -> list[str]:
        return _coerce_string_list(v)

    model_config = ConfigDict(extra="ignore")


class PatchEdit(BaseModel):
    """Exact verbatim search-and-replace block compiled deterministically to unified diff."""
    file_path: str | None = None
    start_line_hint: int | None = None
    original_code: str = Field(..., description="Exact verbatim contiguous lines from the target baseline file")
    replacement_code: str = Field(..., description="Replacement code lines")

    model_config = ConfigDict(extra="ignore")


class PatchProposal(BaseModel):
    """Proposed unified diff code patch (supports single-file and multi-file patches)."""
    target_file: str | None = None
    target_files: list[str] = Field(default_factory=list, description="All target files affected by the patch")
    unified_diff: str | None = None
    edits: list[PatchEdit] = Field(default_factory=list, description="Structured exact-match edits compiled against baseline")
    patch_explanation: str = Field(default="", description="Explanation of the code modifications")
    can_safely_patch: bool = Field(default=False, description="False if evidence is insufficient to propose a safe patch")
    safety_reason: str | None = None

    @model_validator(mode="after")
    def populate_target_files_compatibility(self) -> "PatchProposal":
        if self.target_files and not self.target_file:
            self.target_file = ", ".join(self.target_files)
        elif self.target_file and not self.target_files:
            self.target_files = [f.strip() for f in self.target_file.split(",") if f.strip()]
        return self

    model_config = ConfigDict(extra="ignore")


class PatchValidationResult(BaseModel):
    """Safe, non-destructive validation of generated code patch."""
    is_valid: bool = False
    hunk_structure_valid: bool = False
    file_path_valid: bool = False
    syntax_valid: bool = False
    error_message: str | None = None
    in_memory_applied: bool = False
    language: str = "text"
    target_files: list[str] = Field(default_factory=list, description="List of validated files in patch")

    model_config = ConfigDict(extra="ignore")


class VerificationTestPlan(BaseModel):
    """Proposed automated test plan to verify the fix."""
    test_framework: str = "pytest"
    test_scenarios: list[str] = Field(default_factory=list, description="Core scenarios verifying the fix")
    regression_cases: list[str] = Field(default_factory=list, description="Edge cases preventing regressions")
    suggested_test_code: str | None = Field(default=None, description="Ready-to-run test function snippet")
    was_executed: bool = Field(default=False, description="Always False for suggested tests unless genuinely run")

    model_config = ConfigDict(extra="ignore")


class GraphInvestigationResult(BaseModel):
    """Complete final output schema from the LangGraph issue solver."""
    issue_id: int
    category: str
    priority: str
    confidence: float
    model_version: str = "repomind-langgraph-v2.1.2"
    triage_source: str = "ai_langgraph"
    field_provenance: dict[str, str] = Field(default_factory=dict)
    root_cause_hypothesis: str
    error_type: str | None = None
    stack_trace_detected: bool = False
    reproduction_steps_detected: bool = False
    extracted_stack_trace: str | None = None
    affected_components: list[str] = Field(default_factory=list)
    issue_facts: list[dict[str, Any]] = Field(default_factory=list)
    repository_evidence: list[dict[str, Any]] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    priority_rationale: str | None = None
    repository_index_status: str | None = None
    repository_indexed_at: datetime | None = None

    # Code Fix & Solution fields
    fix_target_file: str | None = None
    proposed_code_patch: str | None = None
    verification_test_code: str | None = None
    patch_explanation: str | None = None
    solution_summary: str | None = None
    implementation_steps: list[str] = Field(default_factory=list)

    # Multi-hop and validation telemetry
    retrieval_hops: int = 1
    evidence_sufficiency: bool = False
    patch_validation: PatchValidationResult | None = None
    test_plan: VerificationTestPlan | None = None
    investigation_status: Literal["completed", "insufficient_evidence", "error"] = "completed"
    trace_id: str | None = None
    provider_info: dict[str, Any] = Field(default_factory=dict)
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = ConfigDict(extra="ignore")
