from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


SeverityLevel = Literal["critical", "high", "medium", "low", "info"]
RiskLevel = Literal["critical", "high", "medium", "low"]


class PullRequestFinding(BaseModel):
    severity: str = "medium"
    category: str = "correctness"
    title: str
    explanation: str
    recommendation: str | None = None
    file_path: str
    line_start: int | None = None
    line_end: int | None = None
    side: Literal["after", "before"] | None = None
    code_quote: str | None = None
    evidence_basis: str | None = None
    verified_anchor: bool = False


class PullRequestSuggestion(BaseModel):
    severity: str = "low"
    category: str = "maintainability"
    title: str
    explanation: str
    recommendation: str | None = None
    file_path: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    side: Literal["after", "before"] | None = None
    code_quote: str | None = None
    verified_anchor: bool = False


class PullRequestCoverage(BaseModel):
    total_files: int = 0
    total_commits: int = 0
    analyzed_files: list[str] = Field(default_factory=list)
    partial_files: list[str] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)
    binary_or_unavailable_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    is_partial_coverage: bool = False
    batches_executed: int = 1
    coverage_note: str | None = None


class PullRequestAnalysisResponse(BaseModel):
    id: int
    pull_request_id: int
    status: str = "completed"
    error_message: str | None = None
    model_version: str
    diff_content_digest: str | None = None
    trace_id: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    provider_failover: bool = False
    fallback_used: bool = False
    execution_status: str | None = None
    cached: bool = False

    summary: str | None = None
    risk_level: str = "low"
    risk_rationale: str | None = None
    changed_components: list[str] = Field(default_factory=list)
    findings: list[PullRequestFinding] = Field(default_factory=list)
    suggestions: list[PullRequestSuggestion] = Field(default_factory=list)
    coverage: PullRequestCoverage = Field(default_factory=PullRequestCoverage)
    repository_context: list[dict[str, Any]] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)

    analyzed_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)

    @field_validator("changed_components", "unknowns", mode="before")
    @classmethod
    def _coerce_list_str(cls, val: Any) -> list[str]:
        if isinstance(val, list):
            return [str(v) for v in val if v is not None]
        return []

    @field_validator("findings", "suggestions", "repository_context", mode="before")
    @classmethod
    def _coerce_list_dict(cls, val: Any) -> list[Any]:
        if isinstance(val, list):
            return val
        return []

    @field_validator("coverage", mode="before")
    @classmethod
    def _coerce_coverage(cls, val: Any) -> Any:
        if isinstance(val, dict):
            return val
        return {}


class PullRequestAnalysisJobStatus(BaseModel):
    pull_request_id: int
    status: str = "idle"
    message: str | None = None
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    analyzed_at: datetime | None = None
