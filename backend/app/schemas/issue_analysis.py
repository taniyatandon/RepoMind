from datetime import datetime
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator

class ActionRecommendationResponse(BaseModel):
    id: int
    issue_id: int
    action_type: str
    action_title: str
    rationale: str
    severity: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class IssueAnalysisResponse(BaseModel):
    id: int
    issue_id: int
    category: str
    priority: str
    confidence: float
    model_version: str
    triage_source: str | None = Field(default="ai_langgraph")
    field_provenance: dict[str, str] = Field(default_factory=dict)
    
    # LLM Provider Telemetry & Traceability
    trace_id: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    provider_failover: bool = False
    fallback_used: bool = False
    execution_status: str | None = None
    provider_info: dict[str, Any] = Field(default_factory=dict)

    root_cause_hypothesis: str | None = None
    error_type: str | None = None
    stack_trace_detected: bool = False
    reproduction_steps_detected: bool = False
    extracted_stack_trace: str | None = None
    affected_components: list[Any] = Field(default_factory=list)
    issue_facts: list[dict[str, Any]] = Field(default_factory=list)
    repository_evidence: list[dict[str, Any]] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    priority_rationale: str | None = None
    repository_index_status: str | None = None
    repository_indexed_at: datetime | None = None
    
    # Proposed Code Fix & Solution fields
    fix_target_file: str | None = None
    proposed_code_patch: str | None = None
    verification_test_code: str | None = None
    patch_explanation: str | None = None
    solution_summary: str | None = None
    implementation_steps: list[str] = Field(default_factory=list)

    # Evidence Breakdown (4-Way Separation)
    reporter_claims: list[dict[str, Any]] = Field(default_factory=list)
    repository_facts: list[dict[str, Any]] = Field(default_factory=list)
    ai_hypotheses: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)

    analyzed_at: datetime
    recommendations: list[ActionRecommendationResponse] = Field(default_factory=list)

    @field_validator("field_provenance", mode="before")
    @classmethod
    def validate_field_provenance(cls, v: Any) -> dict[str, str]:
        if v is None:
            return {}
        if isinstance(v, dict):
            return {str(k): str(val) for k, val in v.items()}
        return {}

    @field_validator("triage_source", mode="before")
    @classmethod
    def validate_triage_source(cls, v: Any) -> str | None:
        if v is None:
            return None
        return str(v)

    @field_validator(
        "affected_components",
        "issue_facts",
        "repository_evidence",
        "assumptions",
        "implementation_steps",
        "reporter_claims",
        "repository_facts",
        "ai_hypotheses",
        "unknowns",
        "recommendations",
        mode="before",
    )
    @classmethod
    def validate_list_fields(cls, v: Any) -> list:
        if v is None:
            return []
        return v if isinstance(v, list) else [v]

    @field_validator("provider_info", mode="before")
    @classmethod
    def validate_provider_info(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        return v if isinstance(v, dict) else {}

    @field_validator(
        "stack_trace_detected",
        "reproduction_steps_detected",
        "provider_failover",
        "fallback_used",
        mode="before",
    )
    @classmethod
    def validate_bool_fields(cls, v: Any) -> bool:
        if v is None:
            return False
        return bool(v)

    model_config = ConfigDict(from_attributes=True)
