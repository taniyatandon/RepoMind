from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ArchitectureCitation(BaseModel):
    file_path: str
    start_line: int | None = None
    end_line: int | None = None
    extraction_method: str = "python_ast"
    verification_status: str = "verified"
    snippet: str | None = None


class ArchitectureSnapshotResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    repository_id: int
    version: int
    status: str
    commit_sha: str | None = None
    commit_message: str | None = None
    files_analyzed: int = 0
    files_unparsed: int = 0
    unparsed_files: list[str] = Field(default_factory=list)
    languages_detected: list[str] = Field(default_factory=list)
    coverage_summary: dict[str, Any] = Field(default_factory=dict)
    summary: str | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    progress_stage: str | None = None
    progress_message: str | None = None
    files_total: int | None = None
    cache_hits: int | None = None
    files_to_download: int | None = None

    @model_validator(mode="after")
    def _populate_progress_fields(self) -> "ArchitectureSnapshotResponse":
        progress = self.coverage_summary.get("progress") if isinstance(self.coverage_summary, dict) else None
        if isinstance(progress, dict):
            if self.progress_stage is None:
                self.progress_stage = progress.get("stage")
            if self.progress_message is None:
                self.progress_message = progress.get("message")
            if self.files_total is None and progress.get("files_total") is not None:
                self.files_total = int(progress["files_total"])
            if self.cache_hits is None and progress.get("cache_hits") is not None:
                self.cache_hits = int(progress["cache_hits"])
            if self.files_to_download is None and progress.get("files_to_download") is not None:
                self.files_to_download = int(progress["files_to_download"])
        return self


class ArchitectureNodeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    snapshot_id: int
    repository_id: int
    stable_id: str
    mermaid_id: str
    node_type: str
    name: str
    module: str | None = None
    file_path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    language: str | None = None
    description: str | None = None
    responsibility: str | None = None
    signature: str | None = None
    extraction_method: str
    verification_status: str
    confidence: float = 1.0
    attributes: dict[str, Any] = Field(default_factory=dict)


class ArchitectureEdgeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    snapshot_id: int
    repository_id: int
    stable_id: str
    source_node_id: str
    target_node_id: str
    edge_type: str
    label: str | None = None
    file_path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    extraction_method: str
    verification_status: str
    confidence: float = 1.0
    edge_metadata: dict[str, Any] = Field(default_factory=dict)


class ArchitectureDiagramResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    repository_id: int
    snapshot_id: int
    diagram_type: str
    title: str
    description: str | None = None
    scope: dict[str, Any] = Field(default_factory=dict)
    mermaid_code: str
    is_custom: bool = False
    is_valid: bool = True
    validation_status: str = "valid"
    validation_errors: list[str] = Field(default_factory=list)
    repair_attempts: int = 0
    node_mapping: dict[str, str] = Field(default_factory=dict)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    provider_info: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class GenerateCustomDiagramRequest(BaseModel):
    diagram_type: Literal[
        "system_architecture",
        "application_flowchart",
        "api_architecture",
        "sequence",
        "database_er",
        "class_diagram",
        "module_dependency",
        "data_flow",
        "deployment_architecture",
        "state_diagram",
    ] = "system_architecture"
    prompt: str = Field(..., min_length=3, max_length=2000)
    scope_type: Literal["entire_repository", "module", "files", "api_layer", "database_layer"] = "entire_repository"
    selected_modules: list[str] = Field(default_factory=list)
    selected_files: list[str] = Field(default_factory=list)
    provider_mode: Literal["auto", "gemini", "ollama"] = "auto"


class UpdateDiagramRequest(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=255)
    mermaid_code: str = Field(..., min_length=1, max_length=200000)


class AnalyzeArchitectureRequest(BaseModel):
    force_refresh: bool = False
    generate_diagrams: bool = True
    max_files: int | None = Field(None, ge=5, le=500)


class ComponentDetailResponse(BaseModel):
    node: ArchitectureNodeResponse
    incoming_edges: list[ArchitectureEdgeResponse] = Field(default_factory=list)
    outgoing_edges: list[ArchitectureEdgeResponse] = Field(default_factory=list)
    related_nodes: list[ArchitectureNodeResponse] = Field(default_factory=list)
    connected_apis: list[ArchitectureNodeResponse] = Field(default_factory=list)
    related_db_entities: list[ArchitectureNodeResponse] = Field(default_factory=list)
    appears_in_diagrams: list[dict[str, Any]] = Field(default_factory=list)
    suggested_questions: list[str] = Field(default_factory=list)
    citations: list[ArchitectureCitation] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    participation_summary: str | None = None
    database_interactions: list[dict[str, Any]] = Field(default_factory=list)


class ComponentDependenciesResponse(BaseModel):
    root_node_id: str
    depth: int
    nodes: list[ArchitectureNodeResponse] = Field(default_factory=list)
    edges: list[ArchitectureEdgeResponse] = Field(default_factory=list)
    node_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)
    has_cycles: bool = False


class ComponentSourceResponse(BaseModel):
    node_stable_id: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    total_lines: int
    content: str
    related_symbols: list[dict[str, Any]] = Field(default_factory=list)
    source: str = "database_or_github"


class ArchitectureChangeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    repository_id: int
    from_snapshot_id: int | None = None
    to_snapshot_id: int
    change_type: str
    category: str
    entity_stable_id: str
    entity_name: str
    file_path: str | None = None
    previous_file_path: str | None = None
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class CompareSnapshotsRequest(BaseModel):
    from_snapshot_id: int
    to_snapshot_id: int


class ExplainChangesRequest(BaseModel):
    from_snapshot_id: int | None = None
    to_snapshot_id: int | None = None


class AskComponentQuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    diagram_id: int | None = None
    provider_mode: Literal["auto", "gemini", "ollama"] = "auto"


class DiagramMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: int
    role: str
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    message_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class DiagramConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    repository_id: int
    diagram_id: int | None = None
    node_stable_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[DiagramMessageResponse] = Field(default_factory=list)
