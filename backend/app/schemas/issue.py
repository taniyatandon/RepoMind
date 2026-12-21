from datetime import datetime
from typing import Any
from pydantic import BaseModel, ConfigDict

class IssueResponse(BaseModel):
    id: int
    repository_id: int
    github_issue_id: int
    issue_number: int
    title: str
    body: str | None = None
    state: str
    author: str | None = None
    labels: list[Any] = []
    comments_count: int = 0
    html_url: str
    created_at: datetime
    updated_at: datetime
    closed_at: datetime | None = None
    provenance: str = "github_issue"

    model_config = ConfigDict(from_attributes=True)

class PaginatedIssuesResponse(BaseModel):
    items: list[IssueResponse]
    total: int
    page: int
    per_page: int
    total_pages: int
    total_open: int = 0
    total_closed: int = 0

class DuplicateMatch(BaseModel):
    issue_id: int
    issue_number: int
    title: str
    html_url: str
    similarity_score: float
    is_duplicate: bool
    explanation: str

class DuplicateIssuesResponse(BaseModel):
    issue_id: int
    issue_number: int
    candidates: list[DuplicateMatch]

class DraftReplyResponse(BaseModel):
    issue_id: int
    issue_number: int
    draft_reply: str
    is_draft: bool = True
    referenced_files: list[str] = []
    provider: str
    model: str
