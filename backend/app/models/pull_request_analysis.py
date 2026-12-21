from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship
from app.database import Base


class PullRequestAnalysis(Base):
    """Persists AI-generated, diff-grounded review results and lock/job state for a PullRequest."""

    __tablename__ = "pull_request_analyses"

    id = Column(Integer, primary_key=True, index=True)
    pull_request_id = Column(
        Integer,
        ForeignKey("pull_requests.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    status = Column(String(30), nullable=False, default="completed", index=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    analyzed_at = Column(DateTime(timezone=True), nullable=True)

    model_version = Column(String(64), nullable=False, default="repomind-pr-diff-v1.0")
    diff_content_digest = Column(String(64), nullable=True, index=True)
    trace_id = Column(String(64), nullable=True, index=True)
    llm_provider = Column(String(50), nullable=True)
    llm_model = Column(String(100), nullable=True)
    provider_failover = Column(Boolean, default=False, nullable=False)
    fallback_used = Column(Boolean, default=False, nullable=False)
    execution_status = Column(String(50), nullable=True, default="ai_generated")

    summary = Column(Text, nullable=True)
    risk_level = Column(String(20), nullable=True, default="low")
    risk_rationale = Column(Text, nullable=True)

    changed_components = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)
    findings = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)
    suggestions = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)
    coverage = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=dict)
    repository_context = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)
    unknowns = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)

    pull_request = relationship("PullRequest", backref="analysis")
