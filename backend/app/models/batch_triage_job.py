from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, JSON, String, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base

_JSON_VARIANT = JSON().with_variant(JSONB, "postgresql")


class BatchTriageJob(Base):
    __tablename__ = "batch_triage_jobs"
    __table_args__ = (
        Index(
            "uq_batch_triage_jobs_active_repo",
            "repository_id",
            unique=True,
            sqlite_where=text("status = 'running'"),
            postgresql_where=text("status = 'running'"),
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status = Column(String(20), nullable=False, default="running", index=True)
    total_candidates = Column(Integer, nullable=False, default=0)
    processed = Column(Integer, nullable=False, default=0)
    total_analyzed = Column(Integer, nullable=False, default=0)
    skipped_count = Column(Integer, nullable=False, default=0)
    failed_count = Column(Integer, nullable=False, default=0)
    message = Column(Text, nullable=False, default="")
    error = Column(Text, nullable=True)
    target_issue_ids = Column(_JSON_VARIANT, nullable=False, default=list)
    started_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    heartbeat_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at = Column(DateTime(timezone=True), nullable=True)

    repository = relationship("Repository")
