from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base


_JSON_VARIANT = JSON().with_variant(JSONB, "postgresql")


class ArchitectureSnapshot(Base):
    __tablename__ = "architecture_snapshots"
    __table_args__ = (
        UniqueConstraint("repository_id", "version", name="uq_arch_snapshots_repo_version"),
        Index(
            "uq_arch_snapshots_active_repo",
            "repository_id",
            unique=True,
            sqlite_where=text("status IN ('pending', 'analyzing')"),
            postgresql_where=text("status IN ('pending', 'analyzing')"),
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version = Column(Integer, nullable=False, default=1)
    status = Column(String(30), nullable=False, default="pending")
    commit_sha = Column(String(40), nullable=True, index=True)
    commit_message = Column(Text, nullable=True)
    files_analyzed = Column(Integer, nullable=False, default=0)
    files_unparsed = Column(Integer, nullable=False, default=0)
    unparsed_files = Column(_JSON_VARIANT, nullable=False, default=list)
    languages_detected = Column(_JSON_VARIANT, nullable=False, default=list)
    coverage_summary = Column(_JSON_VARIANT, nullable=False, default=dict)
    file_hashes = Column(_JSON_VARIANT, nullable=False, default=dict)
    summary = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at = Column(DateTime(timezone=True), nullable=True)

    nodes = relationship(
        "ArchitectureNode",
        back_populates="snapshot",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    edges = relationship(
        "ArchitectureEdge",
        back_populates="snapshot",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    diagrams = relationship(
        "ArchitectureDiagram",
        back_populates="snapshot",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ArchitectureNode(Base):
    __tablename__ = "architecture_nodes"

    id = Column(Integer, primary_key=True, index=True)
    snapshot_id = Column(
        Integer,
        ForeignKey("architecture_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stable_id = Column(String(160), nullable=False, index=True)
    mermaid_id = Column(String(80), nullable=False, index=True)
    node_type = Column(String(40), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    module = Column(String(255), nullable=True)
    file_path = Column(String(500), nullable=True, index=True)
    start_line = Column(Integer, nullable=True)
    end_line = Column(Integer, nullable=True)
    language = Column(String(50), nullable=True)
    description = Column(Text, nullable=True)
    responsibility = Column(Text, nullable=True)
    signature = Column(Text, nullable=True)
    extraction_method = Column(String(50), nullable=False, default="python_ast")
    verification_status = Column(String(20), nullable=False, default="verified")
    confidence = Column(Float, nullable=False, default=1.0)
    attributes = Column(_JSON_VARIANT, nullable=False, default=dict)

    snapshot = relationship("ArchitectureSnapshot", back_populates="nodes")


class ArchitectureEdge(Base):
    __tablename__ = "architecture_edges"

    id = Column(Integer, primary_key=True, index=True)
    snapshot_id = Column(
        Integer,
        ForeignKey("architecture_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stable_id = Column(String(180), nullable=False, index=True)
    source_node_id = Column(String(160), nullable=False, index=True)
    target_node_id = Column(String(160), nullable=False, index=True)
    edge_type = Column(String(40), nullable=False, index=True)
    label = Column(String(255), nullable=True)
    file_path = Column(String(500), nullable=True)
    start_line = Column(Integer, nullable=True)
    end_line = Column(Integer, nullable=True)
    extraction_method = Column(String(50), nullable=False, default="python_ast")
    verification_status = Column(String(20), nullable=False, default="verified")
    confidence = Column(Float, nullable=False, default=1.0)
    edge_metadata = Column(_JSON_VARIANT, nullable=False, default=dict)

    snapshot = relationship("ArchitectureSnapshot", back_populates="edges")


class ArchitectureChange(Base):
    __tablename__ = "architecture_changes"

    id = Column(Integer, primary_key=True, index=True)
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    from_snapshot_id = Column(
        Integer,
        ForeignKey("architecture_snapshots.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    to_snapshot_id = Column(
        Integer,
        ForeignKey("architecture_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    change_type = Column(String(30), nullable=False, index=True)
    category = Column(String(40), nullable=False, index=True)
    entity_stable_id = Column(String(160), nullable=False, index=True)
    entity_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=True)
    previous_file_path = Column(String(500), nullable=True)
    summary = Column(Text, nullable=False)
    details = Column(_JSON_VARIANT, nullable=False, default=dict)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class ArchitectureDiagram(Base):
    __tablename__ = "architecture_diagrams"

    id = Column(Integer, primary_key=True, index=True)
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    snapshot_id = Column(
        Integer,
        ForeignKey("architecture_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    diagram_type = Column(String(50), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    scope = Column(_JSON_VARIANT, nullable=False, default=dict)
    mermaid_code = Column(Text, nullable=False)
    is_custom = Column(Boolean, nullable=False, default=False)
    is_valid = Column(Boolean, nullable=False, default=True)
    validation_status = Column(String(40), nullable=False, default="valid")
    validation_errors = Column(_JSON_VARIANT, nullable=False, default=list)
    repair_attempts = Column(Integer, nullable=False, default=0)
    node_mapping = Column(_JSON_VARIANT, nullable=False, default=dict)
    citations = Column(_JSON_VARIANT, nullable=False, default=list)
    provider_info = Column(_JSON_VARIANT, nullable=False, default=dict)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    snapshot = relationship("ArchitectureSnapshot", back_populates="diagrams")


class DiagramConversation(Base):
    __tablename__ = "diagram_conversations"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    diagram_id = Column(
        Integer,
        ForeignKey("architecture_diagrams.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    node_stable_id = Column(String(160), nullable=False, index=True)
    title = Column(String(255), nullable=False, default="Component Q&A")
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    messages = relationship(
        "DiagramMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DiagramMessage.created_at.asc(), DiagramMessage.id.asc()",
    )


class DiagramMessage(Base):
    __tablename__ = "diagram_messages"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(
        Integer,
        ForeignKey("diagram_conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    citations = Column(_JSON_VARIANT, nullable=False, default=list)
    message_metadata = Column(_JSON_VARIANT, nullable=False, default=dict)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    conversation = relationship("DiagramConversation", back_populates="messages")
