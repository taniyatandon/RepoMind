from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship
from app.database import Base

class CodeChunk(Base):
    __tablename__ = "code_chunks"

    id = Column(Integer, primary_key=True, index=True)
    repository_id = Column(
        Integer,
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    file_path = Column(String(500), nullable=False, index=True)
    language = Column(String(50), nullable=True, index=True)
    start_line = Column(Integer, nullable=False, default=1)
    end_line = Column(Integer, nullable=False, default=1)
    chunk_hash = Column(String(64), nullable=False, index=True)
    content = Column(Text, nullable=False)
    commit_sha = Column(String(40), nullable=True)
    embedding = Column(JSON().with_variant(JSONB, "postgresql"), nullable=True)
    indexed_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # RAG metadata fields
    source_type = Column(String(50), nullable=True, default="code", index=True)
    document_id = Column(String(100), nullable=True, index=True)
    source_url = Column(String(500), nullable=True)
    chunk_metadata = Column(JSON().with_variant(JSONB, "postgresql"), nullable=True)

    # Content-aware incremental indexing & embedding provenance fields
    file_hash = Column(String(64), nullable=True, index=True)
    embedding_provider = Column(String(50), nullable=True, default="local", index=True)
    embedding_model = Column(String(100), nullable=True)
    embedding_dim = Column(Integer, nullable=True, default=128)
    embedding_version = Column(String(30), nullable=True, default="1.0")

    repository = relationship("Repository", back_populates="code_chunks")
