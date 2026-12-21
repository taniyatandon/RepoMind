from __future__ import annotations

from app.config import settings
from app.services.vector_store.base import (
    REPOMIND_POINT_NAMESPACE,
    REQUIRED_PAYLOAD_INDEXES,
    CodeChunkSyncSpec,
    CodeEmbeddingWindow,
    CollectionSchemaMismatchError,
    NullVectorStore,
    VectorPoint,
    VectorRecord,
    VectorSearchHit,
    VectorStoreError,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
    build_code_window_points,
    build_qdrant_point_id,
    build_vector_point_from_window,
    expand_code_window_specs,
    format_code_chunk_for_embedding,
)
from app.services.vector_store.minilm_embedder import (
    MINILM_VECTOR_DIM,
    MiniLMEmbedder,
    MiniLMEmbedderUnavailableError,
    get_minilm_embedder,
    reset_minilm_embedder,
)
from app.services.vector_store.qdrant_store import (
    CircuitBreaker,
    QdrantVectorStore,
    redact_qdrant_secrets,
)


import threading

_LAST_STORE_LOCK = threading.Lock()
_LAST_DEFAULT_STORE: QdrantVectorStore | None = None


def get_last_vector_store() -> QdrantVectorStore | None:
    """Returns the most recently instantiated default QdrantVectorStore for non-invasive breaker inspection."""
    with _LAST_STORE_LOCK:
        return _LAST_DEFAULT_STORE


def create_vector_store(settings_obj=None) -> VectorStoreProtocol:
    """
    Factory returning NullVectorStore when QDRANT_ENABLED=false, or a configured
    QdrantVectorStore when QDRANT_ENABLED=true. Never connects or loads models eagerly.
    """
    global _LAST_DEFAULT_STORE
    cfg = settings_obj or settings
    if not getattr(cfg, "QDRANT_ENABLED", False):
        return NullVectorStore()
    store = QdrantVectorStore(
        url=cfg.QDRANT_URL,
        grpc_port=cfg.QDRANT_GRPC_PORT,
        prefer_grpc=cfg.QDRANT_PREFER_GRPC,
        collection_name=cfg.QDRANT_COLLECTION,
        vector_size=cfg.QDRANT_VECTOR_SIZE,
        timeout_seconds=cfg.QDRANT_TIMEOUT_SECONDS,
        circuit_breaker_threshold=cfg.QDRANT_CIRCUIT_BREAKER_THRESHOLD,
        circuit_breaker_cooldown_seconds=cfg.QDRANT_CIRCUIT_BREAKER_COOLDOWN_SECONDS,
        api_key=getattr(cfg, "QDRANT_API_KEY", None),
        https=getattr(cfg, "QDRANT_HTTPS", None),
        verify_tls=getattr(cfg, "QDRANT_VERIFY_TLS", True),
        ca_cert_path=getattr(cfg, "QDRANT_CA_CERT_PATH", None),
    )
    if settings_obj is None:
        with _LAST_STORE_LOCK:
            _LAST_DEFAULT_STORE = store
    return store


__all__ = [
    "CircuitBreaker",
    "CodeChunkSyncSpec",
    "CodeEmbeddingWindow",
    "CollectionSchemaMismatchError",
    "MINILM_VECTOR_DIM",
    "MiniLMEmbedder",
    "MiniLMEmbedderUnavailableError",
    "NullVectorStore",
    "QdrantVectorStore",
    "REPOMIND_POINT_NAMESPACE",
    "REQUIRED_PAYLOAD_INDEXES",
    "VectorPoint",
    "VectorRecord",
    "VectorSearchHit",
    "VectorStoreError",
    "VectorStoreProtocol",
    "VectorStoreUnavailableError",
    "build_code_window_points",
    "build_qdrant_point_id",
    "build_vector_point_from_window",
    "create_vector_store",
    "expand_code_window_specs",
    "format_code_chunk_for_embedding",
    "get_last_vector_store",
    "get_minilm_embedder",
    "redact_qdrant_secrets",
    "reset_minilm_embedder",
]
