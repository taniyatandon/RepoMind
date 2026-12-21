from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable
import uuid

# Fixed UUID5 namespace for deterministic RepoMind Qdrant point IDs.
REPOMIND_POINT_NAMESPACE = uuid.UUID("7f3d4f20-8a1e-4b3c-9c2a-510d9a3e2520")

# Exact payload schema required on the Qdrant MiniLM 384D collection.
REQUIRED_PAYLOAD_INDEXES: dict[str, str] = {
    "repository_id": "INTEGER",
    "repo_generation": "KEYWORD",
    "source_type": "KEYWORD",
    "file_path": "KEYWORD",
    "embedding_version": "KEYWORD",
    "sqlite_chunk_id": "INTEGER",
}


class VectorStoreError(RuntimeError):
    """Base error raised by vector store adapters."""


class VectorStoreUnavailableError(VectorStoreError):
    """Raised when Qdrant is unreachable, timed out, or circuit-broken."""


class CollectionSchemaMismatchError(VectorStoreError):
    """Raised when an existing Qdrant collection violates expected vector/payload schema."""


@dataclass(frozen=True, slots=True)
class VectorPoint:
    id: str
    vector: list[float]
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VectorRecord:
    id: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CodeEmbeddingWindow:
    window_index: int
    window_count: int
    text: str
    token_count: int
    start_line: int
    end_line: int


def build_qdrant_point_id(
    repo_generation: str,
    source_type: str,
    sqlite_chunk_id: int,
    chunk_hash: str,
    window_index: int = 0,
) -> str:
    """
    Computes a deterministic, collision-resistant UUID5 point ID bound to:
    `(repo_generation, source_type, sqlite_chunk_id, chunk_hash[, window_index])`.

    - `window_index == 0` preserves the canonical 4-tuple UUID5 key for backwards compatibility.
    - `window_index > 0` appends `:w{window_index}` so multi-window points from long chunks
      remain deterministic, disjoint, and collision-free on retries/re-indexing.
    """
    if not isinstance(repo_generation, str) or not repo_generation.strip():
        raise ValueError("repo_generation must be a non-empty string")
    if not isinstance(source_type, str) or not source_type.strip():
        raise ValueError("source_type must be a non-empty string")
    if isinstance(sqlite_chunk_id, bool) or not isinstance(sqlite_chunk_id, int) or sqlite_chunk_id < 1:
        raise ValueError("sqlite_chunk_id must be a positive integer")
    if not isinstance(chunk_hash, str) or not chunk_hash.strip():
        raise ValueError("chunk_hash must be a non-empty string")
    if isinstance(window_index, bool) or not isinstance(window_index, int) or window_index < 0:
        raise ValueError("window_index must be a non-negative integer")

    key = f"{repo_generation.strip()}:{source_type.strip()}:{int(sqlite_chunk_id)}:{chunk_hash.strip()}"
    if window_index > 0:
        key = f"{key}:w{int(window_index)}"
    return str(uuid.uuid5(REPOMIND_POINT_NAMESPACE, key))


def format_code_chunk_for_embedding(file_path: str | None, content: str) -> str:
    """
    Prepends the repository-relative `# File: {file_path}` header to code content
    before dense MiniLM encoding so module and filename signals are represented in
    Qdrant vectors without altering stored `CodeChunk.content` or `chunk_hash`.
    """
    body = content or ""
    clean_path = (file_path or "").replace("\\", "/").strip()
    if not clean_path:
        return body
    return f"# File: {clean_path}\n{body}"


@dataclass(frozen=True, slots=True)
class CodeChunkSyncSpec:
    sqlite_chunk_id: int
    repository_id: int
    repo_generation: str
    source_type: str
    file_path: str
    chunk_hash: str
    content: str
    start_line: int
    end_line: int
    sync_version: int


def expand_code_window_specs(
    chunk_specs: Sequence[CodeChunkSyncSpec],
    embedder: Any,
) -> list[tuple[CodeChunkSyncSpec, CodeEmbeddingWindow]]:
    """
    Expands each `CodeChunkSyncSpec` into deterministic `CodeEmbeddingWindow` items
    using `embedder.window_code_chunk` when available, or a single fallback window.
    """
    if not chunk_specs:
        return []

    win_fn = getattr(embedder, "window_code_chunk", None)
    expanded: list[tuple[CodeChunkSyncSpec, CodeEmbeddingWindow]] = []
    for spec in chunk_specs:
        if callable(win_fn):
            windows = win_fn(
                file_path=spec.file_path,
                content=spec.content,
                start_line=spec.start_line,
                end_line=spec.end_line,
            )
        else:
            windows = [
                CodeEmbeddingWindow(
                    window_index=0,
                    window_count=1,
                    text=format_code_chunk_for_embedding(spec.file_path, spec.content),
                    token_count=0,
                    start_line=int(spec.start_line),
                    end_line=max(int(spec.start_line), int(spec.end_line)),
                )
            ]
        for win in windows:
            expanded.append((spec, win))
    return expanded


def build_vector_point_from_window(
    *,
    spec: CodeChunkSyncSpec,
    win: CodeEmbeddingWindow,
    vector: Sequence[float],
    embedding_version: str,
) -> VectorPoint:
    """Constructs a canonical Qdrant `VectorPoint` for one embedded code window."""
    pid = build_qdrant_point_id(
        repo_generation=spec.repo_generation,
        source_type=spec.source_type,
        sqlite_chunk_id=spec.sqlite_chunk_id,
        chunk_hash=spec.chunk_hash,
        window_index=win.window_index,
    )
    return VectorPoint(
        id=pid,
        vector=vector,
        payload={
            "sqlite_chunk_id": int(spec.sqlite_chunk_id),
            "repository_id": int(spec.repository_id),
            "repo_generation": str(spec.repo_generation),
            "source_type": str(spec.source_type),
            "file_path": str(spec.file_path),
            "chunk_hash": str(spec.chunk_hash),
            "embedding_version": str(embedding_version),
            "sync_version": int(spec.sync_version),
            "window_index": int(win.window_index),
            "window_count": int(win.window_count),
            "window_start_line": int(win.start_line),
            "window_end_line": int(win.end_line),
        },
    )


async def build_code_window_points(
    *,
    chunk_specs: Sequence[CodeChunkSyncSpec],
    embedder: Any,
    embedding_version: str,
    batch_size: int = 16,
) -> list[VectorPoint]:
    """
    Shared Stage 2F.2 encoder helper used by both `OutboxDrainWorker` and `backfill_qdrant`.
    Splits each source `CodeChunk` into token-aware windows (when `embedder.window_code_chunk`
    is available), encodes in bounded `batch_size`, and builds deterministic `VectorPoint`s
    with full traceability back to the authoritative parent `CodeChunk`.
    """
    expanded = expand_code_window_specs(chunk_specs, embedder)
    if not expanded:
        return []

    texts = [win.text for _spec, win in expanded]
    vectors = await embedder.embed_texts(texts, batch_size=batch_size)
    if len(vectors) != len(expanded):
        raise RuntimeError(
            f"Embedder returned {len(vectors)} vectors for {len(expanded)} code windows"
        )

    return [
        build_vector_point_from_window(
            spec=spec,
            win=win,
            vector=vec,
            embedding_version=embedding_version,
        )
        for (spec, win), vec in zip(expanded, vectors)
    ]


@runtime_checkable
class VectorStoreProtocol(Protocol):
    enabled: bool

    async def health_check(self) -> bool:
        ...

    async def ensure_collection(self) -> bool:
        ...

    async def upsert_points(self, points: Sequence[VectorPoint], wait: bool = True) -> bool:
        ...

    async def delete_by_ids(self, point_ids: Sequence[str], wait: bool = True) -> bool:
        ...

    async def delete_by_filter(
        self,
        repository_id: int,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
        exclude_point_ids: Sequence[str] | None = None,
        wait: bool = True,
    ) -> bool:
        ...

    async def search(
        self,
        query_vector: Sequence[float],
        allowed_repository_ids: Sequence[int] | None = None,
        repo_generation: str | None = None,
        repo_generation_pairs: Sequence[tuple[int, str]] | None = None,
        source_type: str | None = "code",
        embedding_version: str | None = None,
        limit: int = 50,
        score_threshold: float | None = None,
    ) -> list[VectorSearchHit]:
        ...

    async def scroll_records(
        self,
        repository_id: int | None = None,
        repo_generation: str | None = None,
        source_type: str | None = "code",
        file_paths: Sequence[str] | None = None,
        limit: int = 250,
        offset: Any | None = None,
        with_payload: bool | Sequence[str] = True,
    ) -> tuple[list[VectorRecord], Any | None]:
        ...

    async def count_points(
        self,
        repository_id: int | None = None,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
    ) -> int:
        ...

    def close(self) -> None:
        ...


class NullVectorStore:
    """No-op VectorStoreProtocol used when QDRANT_ENABLED=false."""

    enabled: bool = False

    async def health_check(self) -> bool:
        return False

    async def ensure_collection(self) -> bool:
        return False

    async def upsert_points(self, points: Sequence[VectorPoint], wait: bool = True) -> bool:
        return False

    async def delete_by_ids(self, point_ids: Sequence[str], wait: bool = True) -> bool:
        return False

    async def delete_by_filter(
        self,
        repository_id: int,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
        exclude_point_ids: Sequence[str] | None = None,
        wait: bool = True,
    ) -> bool:
        return False

    async def search(
        self,
        query_vector: Sequence[float],
        allowed_repository_ids: Sequence[int] | None = None,
        repo_generation: str | None = None,
        repo_generation_pairs: Sequence[tuple[int, str]] | None = None,
        source_type: str | None = "code",
        embedding_version: str | None = None,
        limit: int = 50,
        score_threshold: float | None = None,
    ) -> list[VectorSearchHit]:
        return []

    async def scroll_records(
        self,
        repository_id: int | None = None,
        repo_generation: str | None = None,
        source_type: str | None = "code",
        file_paths: Sequence[str] | None = None,
        limit: int = 250,
        offset: Any | None = None,
        with_payload: bool | Sequence[str] = True,
    ) -> tuple[list[VectorRecord], Any | None]:
        return [], None

    async def count_points(
        self,
        repository_id: int | None = None,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
    ) -> int:
        return 0

    def close(self) -> None:
        return None
