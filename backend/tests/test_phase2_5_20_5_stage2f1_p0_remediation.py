"""
Phase 2.5.20.5 — Stage 2F.1 P0 Retrieval Remediation Regression Tests.

Verifies ONLY the four approved Stage 2F.1 changes:
1. `# File: {file_path}` header prepending in both `outbox_service.py` and `backfill_qdrant.py`
   (without modifying `CodeChunk.content` or `chunk_hash`).
2. `repomind_chunks_minilm_384d_v2` / `minilm-384d-v2` version bump and v1/v2 isolation.
3. `batch_size=16` defaults across `MiniLMEmbedder`, `OutboxDrainWorker`, and `backfill_qdrant.py`.
4. Fair code-scoped shadow telemetry in `RAGService` + `VectorRetrievalCoordinator` when
   `source_types=None`, without altering returned authoritative SQLite results.
"""

from __future__ import annotations

import inspect
import sys
import uuid

import pytest
from sqlalchemy.orm import sessionmaker

from app.config import Settings, settings
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.vector_sync import FileVectorVersion
from app.scripts import backfill_qdrant
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService
from app.services.vector_store import (
    MiniLMEmbedder,
    VectorPoint,
    VectorSearchHit,
    VectorStoreProtocol,
    build_qdrant_point_id,
    format_code_chunk_for_embedding,
)
from app.services.vector_store.outbox_service import OutboxDrainWorker, enqueue_file_upsert
from app.services.vector_store.reconciler import DriftReconciler
from app.services.vector_store.retrieval_service import (
    VectorRetrievalCoordinator,
    get_retrieval_telemetry,
    reset_retrieval_telemetry,
)


class _SpyStore(VectorStoreProtocol):
    enabled: bool = True

    def __init__(self, hits: list[VectorSearchHit] | None = None, ignore_filters: bool = False):
        self.points: dict[str, VectorPoint] = {}
        self.hits = list(hits or [])
        self.ignore_filters = ignore_filters
        self.search_calls: list[dict] = []

    async def health_check(self) -> bool:
        return True

    async def ensure_collection(self) -> bool:
        return True

    async def upsert_points(self, points, wait: bool = True) -> bool:
        for p in points:
            self.points[p.id] = p
        return True

    async def delete_by_ids(self, point_ids, wait: bool = True) -> bool:
        for pid in point_ids:
            self.points.pop(pid, None)
        return True

    async def delete_by_filter(self, repository_id: int, **kwargs) -> bool:
        return True

    async def search(
        self,
        query_vector,
        allowed_repository_ids=None,
        repo_generation=None,
        repo_generation_pairs=None,
        source_type="code",
        embedding_version=None,
        limit=50,
        score_threshold=None,
    ) -> list[VectorSearchHit]:
        self.search_calls.append(
            {
                "repo_generation_pairs": list(repo_generation_pairs or []),
                "embedding_version": embedding_version,
                "source_type": source_type,
                "limit": limit,
            }
        )
        if self.ignore_filters:
            return list(self.hits)[:limit]
        out = []
        pair_set = set(repo_generation_pairs) if repo_generation_pairs is not None else None
        for h in self.hits:
            pl = h.payload or {}
            if pair_set is not None and (pl.get("repository_id"), pl.get("repo_generation")) not in pair_set:
                continue
            if embedding_version is not None and pl.get("embedding_version") != embedding_version:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            out.append(h)
        return out[:limit]

    async def scroll_records(self, repository_id=None, repo_generation=None, source_type="code", file_paths=None, limit=250, offset=None, with_payload=True):
        from app.services.vector_store.base import VectorRecord

        recs = []
        for p in self.points.values():
            pl = p.payload or {}
            if repository_id is not None and pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if file_paths is not None and pl.get("file_path") not in file_paths:
                continue
            recs.append(VectorRecord(id=p.id, payload=dict(pl)))
        return recs[:limit], None

    async def count_points(self, **kwargs) -> int:
        return len(self.points)

    def close(self) -> None:
        return None


class _SpyEmbedder:
    def __init__(self):
        self.embed_texts_calls: list[tuple[list[str], int | None]] = []
        self.query_calls: list[str] = []

    async def embed_texts(self, texts, batch_size: int = 16):
        self.embed_texts_calls.append((list(texts), batch_size))
        return [[0.5] + [0.0] * 383 for _ in texts]

    async def embed_query(self, text: str):
        self.query_calls.append(text)
        return [0.5] + [0.0] * 383


@pytest.fixture(autouse=True)
def _reset_tel():
    reset_retrieval_telemetry()
    yield
    reset_retrieval_telemetry()


def test_format_code_chunk_for_embedding_and_config_v2_defaults():
    formatted = format_code_chunk_for_embedding("src\\flask\\globals.py", "current_app = LocalProxy()")
    assert formatted == "# File: src/flask/globals.py\ncurrent_app = LocalProxy()"
    assert format_code_chunk_for_embedding("", "def x(): pass") == "def x(): pass"
    assert format_code_chunk_for_embedding(None, "def y(): pass") == "def y(): pass"

    fresh = Settings(_env_file=None)
    assert fresh.QDRANT_ENABLED is False
    assert fresh.effective_qdrant_retrieval_mode == "disabled"
    assert fresh.QDRANT_COLLECTION == "repomind_chunks_minilm_384d_v3"
    assert fresh.QDRANT_COLLECTION_VERSION == "minilm-384d-v3"


def test_batch_size_defaults_are_16_everywhere(monkeypatch):
    sig_embed = inspect.signature(MiniLMEmbedder.embed_texts)
    assert sig_embed.parameters["batch_size"].default == 16

    sig_dry = inspect.signature(backfill_qdrant.run_backfill_dry_run)
    assert sig_dry.parameters["batch_size"].default == 16

    sig_run = inspect.signature(backfill_qdrant.run_backfill)
    assert sig_run.parameters["batch_size"].default == 16

    monkeypatch.setattr(sys, "argv", ["backfill_qdrant.py", "--dry-run"])
    args = backfill_qdrant._parse_args()
    assert args.batch_size == 16

    recorded_batches: list[int] = []

    class _FakeModel:
        def embed(self, texts, batch_size=16):
            recorded_batches.append(batch_size)
            return [[0.1] * 384 for _ in texts]

    embedder = MiniLMEmbedder(model_factory=lambda **_kw: _FakeModel())
    import asyncio

    vecs = asyncio.run(embedder.embed_texts(["alpha", "beta"]))
    assert len(vecs) == 2
    assert recorded_batches == [16]


async def test_outbox_and_backfill_prepend_file_header_and_stamp_v2_without_mutating_sqlite(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=95001,
        full_name="org/stage2f1-repo",
        name="stage2f1-repo",
        owner="org",
        html_url="https://github.com/org/stage2f1-repo",
    )
    db_session.add(repo)
    db_session.flush()

    raw_content = "def verify_token(tok: str) -> bool:\n    return bool(tok)\n"
    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/auth/jwt_validator.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="hash_2f1_1",
        content=raw_content,
        source_type="code",
        embedding=[0.1] * 128,
        embedding_dim=128,
        embedding_version="1.0",
    )
    db_session.add(chunk)
    db_session.flush()

    # Checkpoint & outbox path: OutboxDrainWorker
    enqueue_file_upsert(
        db_session,
        repository_id=repo.id,
        repo_generation=rgen,
        file_path="src/auth/jwt_validator.py",
        collection_name="repomind_chunks_minilm_384d_v3",
        enabled=True,
    )
    db_session.commit()

    outbox_store = _SpyStore()
    outbox_embedder = _SpyEmbedder()
    worker = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=outbox_store,
        embedder=outbox_embedder,
    )
    drain_res = await worker.drain_once(batch_limit=10)
    assert drain_res["succeeded"] == 1
    assert len(outbox_embedder.embed_texts_calls) == 1
    outbox_texts, outbox_bs = outbox_embedder.embed_texts_calls[0]
    assert outbox_bs == 16
    assert outbox_texts == ["# File: src/auth/jwt_validator.py\n" + raw_content]
    stored_outbox_pt = next(iter(outbox_store.points.values()))
    assert stored_outbox_pt.payload["embedding_version"] == "minilm-384d-v3"

    # Backfill path: run_backfill produces identical formatted input and v3 stamp
    backfill_store = _SpyStore()
    backfill_embedder = _SpyEmbedder()
    bf_res = await backfill_qdrant.run_backfill(
        session_factory=SessionMaker,
        vector_store=backfill_store,
        embedder=backfill_embedder,
        repository_id=repo.id,
        run_reconcile=False,
    )
    assert bf_res["chunks_upserted"] == 1
    assert len(backfill_embedder.embed_texts_calls) == 1
    bf_texts, bf_bs = backfill_embedder.embed_texts_calls[0]
    assert bf_bs == 16
    assert bf_texts == outbox_texts
    stored_bf_pt = next(iter(backfill_store.points.values()))
    assert stored_bf_pt.payload["embedding_version"] == "minilm-384d-v3"

    # Authoritative SQLite content & chunk_hash & 128D embeddings remain untouched
    db_session.refresh(chunk)
    assert chunk.content == raw_content
    assert chunk.chunk_hash == "hash_2f1_1"
    assert chunk.embedding_dim == 128
    assert chunk.embedding_version == "1.0"


async def test_v1_and_v2_embeddings_cannot_contaminate_and_reconciler_upgrades_stale_version(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=95002,
        full_name="org/version-iso",
        name="version-iso",
        owner="org",
        html_url="https://github.com/org/version-iso",
    )
    db_session.add(repo)
    db_session.flush()

    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/core.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="hash_core_v2",
        content="def core(): return 42",
        source_type="code",
    )
    db_session.add(chunk)
    db_session.flush()
    db_session.add(
        FileVectorVersion(
            repository_id=repo.id,
            repo_generation=rgen,
            source_type="code",
            file_path="src/core.py",
            file_sync_version=1,
        )
    )
    db_session.commit()

    pid = build_qdrant_point_id(rgen, "code", chunk.id, chunk.chunk_hash)
    v1_hit = VectorSearchHit(
        id=pid,
        score=0.95,
        payload={
            "sqlite_chunk_id": chunk.id,
            "repository_id": repo.id,
            "repo_generation": rgen,
            "source_type": "code",
            "file_path": "src/core.py",
            "chunk_hash": chunk.chunk_hash,
            "embedding_version": "minilm-384d-v1",
            "sync_version": 1,
        },
    )
    # Even if an underlying vector store ignores filters, coordinator drops v1 hits cleanly
    store = _SpyStore(hits=[v1_hit], ignore_filters=True)
    store.points[pid] = VectorPoint(id=pid, vector=[0.1] * 384, payload=dict(v1_hit.payload))
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=_SpyEmbedder())
    assert coord.embedding_version == "minilm-384d-v3"

    results, filtered_count = await coord._query_qdrant_and_hydrate(
        db_session,
        query="core",
        allowed_pairs=[(repo.id, rgen)],
        user_id=test_user.id,
        limit=5,
        min_sim=0.1,
    )
    assert results == []
    assert filtered_count == 1
    assert store.search_calls[0]["embedding_version"] == "minilm-384d-v3"

    # Reconciler also flags v1 points for repair when targeting minilm-384d-v3
    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    rec_stats = await reconciler.reconcile_repository(repo.id)
    assert rec_stats["repairs_enqueued"] == 1


async def test_fair_code_scoped_shadow_telemetry_preserves_mixed_sqlite_return_results(
    monkeypatch, db_session, test_user
):
    emb = EmbeddingService(provider="local")
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=95003,
        full_name="org/fair-shadow",
        name="fair-shadow",
        owner="org",
        html_url="https://github.com/org/fair-shadow",
    )
    db_session.add(repo)
    db_session.flush()

    # Code chunk vs high-keyword issue chunk on the exact same query
    code_txt = "def dispatch_token_refresh(session_id: str):\n    return rotate_keys(session_id)\n"
    issue_txt = "dispatch_token_refresh rotate_keys dispatch_token_refresh issue report bug"
    c_code = CodeChunk(
        repository_id=repo.id,
        file_path="src/tokens/refresh.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="h_code_1",
        content=code_txt,
        embedding=emb.local_provider.embed_text(code_txt),
        source_type="code",
    )
    c_issue = CodeChunk(
        repository_id=repo.id,
        file_path="issues/101",
        language="text",
        start_line=1,
        end_line=1,
        chunk_hash="h_issue_101",
        content=issue_txt,
        embedding=emb.local_provider.embed_text(issue_txt),
        source_type="issue",
        document_id="101",
    )
    db_session.add_all([c_code, c_issue])
    db_session.commit()
    db_session.refresh(c_code)
    db_session.refresh(c_issue)

    q_hit = VectorSearchHit(
        id=build_qdrant_point_id(rgen, "code", c_code.id, c_code.chunk_hash),
        score=0.88,
        payload={
            "sqlite_chunk_id": c_code.id,
            "repository_id": repo.id,
            "repo_generation": rgen,
            "source_type": "code",
            "file_path": "src/tokens/refresh.py",
            "chunk_hash": c_code.chunk_hash,
            "embedding_version": "minilm-384d-v3",
            "sync_version": 1,
        },
    )
    store = _SpyStore(hits=[q_hit])
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=_SpyEmbedder())
    rag = RAGService(retrieval_coordinator=coord)

    # 1. Baseline disabled: top_k=1 with source_types=None returns c_issue
    monkeypatch.setattr(settings, "QDRANT_ENABLED", False)
    baseline = await rag.retrieve_evidence(
        db_session,
        query="dispatch_token_refresh rotate_keys",
        repository_id=repo.id,
        user_id=test_user.id,
        top_k=1,
        threshold=0.05,
        source_types=None,
    )
    assert [r["id"] for r in baseline] == [c_issue.id]

    # 2. Shadow mode: STILL returns [c_issue.id] unchanged, yet compares Qdrant ('code')
    # fairly against SQLite code-only ([c_code.id]) -> Jaccard == 1.0, top1_agree == True!
    reset_retrieval_telemetry()
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "shadow")
    shadow_out = await rag.retrieve_evidence(
        db_session,
        query="dispatch_token_refresh rotate_keys",
        repository_id=repo.id,
        user_id=test_user.id,
        top_k=1,
        threshold=0.05,
        source_types=None,
    )
    assert shadow_out == baseline

    ev = get_retrieval_telemetry().snapshot()["recent_events"][-1]
    assert ev.comparison_scope == "code_scoped"
    assert ev.sqlite_count == 1
    assert ev.sqlite_code_count == 1
    assert ev.qdrant_count == 1
    assert ev.chunk_id_jaccard == 1.0
    assert ev.file_path_jaccard == 1.0
    assert ev.rank_agreement_top1 is True
