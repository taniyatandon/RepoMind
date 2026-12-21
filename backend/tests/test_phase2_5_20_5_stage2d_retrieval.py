"""
Phase 2.5.20.5 — Stage 2D: Shadow Retrieval, Isolated vector_only Routing,
Pre-Filtering, Fail-Closed Guards, Reconcile Fallback, 128D Duplicate Pin & Telemetry Tests.

All tests execute against isolated SQLite DBs and stateful in-memory `VectorStoreProtocol`
doubles without modifying `repomind.db`, downloading ONNX models, or changing default production routing.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch
import uuid

import pytest

from app.config import Settings, settings
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.repository import Repository
from app.models.user import User
from app.models.vector_sync import RepositoryReconcileFlag
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.embedding_service import EMBEDDING_DIM, EmbeddingService
from app.services.rag_service import RAGService
from app.services.vector_store.base import (
    VectorSearchHit,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
)
from app.services.vector_store.minilm_embedder import MiniLMEmbedderUnavailableError
from app.services.vector_store.retrieval_service import (
    RetrievalTelemetryRecorder,
    VectorRetrievalCoordinator,
    get_retrieval_telemetry,
    reset_retrieval_telemetry,
)


class _SearchTestVectorStore(VectorStoreProtocol):
    enabled: bool = True

    def __init__(
        self,
        hits: list[VectorSearchHit] | None = None,
        *,
        ignore_filters: bool = False,
        raise_on_search: Exception | None = None,
        delay_seconds: float = 0.0,
    ):
        self.hits = list(hits or [])
        self.ignore_filters = ignore_filters
        self.search_calls: list[dict] = []
        self.raise_on_search: Exception | None = raise_on_search
        self.delay_seconds: float = delay_seconds

    async def health_check(self) -> bool:
        return True

    async def ensure_collection(self) -> bool:
        return True

    async def upsert_points(self, points, wait: bool = True) -> bool:
        return True

    async def delete_by_ids(self, point_ids, wait: bool = True) -> bool:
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
                "query_vector_len": len(query_vector),
                "allowed_repository_ids": allowed_repository_ids,
                "repo_generation": repo_generation,
                "repo_generation_pairs": list(repo_generation_pairs) if repo_generation_pairs is not None else None,
                "source_type": source_type,
                "embedding_version": embedding_version,
                "limit": limit,
            }
        )
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_on_search is not None:
            raise self.raise_on_search
        if repo_generation_pairs is not None and len(repo_generation_pairs) == 0:
            return []
        if self.ignore_filters:
            return list(self.hits)[:limit]

        pair_set = set(repo_generation_pairs) if repo_generation_pairs is not None else None
        out = []
        for h in self.hits:
            pl = h.payload or {}
            if pair_set is not None and (pl.get("repository_id"), pl.get("repo_generation")) not in pair_set:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if embedding_version is not None and pl.get("embedding_version") != embedding_version:
                continue
            out.append(h)
        return out[:limit]

    async def scroll_records(self, **kwargs):
        return [], None

    async def count_points(self, **kwargs) -> int:
        return len(self.hits)

    def close(self) -> None:
        return None


class _FakeQueryEmbedder:
    def __init__(self, *, fail: Exception | None = None):
        self.calls: list[str] = []
        self.fail = fail

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        if self.fail is not None:
            raise self.fail
        return [0.25] + [0.0] * 383


@pytest.fixture(autouse=True)
def _clean_telemetry():
    reset_retrieval_telemetry()
    yield
    reset_retrieval_telemetry()


def _seed_retrieval_repo(db_session, test_user):
    emb = EmbeddingService(provider="local")
    repo = Repository(
        user_id=test_user.id,
        vector_generation="gen-2d-11111111-1111-4111-8111-111111111111",
        github_repo_id=91001,
        full_name="org/stage2d-repo",
        name="stage2d-repo",
        owner="org",
        html_url="https://github.com/org/stage2d-repo",
    )
    db_session.add(repo)
    db_session.flush()

    c1_txt = "def authenticate_session(token: str):\n    return verify_jwt_credentials(token)\n"
    c2_txt = "def render_markdown_table(rows):\n    return '|'.join(rows)\n"
    c3_txt = "Issue #42 report about authentication session failures."

    c1 = CodeChunk(
        repository_id=repo.id,
        file_path="src/auth.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="hash_auth_1",
        content=c1_txt,
        embedding=emb.local_provider.embed_text(c1_txt),
        source_type="code",
    )
    c2 = CodeChunk(
        repository_id=repo.id,
        file_path="src/render.py",
        language="python",
        start_line=1,
        end_line=2,
        chunk_hash="hash_render_2",
        content=c2_txt,
        embedding=emb.local_provider.embed_text(c2_txt),
        source_type="code",
    )
    c3 = CodeChunk(
        repository_id=repo.id,
        file_path="issues/42",
        language="text",
        start_line=1,
        end_line=1,
        chunk_hash="hash_issue_3",
        content=c3_txt,
        embedding=emb.local_provider.embed_text(c3_txt),
        source_type="issue",
        document_id="42",
    )
    db_session.add_all([c1, c2, c3])
    db_session.commit()
    db_session.refresh(c1)
    db_session.refresh(c2)
    db_session.refresh(c3)
    return repo, c1, c2, c3


# ==============================================================================
# 1. Defaults & Disabled Mode Parity
# ==============================================================================


def test_stage2d_config_defaults_preserve_disabled_qdrant_and_shadow_default():
    fresh = Settings(_env_file=None)
    assert fresh.QDRANT_ENABLED is False
    assert fresh.QDRANT_RETRIEVAL_MODE == "shadow"
    assert fresh.effective_qdrant_retrieval_mode == "disabled"


async def test_disabled_qdrant_runs_unchanged_sqlite_path_with_zero_qdrant_calls(
    monkeypatch, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", False)
    repo, c1, _c2, _c3 = _seed_retrieval_repo(db_session, test_user)

    store = _SearchTestVectorStore()
    embedder = _FakeQueryEmbedder()
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=embedder)

    rag = RAGService(retrieval_coordinator=coord)
    intel = CodeIntelligenceService(retrieval_coordinator=coord)

    rag_res = await rag.retrieve_evidence(
        db_session, query="authenticate_session token", repository_id=repo.id, user_id=test_user.id, source_types=["code"]
    )
    code_res = await intel.search_code(
        db_session, query="authenticate_session token", repository_id=repo.id, user_id=test_user.id
    )

    assert len(rag_res) >= 1 and rag_res[0]["id"] == c1.id
    assert len(code_res) >= 1 and code_res[0]["id"] == c1.id
    assert store.search_calls == []
    assert embedder.calls == []

    snap = get_retrieval_telemetry().snapshot()
    assert snap["counters"]["mode_disabled"] == 2
    assert snap["counters"]["serving_sqlite"] == 2


# ==============================================================================
# 2. Shadow Retrieval Default: SQLite Authoritative + Telemetry + Outage Safety
# ==============================================================================


async def test_shadow_mode_preserves_exact_sqlite_results_and_records_telemetry(
    monkeypatch, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "shadow")
    repo, c1, c2, _c3 = _seed_retrieval_repo(db_session, test_user)

    # Shadow Qdrant purposely ranks c2 higher than c1 to prove SQLite stays authoritative!
    hits = [
        VectorSearchHit(
            id="p2",
            score=0.91,
            payload={
                "sqlite_chunk_id": c2.id,
                "repository_id": repo.id,
                "repo_generation": repo.vector_generation,
                "source_type": "code",
                "chunk_hash": c2.chunk_hash,
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
        VectorSearchHit(
            id="p1",
            score=0.65,
            payload={
                "sqlite_chunk_id": c1.id,
                "repository_id": repo.id,
                "repo_generation": repo.vector_generation,
                "source_type": "code",
                "chunk_hash": c1.chunk_hash,
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
    ]
    store = _SearchTestVectorStore(hits=hits)
    embedder = _FakeQueryEmbedder()
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=embedder)

    rag = RAGService(retrieval_coordinator=coord)
    intel = CodeIntelligenceService(retrieval_coordinator=coord)

    # Query strongly matches c1 lexically/128D
    res_rag = await rag.retrieve_evidence(
        db_session,
        query="authenticate_session verify_jwt_credentials",
        repository_id=repo.id,
        user_id=test_user.id,
        top_k=5,
        source_types=["code"],
    )
    res_intel = await intel.search_code(
        db_session,
        query="authenticate_session verify_jwt_credentials",
        repository_id=repo.id,
        user_id=test_user.id,
    )

    assert res_rag[0]["id"] == c1.id
    assert res_intel[0]["id"] == c1.id
    assert len(store.search_calls) == 2

    snap = get_retrieval_telemetry().snapshot()
    assert snap["counters"]["mode_shadow"] == 2
    assert snap["counters"]["serving_sqlite"] == 2
    assert snap["averages"]["qdrant_latency_ms"] >= 0.0
    assert snap["averages"]["sqlite_latency_ms"] >= 0.0
    assert snap["recent_events"][0].qdrant_top1_score == pytest.approx(0.91)
    assert snap["recent_events"][0].chunk_id_overlap_count >= 1
    assert snap["recent_events"][0].rank_agreement_top1 is False

    # Shadow timeout / outage must NEVER break or alter authoritative SQLite response
    store.raise_on_search = VectorStoreUnavailableError("qdrant down")
    res_outage = await rag.retrieve_evidence(
        db_session,
        query="authenticate_session verify_jwt_credentials",
        repository_id=repo.id,
        user_id=test_user.id,
        source_types=["code"],
    )
    assert res_outage[0]["id"] == c1.id

    # Shadow timeout bounded cleanly by QDRANT_SHADOW_TIMEOUT_SECONDS
    store.raise_on_search = None
    store.delay_seconds = 0.25
    monkeypatch.setattr(settings, "QDRANT_SHADOW_TIMEOUT_SECONDS", 0.05)
    res_timeout = await rag.retrieve_evidence(
        db_session,
        query="authenticate_session verify_jwt_credentials",
        repository_id=repo.id,
        user_id=test_user.id,
        source_types=["code"],
    )
    assert res_timeout[0]["id"] == c1.id
    snap2 = get_retrieval_telemetry().snapshot()
    assert snap2["counters"]["shadow_failures"] == 2
    assert snap2["fallback_reasons"]["VectorStoreUnavailableError"] == 1
    assert snap2["fallback_reasons"]["shadow_timeout"] == 1


# ==============================================================================
# 3. Isolated vector_only Mode (Opt-In Only) & No Hybrid Score Mixing
# ==============================================================================


async def test_vector_only_routing_no_score_mixing_and_sqlite_fallback(
    monkeypatch, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "vector_only")
    repo, c1, c2, c3 = _seed_retrieval_repo(db_session, test_user)

    hits = [
        VectorSearchHit(
            id="p2",
            score=0.88,
            payload={
                "sqlite_chunk_id": c2.id,
                "repository_id": repo.id,
                "repo_generation": repo.vector_generation,
                "source_type": "code",
                "chunk_hash": c2.chunk_hash,
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
        VectorSearchHit(
            id="p1",
            score=0.42,
            payload={
                "sqlite_chunk_id": c1.id,
                "repository_id": repo.id,
                "repo_generation": repo.vector_generation,
                "source_type": "code",
                "chunk_hash": c1.chunk_hash,
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
    ]
    store = _SearchTestVectorStore(hits=hits)
    embedder = _FakeQueryEmbedder()
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=embedder)

    rag = RAGService(retrieval_coordinator=coord)
    intel = CodeIntelligenceService(retrieval_coordinator=coord)

    # Assert hybrid_relevance_score is NOT invoked in vector_only path (zero uncalibrated mixing!)
    with patch.object(
        rag.embedding_service,
        "hybrid_relevance_score",
        side_effect=AssertionError("Must not mix Qdrant scores with 128D hybrid_relevance_score"),
    ):
        vo_res = await rag.retrieve_evidence(
            db_session,
            query="authenticate_session",
            repository_id=repo.id,
            user_id=test_user.id,
            threshold=0.20,
            source_types=["code"],
        )
        intel_vo = await intel.search_code(
            db_session,
            query="authenticate_session",
            repository_id=repo.id,
            user_id=test_user.id,
        )

    assert [r["id"] for r in vo_res] == [c2.id, c1.id]
    assert vo_res[0]["relevance_score"] == pytest.approx(0.88)
    assert [r["id"] for r in intel_vo] == [c2.id, c1.id]

    # Issue-only source_type stays on SQLite cleanly
    issue_res = await rag.retrieve_evidence(
        db_session,
        query="authentication session failures",
        repository_id=repo.id,
        user_id=test_user.id,
        source_types=["issue"],
    )
    assert len(issue_res) == 1 and issue_res[0]["id"] == c3.id

    # Embedder or Qdrant failure triggers transparent SQLite fallback
    embedder.fail = MiniLMEmbedderUnavailableError("onnx missing")
    fb_res = await rag.retrieve_evidence(
        db_session,
        query="authenticate_session verify_jwt_credentials",
        repository_id=repo.id,
        user_id=test_user.id,
        source_types=["code"],
    )
    assert len(fb_res) >= 1 and fb_res[0]["id"] == c1.id
    snap = get_retrieval_telemetry().snapshot()
    assert snap["counters"]["serving_qdrant_vector_only"] == 2
    assert snap["counters"]["serving_sqlite_fallback"] == 1
    assert snap["fallback_reasons"]["MiniLMEmbedderUnavailableError"] == 1


# ==============================================================================
# 4. Pre-Filtering, Hydration Revalidation, Fail-Closed & Ownership Isolation
# ==============================================================================


async def test_strict_prefilter_hydration_revalidation_and_ownership_isolation(
    monkeypatch, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "vector_only")
    repo, c1, c2, _c3 = _seed_retrieval_repo(db_session, test_user)

    other_user = User(email="other@repomind.local", username="other2d", password_hash="h", is_active=True)
    db_session.add(other_user)
    db_session.flush()
    other_repo = Repository(
        user_id=other_user.id,
        vector_generation="gen-other-22222222-2222-4222-8222-222222222222",
        github_repo_id=91002,
        full_name="other/foreign-repo",
        name="foreign-repo",
        owner="other",
        html_url="https://github.com/other/foreign-repo",
    )
    db_session.add(other_repo)
    db_session.flush()
    c_foreign = CodeChunk(
        repository_id=other_repo.id,
        file_path="secret.py",
        chunk_hash="hash_foreign",
        content="SECRET_KEY = 'foreign'",
        source_type="code",
    )
    db_session.add(c_foreign)
    db_session.commit()

    # Use ignore_filters=True to verify defensive hydration revalidation drops ALL invalid/foreign hits!
    dirty_hits = [
        # Wrong embedding_version -> dropped
        VectorSearchHit(
            id="bad_emb",
            score=0.99,
            payload={
                "sqlite_chunk_id": c1.id,
                "repository_id": repo.id,
                "repo_generation": repo.vector_generation,
                "source_type": "code",
                "chunk_hash": c1.chunk_hash,
                "embedding_version": "legacy-v0",
            },
        ),
        # Old repo_generation -> dropped
        VectorSearchHit(
            id="old_gen",
            score=0.98,
            payload={
                "sqlite_chunk_id": c1.id,
                "repository_id": repo.id,
                "repo_generation": "deleted-old-gen",
                "source_type": "code",
                "chunk_hash": c1.chunk_hash,
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
        # Stale chunk_hash -> dropped
        VectorSearchHit(
            id="stale_hash",
            score=0.97,
            payload={
                "sqlite_chunk_id": c1.id,
                "repository_id": repo.id,
                "repo_generation": repo.vector_generation,
                "source_type": "code",
                "chunk_hash": "wrong_old_hash",
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
        # Foreign user's chunk -> dropped
        VectorSearchHit(
            id="foreign",
            score=0.96,
            payload={
                "sqlite_chunk_id": c_foreign.id,
                "repository_id": other_repo.id,
                "repo_generation": other_repo.vector_generation,
                "source_type": "code",
                "chunk_hash": c_foreign.chunk_hash,
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
        # Valid current hit -> accepted
        VectorSearchHit(
            id="valid_c2",
            score=0.77,
            payload={
                "sqlite_chunk_id": c2.id,
                "repository_id": repo.id,
                "repo_generation": repo.vector_generation,
                "source_type": "code",
                "chunk_hash": c2.chunk_hash,
                "embedding_version": settings.QDRANT_COLLECTION_VERSION,
            },
        ),
    ]
    store = _SearchTestVectorStore(hits=dirty_hits, ignore_filters=True)
    embedder = _FakeQueryEmbedder()
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=embedder)
    rag = RAGService(retrieval_coordinator=coord)

    results = await rag.retrieve_evidence(
        db_session,
        query="render_markdown_table",
        repository_id=None,
        user_id=test_user.id,
        source_types=["code"],
    )
    assert [r["id"] for r in results] == [c2.id]

    # Confirm Qdrant received strict pre-filters `(repo_id, repo_generation)` + `embedding_version` + `code`
    call = store.search_calls[-1]
    assert call["repo_generation_pairs"] == [(repo.id, repo.vector_generation)]
    assert call["embedding_version"] == settings.QDRANT_COLLECTION_VERSION
    assert call["source_type"] == "code"

    # Ownership transfer: transfer `repo` to `other_user` -> `test_user` receives 0 results (fail closed!)
    repo.user_id = other_user.id
    db_session.commit()
    after_transfer = await rag.retrieve_evidence(
        db_session,
        query="render_markdown_table",
        repository_id=repo.id,
        user_id=test_user.id,
        source_types=["code"],
    )
    assert after_transfer == []


async def test_fail_closed_empty_allowed_pairs_and_needs_reconcile_fallback(
    monkeypatch, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "vector_only")
    repo, c1, c2, _c3 = _seed_retrieval_repo(db_session, test_user)

    store = _SearchTestVectorStore(
        hits=[
            VectorSearchHit(
                id="p2",
                score=0.95,
                payload={
                    "sqlite_chunk_id": c2.id,
                    "repository_id": repo.id,
                    "repo_generation": repo.vector_generation,
                    "source_type": "code",
                    "chunk_hash": c2.chunk_hash,
                    "embedding_version": settings.QDRANT_COLLECTION_VERSION,
                },
            )
        ]
    )
    embedder = _FakeQueryEmbedder()
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=embedder)
    rag = RAGService(retrieval_coordinator=coord)

    # 1. Fail-closed empty allowlist (`allowed_repository_ids=[]` and unknown `repository_id`)
    assert await rag.retrieve_evidence(db_session, query="auth", allowed_repository_ids=[], user_id=test_user.id) == []
    assert await rag.retrieve_evidence(db_session, query="auth", repository_id=999999, user_id=test_user.id) == []
    assert store.search_calls == []
    assert embedder.calls == []

    # 2. `needs_reconcile=True` routes cleanly to SQLite fallback without querying Qdrant
    flag = RepositoryReconcileFlag(
        repository_id=repo.id,
        repo_generation=repo.vector_generation,
        needs_reconcile=True,
        reason="outbox_overflow",
    )
    db_session.add(flag)
    db_session.commit()

    fb_res = await rag.retrieve_evidence(
        db_session,
        query="authenticate_session verify_jwt_credentials",
        repository_id=repo.id,
        user_id=test_user.id,
        source_types=["code"],
    )
    assert fb_res[0]["id"] == c1.id  # SQLite picked c1!
    assert store.search_calls == []

    snap = get_retrieval_telemetry().snapshot()
    assert snap["fallback_reasons"]["needs_reconcile"] == 1
    assert snap["counters"]["fail_closed_empty_pairs"] >= 1

    # Clearing `needs_reconcile=False` restores Qdrant vector_only serving
    flag.needs_reconcile = False
    db_session.commit()
    resumed = await rag.retrieve_evidence(
        db_session,
        query="authenticate_session verify_jwt_credentials",
        repository_id=repo.id,
        user_id=test_user.id,
        source_types=["code"],
    )
    assert resumed[0]["id"] == c2.id
    assert len(store.search_calls) == 1


# ==============================================================================
# 5. `get_duplicate_candidates` 128D Compatibility Pin & API End-to-End
# ==============================================================================


async def test_get_duplicate_candidates_pinned_to_128d_even_when_minilm_and_qdrant_enabled(
    monkeypatch, client, auth_headers, db_session, test_user
):
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "vector_only")

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=91005,
        full_name="org/dup-128d",
        name="dup-128d",
        owner="org",
        html_url="https://github.com/org/dup-128d",
    )
    db_session.add(repo)
    db_session.flush()

    target = Issue(
        repository_id=repo.id,
        github_issue_id=8001,
        issue_number=1,
        title="JWT token authentication fails with 401 unauthorized error",
        body="Bearer JWT authentication raises 401 when verifying token signature.",
        state="open",
        author="alice",
        html_url="https://github.com/org/dup-128d/issues/1",
    )
    similar = Issue(
        repository_id=repo.id,
        github_issue_id=8002,
        issue_number=2,
        title="JWT token verification throws 401 authentication failure",
        body="Verifying bearer JWT token fails during user authentication.",
        state="open",
        author="bob",
        html_url="https://github.com/org/dup-128d/issues/2",
    )
    db_session.add_all([target, similar])
    db_session.commit()
    db_session.refresh(target)

    observed_providers: list[tuple[str, int | None]] = []
    orig_get_emb = EmbeddingService.get_embedding

    async def _spy_get_emb(self, text: str):
        observed_providers.append((self.provider, self.dimension))
        assert self.provider == "local"
        assert self.dimension == EMBEDDING_DIM == 128
        vec = await orig_get_emb(self, text)
        assert len(vec) == 128
        return vec

    monkeypatch.setattr(EmbeddingService, "get_embedding", _spy_get_emb)
    resp = client.get(f"/api/issues/{target.id}/duplicates", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["issue_id"] == target.id
    assert len(data["candidates"]) == 1
    assert data["candidates"][0]["issue_number"] == 2
    assert len(observed_providers) == 2


async def test_search_routes_preserve_sqlite_parity_in_shadow_mode(
    monkeypatch, client, auth_headers, db_session, test_user
):
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "shadow")
    repo, c1, _c2, _c3 = _seed_retrieval_repo(db_session, test_user)

    with patch(
        "app.services.vector_store.retrieval_service.create_vector_store",
        return_value=_SearchTestVectorStore(raise_on_search=VectorStoreUnavailableError("offline")),
    ), patch(
        "app.services.vector_store.retrieval_service.get_minilm_embedder",
        return_value=_FakeQueryEmbedder(),
    ):
        res_code = client.get(
            f"/api/search/code?q=authenticate_session&repository_id={repo.id}",
            headers=auth_headers,
        )
        assert res_code.status_code == 200
        items = res_code.json()
        assert len(items) >= 1 and items[0]["id"] == c1.id

        res_global = client.get(
            "/api/search?q=authenticate_session&mode=code",
            headers=auth_headers,
        )
        assert res_global.status_code == 200
        gdata = res_global.json()
        assert gdata["code_chunks"][0]["id"] == c1.id


async def test_rem08_duplicate_candidates_cache_reuses_128d_local_embeddings_without_qdrant_or_minilm(
    monkeypatch, client, auth_headers, db_session, test_user
):
    """
    REM-08 regression test:
    Verifies duplicate candidate scoring uses `EmbeddingService(provider='local')`
    pinned to 128D via `get_embedding()`, never touches MiniLM or Qdrant even when enabled,
    and reuses cached 128D vectors on subsequent calls.
    """
    from app.routers import issues as issues_router
    from app.services.embedding_service import HASH_EMBEDDING_MODEL, HASH_EMBEDDING_VERSION

    issues_router._ISSUE_EMBEDDING_CACHE.clear()
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setattr(settings, "QDRANT_ENABLED", True)
    monkeypatch.setattr(settings, "QDRANT_RETRIEVAL_MODE", "vector_only")

    repo = Repository(
        user_id=test_user.id,
        github_repo_id=91099,
        full_name="org/dup-cache-128d",
        name="dup-cache-128d",
        owner="org",
        html_url="https://github.com/org/dup-cache-128d",
    )
    db_session.add(repo)
    db_session.flush()

    target = Issue(
        repository_id=repo.id,
        github_issue_id=8901,
        issue_number=1,
        title="OAuth callback raises ValueError on expired state",
        body="State verification throws ValueError during OAuth callback handling.",
        state="open",
        author="alice",
        html_url="https://github.com/org/dup-cache-128d/issues/1",
    )
    cand = Issue(
        repository_id=repo.id,
        github_issue_id=8902,
        issue_number=2,
        title="ValueError raised in OAuth callback when state expires",
        body="OAuth callback state validation raises ValueError on expiry.",
        state="open",
        author="bob",
        html_url="https://github.com/org/dup-cache-128d/issues/2",
    )
    db_session.add_all([target, cand])
    db_session.commit()
    db_session.refresh(target)

    observed_calls: list[tuple[str, int | None, int]] = []
    orig_get_emb = EmbeddingService.get_embedding

    async def _spy_get_emb(self, text: str):
        vec = await orig_get_emb(self, text)
        observed_calls.append((self.provider, self.dimension, len(vec)))
        return vec

    monkeypatch.setattr(EmbeddingService, "get_embedding", _spy_get_emb)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Duplicate detection must not invoke Qdrant or MiniLM embedder")

    with patch("app.services.vector_store.retrieval_service.create_vector_store", side_effect=_forbid), patch(
        "app.services.vector_store.retrieval_service.get_minilm_embedder", side_effect=_forbid
    ):
        first = client.get(f"/api/issues/{target.id}/duplicates", headers=auth_headers)
        assert first.status_code == 200
        assert len(observed_calls) == 2
        assert all(call == ("local", 128, 128) for call in observed_calls)
        assert all(
            key[0] == HASH_EMBEDDING_MODEL and key[1] == HASH_EMBEDDING_VERSION and len(vec) == 128
            for key, vec in issues_router._ISSUE_EMBEDDING_CACHE.items()
        )

        # Second call reuses _ISSUE_EMBEDDING_CACHE without re-invoking get_embedding()
        second = client.get(f"/api/issues/{target.id}/duplicates", headers=auth_headers)
        assert second.status_code == 200
        assert len(observed_calls) == 2
        assert second.json()["candidates"][0]["issue_number"] == 2
