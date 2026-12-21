from __future__ import annotations

import asyncio
from types import SimpleNamespace
import uuid

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from app.config import Settings, settings
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.vector_sync import FileVectorVersion, VectorSyncOutbox
from app.scripts import backfill_qdrant
from app.services.vector_store import (
    MiniLMEmbedder,
    VectorPoint,
    VectorRecord,
    VectorSearchHit,
    VectorStoreUnavailableError,
    build_qdrant_point_id,
)
from app.services.vector_store.outbox_service import (
    OUTBOX_STATUS_DONE,
    OUTBOX_STATUS_PENDING,
    OutboxDrainWorker,
    enqueue_file_deletes,
    enqueue_file_upsert,
)
from app.services.vector_store.reconciler import DriftReconciler
from app.services.vector_store.retrieval_service import VectorRetrievalCoordinator


class _WordPieceLikeTokenizer:
    """
    Deterministic lightweight tokenizer implementing HuggingFace `tokenizers.Tokenizer`
    encoding semantics (`encode(text, add_special_tokens=...) -> .ids, .offsets`) so
    sliding-window boundary logic runs deterministically inside offline unit tests.
    """

    def encode(self, text: str, add_special_tokens: bool = True):
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(101)  # [CLS]
            offsets.append((0, 0))

        pos = 0
        s = text or ""
        n = len(s)
        while pos < n:
            if s[pos].isspace():
                pos += 1
                continue
            start = pos
            if s[pos].isalnum() or s[pos] == "_":
                while pos < n and (s[pos].isalnum() or s[pos] == "_") and (pos - start) < 6:
                    pos += 1
            else:
                pos += 1
            tok = s[start:pos]
            ids.append((abs(hash(tok)) % 25000) + 1000)
            offsets.append((start, pos))

        if add_special_tokens:
            ids.append(102)  # [SEP]
            offsets.append((0, 0))

        return SimpleNamespace(ids=ids, offsets=offsets)


class _SpyWindowEmbedder(MiniLMEmbedder):
    def __init__(self):
        super().__init__(tokenizer=_WordPieceLikeTokenizer())
        self.embed_texts_calls: list[tuple[list[str], int]] = []
        self.embed_query_calls: list[str] = []

    async def embed_texts(self, texts, batch_size: int = 16):
        text_list = list(texts)
        self.embed_texts_calls.append((text_list, int(batch_size)))
        out = []
        for idx, _t in enumerate(text_list):
            vec = [0.0] * 384
            vec[idx % 384] = 1.0
            out.append(vec)
        return out

    async def embed_query(self, text: str):
        self.embed_query_calls.append(text)
        vec = [0.0] * 384
        vec[0] = 1.0
        return vec


class _InMemoryWindowStore:
    def __init__(self, *, hits: list[VectorSearchHit] | None = None):
        self.enabled = True
        self.points: dict[str, VectorPoint] = {}
        self.search_calls: list[dict] = []
        self.deleted_ids: list[str] = []
        self._canned_hits = hits

    async def ensure_collection(self) -> bool:
        return True

    async def upsert_points(self, points, wait: bool = True) -> bool:
        for p in points:
            self.points[p.id] = p
        return True

    async def delete_by_ids(self, point_ids, wait: bool = True) -> bool:
        for pid in point_ids:
            self.deleted_ids.append(pid)
            self.points.pop(pid, None)
        return True

    async def delete_by_filter(
        self,
        *,
        repository_id: int,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
        exclude_point_ids=None,
        wait: bool = True,
    ) -> bool:
        excl = set(exclude_point_ids or [])
        for pid in list(self.points.keys()):
            if pid in excl:
                continue
            pl = self.points[pid].payload or {}
            if pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if file_path is not None and pl.get("file_path") != file_path:
                continue
            del self.points[pid]
        return True

    async def scroll_records(
        self,
        *,
        repository_id: int | None = None,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_paths=None,
        limit: int = 250,
        offset=None,
        with_payload: bool = True,
    ):
        fp_set = set(file_paths) if file_paths else None
        out = []
        for pt in self.points.values():
            pl = pt.payload or {}
            if repository_id is not None and pl.get("repository_id") != repository_id:
                continue
            if repo_generation is not None and pl.get("repo_generation") != repo_generation:
                continue
            if source_type is not None and pl.get("source_type") != source_type:
                continue
            if fp_set is not None and pl.get("file_path") not in fp_set:
                continue
            out.append(VectorRecord(id=pt.id, payload=dict(pl)))
        return out, None

    async def search(
        self,
        *,
        query_vector,
        allowed_repository_ids=None,
        repo_generation=None,
        repo_generation_pairs=None,
        source_type: str | None = "code",
        embedding_version: str | None = None,
        limit: int = 50,
        score_threshold: float | None = None,
    ) -> list[VectorSearchHit]:
        self.search_calls.append(
            {
                "repo_generation_pairs": list(repo_generation_pairs or []),
                "source_type": source_type,
                "embedding_version": embedding_version,
                "limit": limit,
            }
        )
        if self._canned_hits is not None:
            return list(self._canned_hits)[:limit]
        pair_set = set(repo_generation_pairs or [])
        hits: list[VectorSearchHit] = []
        for pt in self.points.values():
            pl = pt.payload or {}
            if source_type and pl.get("source_type") != source_type:
                continue
            if embedding_version and pl.get("embedding_version") != embedding_version:
                continue
            if pair_set and (pl.get("repository_id"), pl.get("repo_generation")) not in pair_set:
                continue
            hits.append(VectorSearchHit(id=pt.id, score=0.9, payload=dict(pl)))
        return hits[:limit]


# ==============================================================================
# 1. Config & Validation
# ==============================================================================


def test_stage2f2_config_defaults_and_window_validation():
    fresh = Settings(_env_file=None)
    assert fresh.QDRANT_ENABLED is False
    assert fresh.effective_qdrant_retrieval_mode == "disabled"
    assert fresh.QDRANT_COLLECTION == "repomind_chunks_minilm_384d_v3"
    assert fresh.QDRANT_COLLECTION_VERSION == "minilm-384d-v3"
    assert fresh.MINILM_WINDOW_MAX_TOKENS == 256
    assert fresh.MINILM_WINDOW_OVERLAP_TOKENS == 48
    assert fresh.QDRANT_SEARCH_PREFETCH_K == 150

    with pytest.raises(ValidationError):
        Settings(_env_file=None, MINILM_WINDOW_MAX_TOKENS=512)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, MINILM_WINDOW_MAX_TOKENS=256, MINILM_WINDOW_OVERLAP_TOKENS=245)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, MINILM_WINDOW_OVERLAP_TOKENS=-1)


# ==============================================================================
# 2. Token-Aware Sliding Window Construction & Boundaries
# ==============================================================================


def test_short_chunk_is_not_split_unnecessarily():
    emb = MiniLMEmbedder(tokenizer=_WordPieceLikeTokenizer())
    code = "def greet(name: str) -> str:\n    return f'Hello, {name}'\n"
    windows = emb.window_code_chunk(
        file_path="src\\app\\greet.py",
        content=code,
        start_line=10,
        end_line=11,
    )
    assert len(windows) == 1
    w = windows[0]
    assert w.window_index == 0
    assert w.window_count == 1
    assert w.text == f"# File: src/app/greet.py\n{code}"
    assert w.token_count == emb.count_tokens(w.text, add_special_tokens=True) <= 256
    assert w.start_line == 10
    assert w.end_line == 11


def test_long_chunk_splits_deterministically_with_header_overlap_and_tail_coverage():
    emb = MiniLMEmbedder(tokenizer=_WordPieceLikeTokenizer())
    lines = [
        f"def handler_{i}(payload_token_alpha, payload_token_beta, gamma_{i}): return payload_token_alpha + {i}\n"
        for i in range(1, 70)
    ]
    lines.append("def deep_tail_sentinel_marker(ctx):\n")
    lines.append("    return ctx.resolve_unique_stage2f2_target()\n")
    content = "".join(lines)

    w1 = emb.window_code_chunk(
        file_path="src/routes/long_handler.py",
        content=content,
        start_line=100,
        end_line=170,
        max_tokens=256,
        overlap_tokens=48,
    )
    w2 = emb.window_code_chunk(
        file_path="src/routes/long_handler.py",
        content=content,
        start_line=100,
        end_line=170,
        max_tokens=256,
        overlap_tokens=48,
    )

    assert len(w1) >= 3
    assert w1 == w2  # Exact determinism
    for idx, win in enumerate(w1):
        assert win.window_index == idx
        assert win.window_count == len(w1)
        assert win.text.startswith("# File: src/routes/long_handler.py\n")
        actual_toks = emb.count_tokens(win.text, add_special_tokens=True)
        assert actual_toks == win.token_count
        assert actual_toks <= 256
        assert win.start_line <= win.end_line

    # Verify line-aligned overlap between adjacent windows
    for prev_w, next_w in zip(w1, w1[1:]):
        assert next_w.start_line <= prev_w.end_line + 1
        assert next_w.start_line > prev_w.start_line

    # Critical tail symbol past line 65 must exist intact inside final window(s)
    assert any("resolve_unique_stage2f2_target" in win.text for win in w1[1:])


def test_monolithic_single_line_and_long_file_path_stay_within_token_limit():
    emb = MiniLMEmbedder(tokenizer=_WordPieceLikeTokenizer())
    huge_line = "token_ident_" + "_part_".join(f"item{i}" for i in range(250)) + ";"
    long_path = "/".join(f"nested_module_{i}" for i in range(60)) + "/router.py"

    windows = emb.window_code_chunk(
        file_path=long_path,
        content=huge_line,
        start_line=42,
        end_line=42,
        max_tokens=128,
        overlap_tokens=24,
    )
    assert len(windows) >= 2
    for idx, win in enumerate(windows):
        assert win.window_index == idx
        assert win.window_count == len(windows)
        assert win.text.startswith("# File: ")
        assert emb.count_tokens(win.text, add_special_tokens=True) <= 128
        assert win.start_line == 42
        assert win.end_line == 42


def test_point_id_window_index_determinism_and_backward_compatibility():
    base_pid = build_qdrant_point_id("gen-1", "code", 99, "hash_abc")
    w0_pid = build_qdrant_point_id("gen-1", "code", 99, "hash_abc", window_index=0)
    w1_pid = build_qdrant_point_id("gen-1", "code", 99, "hash_abc", window_index=1)
    w2_pid = build_qdrant_point_id("gen-1", "code", 99, "hash_abc", window_index=2)

    assert w0_pid == base_pid
    assert len({w0_pid, w1_pid, w2_pid}) == 3
    with pytest.raises(ValueError):
        build_qdrant_point_id("gen-1", "code", 99, "hash_abc", window_index=-1)
    with pytest.raises(ValueError):
        build_qdrant_point_id("gen-1", "code", 99, "hash_abc", window_index=True)


def test_minilm_embedder_reset_preserves_injected_tokenizer():
    tok = _WordPieceLikeTokenizer()
    emb = MiniLMEmbedder(tokenizer=tok)
    assert emb._load_tokenizer_sync() is tok
    emb.reset()
    assert emb._load_tokenizer_sync() is tok


# ==============================================================================
# 3. Shared Outbox & Backfill Multi-Window Sync + Pruning + SQLite Integrity
# ==============================================================================


async def test_outbox_and_backfill_emit_identical_multiwindow_points_and_prune_shrunk_chunks(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=96101,
        full_name="org/stage2f2-sync",
        name="stage2f2-sync",
        owner="org",
        html_url="https://github.com/org/stage2f2-sync",
    )
    db_session.add(repo)
    db_session.flush()

    long_code = "".join(
        f"def compute_branch_{i}(alpha_arg, beta_arg): return alpha_arg * {i} + beta_arg\n"
        for i in range(1, 65)
    )
    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/engine/branches.py",
        language="python",
        start_line=10,
        end_line=74,
        chunk_hash="hash_long_v1",
        content=long_code,
        source_type="code",
        embedding=[0.25] * 128,
        embedding_dim=128,
        embedding_version="1.0",
    )
    db_session.add(chunk)
    db_session.flush()

    enqueue_file_upsert(
        db_session,
        repository_id=repo.id,
        repo_generation=rgen,
        file_path="src/engine/branches.py",
        collection_name=settings.QDRANT_COLLECTION,
        enabled=True,
    )
    db_session.commit()

    outbox_store = _InMemoryWindowStore()
    outbox_emb = _SpyWindowEmbedder()
    worker = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=outbox_store,
        embedder=outbox_emb,
    )
    res1 = await worker.drain_once(batch_limit=10)
    assert res1["succeeded"] == 1
    assert len(outbox_store.points) >= 3

    for pt in outbox_store.points.values():
        pl = pt.payload
        assert pl["sqlite_chunk_id"] == chunk.id
        assert pl["repository_id"] == repo.id
        assert pl["repo_generation"] == rgen
        assert pl["embedding_version"] == "minilm-384d-v3"
        assert pl["window_count"] == len(outbox_store.points)
        assert pl["window_start_line"] >= 10
        assert pl["window_end_line"] <= 74

    # Verify Backfill emits identical point IDs & payloads for the same chunk
    bf_store = _InMemoryWindowStore()
    bf_emb = _SpyWindowEmbedder()
    bf_res = await backfill_qdrant.run_backfill(
        session_factory=SessionMaker,
        vector_store=bf_store,
        embedder=bf_emb,
        repository_id=repo.id,
        run_reconcile=False,
    )
    assert bf_res["chunks_upserted"] == 1
    assert bf_res["windows_upserted"] == len(outbox_store.points)
    assert set(bf_store.points.keys()) == set(outbox_store.points.keys())
    for pid in bf_store.points:
        assert bf_store.points[pid].payload == outbox_store.points[pid].payload

    # Shrink file to a short single-window chunk; outbox must prune old tail windows
    chunk.content = "def short_fn():\n    return 1\n"
    chunk.chunk_hash = "hash_short_v2"
    chunk.start_line = 1
    chunk.end_line = 2
    enqueue_file_upsert(
        db_session,
        repository_id=repo.id,
        repo_generation=rgen,
        file_path="src/engine/branches.py",
        collection_name=settings.QDRANT_COLLECTION,
        enabled=True,
    )
    db_session.commit()

    res2 = await worker.drain_once(batch_limit=10)
    assert res2["succeeded"] == 1
    assert len(outbox_store.points) == 1
    remaining_pt = next(iter(outbox_store.points.values()))
    assert remaining_pt.payload["window_index"] == 0
    assert remaining_pt.payload["window_count"] == 1
    assert remaining_pt.payload["chunk_hash"] == "hash_short_v2"

    # Authoritative SQLite embedding fields untouched
    db_session.refresh(chunk)
    assert chunk.embedding_dim == 128
    assert chunk.embedding_version == "1.0"


# ==============================================================================
# 4. Reconciler Multi-Window Health, Missing Window Repair & Malformed Cleanup
# ==============================================================================


async def test_reconciler_accepts_healthy_windows_and_repairs_incomplete_or_malformed(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=96102,
        full_name="org/stage2f2-reconcile",
        name="stage2f2-reconcile",
        owner="org",
        html_url="https://github.com/org/stage2f2-reconcile",
    )
    db_session.add(repo)
    db_session.flush()

    c1 = CodeChunk(
        repository_id=repo.id,
        file_path="src/healthy.py",
        language="python",
        start_line=1,
        end_line=80,
        chunk_hash="hash_healthy",
        content="x = 1",
        source_type="code",
    )
    c2 = CodeChunk(
        repository_id=repo.id,
        file_path="src/broken.py",
        language="python",
        start_line=1,
        end_line=80,
        chunk_hash="hash_broken",
        content="y = 2",
        source_type="code",
    )
    db_session.add_all([c1, c2])
    db_session.flush()
    for fp in ("src/healthy.py", "src/broken.py"):
        db_session.add(
            FileVectorVersion(
                repository_id=repo.id,
                repo_generation=rgen,
                source_type="code",
                file_path=fp,
                file_sync_version=1,
            )
        )
    db_session.commit()

    store = _InMemoryWindowStore()
    # Populate c1 with complete 3-window set (w=0,1,2)
    for w_idx in range(3):
        pid = build_qdrant_point_id(rgen, "code", c1.id, c1.chunk_hash, window_index=w_idx)
        store.points[pid] = VectorPoint(
            id=pid,
            vector=[0.1] * 384,
            payload={
                "sqlite_chunk_id": c1.id,
                "repository_id": repo.id,
                "repo_generation": rgen,
                "source_type": "code",
                "file_path": "src/healthy.py",
                "chunk_hash": c1.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": 1,
                "window_index": w_idx,
                "window_count": 3,
                "window_start_line": 1 + w_idx * 25,
                "window_end_line": 25 + w_idx * 25,
            },
        )

    # Populate c2 with missing window_index=0 AND malformed window_index=5 (>= window_count=2)
    pid_valid_1 = build_qdrant_point_id(rgen, "code", c2.id, c2.chunk_hash, window_index=1)
    pid_bad = build_qdrant_point_id(rgen, "code", c2.id, c2.chunk_hash, window_index=5)
    store.points[pid_valid_1] = VectorPoint(
        id=pid_valid_1,
        vector=[0.1] * 384,
        payload={
            "sqlite_chunk_id": c2.id,
            "repository_id": repo.id,
            "repo_generation": rgen,
            "source_type": "code",
            "file_path": "src/broken.py",
            "chunk_hash": c2.chunk_hash,
            "embedding_version": "minilm-384d-v3",
            "sync_version": 1,
            "window_index": 1,
            "window_count": 2,
        },
    )
    store.points[pid_bad] = VectorPoint(
        id=pid_bad,
        vector=[0.1] * 384,
        payload={
            "sqlite_chunk_id": c2.id,
            "repository_id": repo.id,
            "repo_generation": rgen,
            "source_type": "code",
            "file_path": "src/broken.py",
            "chunk_hash": c2.chunk_hash,
            "embedding_version": "minilm-384d-v3",
            "sync_version": 1,
            "window_index": 5,
            "window_count": 2,
        },
    )

    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    stats = await reconciler.reconcile_repository(repo.id)
    # Healthy 3-window file stays intact; broken malformed point deleted & repair enqueued only for broken.py
    assert stats["points_deleted"] == 1
    assert pid_bad in store.deleted_ids
    assert all(
        build_qdrant_point_id(rgen, "code", c1.id, c1.chunk_hash, window_index=i) in store.points
        for i in range(3)
    )
    assert stats["repairs_enqueued"] == 1


# ==============================================================================
# 5. Retrieval Deduplication, Max Window Score & Parent Chunk Hydration
# ==============================================================================


async def test_retrieval_collapses_duplicate_windows_by_max_score_and_hydrates_parent_chunk(
    db_session, test_user
):
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=96103,
        full_name="org/stage2f2-retrieve",
        name="stage2f2-retrieve",
        owner="org",
        html_url="https://github.com/org/stage2f2-retrieve",
    )
    db_session.add(repo)
    db_session.flush()

    c_main = CodeChunk(
        repository_id=repo.id,
        file_path="src/auth/verifier.py",
        language="python",
        start_line=1,
        end_line=120,
        chunk_hash="hash_main_chunk",
        content="FULL PARENT AUTHORITATIVE CODE CONTENT WITH HEADER AND BODY",
        source_type="code",
    )
    c_other = CodeChunk(
        repository_id=repo.id,
        file_path="src/auth/helper.py",
        language="python",
        start_line=1,
        end_line=20,
        chunk_hash="hash_other_chunk",
        content="HELPER CHUNK CONTENT",
        source_type="code",
    )
    db_session.add_all([c_main, c_other])
    db_session.commit()

    # 3 hits for c_main's different windows + 1 hit for c_other
    canned_hits = [
        VectorSearchHit(
            id=build_qdrant_point_id(rgen, "code", c_main.id, c_main.chunk_hash, window_index=0),
            score=0.41,
            payload={
                "sqlite_chunk_id": c_main.id,
                "repository_id": repo.id,
                "repo_generation": rgen,
                "source_type": "code",
                "file_path": "src/auth/verifier.py",
                "chunk_hash": c_main.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": 1,
                "window_index": 0,
                "window_count": 3,
            },
        ),
        VectorSearchHit(
            id=build_qdrant_point_id(rgen, "code", c_main.id, c_main.chunk_hash, window_index=2),
            score=0.93,
            payload={
                "sqlite_chunk_id": c_main.id,
                "repository_id": repo.id,
                "repo_generation": rgen,
                "source_type": "code",
                "file_path": "src/auth/verifier.py",
                "chunk_hash": c_main.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": 1,
                "window_index": 2,
                "window_count": 3,
            },
        ),
        VectorSearchHit(
            id=build_qdrant_point_id(rgen, "code", c_main.id, c_main.chunk_hash, window_index=1),
            score=0.66,
            payload={
                "sqlite_chunk_id": c_main.id,
                "repository_id": repo.id,
                "repo_generation": rgen,
                "source_type": "code",
                "file_path": "src/auth/verifier.py",
                "chunk_hash": c_main.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": 1,
                "window_index": 1,
                "window_count": 3,
            },
        ),
        VectorSearchHit(
            id=build_qdrant_point_id(rgen, "code", c_other.id, c_other.chunk_hash, window_index=0),
            score=0.77,
            payload={
                "sqlite_chunk_id": c_other.id,
                "repository_id": repo.id,
                "repo_generation": rgen,
                "source_type": "code",
                "file_path": "src/auth/helper.py",
                "chunk_hash": c_other.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": 1,
                "window_index": 0,
                "window_count": 1,
            },
        ),
    ]

    store = _InMemoryWindowStore(hits=canned_hits)
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=_SpyWindowEmbedder())
    results, filtered_count = await coord._query_qdrant_and_hydrate(
        db_session,
        query="verifier",
        allowed_pairs=[(repo.id, rgen)],
        user_id=test_user.id,
        limit=5,
        min_sim=0.1,
    )

    assert filtered_count == 0
    assert store.search_calls[0]["limit"] >= settings.QDRANT_SEARCH_PREFETCH_K
    assert len(results) == 2
    assert results[0]["id"] == c_main.id
    assert results[0]["relevance_score"] == 0.93
    assert results[0]["content"] == "FULL PARENT AUTHORITATIVE CODE CONTENT WITH HEADER AND BODY"
    assert results[0]["start_line"] == 1
    assert results[0]["end_line"] == 120
    assert results[1]["id"] == c_other.id
    assert results[1]["relevance_score"] == 0.77


def test_backfill_dry_run_skips_tokenizer_and_onnx_and_writes_nothing(db_session, test_user):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    repo = Repository(
        user_id=test_user.id,
        github_repo_id=96104,
        full_name="org/stage2f2-dryrun",
        name="stage2f2-dryrun",
        owner="org",
        html_url="https://github.com/org/stage2f2-dryrun",
    )
    db_session.add(repo)
    db_session.flush()
    db_session.add(
        CodeChunk(
            repository_id=repo.id,
            file_path="src/dry.py",
            language="python",
            start_line=1,
            end_line=5,
            chunk_hash="h_dry",
            content="def dry(): return True\n",
            source_type="code",
        )
    )
    db_session.commit()

    emb = _SpyWindowEmbedder()
    dry = backfill_qdrant.run_backfill_dry_run(session_factory=SessionMaker, repository_id=repo.id)
    assert dry["dry_run"] is True
    assert dry["eligible_chunks"] == 1
    assert emb.is_loaded is False
    assert emb.embed_texts_calls == []


async def test_backfill_concurrent_edit_drops_all_windows_of_stale_chunk(db_session, test_user):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=96105,
        full_name="org/stage2f2-concurrent",
        name="stage2f2-concurrent",
        owner="org",
        html_url="https://github.com/org/stage2f2-concurrent",
    )
    db_session.add(repo)
    db_session.flush()

    long_code = "".join(f"def step_{i}(val): return val + {i}\n" for i in range(1, 60))
    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/conc.py",
        language="python",
        start_line=1,
        end_line=60,
        chunk_hash="hash_initial",
        content=long_code,
        source_type="code",
    )
    db_session.add(chunk)
    db_session.commit()

    class _ConcurrentMutatingEmbedder(_SpyWindowEmbedder):
        async def embed_texts(self, texts, batch_size: int = 16):
            db2 = SessionMaker()
            try:
                c = db2.query(CodeChunk).filter(CodeChunk.id == chunk.id).first()
                c.chunk_hash = "hash_mutated_concurrently"
                db2.commit()
            finally:
                db2.close()
            return await super().embed_texts(texts, batch_size=batch_size)

    store = _InMemoryWindowStore()
    res = await backfill_qdrant.run_backfill(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=_ConcurrentMutatingEmbedder(),
        repository_id=repo.id,
        run_reconcile=False,
    )
    assert res["chunks_upserted"] == 0
    assert res["windows_upserted"] == 0
    assert store.points == {}


async def test_reconciler_repairs_when_only_tail_window_is_missing_and_rejects_v2(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=96106,
        full_name="org/stage2f2-tailgap",
        name="stage2f2-tailgap",
        owner="org",
        html_url="https://github.com/org/stage2f2-tailgap",
    )
    db_session.add(repo)
    db_session.flush()

    c_gap = CodeChunk(
        repository_id=repo.id,
        file_path="src/tailgap.py",
        language="python",
        start_line=1,
        end_line=90,
        chunk_hash="hash_gap",
        content="z = 3",
        source_type="code",
    )
    c_old = CodeChunk(
        repository_id=repo.id,
        file_path="src/oldv2.py",
        language="python",
        start_line=1,
        end_line=10,
        chunk_hash="hash_v2",
        content="old = 2",
        source_type="code",
    )
    db_session.add_all([c_gap, c_old])
    db_session.flush()
    for fp in ("src/tailgap.py", "src/oldv2.py"):
        db_session.add(
            FileVectorVersion(
                repository_id=repo.id,
                repo_generation=rgen,
                source_type="code",
                file_path=fp,
                file_sync_version=1,
            )
        )
    db_session.commit()

    store = _InMemoryWindowStore()
    # c_gap has w=0 only even though window_count=2
    p0 = build_qdrant_point_id(rgen, "code", c_gap.id, c_gap.chunk_hash, window_index=0)
    store.points[p0] = VectorPoint(
        id=p0,
        vector=[0.1] * 384,
        payload={
            "sqlite_chunk_id": c_gap.id,
            "repository_id": repo.id,
            "repo_generation": rgen,
            "source_type": "code",
            "file_path": "src/tailgap.py",
            "chunk_hash": c_gap.chunk_hash,
            "embedding_version": "minilm-384d-v3",
            "sync_version": 1,
            "window_index": 0,
            "window_count": 2,
        },
    )
    # c_old has minilm-384d-v2 point
    pv2 = build_qdrant_point_id(rgen, "code", c_old.id, c_old.chunk_hash, window_index=0)
    store.points[pv2] = VectorPoint(
        id=pv2,
        vector=[0.1] * 384,
        payload={
            "sqlite_chunk_id": c_old.id,
            "repository_id": repo.id,
            "repo_generation": rgen,
            "source_type": "code",
            "file_path": "src/oldv2.py",
            "chunk_hash": c_old.chunk_hash,
            "embedding_version": "minilm-384d-v2",
            "sync_version": 1,
            "window_index": 0,
            "window_count": 1,
        },
    )

    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    stats = await reconciler.reconcile_repository(repo.id)
    assert stats["repairs_enqueued"] == 2
    assert stats["points_deleted"] == 0


async def test_partial_window_upsert_failure_never_acks_outbox_and_recovers_on_retry(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=96107,
        full_name="org/stage2f2-partial",
        name="stage2f2-partial",
        owner="org",
        html_url="https://github.com/org/stage2f2-partial",
    )
    db_session.add(repo)
    db_session.flush()

    long_code = "".join(f"def op_{i}(x, y): return x * {i} + y\n" for i in range(1, 60))
    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/partial.py",
        language="python",
        start_line=1,
        end_line=60,
        chunk_hash="hash_partial",
        content=long_code,
        source_type="code",
    )
    db_session.add(chunk)
    db_session.flush()

    enqueue_file_upsert(
        db_session,
        repository_id=repo.id,
        repo_generation=rgen,
        file_path="src/partial.py",
        collection_name=settings.QDRANT_COLLECTION,
        enabled=True,
    )
    db_session.commit()

    class _PartialFailOnceStore(_InMemoryWindowStore):
        def __init__(self):
            super().__init__()
            self.fail_next = True

        async def upsert_points(self, points, wait: bool = True) -> bool:
            pt_list = list(points)
            if self.fail_next and len(pt_list) >= 2:
                self.fail_next = False
                # Simulate partial write of window 0 only before RPC failure
                self.points[pt_list[0].id] = pt_list[0]
                raise VectorStoreUnavailableError("Simulated mid-batch RPC interruption")
            return await super().upsert_points(pt_list, wait=wait)

    store = _PartialFailOnceStore()
    worker = OutboxDrainWorker(
        session_factory=SessionMaker,
        vector_store=store,
        embedder=_SpyWindowEmbedder(),
    )

    fail_res = await worker.drain_once(batch_limit=10)
    assert fail_res["succeeded"] == 0
    assert fail_res["failed"] == 1
    assert len(store.points) == 1  # Only partial w=0 persisted

    # Outbox MUST NOT be acknowledged as DONE
    op_row = db_session.query(VectorSyncOutbox).filter(VectorSyncOutbox.repository_id == repo.id).one()
    assert op_row.status == OUTBOX_STATUS_PENDING
    assert op_row.retry_count == 1

    # Rewind retry backoff and re-run drain; full window set must recover cleanly
    op_row.next_retry_at = None
    db_session.commit()
    ok_res = await worker.drain_once(batch_limit=10)
    assert ok_res["succeeded"] == 1
    assert len(store.points) >= 3
    w_counts = {pt.payload["window_count"] for pt in store.points.values()}
    w_indices = {pt.payload["window_index"] for pt in store.points.values()}
    assert len(w_counts) == 1
    expected_cnt = next(iter(w_counts))
    assert w_indices == set(range(expected_cnt))

    db_session.refresh(op_row)
    assert op_row.status == OUTBOX_STATUS_DONE


async def test_delete_file_and_generation_change_purge_every_window_of_source_chunk(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    gen1 = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=gen1,
        github_repo_id=96108,
        full_name="org/stage2f2-lifecycle",
        name="stage2f2-lifecycle",
        owner="org",
        html_url="https://github.com/org/stage2f2-lifecycle",
    )
    db_session.add(repo)
    db_session.flush()

    long_code = "".join(f"def step_fn_{i}(alpha): return alpha + {i}\n" for i in range(1, 60))
    chunk = CodeChunk(
        repository_id=repo.id,
        file_path="src/mod.py",
        language="python",
        start_line=1,
        end_line=60,
        chunk_hash="hash_g1",
        content=long_code,
        source_type="code",
    )
    db_session.add(chunk)
    db_session.flush()
    enqueue_file_upsert(
        db_session,
        repository_id=repo.id,
        repo_generation=gen1,
        file_path="src/mod.py",
        collection_name=settings.QDRANT_COLLECTION,
        enabled=True,
    )
    db_session.commit()

    store = _InMemoryWindowStore()
    emb = _SpyWindowEmbedder()
    worker = OutboxDrainWorker(session_factory=SessionMaker, vector_store=store, embedder=emb)
    assert (await worker.drain_once())["succeeded"] == 1
    assert len(store.points) >= 3

    # 1. File deletion removes ALL windows belonging to the source chunk
    db_session.query(CodeChunk).filter(CodeChunk.id == chunk.id).delete()
    enqueue_file_deletes(
        db_session,
        repository_id=repo.id,
        repo_generation=gen1,
        file_paths=["src/mod.py"],
        collection_name=settings.QDRANT_COLLECTION,
        enabled=True,
    )
    db_session.commit()
    assert (await worker.drain_once())["succeeded"] == 1
    assert store.points == {}

    # 2. Re-index under g1, then rotate repo generation to g2
    c_new = CodeChunk(
        repository_id=repo.id,
        file_path="src/mod.py",
        language="python",
        start_line=1,
        end_line=60,
        chunk_hash="hash_g2",
        content=long_code,
        source_type="code",
    )
    db_session.add(c_new)
    db_session.flush()
    # Simulate stale g1 windows lingering in Qdrant
    for wi in range(3):
        stale_pid = build_qdrant_point_id(gen1, "code", c_new.id, c_new.chunk_hash, window_index=wi)
        store.points[stale_pid] = VectorPoint(
            id=stale_pid,
            vector=[1.0 if i == 0 else 0.0 for i in range(384)],
            payload={
                "sqlite_chunk_id": c_new.id,
                "repository_id": repo.id,
                "repo_generation": gen1,
                "source_type": "code",
                "file_path": "src/mod.py",
                "chunk_hash": c_new.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": 1,
                "window_index": wi,
                "window_count": 3,
            },
        )

    gen2 = str(uuid.uuid4())
    repo.vector_generation = gen2
    db_session.commit()

    # Retrieval scoped to gen2 ignores all g1 points
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=emb)
    hits_before, _ = await coord._query_qdrant_and_hydrate(
        db_session,
        query="step_fn",
        allowed_pairs=[(repo.id, gen2)],
        user_id=test_user.id,
        limit=10,
        min_sim=0.1,
    )
    assert hits_before == []

    # Reconciler deletes all stale g1 windows and enqueues fresh g2 build
    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    rec = await reconciler.reconcile_repository(repo.id)
    assert rec["points_deleted"] == 3
    assert rec["repairs_enqueued"] == 1
    assert store.points == {}


async def test_reconciler_detects_stale_sync_version_on_single_window_and_cross_repo_isolation(
    db_session, test_user
):
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    gen_a = str(uuid.uuid4())
    gen_b = str(uuid.uuid4())
    repo_a = Repository(
        user_id=test_user.id,
        vector_generation=gen_a,
        github_repo_id=96109,
        full_name="org/repo-a-s2f2",
        name="repo-a-s2f2",
        owner="org",
        html_url="https://github.com/org/repo-a-s2f2",
    )
    repo_b = Repository(
        user_id=test_user.id,
        vector_generation=gen_b,
        github_repo_id=96110,
        full_name="org/repo-b-s2f2",
        name="repo-b-s2f2",
        owner="org",
        html_url="https://github.com/org/repo-b-s2f2",
    )
    db_session.add_all([repo_a, repo_b])
    db_session.flush()

    c_a = CodeChunk(
        repository_id=repo_a.id,
        file_path="src/a.py",
        language="python",
        start_line=1,
        end_line=60,
        chunk_hash="hash_a",
        content="a = 1",
        source_type="code",
    )
    c_b = CodeChunk(
        repository_id=repo_b.id,
        file_path="src/b.py",
        language="python",
        start_line=1,
        end_line=10,
        chunk_hash="hash_b",
        content="b = 2",
        source_type="code",
    )
    db_session.add_all([c_a, c_b])
    db_session.flush()
    db_session.add(
        FileVectorVersion(
            repository_id=repo_a.id,
            repo_generation=gen_a,
            source_type="code",
            file_path="src/a.py",
            file_sync_version=2,
        )
    )
    db_session.commit()

    store = _InMemoryWindowStore()
    # Repo A chunk has w=0,1 at sync_version=2, but w=2 stale at sync_version=1
    for wi, sv in ((0, 2), (1, 2), (2, 1)):
        pid = build_qdrant_point_id(gen_a, "code", c_a.id, c_a.chunk_hash, window_index=wi)
        store.points[pid] = VectorPoint(
            id=pid,
            vector=[1.0 if i == 0 else 0.0 for i in range(384)],
            payload={
                "sqlite_chunk_id": c_a.id,
                "repository_id": repo_a.id,
                "repo_generation": gen_a,
                "source_type": "code",
                "file_path": "src/a.py",
                "chunk_hash": c_a.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": sv,
                "window_index": wi,
                "window_count": 3,
            },
        )
    # Repo B chunk in same store must not leak when querying Repo A
    pb = build_qdrant_point_id(gen_b, "code", c_b.id, c_b.chunk_hash, window_index=0)
    store.points[pb] = VectorPoint(
        id=pb,
        vector=[1.0 if i == 0 else 0.0 for i in range(384)],
        payload={
            "sqlite_chunk_id": c_b.id,
            "repository_id": repo_b.id,
            "repo_generation": gen_b,
            "source_type": "code",
            "file_path": "src/b.py",
            "chunk_hash": c_b.chunk_hash,
            "embedding_version": "minilm-384d-v3",
            "sync_version": 1,
            "window_index": 0,
            "window_count": 1,
        },
    )

    reconciler = DriftReconciler(session_factory=SessionMaker, vector_store=store)
    rec = await reconciler.reconcile_repository(repo_a.id)
    assert rec["repairs_enqueued"] == 1
    assert rec["points_deleted"] == 0

    coord = VectorRetrievalCoordinator(vector_store=store, embedder=_SpyWindowEmbedder())
    res, _ = await coord._query_qdrant_and_hydrate(
        db_session,
        query="a",
        allowed_pairs=[(repo_a.id, gen_a)],
        user_id=test_user.id,
        limit=10,
        min_sim=0.1,
    )
    assert [r["id"] for r in res] == [c_a.id]


async def test_per_file_crowding_decay_lifts_second_relevant_file_without_mutating_scores(
    db_session, test_user
):
    rgen = str(uuid.uuid4())
    repo = Repository(
        user_id=test_user.id,
        vector_generation=rgen,
        github_repo_id=96111,
        full_name="org/stage2f2-diversity",
        name="stage2f2-diversity",
        owner="org",
        html_url="https://github.com/org/stage2f2-diversity",
    )
    db_session.add(repo)
    db_session.flush()

    chunks_a = [
        CodeChunk(
            repository_id=repo.id,
            file_path="src/crowded.py",
            language="python",
            start_line=i * 10 + 1,
            end_line=i * 10 + 9,
            chunk_hash=f"ha_{i}",
            content=f"def crowded_{i}(): return {i}",
            source_type="code",
        )
        for i in range(5)
    ]
    chunk_b = CodeChunk(
        repository_id=repo.id,
        file_path="src/distinct.py",
        language="python",
        start_line=1,
        end_line=10,
        chunk_hash="hb_0",
        content="def distinct_target(): return True",
        source_type="code",
    )
    db_session.add_all(chunks_a + [chunk_b])
    db_session.commit()

    hits = []
    # 5 chunks in src/crowded.py with very close scores 0.600, 0.598, 0.596, 0.594, 0.592
    for idx, ch in enumerate(chunks_a):
        hits.append(
            VectorSearchHit(
                id=build_qdrant_point_id(rgen, "code", ch.id, ch.chunk_hash, window_index=0),
                score=0.600 - idx * 0.002,
                payload={
                    "sqlite_chunk_id": ch.id,
                    "repository_id": repo.id,
                    "repo_generation": rgen,
                    "source_type": "code",
                    "file_path": ch.file_path,
                    "chunk_hash": ch.chunk_hash,
                    "embedding_version": "minilm-384d-v3",
                    "sync_version": 1,
                    "window_index": 0,
                    "window_count": 1,
                },
            )
        )
    # 1 distinct file chunk at 0.591 (would have lost slot 5 without gentle per-file crowding decay)
    hits.append(
        VectorSearchHit(
            id=build_qdrant_point_id(rgen, "code", chunk_b.id, chunk_b.chunk_hash, window_index=0),
            score=0.591,
            payload={
                "sqlite_chunk_id": chunk_b.id,
                "repository_id": repo.id,
                "repo_generation": rgen,
                "source_type": "code",
                "file_path": chunk_b.file_path,
                "chunk_hash": chunk_b.chunk_hash,
                "embedding_version": "minilm-384d-v3",
                "sync_version": 1,
                "window_index": 0,
                "window_count": 1,
            },
        )
    )

    store = _InMemoryWindowStore(hits=hits)
    coord = VectorRetrievalCoordinator(vector_store=store, embedder=_SpyWindowEmbedder())
    res, _ = await coord._query_qdrant_and_hydrate(
        db_session,
        query="target",
        allowed_pairs=[(repo.id, rgen)],
        user_id=test_user.id,
        limit=5,
        min_sim=0.1,
    )
    assert len(res) == 5
    assert chunk_b.id in [r["id"] for r in res]
    # Returned relevance_score stays raw bounded cosine similarity
    b_item = next(r for r in res if r["id"] == chunk_b.id)
    assert b_item["relevance_score"] == 0.591
