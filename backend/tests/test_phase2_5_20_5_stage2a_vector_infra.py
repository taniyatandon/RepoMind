"""
Phase 2.5.20.5 — Stage 2A: Qdrant Config, Point Identity, MiniLMEmbedder & QdrantVectorStore Tests.

All tests execute without starting external Docker/Qdrant services, downloading
HuggingFace models, or touching `repomind.db`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import pytest

from app.config import Settings, settings
from app.services.vector_store import (
    MINILM_VECTOR_DIM,
    REQUIRED_PAYLOAD_INDEXES,
    CircuitBreaker,
    MiniLMEmbedder,
    MiniLMEmbedderUnavailableError,
    NullVectorStore,
    QdrantVectorStore,
    VectorPoint,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
    build_qdrant_point_id,
    create_vector_store,
)


# ==============================================================================
# Fake Qdrant SDK Objects (for Qdrant-free unit execution in any environment)
# ==============================================================================


class _FakeDistance(str, Enum):
    COSINE = "Cosine"
    EUCLID = "Euclid"


class _FakePayloadSchemaType(str, Enum):
    KEYWORD = "keyword"
    INTEGER = "integer"


class _FakeUpdateStatus(str, Enum):
    COMPLETED = "completed"
    ACKNOWLEDGED = "acknowledged"


@dataclass
class _FakeVectorParams:
    size: int
    distance: Any


@dataclass
class _FakePointStruct:
    id: str
    vector: list[float]
    payload: dict


@dataclass
class _FakeFieldCondition:
    key: str
    match: Any


@dataclass
class _FakeMatchValue:
    value: Any


@dataclass
class _FakeMatchAny:
    any: list[Any]


@dataclass
class _FakeHasIdCondition:
    has_id: list[str]


@dataclass
class _FakeFilter:
    must: list[Any] | None = None
    should: list[Any] | None = None
    must_not: list[Any] | None = None


@dataclass
class _FakePointIdsList:
    points: list[str]


@dataclass
class _FakeFilterSelector:
    filter: Any


_FAKE_MODELS = SimpleNamespace(
    Distance=_FakeDistance,
    PayloadSchemaType=_FakePayloadSchemaType,
    VectorParams=_FakeVectorParams,
    PointStruct=_FakePointStruct,
    FieldCondition=_FakeFieldCondition,
    MatchValue=_FakeMatchValue,
    MatchAny=_FakeMatchAny,
    HasIdCondition=_FakeHasIdCondition,
    Filter=_FakeFilter,
    PointIdsList=_FakePointIdsList,
    FilterSelector=_FakeFilterSelector,
)


class _FakeQdrantClient:
    def __init__(
        self,
        *,
        existing_vectors: Any = None,
        existing_payload_schema: dict | None = None,
        collection_exists_initially: bool = False,
        upsert_status: Any = _FakeUpdateStatus.COMPLETED,
        raise_on_call: Exception | None = None,
        delay_seconds: float = 0.0,
    ):
        self.exists = collection_exists_initially
        self.vectors = existing_vectors
        self.payload_schema = dict(existing_payload_schema or {})
        self.upsert_status = upsert_status
        self.raise_on_call = raise_on_call
        self.delay_seconds = delay_seconds

        self.create_collection_calls: list[dict] = []
        self.delete_collection_calls: list[str] = []
        self.create_payload_index_calls: list[tuple[str, str, str]] = []
        self.upsert_calls: list[dict] = []
        self.delete_calls: list[dict] = []
        self.query_calls: list[dict] = []
        self.scroll_calls: list[dict] = []
        self.count_calls: list[dict] = []
        self.closed = False

    def _maybe_delay_or_fail(self):
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        if self.raise_on_call is not None:
            raise self.raise_on_call

    def get_collections(self):
        self._maybe_delay_or_fail()
        return SimpleNamespace(collections=[])

    def collection_exists(self, collection_name: str) -> bool:
        self._maybe_delay_or_fail()
        return self.exists

    def get_collection(self, collection_name: str):
        self._maybe_delay_or_fail()
        if not self.exists:
            raise RuntimeError(f"Collection {collection_name} not found (404)")
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=self.vectors)),
            payload_schema=self.payload_schema,
        )

    def create_collection(self, collection_name: str, vectors_config: Any):
        self._maybe_delay_or_fail()
        self.exists = True
        self.vectors = vectors_config
        self.create_collection_calls.append(
            {"collection_name": collection_name, "vectors_config": vectors_config}
        )
        return True

    def delete_collection(self, collection_name: str):
        self.delete_collection_calls.append(collection_name)
        self.exists = False
        return True

    def create_payload_index(self, collection_name: str, field_name: str, field_schema: Any, wait: bool = True):
        self._maybe_delay_or_fail()
        norm_type = getattr(field_schema, "value", str(field_schema)).lower()
        self.payload_schema[field_name] = SimpleNamespace(data_type=norm_type)
        self.create_payload_index_calls.append((collection_name, field_name, norm_type))
        return SimpleNamespace(status=_FakeUpdateStatus.COMPLETED)

    def upsert(self, collection_name: str, points: list[Any], wait: bool = True):
        self._maybe_delay_or_fail()
        self.upsert_calls.append({"collection_name": collection_name, "points": points, "wait": wait})
        return SimpleNamespace(status=self.upsert_status)

    def delete(self, collection_name: str, points_selector: Any, wait: bool = True):
        self._maybe_delay_or_fail()
        self.delete_calls.append(
            {"collection_name": collection_name, "points_selector": points_selector, "wait": wait}
        )
        return SimpleNamespace(status=self.upsert_status)

    def query_points(self, **kwargs):
        self._maybe_delay_or_fail()
        self.query_calls.append(kwargs)
        return SimpleNamespace(points=[])

    def scroll(self, **kwargs):
        self._maybe_delay_or_fail()
        self.scroll_calls.append(kwargs)
        return [], None

    def count(self, **kwargs):
        self._maybe_delay_or_fail()
        self.count_calls.append(kwargs)
        return SimpleNamespace(count=0)

    def close(self):
        self.closed = True


# ==============================================================================
# 1. Config, Factory Defaults & Lazy Import Tests
# ==============================================================================


def test_qdrant_settings_safe_disabled_defaults():
    fresh = Settings(_env_file=None)
    assert fresh.QDRANT_ENABLED is False
    assert fresh.QDRANT_RETRIEVAL_MODE == "shadow"
    assert fresh.effective_qdrant_retrieval_mode == "disabled"
    assert fresh.QDRANT_COLLECTION == "repomind_chunks_minilm_384d_v3"
    assert fresh.QDRANT_COLLECTION_VERSION == "minilm-384d-v3"
    assert fresh.QDRANT_VECTOR_SIZE == 384
    assert fresh.QDRANT_TIMEOUT_SECONDS == 2.0
    assert fresh.MINILM_MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
    assert fresh.FASTEMBED_CACHE_PATH is None
    assert fresh.VECTOR_SYNC_ENABLED is True


def test_create_vector_store_factory_and_null_store_protocol():
    disabled_cfg = Settings(_env_file=None, QDRANT_ENABLED=False)
    null_store = create_vector_store(disabled_cfg)
    assert isinstance(null_store, NullVectorStore)
    assert isinstance(null_store, VectorStoreProtocol)
    assert null_store.enabled is False

    enabled_cfg = Settings(_env_file=None, QDRANT_ENABLED=True)
    qstore = create_vector_store(enabled_cfg)
    assert isinstance(qstore, QdrantVectorStore)
    assert isinstance(qstore, VectorStoreProtocol)
    assert qstore.enabled is True
    qstore.close()


async def test_null_vector_store_noops_safely():
    store = NullVectorStore()
    assert await store.health_check() is False
    assert await store.ensure_collection() is False
    assert await store.upsert_points([VectorPoint(id="x", vector=[0.0] * 384, payload={})]) is False
    assert await store.delete_by_ids(["x"]) is False
    assert await store.delete_by_filter(repository_id=1) is False
    assert await store.search([0.0] * 384) == []
    assert await store.scroll_records(repository_id=1) == ([], None)
    assert await store.count_points(repository_id=1) == 0
    store.close()


def test_lazy_imports_do_not_load_qdrant_or_fastembed_when_disabled():
    backend_dir = str(Path(__file__).resolve().parent.parent)
    probe = (
        "import sys; "
        "import app.main; "
        "from app.services.vector_store import create_vector_store, get_minilm_embedder, QdrantVectorStore; "
        "s = create_vector_store(); "
        "e = get_minilm_embedder(); "
        "assert not s.enabled; "
        "assert not e.is_loaded; "
        "loaded = [m for m in ('qdrant_client', 'fastembed') if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    env = dict(os.environ)
    env["QDRANT_ENABLED"] = "false"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


# ==============================================================================
# 2. 4-Tuple Deterministic UUID5 Point Identity Tests
# ==============================================================================


def test_build_qdrant_point_id_4_tuple_determinism_and_disjointness():
    gen1 = "8d7c51a0-4f7a-4b11-9e08-3c5910b7b3e1"
    gen2 = "9e1f22b1-5a8b-4c22-8f19-4d6021c8c4f2"

    # Identical inputs -> identical deterministic canonical UUID5 (safe for retries)
    pid_a1 = build_qdrant_point_id(gen1, "code", 42, "hash_old")
    pid_a2 = build_qdrant_point_id(gen1, "code", 42, "hash_old")
    assert pid_a1 == pid_a2
    parsed = uuid.UUID(pid_a1)
    assert parsed.version == 5

    # Same repo_generation + same sqlite_chunk_id + DIFFERENT chunk_hash -> DIFFERENT point ID!
    pid_new_content = build_qdrant_point_id(gen1, "code", 42, "hash_new")
    assert pid_new_content != pid_a1

    # Different repo_generation + same sqlite_chunk_id + same hash -> DIFFERENT point ID!
    pid_new_gen = build_qdrant_point_id(gen2, "code", 42, "hash_old")
    assert pid_new_gen != pid_a1

    # Different source_type -> DIFFERENT point ID
    pid_issue = build_qdrant_point_id(gen1, "issue", 42, "hash_old")
    assert pid_issue != pid_a1


@pytest.mark.parametrize(
    "gen,src,cid,chash",
    [
        ("", "code", 1, "abc"),
        ("gen", "", 1, "abc"),
        ("gen", "code", 0, "abc"),
        ("gen", "code", -5, "abc"),
        ("gen", "code", True, "abc"),
        ("gen", "code", 1, ""),
    ],
)
def test_build_qdrant_point_id_rejects_invalid_inputs(gen, src, cid, chash):
    with pytest.raises(ValueError):
        build_qdrant_point_id(gen, src, cid, chash)


# ==============================================================================
# 3. MiniLMEmbedder Lazy Loading, Cache Path & Thread Offload Tests
# ==============================================================================


async def test_minilm_embedder_lazy_load_cache_path_and_batch_alignment():
    factory_calls: list[dict] = []

    class _FakeArray:
        def __init__(self, vals):
            self._vals = vals

        def tolist(self):
            return list(self._vals)

    class _FakeTextEmbedding:
        def embed(self, texts, batch_size=32):
            for idx, txt in enumerate(texts):
                yield _FakeArray([float(idx + 1) * 0.001] * MINILM_VECTOR_DIM)

    def _factory(**kwargs):
        factory_calls.append(kwargs)
        return _FakeTextEmbedding()

    embedder = MiniLMEmbedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_dir="/tmp/repomind-fastembed-cache",
        model_factory=_factory,
    )
    assert embedder.dimension == 384
    assert embedder.is_loaded is False
    assert factory_calls == []

    # Whitespace-only input does not even trigger model initialization
    blank_vec = await embedder.embed_query("   ")
    assert len(blank_vec) == 384
    assert all(v == 0.0 for v in blank_vec)
    assert embedder.is_loaded is False

    try:
        vecs = await embedder.embed_texts(["def foo(): pass", "   ", "class Bar: pass"], batch_size=16)
        assert embedder.is_loaded is True
        assert len(factory_calls) == 1
        assert factory_calls[0]["cache_dir"] == "/tmp/repomind-fastembed-cache"
        assert len(vecs) == 3
        assert len(vecs[0]) == 384 and vecs[0][0] == pytest.approx(0.001)
        assert all(v == 0.0 for v in vecs[1])
        assert len(vecs[2]) == 384 and vecs[2][0] == pytest.approx(0.002)

        # Second call reuses loaded singleton without calling factory again
        qvec = await embedder.embed_query("lookup query")
        assert len(qvec) == 384
        assert len(factory_calls) == 1
    finally:
        embedder.reset()
        assert embedder.is_loaded is False


async def test_minilm_embedder_nonblocking_event_loop_and_error_handling():
    class _SlowModel:
        def embed(self, texts, batch_size=32):
            time.sleep(0.08)
            for _ in texts:
                yield [0.01] * MINILM_VECTOR_DIM

    embedder = MiniLMEmbedder(model_factory=lambda **_: _SlowModel())
    ticks = 0

    async def _ticker():
        nonlocal ticks
        for _ in range(4):
            await asyncio.sleep(0.01)
            ticks += 1

    try:
        await asyncio.gather(embedder.embed_texts(["chunk_1", "chunk_2"]), _ticker())
        assert ticks == 4
    finally:
        embedder.reset()

    broken = MiniLMEmbedder(model_factory=lambda **_: (_ for _ in ()).throw(ImportError("no fastembed")))
    with pytest.raises(MiniLMEmbedderUnavailableError):
        await broken.embed_query("hello")
    broken.reset()


# ==============================================================================
# 4. QdrantVectorStore Schema Bootstrap, Fail-Closed & Circuit Breaker Tests
# ==============================================================================


async def test_ensure_collection_creates_384d_cosine_and_6_indexes_idempotently():
    fake = _FakeQdrantClient(collection_exists_initially=False)
    store = QdrantVectorStore(client_factory=lambda: fake, models_module=_FAKE_MODELS)

    try:
        ok = await store.ensure_collection()
        assert ok is True
        assert len(fake.create_collection_calls) == 1
        vec_cfg = fake.create_collection_calls[0]["vectors_config"]
        assert vec_cfg.size == 384
        assert vec_cfg.distance == _FakeDistance.COSINE

        created_indexes = {name: schema for _col, name, schema in fake.create_payload_index_calls}
        expected = {k: v.lower() for k, v in REQUIRED_PAYLOAD_INDEXES.items()}
        assert created_indexes == expected

        # Second call sees all 6 payload indexes present and executes 0 creates
        fake.create_payload_index_calls.clear()
        ok_again = await store.ensure_collection()
        assert ok_again is True
        assert len(fake.create_collection_calls) == 1
        assert fake.create_payload_index_calls == []
    finally:
        store.close()


async def test_ensure_collection_creates_only_missing_payload_indexes():
    partial_schema = {
        "repository_id": SimpleNamespace(data_type="integer"),
        "source_type": SimpleNamespace(data_type="keyword"),
    }
    fake = _FakeQdrantClient(
        collection_exists_initially=True,
        existing_vectors=_FakeVectorParams(size=384, distance=_FakeDistance.COSINE),
        existing_payload_schema=partial_schema,
    )
    store = QdrantVectorStore(client_factory=lambda: fake, models_module=_FAKE_MODELS)

    try:
        assert await store.ensure_collection() is True
        created = {name for _col, name, _schema in fake.create_payload_index_calls}
        assert created == {"repo_generation", "file_path", "embedding_version", "sqlite_chunk_id"}
    finally:
        store.close()


@pytest.mark.parametrize(
    "bad_vectors,bad_schema",
    [
        (_FakeVectorParams(size=128, distance=_FakeDistance.COSINE), {}),
        (_FakeVectorParams(size=384, distance=_FakeDistance.EUCLID), {}),
        ({"dense": _FakeVectorParams(size=384, distance=_FakeDistance.COSINE)}, {}),
        (
            _FakeVectorParams(size=384, distance=_FakeDistance.COSINE),
            {"repository_id": SimpleNamespace(data_type="keyword")},
        ),
    ],
)
async def test_ensure_collection_fails_closed_on_schema_mismatch(caplog, bad_vectors, bad_schema):
    fake = _FakeQdrantClient(
        collection_exists_initially=True,
        existing_vectors=bad_vectors,
        existing_payload_schema=bad_schema,
    )
    store = QdrantVectorStore(client_factory=lambda: fake, models_module=_FAKE_MODELS)

    try:
        with caplog.at_level(logging.ERROR):
            ok = await store.ensure_collection()
        assert ok is False
        assert store.circuit_breaker.is_open is True
        assert fake.delete_collection_calls == []
        assert fake.create_collection_calls == []
        assert any(rec.levelno == logging.ERROR for rec in caplog.records)
    finally:
        store.close()


async def test_upsert_acknowledgement_gate_timeout_and_reconnect():
    # 1. Ambiguous non-completed status under wait=True -> failure (never assumes success)
    ambiguous = _FakeQdrantClient(
        collection_exists_initially=True,
        existing_vectors=_FakeVectorParams(size=384, distance=_FakeDistance.COSINE),
        upsert_status=_FakeUpdateStatus.ACKNOWLEDGED,
    )
    store_ambig = QdrantVectorStore(client_factory=lambda: ambiguous, models_module=_FAKE_MODELS)
    try:
        with pytest.raises(VectorStoreUnavailableError):
            await store_ambig.upsert_points(
                [VectorPoint(id="id1", vector=[0.1] * 384, payload={"repository_id": 1})],
                wait=True,
            )
        assert ambiguous.closed is True
    finally:
        store_ambig.close()

    # 2. Timeout invalidates channel and next healthy client reconnects
    now = [100.0]
    created_clients: list[_FakeQdrantClient] = []

    def _factory():
        idx = len(created_clients)
        if idx == 0:
            c = _FakeQdrantClient(delay_seconds=0.35)
        else:
            c = _FakeQdrantClient(upsert_status=_FakeUpdateStatus.COMPLETED)
        created_clients.append(c)
        return c

    store_rec = QdrantVectorStore(
        timeout_seconds=0.1,
        circuit_breaker_threshold=2,
        circuit_breaker_cooldown_seconds=10.0,
        client_factory=_factory,
        models_module=_FAKE_MODELS,
        clock=lambda: now[0],
    )
    try:
        with pytest.raises(VectorStoreUnavailableError):
            await store_rec.upsert_points([VectorPoint(id="id1", vector=[0.1] * 384, payload={})])
        assert created_clients[0].closed is True

        # Second client succeeds and resets failure count
        assert await store_rec.upsert_points([VectorPoint(id="id2", vector=[0.2] * 384, payload={})]) is True
        assert store_rec.circuit_breaker.failure_count == 0
    finally:
        store_rec.close()


async def test_circuit_breaker_and_fail_closed_empty_allowlist():
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=15.0, clock=lambda: now[0])
    assert cb.allow_request() is True
    cb.record_failure("err1")
    assert cb.is_open is False
    cb.record_failure("err2")
    assert cb.is_open is True
    assert cb.allow_request() is False

    now[0] = 15.1
    assert cb.is_open is False
    assert cb.allow_request() is True
    cb.record_success()
    assert cb.failure_count == 0

    fake = _FakeQdrantClient()
    store = QdrantVectorStore(client_factory=lambda: fake, models_module=_FAKE_MODELS)
    try:
        # Empty allowlists must fail closed with 0 Qdrant RPC calls
        assert await store.search([0.1] * 384, allowed_repository_ids=[]) == []
        assert await store.search([0.1] * 384, repo_generation_pairs=[]) == []
        assert fake.query_calls == []
    finally:
        store.close()


async def test_real_qdrant_in_memory_roundtrip_if_installed():
    qdrant_client = pytest.importorskip("qdrant_client")
    store = QdrantVectorStore(
        collection_name="repomind_stage2a_test",
        client_factory=lambda: qdrant_client.QdrantClient(":memory:"),
    )
    try:
        assert await store.ensure_collection() is True

        gen1 = "11111111-1111-4111-8111-111111111111"
        gen2 = "22222222-2222-4222-8222-222222222222"
        old_id = build_qdrant_point_id(gen1, "code", 10, "hash_v1")
        new_id = build_qdrant_point_id(gen1, "code", 10, "hash_v2")
        other_gen_id = build_qdrant_point_id(gen2, "code", 10, "hash_v2")

        vec_a = [1.0] + [0.0] * 383
        vec_b = [0.0, 1.0] + [0.0] * 382

        assert await store.upsert_points(
            [
                VectorPoint(
                    id=old_id,
                    vector=vec_a,
                    payload={
                        "sqlite_chunk_id": 10,
                        "repository_id": 17,
                        "repo_generation": gen1,
                        "source_type": "code",
                        "file_path": "a.py",
                        "chunk_hash": "hash_v1",
                        "embedding_version": "minilm-384d-v1",
                        "sync_version": 1,
                    },
                ),
                VectorPoint(
                    id=new_id,
                    vector=vec_a,
                    payload={
                        "sqlite_chunk_id": 10,
                        "repository_id": 17,
                        "repo_generation": gen1,
                        "source_type": "code",
                        "file_path": "a.py",
                        "chunk_hash": "hash_v2",
                        "embedding_version": "minilm-384d-v1",
                        "sync_version": 2,
                    },
                ),
                VectorPoint(
                    id=other_gen_id,
                    vector=vec_b,
                    payload={
                        "sqlite_chunk_id": 10,
                        "repository_id": 17,
                        "repo_generation": gen2,
                        "source_type": "code",
                        "file_path": "a.py",
                        "chunk_hash": "hash_v2",
                        "embedding_version": "minilm-384d-v1",
                        "sync_version": 1,
                    },
                ),
            ],
            wait=True,
        )

        # Prune old content-incarnation while excluding new_id
        assert await store.delete_by_filter(
            repository_id=17,
            repo_generation=gen1,
            source_type="code",
            file_path="a.py",
            exclude_point_ids=[new_id],
            wait=True,
        )
        assert await store.count_points(repository_id=17, repo_generation=gen1) == 1
        assert await store.count_points(repository_id=17, repo_generation=gen2) == 1

        hits = await store.search(
            query_vector=vec_a,
            repo_generation_pairs=[(17, gen1)],
            source_type="code",
            embedding_version="minilm-384d-v1",
            limit=5,
        )
        assert [h.id for h in hits] == [new_id]

        recs, next_off = await store.scroll_records(
            repository_id=17,
            repo_generation=gen2,
            source_type="code",
            file_paths=["a.py"],
        )
        assert [r.id for r in recs] == [other_gen_id]
        assert next_off is None
    finally:
        store.close()
