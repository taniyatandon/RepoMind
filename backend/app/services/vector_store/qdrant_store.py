from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import re
import threading
import time
from typing import Any, Callable, Sequence, TypeVar

from app.config import settings
from app.services.vector_store.base import (
    REQUIRED_PAYLOAD_INDEXES,
    CollectionSchemaMismatchError,
    VectorPoint,
    VectorRecord,
    VectorSearchHit,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

_URL_USERINFO_RE = re.compile(r"(https?://)([^:@/\s]+:[^@/\s]+)@")


def redact_qdrant_secrets(text: str | None, api_key: str | None = None) -> str:
    """Strips Qdrant API keys and any URL userinfo credentials from error/log messages."""
    cleaned = str(text or "")
    if not cleaned:
        return ""
    if isinstance(api_key, str) and api_key.strip():
        cleaned = cleaned.replace(api_key.strip(), "[REDACTED]")
    cfg_key = getattr(settings, "QDRANT_API_KEY", None)
    if isinstance(cfg_key, str) and cfg_key.strip():
        cleaned = cleaned.replace(cfg_key.strip(), "[REDACTED]")
    cleaned = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", cleaned)
    return cleaned


class CircuitBreaker:
    """
    Lightweight thread-safe circuit breaker with cooldown half-open recovery.
    Uses an injectable clock so unit tests run deterministically without sleeping.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._last_error: str | None = None

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._consecutive_failures

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            return (self._clock() - self._opened_at) < self.cooldown_seconds

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if (self._clock() - self._opened_at) < self.cooldown_seconds:
                return "open"
            return "half_open"

    def allow_request(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if (self._clock() - self._opened_at) >= self.cooldown_seconds:
                # Cooldown elapsed: allow a half-open probe request
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._last_error = None

    def record_failure(self, error: str | None = None) -> bool:
        with self._lock:
            self._consecutive_failures += 1
            if error:
                self._last_error = error
            if self._consecutive_failures >= self.failure_threshold:
                self._opened_at = self._clock()
                return True
            return False

    def trip_open(self, error: str | None = None) -> None:
        with self._lock:
            self._consecutive_failures = max(self._consecutive_failures + 1, self.failure_threshold)
            self._opened_at = self._clock()
            if error:
                self._last_error = error

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._last_error = None


def _normalize_enum_or_str(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()


def _extract_payload_data_type(schema_entry: Any) -> str | None:
    if schema_entry is None:
        return None
    if isinstance(schema_entry, dict):
        raw = schema_entry.get("data_type") or schema_entry.get("type")
        return _normalize_enum_or_str(raw) if raw is not None else None
    raw = getattr(schema_entry, "data_type", None)
    if raw is not None:
        return _normalize_enum_or_str(raw)
    if isinstance(schema_entry, str):
        return schema_entry.strip().lower()
    raw_val = getattr(schema_entry, "value", None)
    if raw_val is not None:
        return str(raw_val).strip().lower()
    return None


def _is_not_found_exception(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 404:
        return True
    msg = str(exc).lower()
    return "not found" in msg or "doesn't exist" in msg or "does not exist" in msg or "404" in msg


def _is_already_exists_exception(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 409:
        return True
    msg = str(exc).lower()
    return "already exists" in msg or "already_exists" in msg


class QdrantVectorStore(VectorStoreProtocol):
    """
    Qdrant Server-mode adapter with lazy `qdrant-client` imports, RPC timeouts,
    channel reset on transport failure, circuit breaker, and fail-closed schema validation.
    """

    enabled: bool = True

    def __init__(
        self,
        url: str | None = None,
        grpc_port: int | None = None,
        prefer_grpc: bool | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
        timeout_seconds: float | None = None,
        circuit_breaker_threshold: int | None = None,
        circuit_breaker_cooldown_seconds: float | None = None,
        api_key: str | None = None,
        https: bool | None = None,
        verify_tls: bool | None = None,
        ca_cert_path: str | None = None,
        client_factory: Callable[[], Any] | None = None,
        models_module: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.url = (url or settings.QDRANT_URL).strip()
        self.grpc_port = int(grpc_port if grpc_port is not None else settings.QDRANT_GRPC_PORT)
        requested_grpc = bool(prefer_grpc if prefer_grpc is not None else settings.QDRANT_PREFER_GRPC)
        raw_key = api_key if api_key is not None else getattr(settings, "QDRANT_API_KEY", None)
        self._api_key = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else None
        self.https = https if https is not None else getattr(settings, "QDRANT_HTTPS", None)
        self.verify_tls = bool(verify_tls if verify_tls is not None else getattr(settings, "QDRANT_VERIFY_TLS", True))
        raw_ca = ca_cert_path if ca_cert_path is not None else getattr(settings, "QDRANT_CA_CERT_PATH", None)
        self.ca_cert_path = raw_ca.strip() if isinstance(raw_ca, str) and raw_ca.strip() else None

        is_https_url = self.url.lower().startswith("https://") or (self.https is True)
        # qdrant-client 1.20.0 QdrantRemote._create_grpc_channel uses bare grpc.ssl_channel_credentials()
        # and ignores per-client `verify` / custom CA paths. Explicitly enforce secure REST-only mode
        # whenever TLS uses a custom CA bundle or disabled verification so TLS settings are honored.
        if requested_grpc and is_https_url and (self.ca_cert_path is not None or not self.verify_tls):
            logger.warning(
                "Qdrant TLS custom CA/verification settings are enforced over REST; disabling gRPC for this client."
            )
            self.prefer_grpc = False
        else:
            self.prefer_grpc = requested_grpc

        self.collection_name = (collection_name or settings.QDRANT_COLLECTION).strip()
        self.vector_size = int(vector_size if vector_size is not None else settings.QDRANT_VECTOR_SIZE)
        self.timeout_seconds = max(0.1, float(timeout_seconds if timeout_seconds is not None else settings.QDRANT_TIMEOUT_SECONDS))
        self._client_factory = client_factory

        self.circuit_breaker = CircuitBreaker(
            failure_threshold=int(
                circuit_breaker_threshold
                if circuit_breaker_threshold is not None
                else settings.QDRANT_CIRCUIT_BREAKER_THRESHOLD
            ),
            cooldown_seconds=float(
                circuit_breaker_cooldown_seconds
                if circuit_breaker_cooldown_seconds is not None
                else settings.QDRANT_CIRCUIT_BREAKER_COOLDOWN_SECONDS
            ),
            clock=clock,
        )

        self._lock = threading.Lock()
        self._client: Any | None = None
        self._models: Any | None = models_module
        self._executor: ThreadPoolExecutor | None = None

    @property
    def last_error(self) -> str | None:
        return self.circuit_breaker.last_error

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="repomind-qdrant",
                )
            return self._executor

    def _ensure_sdk_imported_sync(self) -> None:
        if self._models is None:
            from qdrant_client import models  # Lazy import by design

            self._models = models
        if self._client_factory is None:
            from qdrant_client import QdrantClient  # Lazy import by design

            _ = QdrantClient

    def _get_models(self) -> Any:
        if self._models is not None:
            return self._models
        from qdrant_client import models  # Lazy import by design

        self._models = models
        return self._models

    def _get_client(self) -> tuple[Any, Any]:
        with self._lock:
            models = self._get_models()
            if self._client is None:
                if self._client_factory is not None:
                    self._client = self._client_factory()
                else:
                    from qdrant_client import QdrantClient  # Lazy import by design

                    sdk_timeout = max(1, math.ceil(self.timeout_seconds))
                    client_kwargs: dict[str, Any] = {
                        "url": self.url,
                        "grpc_port": self.grpc_port,
                        "prefer_grpc": self.prefer_grpc,
                        "timeout": sdk_timeout,
                        "check_compatibility": False,
                    }
                    if self._api_key is not None:
                        client_kwargs["api_key"] = self._api_key
                    if self.https is not None:
                        client_kwargs["https"] = self.https
                    is_https = self.url.lower().startswith("https://") or (self.https is True)
                    if is_https:
                        if self.ca_cert_path is not None:
                            client_kwargs["verify"] = self.ca_cert_path
                        elif not self.verify_tls:
                            client_kwargs["verify"] = False
                    self._client = QdrantClient(**client_kwargs)
            return self._client, models

    def _reset_client(self) -> None:
        with self._lock:
            client = self._client
            self._client = None
        if client is not None:
            try:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception:
                pass

    def close(self) -> None:
        self._reset_client()
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None

    async def _run_rpc(
        self,
        op_name: str,
        fn: Callable[[Any, Any], T],
        *,
        timeout_seconds: float | None = None,
    ) -> T:
        if not self.circuit_breaker.allow_request():
            raise VectorStoreUnavailableError(
                f"Qdrant circuit breaker is open during {op_name}: {self.circuit_breaker.last_error or 'unavailable'}"
            )

        effective_timeout = (
            self.timeout_seconds
            if timeout_seconds is None
            else max(0.1, float(timeout_seconds))
        )

        loop = asyncio.get_running_loop()

        # Warm lazy SDK imports outside the RPC network timeout so first-call module
        # loading never burns the short QDRANT_TIMEOUT_SECONDS budget and trips the breaker.
        if self._models is None or (self._client is None and self._client_factory is None):
            try:
                await loop.run_in_executor(self._get_executor(), self._ensure_sdk_imported_sync)
            except Exception as exc:
                err = redact_qdrant_secrets(f"Qdrant {op_name} SDK initialization failed: {exc}", self._api_key)
                self.circuit_breaker.record_failure(err)
                logger.warning(err)
                raise VectorStoreUnavailableError(err) from exc

        def _invoke() -> T:
            client, models = self._get_client()
            return fn(client, models)

        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(self._get_executor(), _invoke),
                timeout=effective_timeout,
            )
        except CollectionSchemaMismatchError:
            raise
        except asyncio.TimeoutError as exc:
            self._reset_client()
            err = redact_qdrant_secrets(
                f"Qdrant {op_name} timed out after {effective_timeout:.2f}s",
                self._api_key,
            )
            self.circuit_breaker.record_failure(err)
            logger.warning(err)
            raise VectorStoreUnavailableError(err) from exc
        except VectorStoreUnavailableError as exc:
            self._reset_client()
            safe_exc = redact_qdrant_secrets(str(exc), self._api_key)
            self.circuit_breaker.record_failure(safe_exc)
            logger.warning("Qdrant %s failed: %s", op_name, safe_exc)
            raise VectorStoreUnavailableError(safe_exc) from exc
        except Exception as exc:
            self._reset_client()
            err = redact_qdrant_secrets(f"Qdrant {op_name} failed: {exc}", self._api_key)
            self.circuit_breaker.record_failure(err)
            logger.warning(err)
            raise VectorStoreUnavailableError(err) from exc

        self.circuit_breaker.record_success()
        return result

    async def health_check(self) -> bool:
        try:
            await self._run_rpc(
                "health_check",
                lambda client, _models: client.get_collections(),
            )
            return True
        except VectorStoreUnavailableError:
            return False

    def _validate_existing_collection_sync(self, client: Any, models: Any, info: Any) -> None:
        config = getattr(info, "config", None)
        params = getattr(config, "params", None)
        vectors = getattr(params, "vectors", None)

        if isinstance(vectors, dict):
            msg = (
                f"Collection '{self.collection_name}' uses named vectors {list(vectors.keys())}; "
                f"expected unnamed {self.vector_size}D Cosine vector"
            )
            logger.error(msg)
            self.circuit_breaker.trip_open(msg)
            raise CollectionSchemaMismatchError(msg)

        actual_size = getattr(vectors, "size", None)
        actual_distance = _normalize_enum_or_str(getattr(vectors, "distance", None))
        if actual_size != self.vector_size or actual_distance != "cosine":
            msg = (
                f"Collection '{self.collection_name}' schema mismatch: "
                f"found size={actual_size}, distance={actual_distance!r}; "
                f"expected size={self.vector_size}, distance='cosine'"
            )
            logger.error(msg)
            self.circuit_breaker.trip_open(msg)
            raise CollectionSchemaMismatchError(msg)

        payload_schema = getattr(info, "payload_schema", None) or {}
        for field_name, expected_schema_name in REQUIRED_PAYLOAD_INDEXES.items():
            if field_name in payload_schema:
                actual_type = _extract_payload_data_type(payload_schema[field_name])
                if actual_type and actual_type != expected_schema_name.lower():
                    msg = (
                        f"Collection '{self.collection_name}' payload index '{field_name}' "
                        f"type mismatch: found {actual_type!r}, expected {expected_schema_name.lower()!r}"
                    )
                    logger.error(msg)
                    self.circuit_breaker.trip_open(msg)
                    raise CollectionSchemaMismatchError(msg)
            else:
                schema_enum = getattr(models.PayloadSchemaType, expected_schema_name)
                client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema_enum,
                    wait=True,
                )

    def _ensure_collection_sync(self, client: Any, models: Any) -> bool:
        exists: bool
        info: Any | None = None

        if hasattr(client, "collection_exists"):
            exists = bool(client.collection_exists(collection_name=self.collection_name))
            if exists:
                info = client.get_collection(collection_name=self.collection_name)
        else:
            try:
                info = client.get_collection(collection_name=self.collection_name)
                exists = True
            except Exception as exc:
                if _is_not_found_exception(exc):
                    exists = False
                else:
                    raise

        if not exists:
            try:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
            except Exception as exc:
                if _is_already_exists_exception(exc):
                    info = client.get_collection(collection_name=self.collection_name)
                    self._validate_existing_collection_sync(client, models, info)
                    return True
                raise
            for field_name, expected_schema_name in REQUIRED_PAYLOAD_INDEXES.items():
                schema_enum = getattr(models.PayloadSchemaType, expected_schema_name)
                client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema_enum,
                    wait=True,
                )
            return True

        self._validate_existing_collection_sync(client, models, info)
        return True

    async def ensure_collection(self) -> bool:
        try:
            ddl_timeout = max(self.timeout_seconds, 15.0)
            return await self._run_rpc(
                "ensure_collection",
                self._ensure_collection_sync,
                timeout_seconds=ddl_timeout,
            )
        except (CollectionSchemaMismatchError, VectorStoreUnavailableError):
            return False

    def _assert_write_acknowledged(self, result: Any, wait: bool, op_name: str) -> None:
        if not wait or result is None:
            return
        status = getattr(result, "status", None)
        if status is None:
            return
        norm_status = _normalize_enum_or_str(status)
        if norm_status != "completed":
            raise VectorStoreUnavailableError(
                f"Qdrant {op_name} returned non-completed status={norm_status!r} with wait=True"
            )

    async def upsert_points(self, points: Sequence[VectorPoint], wait: bool = True) -> bool:
        point_list = list(points)
        if not point_list:
            return True

        for p in point_list:
            if len(p.vector) != self.vector_size:
                raise ValueError(
                    f"Point {p.id} vector dimension {len(p.vector)} != expected {self.vector_size}"
                )

        def _op(client: Any, models: Any) -> bool:
            structs = [
                models.PointStruct(
                    id=str(p.id),
                    vector=[float(x) for x in p.vector],
                    payload=dict(p.payload),
                )
                for p in point_list
            ]
            res = client.upsert(
                collection_name=self.collection_name,
                points=structs,
                wait=wait,
            )
            self._assert_write_acknowledged(res, wait=wait, op_name="upsert_points")
            return True

        return await self._run_rpc("upsert_points", _op)

    async def delete_by_ids(self, point_ids: Sequence[str], wait: bool = True) -> bool:
        id_list = [str(pid) for pid in point_ids if pid]
        if not id_list:
            return True

        def _op(client: Any, models: Any) -> bool:
            selector = models.PointIdsList(points=id_list)
            res = client.delete(
                collection_name=self.collection_name,
                points_selector=selector,
                wait=wait,
            )
            self._assert_write_acknowledged(res, wait=wait, op_name="delete_by_ids")
            return True

        return await self._run_rpc("delete_by_ids", _op)

    def _build_filter(
        self,
        models: Any,
        *,
        repository_id: int | None = None,
        allowed_repository_ids: Sequence[int] | None = None,
        repo_generation: str | None = None,
        repo_generation_pairs: Sequence[tuple[int, str]] | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
        file_paths: Sequence[str] | None = None,
        embedding_version: str | None = None,
        exclude_point_ids: Sequence[str] | None = None,
    ) -> Any | None:
        must_conditions: list[Any] = []
        should_conditions: list[Any] = []
        must_not_conditions: list[Any] = []

        if repo_generation_pairs is not None:
            for pair_repo_id, pair_gen in repo_generation_pairs:
                should_conditions.append(
                    models.Filter(
                        must=[
                            models.FieldCondition(
                                key="repository_id",
                                match=models.MatchValue(value=int(pair_repo_id)),
                            ),
                            models.FieldCondition(
                                key="repo_generation",
                                match=models.MatchValue(value=str(pair_gen)),
                            ),
                        ]
                    )
                )
        elif repository_id is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="repository_id",
                    match=models.MatchValue(value=int(repository_id)),
                )
            )
        elif allowed_repository_ids is not None:
            repo_ids = sorted({int(rid) for rid in allowed_repository_ids})
            if len(repo_ids) == 1:
                must_conditions.append(
                    models.FieldCondition(
                        key="repository_id",
                        match=models.MatchValue(value=repo_ids[0]),
                    )
                )
            else:
                must_conditions.append(
                    models.FieldCondition(
                        key="repository_id",
                        match=models.MatchAny(any=repo_ids),
                    )
                )

        if repo_generation is not None and repo_generation_pairs is None:
            must_conditions.append(
                models.FieldCondition(
                    key="repo_generation",
                    match=models.MatchValue(value=str(repo_generation)),
                )
            )

        if source_type is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchValue(value=str(source_type)),
                )
            )

        if file_path is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="file_path",
                    match=models.MatchValue(value=str(file_path)),
                )
            )
        elif file_paths is not None:
            paths = list(dict.fromkeys(str(fp) for fp in file_paths))
            must_conditions.append(
                models.FieldCondition(
                    key="file_path",
                    match=models.MatchAny(any=paths),
                )
            )

        if embedding_version is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="embedding_version",
                    match=models.MatchValue(value=str(embedding_version)),
                )
            )

        if exclude_point_ids:
            must_not_conditions.append(
                models.HasIdCondition(has_id=[str(pid) for pid in exclude_point_ids])
            )

        if not must_conditions and not should_conditions and not must_not_conditions:
            return None

        return models.Filter(
            must=must_conditions or None,
            should=should_conditions or None,
            must_not=must_not_conditions or None,
        )

    async def delete_by_filter(
        self,
        repository_id: int,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
        exclude_point_ids: Sequence[str] | None = None,
        wait: bool = True,
    ) -> bool:
        def _op(client: Any, models: Any) -> bool:
            qfilter = self._build_filter(
                models,
                repository_id=repository_id,
                repo_generation=repo_generation,
                source_type=source_type,
                file_path=file_path,
                exclude_point_ids=exclude_point_ids,
            )
            res = client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=qfilter),
                wait=wait,
            )
            self._assert_write_acknowledged(res, wait=wait, op_name="delete_by_filter")
            return True

        return await self._run_rpc("delete_by_filter", _op)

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
        # Fail-closed tenant isolation: empty allowlist returns zero hits without querying Qdrant.
        if repo_generation_pairs is not None and len(repo_generation_pairs) == 0:
            return []
        if allowed_repository_ids is not None and len(allowed_repository_ids) == 0:
            return []

        vec = [float(x) for x in query_vector]
        if len(vec) != self.vector_size:
            raise ValueError(f"Query vector dimension {len(vec)} != expected {self.vector_size}")

        def _op(client: Any, models: Any) -> list[VectorSearchHit]:
            qfilter = self._build_filter(
                models,
                allowed_repository_ids=allowed_repository_ids,
                repo_generation=repo_generation,
                repo_generation_pairs=repo_generation_pairs,
                source_type=source_type,
                embedding_version=embedding_version,
            )
            resp = client.query_points(
                collection_name=self.collection_name,
                query=vec,
                query_filter=qfilter,
                limit=max(1, int(limit)),
                with_payload=True,
                with_vectors=False,
                score_threshold=score_threshold,
            )
            raw_points = getattr(resp, "points", resp) or []
            return [
                VectorSearchHit(
                    id=str(pt.id),
                    score=float(getattr(pt, "score", 0.0)),
                    payload=dict(getattr(pt, "payload", None) or {}),
                )
                for pt in raw_points
            ]

        return await self._run_rpc("search", _op)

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
        if file_paths is not None and len(file_paths) == 0:
            return [], None

        def _op(client: Any, models: Any) -> tuple[list[VectorRecord], Any | None]:
            qfilter = self._build_filter(
                models,
                repository_id=repository_id,
                repo_generation=repo_generation,
                source_type=source_type,
                file_paths=file_paths,
            )
            payload_arg: Any = list(with_payload) if isinstance(with_payload, (list, tuple, set)) else with_payload
            raw_records, next_offset = client.scroll(
                collection_name=self.collection_name,
                scroll_filter=qfilter,
                limit=max(1, int(limit)),
                offset=offset,
                with_payload=payload_arg,
                with_vectors=False,
            )
            records = [
                VectorRecord(
                    id=str(rec.id),
                    payload=dict(getattr(rec, "payload", None) or {}),
                )
                for rec in (raw_records or [])
            ]
            return records, next_offset

        return await self._run_rpc("scroll_records", _op)

    async def count_points(
        self,
        repository_id: int | None = None,
        repo_generation: str | None = None,
        source_type: str | None = None,
        file_path: str | None = None,
    ) -> int:
        def _op(client: Any, models: Any) -> int:
            qfilter = self._build_filter(
                models,
                repository_id=repository_id,
                repo_generation=repo_generation,
                source_type=source_type,
                file_path=file_path,
            )
            res = client.count(
                collection_name=self.collection_name,
                count_filter=qfilter,
                exact=True,
            )
            return int(getattr(res, "count", res))

        return await self._run_rpc("count_points", _op)
