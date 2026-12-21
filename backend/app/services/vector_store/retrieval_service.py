from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field, replace
import hashlib
import logging
import threading
import time
from typing import Any, Awaitable, Callable, Sequence

from sqlalchemy.orm import Session

from app.config import settings
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.models.vector_sync import RepositoryReconcileFlag
from app.services.vector_store import (
    MiniLMEmbedder,
    MiniLMEmbedderUnavailableError,
    VectorStoreProtocol,
    VectorStoreUnavailableError,
    create_vector_store,
    get_minilm_embedder,
    redact_qdrant_secrets,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalTelemetryEvent:
    mode: str
    serving_path: str  # 'sqlite' | 'qdrant_vector_only' | 'sqlite_fallback' | 'fail_closed_empty'
    sqlite_latency_ms: float
    qdrant_latency_ms: float | None = None
    sqlite_count: int = 0
    qdrant_count: int = 0
    chunk_id_overlap_count: int = 0
    chunk_id_jaccard: float = 0.0
    file_path_overlap_count: int = 0
    file_path_jaccard: float = 0.0
    rank_agreement_top1: bool = False
    sqlite_top1_score: float | None = None
    sqlite_mean_score: float | None = None
    qdrant_top1_score: float | None = None
    qdrant_mean_score: float | None = None
    hydrated_filtered_count: int = 0
    fallback_reason: str | None = None
    error: str | None = None
    sqlite_code_count: int | None = None
    comparison_scope: str | None = None


class RetrievalTelemetryRecorder:
    """
    Thread-safe bounded telemetry recorder capturing Stage 2D latency, failures,
    fallback reasons, retrieval overlap, and comparative relevance scores.
    """

    def __init__(self, max_events: int = 200):
        self._lock = threading.Lock()
        self._events: deque[RetrievalTelemetryEvent] = deque(maxlen=max(10, int(max_events)))
        self._counters: dict[str, int] = {
            "total_queries": 0,
            "mode_disabled": 0,
            "mode_shadow": 0,
            "mode_vector_only": 0,
            "serving_sqlite": 0,
            "serving_qdrant_vector_only": 0,
            "serving_sqlite_fallback": 0,
            "fail_closed_empty_pairs": 0,
            "shadow_failures": 0,
            "vector_only_failures": 0,
            "hydrated_filtered_total": 0,
        }
        self._fallback_reasons: dict[str, int] = {}

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            for key in self._counters:
                self._counters[key] = 0
            self._fallback_reasons.clear()

    def record(self, event: RetrievalTelemetryEvent) -> None:
        if event.error:
            redacted = redact_qdrant_secrets(event.error, getattr(settings, "QDRANT_API_KEY", None))[:300]
            if redacted != event.error:
                event = replace(event, error=redacted)
        with self._lock:
            self._events.append(event)
            self._counters["total_queries"] += 1
            mode_key = f"mode_{event.mode}"
            if mode_key in self._counters:
                self._counters[mode_key] += 1
            if event.serving_path == "qdrant_vector_only":
                self._counters["serving_qdrant_vector_only"] += 1
            elif event.serving_path == "sqlite_fallback":
                self._counters["serving_sqlite_fallback"] += 1
            elif event.serving_path == "fail_closed_empty":
                self._counters["fail_closed_empty_pairs"] += 1
            else:
                self._counters["serving_sqlite"] += 1

            self._counters["hydrated_filtered_total"] += int(event.hydrated_filtered_count)
            if event.fallback_reason:
                self._fallback_reasons[event.fallback_reason] = (
                    self._fallback_reasons.get(event.fallback_reason, 0) + 1
                )
            if event.error:
                if event.mode == "shadow":
                    self._counters["shadow_failures"] += 1
                elif event.mode == "vector_only":
                    self._counters["vector_only_failures"] += 1

        logger.info(
            "qdrant_retrieval_telemetry mode=%s serving_path=%s sqlite_ms=%.2f qdrant_ms=%s "
            "sqlite_n=%d sqlite_code_n=%s qdrant_n=%d comp_scope=%s id_jaccard=%.3f path_jaccard=%.3f top1_agree=%s "
            "sqlite_top1=%s qdrant_top1=%s filtered=%d fallback_reason=%s error=%s",
            event.mode,
            event.serving_path,
            event.sqlite_latency_ms,
            f"{event.qdrant_latency_ms:.2f}" if event.qdrant_latency_ms is not None else "none",
            event.sqlite_count,
            event.sqlite_code_count if event.sqlite_code_count is not None else "none",
            event.qdrant_count,
            event.comparison_scope or "none",
            event.chunk_id_jaccard,
            event.file_path_jaccard,
            event.rank_agreement_top1,
            f"{event.sqlite_top1_score:.4f}" if event.sqlite_top1_score is not None else "none",
            f"{event.qdrant_top1_score:.4f}" if event.qdrant_top1_score is not None else "none",
            event.hydrated_filtered_count,
            event.fallback_reason or "none",
            event.error or "none",
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            events = list(self._events)
            sqlite_latencies = [e.sqlite_latency_ms for e in events]
            qdrant_latencies = [e.qdrant_latency_ms for e in events if e.qdrant_latency_ms is not None]
            id_jaccards = [e.chunk_id_jaccard for e in events if e.qdrant_latency_ms is not None]
            path_jaccards = [e.file_path_jaccard for e in events if e.qdrant_latency_ms is not None]
            sqlite_means = [e.sqlite_mean_score for e in events if e.sqlite_mean_score is not None]
            qdrant_means = [e.qdrant_mean_score for e in events if e.qdrant_mean_score is not None]

            return {
                "counters": dict(self._counters),
                "fallback_reasons": dict(self._fallback_reasons),
                "averages": {
                    "sqlite_latency_ms": (sum(sqlite_latencies) / len(sqlite_latencies)) if sqlite_latencies else 0.0,
                    "qdrant_latency_ms": (sum(qdrant_latencies) / len(qdrant_latencies)) if qdrant_latencies else 0.0,
                    "chunk_id_jaccard": (sum(id_jaccards) / len(id_jaccards)) if id_jaccards else 0.0,
                    "file_path_jaccard": (sum(path_jaccards) / len(path_jaccards)) if path_jaccards else 0.0,
                    "sqlite_mean_score": (sum(sqlite_means) / len(sqlite_means)) if sqlite_means else 0.0,
                    "qdrant_mean_score": (sum(qdrant_means) / len(qdrant_means)) if qdrant_means else 0.0,
                },
                "recent_events": list(events),
            }


_GLOBAL_TELEMETRY = RetrievalTelemetryRecorder()


def get_retrieval_telemetry() -> RetrievalTelemetryRecorder:
    return _GLOBAL_TELEMETRY


def reset_retrieval_telemetry() -> None:
    _GLOBAL_TELEMETRY.reset()


def get_sanitized_vector_telemetry(
    *,
    circuit_breaker_state: str = "closed",
    circuit_breaker_failure_count: int = 0,
    sync_stats: dict[str, Any] | None = None,
    recent_limit: int = 20,
) -> dict[str, Any]:
    """
    Produces a strictly allowlisted telemetry payload for HTTP diagnostics.
    Omits raw error strings, URLs, API keys, repository paths, chunk contents, and query text.
    """
    snap = _GLOBAL_TELEMETRY.snapshot()
    raw_events = snap.get("recent_events") or []
    recent_sanitized = [
        {
            "mode": str(ev.mode),
            "serving_path": str(ev.serving_path),
            "sqlite_latency_ms": round(float(ev.sqlite_latency_ms), 3),
            "qdrant_latency_ms": round(float(ev.qdrant_latency_ms), 3) if ev.qdrant_latency_ms is not None else None,
            "sqlite_count": int(ev.sqlite_count),
            "sqlite_code_count": int(ev.sqlite_code_count) if ev.sqlite_code_count is not None else None,
            "qdrant_count": int(ev.qdrant_count),
            "comparison_scope": ev.comparison_scope,
            "chunk_id_jaccard": round(float(ev.chunk_id_jaccard), 4),
            "file_path_jaccard": round(float(ev.file_path_jaccard), 4),
            "rank_agreement_top1": bool(ev.rank_agreement_top1),
            "hydrated_filtered_count": int(ev.hydrated_filtered_count),
            "fallback_reason": ev.fallback_reason,
            "has_error": bool(ev.error),
        }
        for ev in raw_events[-max(1, int(recent_limit)) :]
    ]

    sync_payload = dict(sync_stats or {})
    alert_flags = list(sync_payload.get("alert_flags") or [])
    if circuit_breaker_state == "open" and "circuit_breaker_open" not in alert_flags:
        alert_flags.append("circuit_breaker_open")
    if sync_payload:
        sync_payload["alert_flags"] = alert_flags

    return {
        "runtime": {
            "qdrant_enabled": bool(settings.QDRANT_ENABLED),
            "effective_retrieval_mode": settings.effective_qdrant_retrieval_mode,
            "collection_name": str(settings.QDRANT_COLLECTION),
            "embedding_version": str(settings.QDRANT_COLLECTION_VERSION),
            "circuit_breaker_state": str(circuit_breaker_state),
            "circuit_breaker_failure_count": int(circuit_breaker_failure_count),
        },
        "retrieval": {
            "counters": dict(snap.get("counters") or {}),
            "fallback_reasons": dict(snap.get("fallback_reasons") or {}),
            "averages": {
                k: round(float(v), 4)
                for k, v in (snap.get("averages") or {}).items()
            },
            "recent_events": recent_sanitized,
        },
        "sync": sync_payload,
    }


def _compute_comparative_metrics(
    sqlite_results: list[dict[str, Any]],
    qdrant_results: list[dict[str, Any]],
) -> dict[str, Any]:
    sqlite_ids = {int(r["id"]) for r in sqlite_results if r.get("id") is not None}
    qdrant_ids = {int(r["id"]) for r in qdrant_results if r.get("id") is not None}
    id_union = sqlite_ids | qdrant_ids
    id_inter = sqlite_ids & qdrant_ids

    sqlite_paths = {str(r["file_path"]) for r in sqlite_results if r.get("file_path")}
    qdrant_paths = {str(r["file_path"]) for r in qdrant_results if r.get("file_path")}
    path_union = sqlite_paths | qdrant_paths
    path_inter = sqlite_paths & qdrant_paths

    sqlite_scores = [float(r["relevance_score"]) for r in sqlite_results if r.get("relevance_score") is not None]
    qdrant_scores = [float(r["relevance_score"]) for r in qdrant_results if r.get("relevance_score") is not None]

    rank_agreement_top1 = False
    if sqlite_results and qdrant_results:
        s0, q0 = sqlite_results[0], qdrant_results[0]
        rank_agreement_top1 = (s0.get("id") == q0.get("id")) or (
            bool(s0.get("file_path")) and s0.get("file_path") == q0.get("file_path")
        )

    return {
        "chunk_id_overlap_count": len(id_inter),
        "chunk_id_jaccard": (len(id_inter) / len(id_union)) if id_union else 0.0,
        "file_path_overlap_count": len(path_inter),
        "file_path_jaccard": (len(path_inter) / len(path_union)) if path_union else 0.0,
        "rank_agreement_top1": rank_agreement_top1,
        "sqlite_top1_score": sqlite_scores[0] if sqlite_scores else None,
        "sqlite_mean_score": (sum(sqlite_scores) / len(sqlite_scores)) if sqlite_scores else None,
        "qdrant_top1_score": qdrant_scores[0] if qdrant_scores else None,
        "qdrant_mean_score": (sum(qdrant_scores) / len(qdrant_scores)) if qdrant_scores else None,
    }


def _deduplicate_generic(chunks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    from app.services.rag_service import deduplicate_evidence_chunks

    return deduplicate_evidence_chunks(chunks, limit)


# Bounded multi-window corroboration weight & gentle per-file crowding decay for Stage 2F.2
MULTI_WINDOW_CORROBORATION_WEIGHT = 0.03
PER_FILE_CROWDING_DECAY = 0.003


def _select_diverse_hydrated_results(
    candidates: list[tuple[float, dict[str, Any]]],
    limit: int,
) -> list[dict[str, Any]]:
    """
    Deduplicates exact spans/content hashes by `rank_score` and selects up to `limit`
    chunks with a mild per-file crowding decay so single multi-chunk files do not
    crowd out distinct relevant files across top-K results.
    """
    if not candidates or limit <= 0:
        return []

    ordered = sorted(candidates, key=lambda pair: (pair[0], pair[1]["relevance_score"]), reverse=True)

    unique_items: list[tuple[float, tuple[Any, str], dict[str, Any]]] = []
    seen_spans: set[tuple[Any, str, int, int]] = set()
    seen_hashes: set[tuple[Any, str, str]] = set()

    for rank_score, item in ordered:
        repo_id = item.get("repository_id")
        norm_fp = (item.get("file_path") or "").replace("\\", "/").strip().lstrip("/")
        span_key = (repo_id, norm_fp, item.get("start_line", 0), item.get("end_line", 0))
        if span_key in seen_spans:
            continue
        content_hash = hashlib.sha256((item.get("content") or "").strip().encode("utf-8")).hexdigest()
        content_key = (repo_id, norm_fp, content_hash)
        if content_key in seen_hashes:
            continue
        seen_spans.add(span_key)
        seen_hashes.add(content_key)
        unique_items.append((rank_score, (repo_id, norm_fp), item))

    selected: list[dict[str, Any]] = []
    file_counts: dict[tuple[Any, str], int] = {}
    remaining = unique_items

    while remaining and len(selected) < limit:
        best_idx = 0
        best_eff = -1.0
        for idx, (rank_score, fkey, _item) in enumerate(remaining):
            eff = rank_score - PER_FILE_CROWDING_DECAY * file_counts.get(fkey, 0)
            if eff > best_eff:
                best_eff = eff
                best_idx = idx
        _rs, fkey, chosen = remaining.pop(best_idx)
        file_counts[fkey] = file_counts.get(fkey, 0) + 1
        selected.append(chosen)

    return selected


class VectorRetrievalCoordinator:
    """
    Stage 2D retrieval coordinator bridging legacy SQLite FTS5/128D retrieval with
    shadow & isolated `vector_only` Qdrant MiniLM 384D retrieval.

    Security & Correctness Guarantees:
    - Defaults to `shadow` when `QDRANT_ENABLED=true` (`disabled` when `QDRANT_ENABLED=false`).
    - Strictly enforces `(repository_id, repo_generation)` and `embedding_version` pre-filters.
    - Fails closed immediately on empty `allowed_pairs` without querying Qdrant.
    - Routes queries targeting repositories with `needs_reconcile=True` cleanly back to SQLite.
    - Hydrates and revalidates `Repository.user_id`, `Repository.vector_generation`,
      `CodeChunk.chunk_hash`, `CodeChunk.source_type == 'code'`, and `embedding_version`
      in SQLite before emitting any Qdrant hit.
    - Never feeds Qdrant MiniLM cosine scores into 128D `hybrid_relevance_score()`.
    """

    def __init__(
        self,
        *,
        vector_store: VectorStoreProtocol | None = None,
        embedder: MiniLMEmbedder | None = None,
        telemetry: RetrievalTelemetryRecorder | None = None,
        embedding_version: str | None = None,
    ):
        self._vector_store = vector_store
        self._embedder = embedder
        self.telemetry = telemetry or get_retrieval_telemetry()
        self.embedding_version = (embedding_version or settings.QDRANT_COLLECTION_VERSION).strip()

    def _get_vector_store(self) -> VectorStoreProtocol:
        if self._vector_store is None:
            self._vector_store = create_vector_store()
        return self._vector_store

    def _get_embedder(self) -> MiniLMEmbedder:
        if self._embedder is None:
            self._embedder = get_minilm_embedder()
        return self._embedder

    @staticmethod
    def resolve_effective_mode(source_types: Sequence[str] | None) -> str:
        if not settings.QDRANT_ENABLED:
            return "disabled"
        mode = settings.QDRANT_RETRIEVAL_MODE
        if mode == "disabled":
            return "disabled"
        # Stage A Qdrant index stores `source_type='code'` only. Requests explicitly scoped
        # to non-code types (e.g. ['issue']) stay strictly on SQLite.
        if source_types is not None and "code" not in source_types:
            return "disabled"
        return mode

    def resolve_allowed_pairs_and_reconcile_status(
        self,
        db: Session,
        *,
        repository_id: int | None = None,
        user_id: int | None = None,
        allowed_repository_ids: Sequence[int] | None = None,
    ) -> tuple[list[tuple[int, str]], set[int]]:
        """
        Resolves authoritative `(repository_id, vector_generation)` allowlist pairs and
        checks whether any eligible repository is flagged `needs_reconcile=True`.
        """
        if allowed_repository_ids is not None and len(allowed_repository_ids) == 0:
            return [], set()

        repo_q = db.query(Repository.id, Repository.vector_generation)
        if user_id is not None:
            repo_q = repo_q.filter(Repository.user_id == user_id)
        if repository_id is not None:
            repo_q = repo_q.filter(Repository.id == repository_id)
        if allowed_repository_ids is not None:
            repo_q = repo_q.filter(Repository.id.in_(list(allowed_repository_ids)))

        repo_rows = repo_q.all()
        allowed_pairs = sorted(
            (int(r.id), str(r.vector_generation))
            for r in repo_rows
            if getattr(r, "vector_generation", None)
        )
        if not allowed_pairs:
            return [], set()

        repo_ids = [rid for rid, _gen in allowed_pairs]
        gens = [gen for _rid, gen in allowed_pairs]
        flagged_rows = (
            db.query(RepositoryReconcileFlag.repository_id)
            .filter(
                RepositoryReconcileFlag.repository_id.in_(repo_ids),
                RepositoryReconcileFlag.repo_generation.in_(gens),
                RepositoryReconcileFlag.needs_reconcile.is_(True),
            )
            .distinct()
            .all()
        )
        flagged_repo_ids = {int(r[0]) for r in flagged_rows}
        return allowed_pairs, flagged_repo_ids

    async def _query_qdrant_and_hydrate(
        self,
        db: Session,
        *,
        query: str,
        allowed_pairs: list[tuple[int, str]],
        user_id: int | None,
        limit: int,
        min_sim: float,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Executes MiniLM query encoding -> Qdrant vector search -> authoritative SQLite hydration.
        Returns `(hydrated_results, filtered_out_count)`.
        """
        if not allowed_pairs:
            return [], 0

        store = self._get_vector_store()
        if not store.enabled:
            raise VectorStoreUnavailableError("VectorStore is disabled")

        embedder = self._get_embedder()
        query_vec = await embedder.embed_query(query)

        prefetch_k = max(int(settings.QDRANT_SEARCH_PREFETCH_K), max(1, int(limit)) * 4)
        hits = await store.search(
            query_vector=query_vec,
            repo_generation_pairs=allowed_pairs,
            source_type="code",
            embedding_version=self.embedding_version,
            limit=prefetch_k,
        )
        if not hits:
            return [], 0

        pair_map = dict(allowed_pairs)
        chunk_ids: list[int] = []
        scores_by_chunk_id: dict[int, list[float]] = {}
        best_by_chunk_id: dict[int, tuple[float, dict[str, Any]]] = {}
        filtered_count = 0

        for hit in hits:
            pl = hit.payload or {}
            cid = pl.get("sqlite_chunk_id")
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < 1:
                filtered_count += 1
                continue
            # Defensive post-filter verification in case a custom/fake store ignored filters
            if pl.get("source_type") != "code":
                filtered_count += 1
                continue
            if pl.get("embedding_version") != self.embedding_version:
                filtered_count += 1
                continue
            rid = pl.get("repository_id")
            rgen = pl.get("repo_generation")
            if not isinstance(rid, int) or pair_map.get(rid) != rgen:
                filtered_count += 1
                continue

            score_f = float(hit.score)
            scores_by_chunk_id.setdefault(cid, []).append(score_f)
            if cid not in best_by_chunk_id:
                best_by_chunk_id[cid] = (score_f, pl)
                chunk_ids.append(cid)
            elif score_f > best_by_chunk_id[cid][0]:
                best_by_chunk_id[cid] = (score_f, pl)

        if not chunk_ids:
            return [], filtered_count

        hydrate_q = (
            db.query(
                CodeChunk,
                Repository.full_name,
                Repository.user_id,
                Repository.vector_generation,
            )
            .join(Repository, CodeChunk.repository_id == Repository.id)
            .filter(
                CodeChunk.id.in_(chunk_ids),
                CodeChunk.source_type == "code",
            )
        )
        if user_id is not None:
            hydrate_q = hydrate_q.filter(Repository.user_id == user_id)

        hydrated_rows = {int(chunk.id): (chunk, repo_name, row_uid, row_gen) for chunk, repo_name, row_uid, row_gen in hydrate_q.all()}

        ranked_candidates: list[tuple[float, dict[str, Any]]] = []
        for cid in sorted(best_by_chunk_id.keys(), key=lambda k: best_by_chunk_id[k][0], reverse=True):
            raw_max, pl = best_by_chunk_id[cid]
            row_tuple = hydrated_rows.get(cid)
            if row_tuple is None:
                filtered_count += 1
                continue
            chunk, repo_name, row_uid, row_gen = row_tuple

            # Authoritative SQLite ownership, generation, content hash & source_type check
            if user_id is not None and row_uid != user_id:
                filtered_count += 1
                continue
            if row_gen != pl.get("repo_generation"):
                filtered_count += 1
                continue
            if chunk.chunk_hash != pl.get("chunk_hash"):
                filtered_count += 1
                continue
            if (chunk.source_type or "code") != "code":
                filtered_count += 1
                continue

            bounded_score = round(max(0.0, min(1.0, float(raw_max))), 4)
            if bounded_score < min_sim:
                continue

            win_scores = sorted(scores_by_chunk_id[cid], reverse=True)
            corr_bonus = (
                MULTI_WINDOW_CORROBORATION_WEIGHT * max(0.0, win_scores[1] - min_sim)
                if len(win_scores) > 1
                else 0.0
            )
            rank_score = max(0.0, min(1.0, float(raw_max) + corr_bonus))

            ranked_candidates.append(
                (
                    rank_score,
                    {
                        "id": chunk.id,
                        "repository_id": chunk.repository_id,
                        "repository_name": repo_name,
                        "file_path": chunk.file_path,
                        "source_type": chunk.source_type or "code",
                        "document_id": chunk.document_id,
                        "source_url": chunk.source_url,
                        "language": chunk.language or "text",
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "content": chunk.content,
                        "relevance_score": bounded_score,
                        "metadata": chunk.chunk_metadata or {},
                    },
                )
            )

        return _select_diverse_hydrated_results(ranked_candidates, limit), filtered_count

    async def execute_retrieval(
        self,
        db: Session,
        *,
        query: str,
        repository_id: int | None,
        user_id: int | None,
        allowed_repository_ids: Sequence[int] | None,
        limit: int,
        min_sim: float,
        source_types: Sequence[str] | None,
        sqlite_executor: Callable[[], Awaitable[list[dict[str, Any]]]],
        sqlite_code_comparator: Callable[[], Awaitable[list[dict[str, Any]]]] | None = None,
    ) -> list[dict[str, Any]]:
        mode = self.resolve_effective_mode(source_types)

        if mode == "disabled":
            t0 = time.perf_counter()
            sqlite_res = await sqlite_executor()
            sqlite_ms = (time.perf_counter() - t0) * 1000.0
            scores = [float(r["relevance_score"]) for r in sqlite_res if r.get("relevance_score") is not None]
            self.telemetry.record(
                RetrievalTelemetryEvent(
                    mode="disabled",
                    serving_path="sqlite",
                    sqlite_latency_ms=sqlite_ms,
                    sqlite_count=len(sqlite_res),
                    sqlite_top1_score=scores[0] if scores else None,
                    sqlite_mean_score=(sum(scores) / len(scores)) if scores else None,
                )
            )
            return sqlite_res

        allowed_pairs, flagged_repo_ids = self.resolve_allowed_pairs_and_reconcile_status(
            db,
            repository_id=repository_id,
            user_id=user_id,
            allowed_repository_ids=allowed_repository_ids,
        )

        # Fail closed when allowlist is empty
        if not allowed_pairs:
            self.telemetry.record(
                RetrievalTelemetryEvent(
                    mode=mode,
                    serving_path="fail_closed_empty",
                    sqlite_latency_ms=0.0,
                    fallback_reason="empty_allowed_pairs",
                )
            )
            return []

        # SQLite fallback when any scoped repository is flagged `needs_reconcile=True`
        if flagged_repo_ids:
            t0 = time.perf_counter()
            sqlite_res = await sqlite_executor()
            sqlite_ms = (time.perf_counter() - t0) * 1000.0
            scores = [float(r["relevance_score"]) for r in sqlite_res if r.get("relevance_score") is not None]
            self.telemetry.record(
                RetrievalTelemetryEvent(
                    mode=mode,
                    serving_path="sqlite_fallback",
                    sqlite_latency_ms=sqlite_ms,
                    sqlite_count=len(sqlite_res),
                    sqlite_top1_score=scores[0] if scores else None,
                    sqlite_mean_score=(sum(scores) / len(scores)) if scores else None,
                    fallback_reason="needs_reconcile",
                )
            )
            return sqlite_res

        if mode == "vector_only":
            qt0 = time.perf_counter()
            try:
                qdrant_res, filtered_cnt = await self._query_qdrant_and_hydrate(
                    db,
                    query=query,
                    allowed_pairs=allowed_pairs,
                    user_id=user_id,
                    limit=limit,
                    min_sim=min_sim,
                )
                qdrant_ms = (time.perf_counter() - qt0) * 1000.0
                qscores = [float(r["relevance_score"]) for r in qdrant_res if r.get("relevance_score") is not None]
                self.telemetry.record(
                    RetrievalTelemetryEvent(
                        mode="vector_only",
                        serving_path="qdrant_vector_only",
                        sqlite_latency_ms=0.0,
                        qdrant_latency_ms=qdrant_ms,
                        qdrant_count=len(qdrant_res),
                        qdrant_top1_score=qscores[0] if qscores else None,
                        qdrant_mean_score=(sum(qscores) / len(qscores)) if qscores else None,
                        hydrated_filtered_count=filtered_cnt,
                    )
                )
                return qdrant_res
            except (VectorStoreUnavailableError, MiniLMEmbedderUnavailableError, asyncio.TimeoutError, Exception) as exc:
                qdrant_ms = (time.perf_counter() - qt0) * 1000.0
                logger.warning("Qdrant vector_only retrieval failed; falling back to SQLite: %s", exc)
                t0 = time.perf_counter()
                sqlite_res = await sqlite_executor()
                sqlite_ms = (time.perf_counter() - t0) * 1000.0
                scores = [float(r["relevance_score"]) for r in sqlite_res if r.get("relevance_score") is not None]
                self.telemetry.record(
                    RetrievalTelemetryEvent(
                        mode="vector_only",
                        serving_path="sqlite_fallback",
                        sqlite_latency_ms=sqlite_ms,
                        qdrant_latency_ms=qdrant_ms,
                        sqlite_count=len(sqlite_res),
                        sqlite_top1_score=scores[0] if scores else None,
                        sqlite_mean_score=(sum(scores) / len(scores)) if scores else None,
                        fallback_reason=exc.__class__.__name__,
                        error=redact_qdrant_secrets(str(exc), getattr(settings, "QDRANT_API_KEY", None))[:300],
                    )
                )
                return sqlite_res

        # Default active mode ("shadow"): SQLite remains 100% authoritative!
        t0 = time.perf_counter()
        sqlite_res = await sqlite_executor()
        sqlite_ms = (time.perf_counter() - t0) * 1000.0

        qt0 = time.perf_counter()
        qdrant_res: list[dict[str, Any]] = []
        filtered_cnt = 0
        shadow_err: str | None = None
        shadow_reason: str | None = None
        try:
            qdrant_res, filtered_cnt = await asyncio.wait_for(
                self._query_qdrant_and_hydrate(
                    db,
                    query=query,
                    allowed_pairs=allowed_pairs,
                    user_id=user_id,
                    limit=limit,
                    min_sim=min_sim,
                ),
                timeout=max(0.1, float(settings.QDRANT_SHADOW_TIMEOUT_SECONDS)),
            )
            qdrant_ms: float | None = (time.perf_counter() - qt0) * 1000.0
        except asyncio.TimeoutError:
            qdrant_ms = (time.perf_counter() - qt0) * 1000.0
            shadow_reason = "shadow_timeout"
            shadow_err = f"Shadow Qdrant query timed out after {settings.QDRANT_SHADOW_TIMEOUT_SECONDS}s"
            logger.warning(shadow_err)
        except Exception as exc:
            qdrant_ms = (time.perf_counter() - qt0) * 1000.0
            shadow_reason = exc.__class__.__name__
            shadow_err = redact_qdrant_secrets(str(exc), getattr(settings, "QDRANT_API_KEY", None))[:300]
            logger.warning("Shadow Qdrant retrieval error (SQLite authoritative unaffected): %s", shadow_err)

        # Compare Qdrant ('code') fairly against a code-scoped SQLite candidate set when possible.
        if source_types is not None and set(source_types) == {"code"}:
            sqlite_code_subset = list(sqlite_res)
            comparison_scope = "code_scoped"
        elif sqlite_code_comparator is not None:
            try:
                sqlite_code_subset = await asyncio.wait_for(
                    sqlite_code_comparator(),
                    timeout=max(0.1, float(settings.QDRANT_SHADOW_TIMEOUT_SECONDS)),
                )
                comparison_scope = "code_scoped"
            except Exception as exc:
                logger.warning("Code-scoped SQLite shadow comparator failed; falling back to result subset: %s", exc)
                sqlite_code_subset = [r for r in sqlite_res if (r.get("source_type") or "code") == "code"]
                comparison_scope = "code_subset_fallback"
        else:
            sqlite_code_subset = [r for r in sqlite_res if (r.get("source_type") or "code") == "code"]
            comparison_scope = "code_subset_fallback"

        comp = _compute_comparative_metrics(sqlite_code_subset, qdrant_res)
        self.telemetry.record(
            RetrievalTelemetryEvent(
                mode="shadow",
                serving_path="sqlite",
                sqlite_latency_ms=sqlite_ms,
                qdrant_latency_ms=qdrant_ms,
                sqlite_count=len(sqlite_res),
                sqlite_code_count=len(sqlite_code_subset),
                comparison_scope=comparison_scope,
                qdrant_count=len(qdrant_res),
                chunk_id_overlap_count=comp["chunk_id_overlap_count"],
                chunk_id_jaccard=comp["chunk_id_jaccard"],
                file_path_overlap_count=comp["file_path_overlap_count"],
                file_path_jaccard=comp["file_path_jaccard"],
                rank_agreement_top1=comp["rank_agreement_top1"],
                sqlite_top1_score=comp["sqlite_top1_score"],
                sqlite_mean_score=comp["sqlite_mean_score"],
                qdrant_top1_score=comp["qdrant_top1_score"],
                qdrant_mean_score=comp["qdrant_mean_score"],
                hydrated_filtered_count=filtered_cnt,
                fallback_reason=shadow_reason,
                error=shadow_err,
            )
        )
        return sqlite_res
