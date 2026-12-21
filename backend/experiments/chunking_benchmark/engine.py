"""
Expanded Benchmark Execution Engine for RepoMind Chunking Experiment.

Fair Comparison & Rigor Protocol:
- Corpus: Identical 16 source files across all strategies.
- Embedding Model: Identical HybridEmbeddingProvider (128-d deterministic feature hashing).
- Scoring: Identical hybrid_relevance_score formula and Top-K (5).
- Metric Inflation Prevention: Deduplicates retrieved results by target location. Multiple
  overlapping chunks matching the same target identifier/location do NOT inflate Precision@5.
- Timing Repeatability: Warm-up pass separated from 10 measured repetitions. Computes
  median, min, max, and standard deviation for indexing, embedding, and retrieval times.
- Fresh Embedding Generation: Embedding times reflect fresh, un-cached vector computations.
- Independent Ground Truth: 42 positive queries across 7 domains + 20 negative controls.
"""

from dataclasses import asdict, dataclass, field
import json
import logging
import statistics
import time
from typing import Any

from app.services.embedding_service import EmbeddingService, HybridEmbeddingProvider
from experiments.chunking_benchmark.dataset import BenchmarkQuery, GroundTruthTarget
from experiments.chunking_benchmark.strategies import BaseChunker, BenchmarkChunk

logger = logging.getLogger(__name__)


@dataclass
class TimingStats:
    median: float = 0.0
    min: float = 0.0
    max: float = 0.0
    stdev: float = 0.0
    raw_runs: list[float] = field(default_factory=list)


@dataclass
class StrategyMetrics:
    strategy_name: str
    chunk_count: int = 0
    avg_chunk_size_chars: float = 0.0
    min_chunk_size_chars: int = 0
    max_chunk_size_chars: int = 0
    avg_tokens: float = 0.0
    avg_overlap_chars: float = 0.0
    total_storage_bytes: int = 0

    # Multi-run performance distributions (10 measured repetitions)
    indexing_time: TimingStats = field(default_factory=TimingStats)
    embedding_time: TimingStats = field(default_factory=TimingStats)
    retrieval_latency: TimingStats = field(default_factory=TimingStats)

    # Retrieval Quality (Deterministic over corpus & queries)
    recall_at_5: float = 0.0
    precision_at_5: float = 0.0
    mrr: float = 0.0
    negative_control_max_score: float = 0.0
    negative_control_avg_score: float = 0.0
    category_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    recorded_limitations: list[str] = field(default_factory=list)
    query_details: list[dict[str, Any]] = field(default_factory=list)


class BenchmarkEngine:
    """Executes fair, repeatable retrieval benchmarking across chunking strategies."""

    def __init__(self, top_k: int = 5, min_score_threshold: float = 0.12):
        self.top_k = top_k
        self.min_score_threshold = min_score_threshold
        self.embedding_provider = HybridEmbeddingProvider(dim=128)

    def calculate_overlap(self, chunks: list[BenchmarkChunk]) -> float:
        """Measures average character overlap between adjacent chunks of the same file."""
        if len(chunks) <= 1:
            return 0.0

        by_file: dict[str, list[BenchmarkChunk]] = {}
        for c in chunks:
            by_file.setdefault(c.file_path, []).append(c)

        total_overlap = 0
        overlap_pairs = 0

        for f_path, file_chunks in by_file.items():
            if len(file_chunks) <= 1:
                continue
            for i in range(len(file_chunks) - 1):
                c1 = file_chunks[i]
                c2 = file_chunks[i + 1]
                s1 = c1.content.rstrip()
                s2 = c2.content.lstrip()
                max_check = min(len(s1), len(s2), 400)
                matched = 0
                for k in range(max_check, 3, -1):
                    if s1.endswith(s2[:k]):
                        matched = k
                        break
                total_overlap += matched
                overlap_pairs += 1

        return round(total_overlap / max(1, overlap_pairs), 2)

    def _compute_stats(self, values: list[float]) -> TimingStats:
        if not values:
            return TimingStats()
        med = statistics.median(values)
        mn = min(values)
        mx = max(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        return TimingStats(
            median=round(med, 2),
            min=round(mn, 2),
            max=round(mx, 2),
            stdev=round(sd, 2),
            raw_runs=[round(v, 2) for v in values],
        )

    def run_strategy(
        self,
        strategy: BaseChunker,
        corpus: dict[str, str],
        queries: list[BenchmarkQuery],
        repetitions: int = 10,
        warmup_runs: int = 1,
    ) -> StrategyMetrics:
        """
        Runs an isolated benchmark evaluation for a single chunking strategy.
        Executes warm-up pass, then repetitions measured passes to calculate
        median and variability statistics.
        """
        metrics = StrategyMetrics(strategy_name=strategy.name)
        metrics.recorded_limitations = list(strategy.limitations)

        # -------------------------------------------------------------
        # 1. Warm-Up Pass (Unmeasured, primes interpreter & allocations)
        # -------------------------------------------------------------
        for _ in range(warmup_runs):
            warm_chunks = []
            for file_path, content in corpus.items():
                warm_chunks.extend(strategy.chunk(file_path=file_path, content=content))
            for c in warm_chunks:
                _ = self.embedding_provider.embed_text(c.content)

        # -------------------------------------------------------------
        # 2. Multi-Run Timing Measurement Passes (10 repetitions)
        # -------------------------------------------------------------
        indexing_times: list[float] = []
        embedding_times: list[float] = []
        retrieval_latencies: list[float] = []

        # Reference chunks collected for storage and evaluation metrics
        reference_chunks: list[BenchmarkChunk] = []

        for run_idx in range(repetitions):
            # A. Fresh Indexing / Chunking Pass
            t_idx_0 = time.perf_counter()
            current_chunks: list[BenchmarkChunk] = []
            for file_path, content in corpus.items():
                current_chunks.extend(strategy.chunk(file_path=file_path, content=content))
            t_idx_1 = time.perf_counter()
            indexing_times.append((t_idx_1 - t_idx_0) * 1000.0)

            # B. Fresh Embedding Generation Pass (No vector caching)
            t_emb_0 = time.perf_counter()
            for c in current_chunks:
                c.embedding = self.embedding_provider.embed_text(c.content)
            t_emb_1 = time.perf_counter()
            embedding_times.append((t_emb_1 - t_emb_0) * 1000.0)

            # C. Retrieval Latency Pass over all queries
            run_query_latencies: list[float] = []
            for q in queries:
                t_q0 = time.perf_counter()
                q_emb = self.embedding_provider.embed_text(q.query_text)
                scored = []
                for c in current_chunks:
                    score = EmbeddingService.hybrid_relevance_score(
                        query=q.query_text,
                        query_embedding=q_emb,
                        content=c.content,
                        content_embedding=c.embedding,
                        file_path=c.file_path,
                    )
                    if score >= self.min_score_threshold:
                        scored.append((score, c))
                scored.sort(key=lambda x: x[0], reverse=True)
                _ = scored[: self.top_k]
                t_q1 = time.perf_counter()
                run_query_latencies.append((t_q1 - t_q0) * 1000.0)

            avg_latency_this_run = sum(run_query_latencies) / len(run_query_latencies)
            retrieval_latencies.append(avg_latency_this_run)

            if run_idx == 0:
                reference_chunks = current_chunks

        # Store timing distributions
        metrics.indexing_time = self._compute_stats(indexing_times)
        metrics.embedding_time = self._compute_stats(embedding_times)
        metrics.retrieval_latency = self._compute_stats(retrieval_latencies)

        # -------------------------------------------------------------
        # 3. Structural & Storage Metrics (from reference chunks)
        # -------------------------------------------------------------
        metrics.chunk_count = len(reference_chunks)
        if not reference_chunks:
            return metrics

        sizes = [c.char_size for c in reference_chunks]
        tokens = [c.token_count for c in reference_chunks]
        metrics.avg_chunk_size_chars = round(sum(sizes) / len(sizes), 2)
        metrics.min_chunk_size_chars = min(sizes)
        metrics.max_chunk_size_chars = max(sizes)
        metrics.avg_tokens = round(sum(tokens) / len(tokens), 2)
        metrics.avg_overlap_chars = self.calculate_overlap(reference_chunks)

        storage_bytes = 0
        for c in reference_chunks:
            storage_bytes += len(c.content.encode("utf-8"))
            if c.embedding:
                storage_bytes += len(json.dumps(c.embedding).encode("utf-8"))
        metrics.total_storage_bytes = storage_bytes

        # -------------------------------------------------------------
        # 4. Retrieval Quality Evaluation with Target Deduplication
        # -------------------------------------------------------------
        positive_queries = [q for q in queries if q.has_ground_truth]
        negative_queries = [q for q in queries if not q.has_ground_truth]

        reciprocal_ranks: list[float] = []
        hits_at_5 = 0
        precision_scores: list[float] = []

        category_stats: dict[str, dict[str, Any]] = {}
        for q in positive_queries:
            category_stats.setdefault(q.category, {"hits": 0, "total": 0, "rr_sum": 0.0, "prec_sum": 0.0})

        neg_scores: list[float] = []

        for q in queries:
            q_emb = self.embedding_provider.embed_text(q.query_text)
            scored_candidates: list[tuple[float, BenchmarkChunk]] = []
            for c in reference_chunks:
                score = EmbeddingService.hybrid_relevance_score(
                    query=q.query_text,
                    query_embedding=q_emb,
                    content=c.content,
                    content_embedding=c.embedding,
                    file_path=c.file_path,
                )
                if score >= self.min_score_threshold:
                    scored_candidates.append((score, c))

            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            top_retrieved = scored_candidates[: self.top_k]

            if q.has_ground_truth:
                category_stats[q.category]["total"] += 1
                query_hit = False
                first_rank = 0
                matched_target_ids: set[str] = set()

                for rank_idx, (score, chunk) in enumerate(top_retrieved, start=1):
                    matched_target = q.match_target(
                        retrieved_file=chunk.file_path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        content=chunk.content,
                    )
                    if matched_target:
                        if not query_hit:
                            query_hit = True
                            first_rank = rank_idx

                        # ANTI-INFLATION DEDUPLICATION RULE:
                        # Only count this chunk if it matches a target NOT yet matched by a previous chunk.
                        # Multiple overlapping chunks from the same source location count as 1 target hit.
                        if matched_target.target_id not in matched_target_ids:
                            matched_target_ids.add(matched_target.target_id)

                if query_hit:
                    hits_at_5 += 1
                    category_stats[q.category]["hits"] += 1
                    rr = 1.0 / first_rank
                    reciprocal_ranks.append(rr)
                    category_stats[q.category]["rr_sum"] += rr
                else:
                    reciprocal_ranks.append(0.0)

                # Precision@5 is unique targets found / K (deduplicated)
                prec = len(matched_target_ids) / self.top_k
                precision_scores.append(prec)
                category_stats[q.category]["prec_sum"] += prec

                metrics.query_details.append({
                    "query_id": q.query_id,
                    "category": q.category,
                    "query_text": q.query_text,
                    "hit": query_hit,
                    "rank": first_rank if query_hit else None,
                    "precision_at_5": prec,
                    "top_match_score": top_retrieved[0][0] if top_retrieved else 0.0,
                    "top_file": top_retrieved[0][1].file_path if top_retrieved else None,
                    "top_lines": f"{top_retrieved[0][1].start_line}-{top_retrieved[0][1].end_line}" if top_retrieved else None,
                })
            else:
                top_score = top_retrieved[0][0] if top_retrieved else 0.0
                neg_scores.append(top_score)
                metrics.query_details.append({
                    "query_id": q.query_id,
                    "category": "Negative Control",
                    "query_text": q.query_text,
                    "has_ground_truth": False,
                    "max_retrieved_score": round(top_score, 4),
                    "negative_control_reason": q.negative_control_reason,
                    "top_retrieved_file": top_retrieved[0][1].file_path if top_retrieved else None,
                    "top_retrieved_lines": f"{top_retrieved[0][1].start_line}-{top_retrieved[0][1].end_line}" if top_retrieved else None,
                })

        if positive_queries:
            metrics.recall_at_5 = round(hits_at_5 / len(positive_queries), 4)
            metrics.precision_at_5 = round(sum(precision_scores) / len(positive_queries), 4)
            metrics.mrr = round(sum(reciprocal_ranks) / len(positive_queries), 4)

        if neg_scores:
            metrics.negative_control_max_score = round(max(neg_scores), 4)
            metrics.negative_control_avg_score = round(sum(neg_scores) / len(neg_scores), 4)

        for cat, stats in category_stats.items():
            tot = stats["total"]
            metrics.category_scores[cat] = {
                "recall_at_5": round(stats["hits"] / tot, 4) if tot > 0 else 0.0,
                "precision_at_5": round(stats["prec_sum"] / tot, 4) if tot > 0 else 0.0,
                "mrr": round(stats["rr_sum"] / tot, 4) if tot > 0 else 0.0,
                "total_queries": tot,
            }

        return metrics
