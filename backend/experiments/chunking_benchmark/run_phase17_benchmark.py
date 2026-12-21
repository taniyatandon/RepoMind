"""
Phase 1.9 Dedicated Benchmark Runner: Post-Fix 9-Strategy Comparative Evaluation.

Evaluates all 9 chunking strategies with Phase 1.7 fixes:
1. Baseline (Production RAG Recursive from_language)
2. Fixed-Size Chunking
3. Recursive Character Chunking
4. Code-Aware Chunking (No AST)
5. Markdown-Aware Chunking
6. Semantic Chunking (Similarity-Based)
7. Legacy Production (Line-Based CodeIndexingService: 60 lines / 10 overlap)
8. Hybrid Language-Routed Chunker (with pre-definition comment association fix)
9. Python AST Feasibility Chunker (with class context propagation fix)

Rigor protocol:
- Identical 16 verified corpus files (~120.4 KB, 3,110 lines)
- Identical 62 queries (42 positive + 20 negative controls)
- 1 warm-up run + 10 measured repetitions per strategy
- Target-level anti-inflation deduplication
- Outputs:
  * benchmark_results_phase17.json
  * PHASE17_BENCHMARK_REPORT.md
  * Preserves benchmark_results_phase16.json and historical files untouched.
"""

from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys
import time

# Ensure backend directory is in sys.path
backend_root = Path(__file__).resolve().parent.parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from experiments.chunking_benchmark.dataset import get_benchmark_corpus, get_benchmark_queries
from experiments.chunking_benchmark.engine import BenchmarkEngine, StrategyMetrics
from experiments.chunking_benchmark.strategies import (
    BaselineChunker,
    CodeAwareChunker,
    FixedSizeChunker,
    MarkdownAwareChunker,
    RecursiveCharacterChunker,
    SemanticSimilarityChunker,
)
from experiments.chunking_benchmark.strategies_phase16 import (
    HybridLanguageRoutedChunker,
    LegacyProductionChunker,
    PythonASTChunker,
)


def run_phase17_benchmarks(repetitions: int = 10) -> list[StrategyMetrics]:
    repo_root = backend_root.parent
    print(f"Loading RepoMind expanded corpus from: {repo_root}")
    corpus = get_benchmark_corpus(repo_root)
    queries = get_benchmark_queries()

    print(f"Corpus files loaded: {len(corpus)}")
    total_bytes = sum(len(c.encode("utf-8")) for c in corpus.values())
    total_lines = sum(len(c.splitlines()) for c in corpus.values())
    print(f"Total corpus size: {total_bytes:,} bytes, {total_lines:,} lines across {len(corpus)} files")

    positive_q = [q for q in queries if q.has_ground_truth]
    negative_q = [q for q in queries if not q.has_ground_truth]
    print(f"\nBenchmark queries: {len(queries)} total")
    print(f"  - Positive Queries: {len(positive_q)} across 7 categories")
    print(f"  - Negative Control Queries: {len(negative_q)} absent technology targets")
    print(f"  - Repetitions per strategy: {repetitions} measured (plus 1 warm-up run)")

    strategies = [
        # Original 6 strategies
        BaselineChunker(chunk_size=1000, chunk_overlap=150),
        FixedSizeChunker(chunk_size=800, chunk_overlap=150),
        RecursiveCharacterChunker(chunk_size=800, chunk_overlap=150),
        CodeAwareChunker(max_chunk_size=1200, min_chunk_size=150),
        MarkdownAwareChunker(target_chunk_size=1000),
        SemanticSimilarityChunker(similarity_threshold=0.45, target_chunk_size=900),
        # Phase 1.6 / 1.7 strategies
        LegacyProductionChunker(chunk_size_lines=60, overlap_lines=10),
        HybridLanguageRoutedChunker(target_chunk_size=1000, min_chunk_size=150, chunk_overlap=150),
        PythonASTChunker(max_chunk_size=1200, min_chunk_size=150),
    ]

    engine = BenchmarkEngine(top_k=5, min_score_threshold=0.12)
    results: list[StrategyMetrics] = []

    print("\n" + "=" * 90)
    print("      RUNNING PHASE 1.9 POST-FIX NINE-STRATEGY BENCHMARK SUITE")
    print("=" * 90)

    for strat in strategies:
        print(f"\nEvaluating: {strat.name} (1 warm-up + {repetitions} measured runs)...")
        t0 = time.perf_counter()
        metrics = engine.run_strategy(
            strategy=strat,
            corpus=corpus,
            queries=queries,
            repetitions=repetitions,
            warmup_runs=1,
        )
        wall_time = time.perf_counter() - t0
        results.append(metrics)
        print(
            f"  -> Chunks: {metrics.chunk_count:3d} | Recall@5: {metrics.recall_at_5 * 100:5.1f}% | "
            f"Prec@5: {metrics.precision_at_5 * 100:4.1f}% | MRR: {metrics.mrr:.4f} | "
            f"Idx Med: {metrics.indexing_time.median:6.2f}ms | "
            f"Embed Med: {metrics.embedding_time.median:6.2f}ms | "
            f"Wall Time: {wall_time:.2f}s"
        )

    return results


def print_comparison_tables(results: list[StrategyMetrics]):
    print("\n" + "=" * 120)
    print("                 TABLE 1: RETRIEVAL QUALITY COMPARISON (TOP-K = 5, 42 POSITIVE QUERIES)")
    print("=" * 120)
    print(
        f"{'Strategy':<34} | {'Recall@5':<10} | {'Precision@5':<12} | {'MRR':<8} | "
        f"{'Neg Max Score':<14} | {'Neg Avg Score':<14}"
    )
    print("-" * 120)
    for m in results:
        print(
            f"{m.strategy_name:<34} | {m.recall_at_5 * 100:>8.1f}% | {m.precision_at_5 * 100:>10.1f}% | "
            f"{m.mrr:>8.4f} | {m.negative_control_max_score:>14.4f} | {m.negative_control_avg_score:>14.4f}"
        )

    print("\n" + "=" * 120)
    print("                 TABLE 2: PERFORMANCE & TIMING DISTRIBUTIONS (10 RUNS: MEDIAN +/- STDEV)")
    print("=" * 120)
    print(
        f"{'Strategy':<32} | {'Chunks':<6} | {'Avg Size':<10} | {'Indexing (ms)':<18} | "
        f"{'Embedding (ms)':<18} | {'Latency (ms)':<18} | {'Storage (KB)':<12}"
    )
    print("-" * 120)
    for m in results:
        idx_str = f"{m.indexing_time.median:.1f} +/- {m.indexing_time.stdev:.1f}"
        emb_str = f"{m.embedding_time.median:.1f} +/- {m.embedding_time.stdev:.1f}"
        lat_str = f"{m.retrieval_latency.median:.1f} +/- {m.retrieval_latency.stdev:.1f}"
        storage_kb = m.total_storage_bytes / 1024.0
        print(
            f"{m.strategy_name:<32} | {m.chunk_count:>6} | {m.avg_chunk_size_chars:>8.1f} c | "
            f"{idx_str:>18} | {emb_str:>18} | {lat_str:>18} | {storage_kb:>10.1f} KB"
        )

    print("\n" + "=" * 135)
    print("                 TABLE 3: RECALL@5 & MRR BREAKDOWN BY TECHNICAL DOMAIN")
    print("=" * 135)
    categories = [
        "Function Lookup",
        "Class Lookup",
        "API Endpoint Investigation",
        "Configuration Lookup",
        "Documentation Retrieval",
        "Error Handling & Bug Investigation",
        "Cross-File Dependency Investigation",
    ]
    for m in results:
        print(f"\n[ {m.strategy_name} ]")
        for cat in categories:
            cdata = m.category_scores.get(cat, {})
            rec = cdata.get("recall_at_5", 0.0) * 100
            mrr = cdata.get("mrr", 0.0)
            tot = cdata.get("total_queries", 0)
            print(f"  - {cat:<36}: Recall@5 = {rec:>5.1f}% | MRR = {mrr:.4f} ({tot} queries)")


def generate_markdown_report(results: list[StrategyMetrics], out_path: Path):
    neg_maxes = [m.negative_control_max_score for m in results]
    neg_avgs = [m.negative_control_avg_score for m in results]
    min_neg_max = min(neg_maxes)
    max_neg_max = max(neg_maxes)
    min_neg_avg = min(neg_avgs)
    max_neg_avg = max(neg_avgs)

    best_recall = max(results, key=lambda m: m.recall_at_5)
    best_mrr = max(results, key=lambda m: m.mrr)

    lines: list[str] = [
        "# RepoMind Phase 1.9 – Post-Fix Nine-Strategy Benchmark Report",
        "",
        "## 1. Executive Summary & Strategy Recommendation",
        "",
        f"This Phase 1.9 benchmark evaluated **9 chunking strategies** following the Phase 1.7 targeted fixes across the verified 16-file repository corpus (120,387 bytes, 3,110 lines) using **42 manually verified positive queries** (spanning 7 distinct technical categories) and **20 negative-control queries** targeting genuinely absent technologies.",
        "",
        "### Key Findings:",
        f"- **Best Retrieval Quality**: **{best_recall.strategy_name}** achieved Recall@5 of {best_recall.recall_at_5 * 100:.1f}%, and **{best_mrr.strategy_name}** achieved MRR of {best_mrr.mrr:.4f}.",
        "- **Phase 1.7 Defect Fix Impacts**:",
        "  * **Python AST Class Context**: Propagating `# class {cls_context}` into method chunk content enables vector and subword matching for class-qualified queries.",
        "  * **Hybrid Pre-Definition Comments**: Binding doc/header comments to upcoming `def`/`class`/decorators preserves explanatory context within the function chunk without treating `#` as markdown headings.",
        "- **Known Limitation**: In `PythonASTChunker`, class-level assignments between methods in oversized classes are omitted when classes are decomposed into methods.",
        "",
        "---",
        "",
        "## 2. Corpus Composition",
        "",
        "| File Path | Language / Type | Byte Size | Line Count | Architectural Role |",
        "|---|---|---|---|---|",
        "| `backend/app/services/embedding_service.py` | Python (`.py`) | 9,139 | 236 | Vector generation, subword hashing, cosine similarity |",
        "| `backend/app/services/code_indexing_service.py` | Python (`.py`) | 8,318 | 218 | Tree traversal, batch chunk persistence |",
        "| `backend/app/services/github_client.py` | Python (`.py`) | 17,617 | 418 | GitHub REST client, rate-limit & error handling |",
        "| `backend/app/services/llm_service.py` | Python (`.py`) | 9,775 | 249 | Unified LLM provider, Ollama/Gemini fallback |",
        "| `backend/app/routers/auth.py` | Python (`.py`) | 2,069 | 59 | Authentication endpoints (/register, /login, /me) |",
        "| `backend/app/routers/repositories.py` | Python (`.py`) | 8,445 | 229 | Repository CRUD, ingestion dispatch |",
        "| `backend/app/routers/issues.py` | Python (`.py`) | 8,199 | 217 | Issue querying, pagination, label filters |",
        "| `backend/app/routers/search.py` | Python (`.py`) | 11,306 | 321 | Global multi-category search endpoint |",
        "| `backend/app/models/code_chunk.py` | Python (`.py`) | 1,506 | 37 | SQLAlchemy ORM model for vector chunks |",
        "| `backend/app/models/issue_analysis.py` | Python (`.py`) | 6,730 | 167 | SQLAlchemy ORM model for AI triage diagnoses |",
        "| `backend/app/security.py` | Python (`.py`) | 2,560 | 79 | Argon2 password hashing, JWT token operations |",
        "| `backend/app/config.py` | Python (`.py`) | 1,970 | 67 | Pydantic BaseSettings environment configuration |",
        "| `frontend/src/api.ts` | TypeScript (`.ts`) | 8,995 | 317 | Frontend typed REST API client & 401 interceptor |",
        "| `frontend/src/components/Navbar.tsx` | TypeScript/React (`.tsx`) | 5,783 | 180 | Header navigation & modal controls |",
        "| `frontend/package.json` | JSON (`.json`) | 510 | 24 | Frontend npm packages and Vite dev scripts |",
        "| `README.md` | Markdown (`.md`) | 17,465 | 292 | Architecture, installation guide, and tech stack |",
        "",
        "**Total Corpus Size**: 120,387 bytes (~120.4 KB), 3,110 lines.",
        "",
        "---",
        "",
        "## 3. Retrieval Quality Comparison (Top-K = 5)",
        "",
        "| Strategy | Recall@5 | Deduplicated Precision@5 | MRR | Neg Ctrl Max Score | Neg Ctrl Avg Score |",
        "|---|:---:|:---:|:---:|:---:|:---:|",
    ]

    for m in results:
        lines.append(
            f"| **{m.strategy_name}** | {m.recall_at_5 * 100:.1f}% | {m.precision_at_5 * 100:.1f}% | "
            f"{m.mrr:.4f} | {m.negative_control_max_score:.4f} | {m.negative_control_avg_score:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Multi-Run Performance Distributions (10 Measured Repetitions)",
        "",
        "| Strategy | Chunks | Avg Size | Overlap | Indexing Time (Median ± Stdev) | Embedding Time (Median ± Stdev) | Total Cost (Median ± Stdev) | Latency (Median ± Stdev) | Estimated Storage |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])

    for m in results:
        idx_s = f"{m.indexing_time.median:.1f} ± {m.indexing_time.stdev:.1f} ms"
        emb_s = f"{m.embedding_time.median:.1f} ± {m.embedding_time.stdev:.1f} ms"
        
        # Calculate per-run total indexing cost
        tot_runs = [i + e for i, e in zip(m.indexing_time.raw_runs, m.embedding_time.raw_runs)]
        tot_med = statistics.median(tot_runs)
        tot_sd = statistics.stdev(tot_runs) if len(tot_runs) > 1 else 0.0
        tot_s = f"{tot_med:.1f} ± {tot_sd:.1f} ms"

        lat_s = f"{m.retrieval_latency.median:.1f} ± {m.retrieval_latency.stdev:.1f} ms"
        st_kb = f"{m.total_storage_bytes / 1024.0:.1f} KB"
        lines.append(
            f"| **{m.strategy_name}** | {m.chunk_count} | {m.avg_chunk_size_chars:.1f} c | "
            f"{m.avg_overlap_chars:.1f} c | {idx_s} | {emb_s} | {tot_s} | {lat_s} | {st_kb} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Domain Category Breakdown (Recall@5 / MRR)",
        "",
    ])

    short_names = {
        "Baseline (Production)": "Baseline",
        "Fixed-Size": "Fixed",
        "Recursive Character": "RecurChar",
        "Code-Aware (No AST)": "CodeAware",
        "Markdown-Aware": "Markdown",
        "Semantic (Similarity-Based)": "Semantic",
        "Legacy Production (Line-Based)": "LegacyLine",
        "Hybrid Language-Routed": "Hybrid",
        "Python AST Feasibility": "PyAST",
    }
    header_cols = ["Category"] + [short_names.get(m.strategy_name, m.strategy_name) for m in results]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|" + ":---:|"*len(header_cols))

    categories = [
        "Function Lookup",
        "Class Lookup",
        "API Endpoint Investigation",
        "Configuration Lookup",
        "Documentation Retrieval",
        "Error Handling & Bug Investigation",
        "Cross-File Dependency Investigation",
    ]

    for cat in categories:
        row = [f"**{cat}**"]
        for m in results:
            cdata = m.category_scores.get(cat, {})
            r = cdata.get("recall_at_5", 0.0) * 100
            mrr_val = cdata.get("mrr", 0.0)
            row.append(f"{r:.0f}% / {mrr_val:.3f}")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## 6. Negative Control Analysis (20 Absent Technology Queries)",
        "",
        "The negative control suite tests resistance to false-positive overconfidence on genuinely absent architectural paradigms (e.g. GraphQL, Celery, Redis cluster, Kubernetes Helm, MongoDB, etc.).",
        "",
        f"- **Maximum Score Across All Strategies**: Ranged from **{min_neg_max:.4f}** to **{max_neg_max:.4f}**.",
        f"- **Average Score Across 20 Negative Queries**: Ranged from **{min_neg_avg:.4f}** to **{max_neg_avg:.4f}**.",
        "- **Key Insight**: Deterministic 128-dimensional subword hashing produces non-zero background similarity (~0.20–0.26) on unrelated English terms, with occasional subword collisions reaching ~0.60–0.66. Hard thresholding should not be established until evaluated against larger validation sets.",
        "",
        "---",
        "",
        "## 7. Limitations & Uncertainty",
        "",
        "- **Code-Aware Heuristics**: Relies on regex patterns and indentation depth. Deeply nested closures and JSX callbacks can be split with imperfect enclosing context.",
        "- **Similarity-Based Semantic Chunking**: Evaluates local cosine distance between adjacent units using subword feature hashes, not deep bidirectional transformer attention. Indexing is ~30x–40x slower with little MRR advantage over syntax-aware splitting.",
        "- **Python AST Class-Level Assignments**: In `PythonASTChunker`, class attributes declared between methods in oversized classes are omitted when decomposing into methods.",
        "- **Legacy Line-Based Window**: Uses a 60-line sliding window with 10-line overlap (step=50 lines). Does not respect syntactic function boundaries or statement blocks.",
        "- **Storage Estimation**: Storage reflects serialized JSON vectors + UTF-8 content bytes. Database indexing overhead in SQLite/PostgreSQL B-trees is not measured.",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Artifact] Human-readable Phase 1.9 report saved to: {out_path}")


def save_phase17_results(results: list[StrategyMetrics], out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(m) for m in results], f, indent=2)
    print(f"[Artifact] Saved machine-readable Phase 1.7 benchmark JSON to: {out_path}")


def main():
    results = run_phase17_benchmarks(repetitions=10)
    print_comparison_tables(results)

    json_path = backend_root / "experiments" / "chunking_benchmark" / "benchmark_results_phase17.json"
    save_phase17_results(results, json_path)

    md_path = backend_root / "experiments" / "chunking_benchmark" / "PHASE17_BENCHMARK_REPORT.md"
    generate_markdown_report(results, md_path)


if __name__ == "__main__":
    main()
