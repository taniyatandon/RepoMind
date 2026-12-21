"""
Phase 1.14 Dedicated Benchmark Runner: 10-Strategy Comparative Evaluation.

Evaluates 10 chunking strategies:
1. Baseline (Production RAG Recursive from_language)
2. Fixed-Size Chunking
3. Recursive Character Chunking
4. Code-Aware Chunking (No AST)
5. Markdown-Aware Chunking
6. Semantic Chunking (Similarity-Based)
7. Legacy Production (Line-Based CodeIndexingService: 60 lines / 10 overlap)
8. Previous Hybrid Chunker (Pre-Fix / Phase 1.11 baseline)
9. Corrected Hybrid Chunker (Phase 1.13 with TS template scanner & character overlap)
10. Python AST Feasibility Chunker (with class context propagation)

Fair protocol:
- Identical 16 verified corpus files (~120.4 KB, 3,110 lines)
- Identical 62 queries (42 positive + 20 negative controls)
- 1 warm-up run + 10 measured repetitions per strategy
- Target-level anti-inflation deduplication
- Outputs:
  * benchmark_results_phase14.json
  * Preserves historical benchmark_results_phase16.json and phase17.json untouched.
"""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

# Ensure backend directory is in sys.path
backend_root = Path(__file__).resolve().parent.parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from experiments.chunking_benchmark.dataset import get_benchmark_corpus, get_benchmark_queries
from experiments.chunking_benchmark.engine import BenchmarkEngine, StrategyMetrics
from experiments.chunking_benchmark.strategies import (
    BaseChunker,
    BaselineChunker,
    BenchmarkChunk,
    CodeAwareChunker,
    FixedSizeChunker,
    MarkdownAwareChunker,
    RecursiveCharacterChunker,
    SemanticSimilarityChunker,
    normalize_content,
)
from experiments.chunking_benchmark.strategies_phase16 import (
    HybridLanguageRoutedChunker,
    LegacyProductionChunker,
    PythonASTChunker,
)


class PreviousHybridLanguageRoutedChunker(BaseChunker):
    """
    Historical Phase 1.11 Hybrid Chunker baseline.
    Reproduces pre-Phase 1.13 behavior:
    1. Flat boolean TS scanner (lacks mode stack for ${...} interpolations).
    2. Line-quantized subdivision overlap (produces 0 character overlap when lines exceed eff_overlap).
    """

    def __init__(
        self,
        target_chunk_size: int = 1000,
        min_chunk_size: int = 150,
        chunk_overlap: int = 150,
    ):
        super().__init__(name="Previous Hybrid Chunker (Phase 1.11)")
        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = chunk_overlap

        self.markdown_chunker = MarkdownAwareChunker(target_chunk_size=target_chunk_size)
        self.fallback_chunker = RecursiveCharacterChunker(
            chunk_size=target_chunk_size, chunk_overlap=chunk_overlap
        )

    def detect_language(self, file_path: str) -> str:
        ext = Path(file_path).suffix.lower()
        if ext == ".py":
            return "python"
        elif ext in (".ts", ".tsx"):
            return "typescript"
        elif ext in (".js", ".jsx"):
            return "javascript"
        elif ext == ".json":
            return "json"
        elif ext == ".md":
            return "markdown"
        return "text"

    @staticmethod
    def _calculate_effective_ts_braces_legacy(
        line: str, in_multiline_comment: bool, in_template_literal: bool
    ) -> tuple[int, bool, bool]:
        delta = 0
        n = len(line)
        i = 0
        while i < n:
            if in_multiline_comment:
                if i + 1 < n and line[i : i + 2] == "*/":
                    in_multiline_comment = False
                    i += 2
                else:
                    i += 1
                continue

            if in_template_literal:
                if line[i] == "\\":
                    i += 2
                    continue
                if i + 1 < n and line[i : i + 2] == "${":
                    delta += 1  # Defect: incremented without matching decrement
                    i += 2
                    continue
                if line[i] == "`":
                    in_template_literal = False
                    i += 1
                    continue
                i += 1
                continue

            if i + 1 < n and line[i : i + 2] == "//":
                break
            if i + 1 < n and line[i : i + 2] == "/*":
                in_multiline_comment = True
                i += 2
                continue
            if line[i] == "'":
                i += 1
                while i < n:
                    if line[i] == "\\":
                        i += 2
                    elif line[i] == "'":
                        i += 1
                        break
                    else:
                        i += 1
                continue
            if line[i] == '"':
                i += 1
                while i < n:
                    if line[i] == "\\":
                        i += 2
                    elif line[i] == '"':
                        i += 1
                        break
                    else:
                        i += 1
                continue
            if line[i] == "`":
                in_template_literal = True
                i += 1
                continue
            if line[i] == "{":
                delta += 1
            elif line[i] == "}":
                delta -= 1
            i += 1
        return delta, in_multiline_comment, in_template_literal

    def _subdivide_block_with_overlap_legacy(
        self,
        start_l: int,
        end_l: int,
        text: str,
        class_context: str | None = None,
    ) -> list[tuple[int, int, str, dict[str, Any]]]:
        lines = text.splitlines()
        if not lines:
            return []
        n = len(lines)
        eff_overlap = max(0, min(self.chunk_overlap, self.target_chunk_size // 2))

        cur_idx = 0
        subdivided: list[tuple[int, int, str, dict[str, Any]]] = []

        line_class_contexts: list[str] = []
        if class_context:
            class_def_pat = re.compile(r"^(\s*)class\s+(\w+)")
            class_stack = [(0, class_context)]
            for line in lines:
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    indent = len(line) - len(line.lstrip())
                    while len(class_stack) > 1 and indent <= class_stack[-1][0]:
                        class_stack.pop()
                    m = class_def_pat.match(line)
                    if m:
                        c_indent = len(m.group(1))
                        c_name = m.group(2)
                        if c_indent > class_stack[-1][0]:
                            class_stack.append((c_indent, c_name))
                line_class_contexts.append(".".join(c[1] for c in class_stack))

        while cur_idx < n:
            chunk_start_idx = cur_idx
            acc_lines: list[str] = []
            acc_len = 0
            end_idx = cur_idx

            while end_idx < n:
                line = lines[end_idx]
                added_len = len(line) + (1 if acc_lines else 0)
                if acc_lines and (acc_len + added_len > self.target_chunk_size):
                    break
                acc_lines.append(line)
                acc_len += added_len
                end_idx += 1

            last_idx = end_idx - 1
            sub_start_l = start_l + chunk_start_idx
            sub_end_l = start_l + last_idx
            sub_content = "\n".join(acc_lines)

            meta: dict[str, Any] = {}
            final_content = sub_content
            if class_context:
                active_cls = (
                    line_class_contexts[chunk_start_idx]
                    if line_class_contexts
                    else class_context
                )
                meta["enclosing_class"] = active_cls
                meta["has_class_context"] = True

                first_non_empty = next((l.strip() for l in acc_lines if l.strip()), "")
                short_name = active_cls.split(".")[-1]
                if not first_non_empty.startswith(f"class {short_name}") and not first_non_empty.startswith(f"class {active_cls}"):
                    final_content = f"# class {active_cls}\n{sub_content}"
                    meta["synthetic_context"] = f"# class {active_cls}"
                else:
                    meta["synthetic_context"] = None
            else:
                meta["has_class_context"] = False
                meta["synthetic_context"] = None

            subdivided.append((sub_start_l, sub_end_l, final_content, meta))

            if end_idx >= n:
                break

            overlap_len = 0
            next_cur_idx = last_idx + 1

            for back_idx in range(last_idx, chunk_start_idx, -1):
                line_len = len(lines[back_idx]) + (1 if back_idx < last_idx else 0)
                if overlap_len + line_len <= eff_overlap:
                    overlap_len += line_len
                    next_cur_idx = back_idx
                else:
                    break

            if next_cur_idx <= chunk_start_idx:
                next_cur_idx = chunk_start_idx + 1

            cur_idx = next_cur_idx

        return subdivided

    def _split_typescript(self, lines: list[str]) -> list[tuple[int, int, str, dict[str, Any]]]:
        blocks: list[tuple[int, int, str, dict[str, Any]]] = []
        current_block: list[str] = []
        block_start = 1

        ts_decl_pattern = re.compile(
            r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|class|interface|type|enum|(?:const|let|var)\s+\w+\s*=)\s*"
        )

        brace_depth = 0
        in_multiline_comment = False
        in_template_literal = False

        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            if (
                brace_depth == 0
                and not in_multiline_comment
                and not in_template_literal
                and ts_decl_pattern.match(stripped)
                and current_block
            ):
                blocks.append((block_start, i - 1, "\n".join(current_block), {"router_path": "typescript"}))
                current_block = [line]
                block_start = i
            else:
                if not current_block:
                    block_start = i
                current_block.append(line)

            delta, in_multiline_comment, in_template_literal = self._calculate_effective_ts_braces_legacy(
                line, in_multiline_comment, in_template_literal
            )
            brace_depth += delta
            brace_depth = max(0, brace_depth)

        if current_block:
            blocks.append((block_start, len(lines), "\n".join(current_block), {"router_path": "typescript"}))

        return blocks

    def _split_python(self, lines: list[str]) -> list[tuple[int, int, str, dict[str, Any]]]:
        # Uses Hybrid Chunker's Python block splitting logic
        chunker_ref = HybridLanguageRoutedChunker()
        return chunker_ref._split_python(lines)

    def _split_json(self, lines: list[str]) -> list[tuple[int, int, str, dict[str, Any]]]:
        chunker_ref = HybridLanguageRoutedChunker()
        return chunker_ref._split_json(lines)

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        ext = Path(file_path).suffix.lower()
        if ext == ".md":
            md_chunks = self.markdown_chunker.chunk(file_path, content, repository_id)
            for c in md_chunks:
                c.strategy_name = self.name
                c.metadata["strategy"] = self.name
                c.metadata["router_path"] = "markdown"
            return md_chunks

        lines = cleaned.splitlines()
        lang = self.detect_language(file_path)

        if ext == ".py":
            raw_blocks = self._split_python(lines)
            router_path = "python"
        elif ext in (".ts", ".tsx", ".js", ".jsx"):
            raw_blocks = self._split_typescript(lines)
            router_path = "typescript"
        elif ext == ".json":
            raw_blocks = self._split_json(lines)
            router_path = "json"
        else:
            fb_chunks = self.fallback_chunker.chunk(file_path, content, repository_id)
            for c in fb_chunks:
                c.strategy_name = self.name
                c.metadata["strategy"] = self.name
                c.metadata["router_path"] = "fallback"
            return fb_chunks

        merged_blocks: list[tuple[int, int, str, dict[str, Any]]] = []
        acc_text = ""
        acc_start = 1
        acc_end = 1
        acc_meta: dict[str, Any] = {}

        for start_l, end_l, text, block_meta in raw_blocks:
            t = text.strip()
            if not t:
                continue

            if len(t) > self.target_chunk_size:
                if acc_text:
                    merged_blocks.append((acc_start, acc_end, acc_text, acc_meta))
                    acc_text = ""
                    acc_meta = {}

                subdivided = self._subdivide_block_with_overlap_legacy(
                    start_l, end_l, text, class_context=block_meta.get("class_context")
                )
                for s_start, s_end, s_content, s_meta in subdivided:
                    combined_meta = dict(block_meta)
                    combined_meta.update(s_meta)
                    merged_blocks.append((s_start, s_end, s_content, combined_meta))
            elif (
                len(acc_text) + len(t) < self.min_chunk_size
                and block_meta.get("class_context") == acc_meta.get("class_context")
            ):
                if not acc_text:
                    acc_start = start_l
                    acc_meta = dict(block_meta)
                acc_text = (acc_text + "\n\n" + t).strip()
                acc_end = end_l
            else:
                if acc_text:
                    merged_blocks.append((acc_start, acc_end, acc_text, acc_meta))
                acc_text = t
                acc_start = start_l
                acc_end = end_l
                acc_meta = dict(block_meta)

        if acc_text:
            merged_blocks.append((acc_start, acc_end, acc_text, acc_meta))

        results: list[BenchmarkChunk] = []
        for idx, (s_line, e_line, b_text, b_meta) in enumerate(merged_blocks):
            h = hashlib.sha256(
                f"hybrid_prev:{file_path}:{s_line}:{e_line}:{b_text}".encode("utf-8")
            ).hexdigest()
            meta = {
                "strategy": self.name,
                "chunk_index": idx,
                "language": lang,
                "router_path": router_path,
                "target_chunk_size": self.target_chunk_size,
                "repository_id": repository_id,
                "enclosing_class": b_meta.get("enclosing_class"),
                "has_class_context": b_meta.get("has_class_context", False),
                "synthetic_context": b_meta.get("synthetic_context"),
            }
            results.append(
                BenchmarkChunk(
                    chunk_id=f"hybrid_prev:{file_path}:{idx}",
                    file_path=file_path,
                    language=lang,
                    start_line=s_line,
                    end_line=max(s_line, e_line),
                    content=b_text,
                    chunk_hash=h,
                    strategy_name=self.name,
                    metadata=meta,
                )
            )

        return results


def run_phase14_benchmarks(repetitions: int = 10) -> list[StrategyMetrics]:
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

    strategies: list[BaseChunker] = [
        # 1. Existing production baseline
        BaselineChunker(chunk_size=1000, chunk_overlap=150),
        # 2. Fixed-size chunking
        FixedSizeChunker(chunk_size=800, chunk_overlap=150),
        # 3. Recursive character chunking
        RecursiveCharacterChunker(chunk_size=800, chunk_overlap=150),
        # 4. Code-aware chunking
        CodeAwareChunker(max_chunk_size=1200, min_chunk_size=150),
        # 5. Markdown-aware chunking
        MarkdownAwareChunker(target_chunk_size=1000),
        # 6. Similarity-based chunking
        SemanticSimilarityChunker(similarity_threshold=0.45, target_chunk_size=900),
        # 7. Legacy production line-based chunking
        LegacyProductionChunker(chunk_size_lines=60, overlap_lines=10),
        # 8. Previous Hybrid Chunker (Pre-Phase 1.13)
        PreviousHybridLanguageRoutedChunker(target_chunk_size=1000, min_chunk_size=150, chunk_overlap=150),
        # 9. Corrected Phase 1.13 Hybrid Chunker
        HybridLanguageRoutedChunker(target_chunk_size=1000, min_chunk_size=150, chunk_overlap=150),
        # 10. Python AST Feasibility Chunker
        PythonASTChunker(max_chunk_size=1200, min_chunk_size=150),
    ]

    engine = BenchmarkEngine(top_k=5, min_score_threshold=0.12)
    results: list[StrategyMetrics] = []

    print("\n" + "=" * 95)
    print("      RUNNING PHASE 1.14 TEN-STRATEGY COMPARATIVE BENCHMARK SUITE")
    print("=" * 95)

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


def save_results_json(results: list[StrategyMetrics], out_file: Path):
    data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "1.14",
        "description": "RepoMind Phase 1.14: Independent Validation, Production Compatibility & Retrieval Benchmark",
        "repetitions": 10,
        "warmup_runs": 1,
        "corpus_files": 16,
        "queries_total": 62,
        "positive_queries": 42,
        "negative_queries": 20,
        "strategies": [asdict(m) for m in results],
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved machine-readable benchmark results to: {out_file}")


if __name__ == "__main__":
    out_dir = backend_root / "experiments" / "chunking_benchmark"
    results = run_phase14_benchmarks(repetitions=10)
    out_json = out_dir / "benchmark_results_phase14.json"
    save_results_json(results, out_json)
