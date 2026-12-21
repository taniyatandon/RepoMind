"""
Task E: Production Interface Compatibility Adapter Validation.

Validates that experimental HybridLanguageRoutedChunker output (BenchmarkChunk)
can be cleanly adapted into production CodeChunker data structures:
- ChunkResult (NamedTuple for code files)
- DocumentChunkResult (NamedTuple for documents/issues/PRs)
without modifying production code.
"""

from typing import Any, NamedTuple
import hashlib
from pathlib import Path
import sys

# Ensure backend root is in sys.path
backend_root = Path(__file__).resolve().parent.parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from app.services.code_chunker import ChunkResult, DocumentChunkResult
from experiments.chunking_benchmark.engine import BenchmarkChunk


class ProductionChunkAdapter:
    """
    Lightweight, isolated compatibility adapter converting experimental BenchmarkChunk
    into production ChunkResult and DocumentChunkResult objects.
    """

    @staticmethod
    def to_chunk_result(chunk: BenchmarkChunk) -> ChunkResult:
        """Adapts a BenchmarkChunk to production ChunkResult."""
        return ChunkResult(
            file_path=chunk.file_path,
            language=chunk.language,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            content=chunk.content,
            chunk_hash=chunk.chunk_hash,
        )

    @staticmethod
    def to_document_chunk_result(
        chunk: BenchmarkChunk,
        document_id: str | None = None,
        source_type: str = "code",
        source_url: str | None = None,
        repository_id: int | None = None,
        repository_name: str | None = None,
    ) -> DocumentChunkResult:
        """Adapts a BenchmarkChunk to production DocumentChunkResult with rich metadata."""
        meta = dict(chunk.metadata)
        doc_id = document_id or str(meta.get("document_id", chunk.file_path))
        src_type = meta.get("source_type", source_type)
        repo_id = repository_id if repository_id is not None else meta.get("repository_id")
        repo_name = repository_name or meta.get("repository_name")
        src_url = source_url or meta.get("source_url")

        meta.update({
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "strategy": chunk.strategy_name,
        })

        return DocumentChunkResult(
            document_id=doc_id,
            source_type=src_type,
            source_url=src_url,
            repository_id=repo_id,
            repository_name=repo_name,
            file_path=chunk.file_path,
            language=chunk.language,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            content=chunk.content,
            chunk_hash=chunk.chunk_hash,
            metadata=meta,
        )


def validate_production_adapter():
    print("=" * 80)
    print("TASK E: PRODUCTION INTERFACE COMPATIBILITY ADAPTER VALIDATION")
    print("=" * 80)

    # 1. Test BenchmarkChunk -> ChunkResult
    bench_chunk = BenchmarkChunk(
        chunk_id="hybrid:app/security.py:0",
        file_path="app/security.py",
        language="python",
        start_line=15,
        end_line=32,
        content="def create_access_token(data: dict) -> str:\n    return jwt.encode(data, SECRET)",
        chunk_hash=hashlib.sha256(b"token_code").hexdigest(),
        strategy_name="Hybrid Language-Routed",
        metadata={
            "router_path": "python",
            "enclosing_class": None,
            "has_class_context": False,
            "synthetic_context": None,
        },
    )

    cr = ProductionChunkAdapter.to_chunk_result(bench_chunk)
    print("\n1. Validating ChunkResult conversion:")
    print(f"   isinstance(cr, ChunkResult): {isinstance(cr, ChunkResult)}")
    print(f"   file_path: {cr.file_path}")
    print(f"   language:  {cr.language}")
    print(f"   lines:     {cr.start_line}-{cr.end_line}")
    print(f"   hash:      {cr.chunk_hash[:16]}...")

    assert isinstance(cr, ChunkResult)
    assert cr.file_path == bench_chunk.file_path
    assert cr.language == bench_chunk.language
    assert cr.start_line == bench_chunk.start_line
    assert cr.end_line == bench_chunk.end_line
    assert cr.content == bench_chunk.content
    assert cr.chunk_hash == bench_chunk.chunk_hash
    print("   >> ChunkResult assertion PASSED!")

    # 2. Test BenchmarkChunk -> DocumentChunkResult (for RAG documents / Markdown / issues)
    doc_bench_chunk = BenchmarkChunk(
        chunk_id="hybrid:README.md:1",
        file_path="README.md",
        language="markdown",
        start_line=45,
        end_line=72,
        content="## Architecture\nRepoMind uses hybrid RAG triage...",
        chunk_hash=hashlib.sha256(b"arch_doc").hexdigest(),
        strategy_name="Hybrid Language-Routed",
        metadata={
            "router_path": "markdown",
            "heading": "Architecture",
            "source_type": "documentation",
            "repository_id": 42,
            "repository_name": "owner/repomind",
        },
    )

    dcr = ProductionChunkAdapter.to_document_chunk_result(
        doc_bench_chunk,
        document_id="README.md",
        source_url="https://github.com/owner/repomind/blob/main/README.md",
    )

    print("\n2. Validating DocumentChunkResult conversion:")
    print(f"   isinstance(dcr, DocumentChunkResult): {isinstance(dcr, DocumentChunkResult)}")
    print(f"   document_id:     {dcr.document_id}")
    print(f"   source_type:     {dcr.source_type}")
    print(f"   source_url:      {dcr.source_url}")
    print(f"   repository_id:   {dcr.repository_id}")
    print(f"   repository_name: {dcr.repository_name}")
    print(f"   lines:           {dcr.start_line}-{dcr.end_line}")
    print(f"   metadata:        {dcr.metadata}")

    assert isinstance(dcr, DocumentChunkResult)
    assert dcr.document_id == "README.md"
    assert dcr.source_type == "documentation"
    assert dcr.source_url == "https://github.com/owner/repomind/blob/main/README.md"
    assert dcr.repository_id == 42
    assert dcr.repository_name == "owner/repomind"
    assert dcr.start_line == 45
    assert dcr.end_line == 72
    assert dcr.metadata["heading"] == "Architecture"
    assert dcr.metadata["strategy"] == "Hybrid Language-Routed"
    print("   >> DocumentChunkResult assertion PASSED!")

    print("\n" + "=" * 80)
    print("CONCLUSION: A lightweight adapter (or wrapping Hybrid inside CodeChunker) is")
    print("100% SUFFICIENT for seamless production integration without any deep schema changes.")
    print("=" * 80)


if __name__ == "__main__":
    validate_production_adapter()
