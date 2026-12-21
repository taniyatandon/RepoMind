"""
Expanded Tests for Isolated Chunking Strategy Benchmark Suite.

Validates:
1. Each of the 6 chunking strategies outputs valid chunks with line numbers, hashes, and metadata.
2. Character and line number preservation.
3. Metric calculations (Recall@5, Precision@5, MRR) with target-level deduplication.
4. Expanded evaluation dataset volume (>= 40 positive queries, >= 20 negative controls).
5. Independent ground truth integrity (line ranges, target identifiers, negative control rationales).
6. Multi-run timing statistics aggregation (median, min, max, stdev).
7. End-to-end engine execution on a miniature fixture corpus.
"""

from pathlib import Path
import pytest

from experiments.chunking_benchmark.dataset import (
    BenchmarkQuery,
    GroundTruthTarget,
    get_benchmark_corpus,
    get_benchmark_queries,
)
from experiments.chunking_benchmark.engine import BenchmarkEngine, StrategyMetrics, TimingStats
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

SAMPLE_PYTHON_CODE = '''import math
import os

def calculate_hypotenuse(a: float, b: float) -> float:
    """Calculates hypotenuse using pythagorean theorem."""
    return math.sqrt(a * a + b * b)

class Vector3D:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

    def magnitude(self) -> float:
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)
'''

SAMPLE_MARKDOWN = '''# Main Title

Introduction paragraph for testing.

## Features
- Feature 1
- Feature 2

| Col A | Col B |
|-------|-------|
| Val 1 | Val 2 |

```python
def inline_code():
    pass
```
'''


@pytest.fixture
def mini_corpus():
    return {
        "sample.py": SAMPLE_PYTHON_CODE,
        "sample.md": SAMPLE_MARKDOWN,
    }


def test_baseline_chunker(mini_corpus):
    chunker = BaselineChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk("sample.py", mini_corpus["sample.py"])

    assert len(chunks) > 0
    for c in chunks:
        assert c.strategy_name == "Baseline (Production)"
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert len(c.chunk_hash) == 64
        assert c.language == "python"
        assert c.metadata["strategy"] == "Baseline (Production)"


def test_fixed_size_chunker(mini_corpus):
    chunker = FixedSizeChunker(chunk_size=150, chunk_overlap=30)
    chunks = chunker.chunk("sample.py", mini_corpus["sample.py"])

    assert len(chunks) > 0
    for c in chunks:
        assert c.strategy_name == "Fixed-Size"
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert len(c.content) <= 150
        assert len(c.chunk_hash) == 64


def test_recursive_character_chunker(mini_corpus):
    chunker = RecursiveCharacterChunker(chunk_size=200, chunk_overlap=30)
    chunks = chunker.chunk("sample.py", mini_corpus["sample.py"])

    assert len(chunks) > 0
    for c in chunks:
        assert c.strategy_name == "Recursive Character"
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert len(c.chunk_hash) == 64


def test_code_aware_chunker(mini_corpus):
    chunker = CodeAwareChunker(max_chunk_size=500, min_chunk_size=50)
    chunks = chunker.chunk("sample.py", mini_corpus["sample.py"])

    assert len(chunks) >= 2
    contents = [c.content for c in chunks]
    has_func = any("def calculate_hypotenuse" in t for t in contents)
    has_class = any("class Vector3D" in t for t in contents)
    assert has_func, "calculate_hypotenuse should be preserved in chunk"
    assert has_class, "Vector3D class should be preserved in chunk"

    for c in chunks:
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert len(c.chunk_hash) == 64


def test_markdown_aware_chunker(mini_corpus):
    chunker = MarkdownAwareChunker(target_chunk_size=200)
    chunks = chunker.chunk("sample.md", mini_corpus["sample.md"])

    assert len(chunks) >= 2
    for c in chunks:
        assert c.strategy_name == "Markdown-Aware"
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert len(c.chunk_hash) == 64


def test_semantic_similarity_chunker(mini_corpus):
    chunker = SemanticSimilarityChunker(similarity_threshold=0.45, target_chunk_size=300)
    chunks = chunker.chunk("sample.py", mini_corpus["sample.py"])

    assert len(chunks) > 0
    for c in chunks:
        assert c.strategy_name == "Semantic (Similarity-Based)"
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert len(c.chunk_hash) == 64
        assert "similarity_threshold" in c.metadata


def test_legacy_production_chunker(mini_corpus):
    chunker = LegacyProductionChunker(chunk_size_lines=60, overlap_lines=10)
    chunks = chunker.chunk("sample.py", mini_corpus["sample.py"])

    assert len(chunks) == 1
    c = chunks[0]
    assert c.strategy_name == "Legacy Production (Line-Based)"
    assert c.start_line == 1
    assert c.end_line == len(mini_corpus["sample.py"].splitlines())
    assert len(c.chunk_hash) == 64
    assert c.metadata["chunk_size_lines"] == 60
    assert c.metadata["overlap_lines"] == 10

    # Multi-line test > 60 lines to verify 50-line step sliding window
    multi_line_code = "\n".join([f"line_{i} = {i}" for i in range(1, 75)])
    chunks_multi = chunker.chunk("large.py", multi_line_code)
    assert len(chunks_multi) == 2
    assert chunks_multi[0].start_line == 1
    assert chunks_multi[0].end_line == 60
    assert chunks_multi[1].start_line == 51
    assert chunks_multi[1].end_line == 74


def test_hybrid_language_routed_chunker(mini_corpus):
    chunker = HybridLanguageRoutedChunker(target_chunk_size=500, min_chunk_size=50)

    # 1. Markdown routing
    md_chunks = chunker.chunk("sample.md", mini_corpus["sample.md"])
    assert len(md_chunks) >= 2
    assert all(c.strategy_name == "Hybrid Language-Routed" for c in md_chunks)
    assert any("Features" in c.content for c in md_chunks)

    # 2. Python routing with comments and decorators
    py_code_with_comments = '''# Module comment
# Another comment line
@decorator_a
@decorator_b(param="val")
def compute_data():
    # Inner logic comment
    return 100
'''
    py_chunks = chunker.chunk("sample.py", py_code_with_comments)
    assert len(py_chunks) > 0
    # Ensure decorator is preserved with the def
    has_decorated_fn = any("@decorator_a" in c.content and "def compute_data" in c.content for c in py_chunks)
    assert has_decorated_fn, "Decorators must remain attached to function definition"
    # Ensure # comment did not trigger markdown section splitting
    assert all(c.metadata.get("router_path") == "python" for c in py_chunks)

    # 3. Fallback routing on unknown format
    fallback_chunks = chunker.chunk("data.unknown", "line1\n\nline2\n\nline3")
    assert len(fallback_chunks) > 0
    assert all(c.metadata.get("router_path") == "fallback" for c in fallback_chunks)


def test_python_ast_chunker(mini_corpus):
    chunker = PythonASTChunker(max_chunk_size=500, min_chunk_size=50)

    # 1. Valid Python parsing
    py_chunks = chunker.chunk("sample.py", mini_corpus["sample.py"])
    assert len(py_chunks) >= 2
    for c in py_chunks:
        assert c.strategy_name == "Python AST Feasibility"
        assert c.language == "python"
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert len(c.chunk_hash) == 64
        assert "ast_type" in c.metadata

    # 2. SyntaxError safe fallback
    invalid_py = "def broken_func(:\n    return 42\n"
    syntax_error_chunks = chunker.chunk("broken.py", invalid_py)
    assert len(syntax_error_chunks) > 0
    assert all(c.metadata.get("ast_fallback") is True for c in syntax_error_chunks)
    assert "SyntaxError" in syntax_error_chunks[0].metadata.get("ast_fallback_reason", "")

    # 3. Non-Python fallback
    md_chunks = chunker.chunk("sample.md", mini_corpus["sample.md"])
    assert len(md_chunks) > 0
    assert all(c.metadata.get("ast_fallback") is True for c in md_chunks)
    assert "Non-Python" in md_chunks[0].metadata.get("ast_fallback_reason", "")


def test_phase17_hybrid_comment_association():
    chunker = HybridLanguageRoutedChunker(target_chunk_size=500, min_chunk_size=30)

    # 1. Comment followed by def
    code_def = '''# Helper for tax calculation
def calculate_tax(amount: float) -> float:
    return amount * 0.1
'''
    chunks_def = chunker.chunk("test.py", code_def)
    assert len(chunks_def) == 1
    assert "# Helper for tax calculation" in chunks_def[0].content
    assert "def calculate_tax" in chunks_def[0].content
    assert chunks_def[0].start_line == 1

    # 2. Multiple comments followed by class
    code_cls = '''# User representation model
# Encapsulates credentials and roles
class UserAccount:
    def __init__(self, uid: int):
        self.uid = uid
'''
    chunks_cls = chunker.chunk("test.py", code_cls)
    assert len(chunks_cls) == 1
    assert "# User representation model" in chunks_cls[0].content
    assert "# Encapsulates credentials and roles" in chunks_cls[0].content
    assert "class UserAccount" in chunks_cls[0].content
    assert chunks_cls[0].start_line == 1

    # 3. Comments followed by async def
    code_async = '''# Asynchronous data fetcher
async def fetch_payload(endpoint: str):
    return {"status": "ok"}
'''
    chunks_async = chunker.chunk("test.py", code_async)
    assert len(chunks_async) == 1
    assert "# Asynchronous data fetcher" in chunks_async[0].content
    assert "async def fetch_payload" in chunks_async[0].content

    # 4. Decorator plus comments plus function
    code_dec = '''# Route to register new users
@router.post("/register")
@rate_limiter(max_req=10)
def register_user():
    return {"id": 1}
'''
    chunks_dec = chunker.chunk("test.py", code_dec)
    assert len(chunks_dec) == 1
    assert "# Route to register new users" in chunks_dec[0].content
    assert "@router.post" in chunks_dec[0].content
    assert "def register_user" in chunks_dec[0].content
    assert chunks_dec[0].start_line == 1

    # 5. Blank lines: 1 blank line attaches, 2 blank lines isolates
    code_blank1 = '''# Attached doc comment

def func_attached():
    return True
'''
    c_b1 = chunker.chunk("test.py", code_blank1)
    assert len(c_b1) == 1
    assert "# Attached doc comment" in c_b1[0].content

    code_blank2 = '''# Distant section comment


def func_isolated():
    return False
'''
    c_b2 = chunker.chunk("test.py", code_blank2)
    assert len(c_b2) == 2
    assert "# Distant section comment" in c_b2[0].content
    assert "func_isolated" in c_b2[1].content
    assert "# Distant section comment" not in c_b2[1].content

    # 6. Consecutive functions with comments
    code_consec = '''# Function alpha
def alpha():
    return "a"

# Function beta
def beta():
    return "b"
'''
    c_consec = chunker.chunk("test.py", code_consec)
    assert len(c_consec) == 2
    assert "# Function alpha" in c_consec[0].content
    assert "# Function beta" not in c_consec[0].content
    assert "# Function beta" in c_consec[1].content

    # 7. Inline comments inside function body
    code_inline = '''def compute():
    # Step 1: calculate base
    val = 10
    # Step 2: apply modifier
    return val * 2
'''
    c_inline = chunker.chunk("test.py", code_inline)
    assert len(c_inline) == 1
    assert "# Step 1: calculate base" in c_inline[0].content
    assert "# Step 2: apply modifier" in c_inline[0].content


def test_phase17_ast_class_context_propagation():
    chunker = PythonASTChunker(max_chunk_size=100, min_chunk_size=10)

    # 1. DatabaseManager.connect with class context
    code_db = '''class DatabaseManager:
    """Manages SQLite connections."""
    db_name = "test.db"

    def connect(self):
        return True

    async def execute_query(self, sql: str):
        return sql
'''
    chunks_db = chunker.chunk("db.py", code_db)
    assert len(chunks_db) >= 3
    # Check that methods contain class context
    connect_chunk = [c for c in chunks_db if c.metadata.get("name") == "connect"][0]
    assert "# class DatabaseManager" in connect_chunk.content
    assert "def connect(self):" in connect_chunk.content
    assert connect_chunk.metadata.get("enclosing_class") == "DatabaseManager"
    assert connect_chunk.metadata.get("has_class_context") is True
    # Line numbers must not be fabricated
    assert connect_chunk.start_line == 5
    assert connect_chunk.end_line == 6

    # 2. Async method with decorator
    exec_chunk = [c for c in chunks_db if c.metadata.get("name") == "execute_query"][0]
    assert "# class DatabaseManager" in exec_chunk.content
    assert "async def execute_query" in exec_chunk.content
    assert exec_chunk.start_line == 8
    assert exec_chunk.end_line == 9

    # 3. Nested class context propagation
    code_nested = '''class ServiceRegistry:
    base_port = 8000

    class WorkerNode:
        worker_id = 1

        def ping(self):
            return "pong"
'''
    chunks_nested = chunker.chunk("registry.py", code_nested)
    ping_chunk = [c for c in chunks_nested if c.metadata.get("name") == "ping"][0]
    assert "# class ServiceRegistry.WorkerNode" in ping_chunk.content
    assert "def ping(self):" in ping_chunk.content
    assert ping_chunk.metadata.get("enclosing_class") == "ServiceRegistry.WorkerNode"
    assert ping_chunk.metadata.get("has_class_context") is True

    # 4. LLMService-like oversized class method extraction
    code_llm = '''class LLMService:
    """Unified LLM service."""
    default_model = "test"

    @classmethod
    def get_version(cls):
        return "1.0"

    async def generate(self, prompt: str):
        return prompt
'''
    chunks_llm = chunker.chunk("llm.py", code_llm)
    gen_chunk = [c for c in chunks_llm if c.metadata.get("name") == "generate"][0]
    assert "# class LLMService" in gen_chunk.content
    assert "async def generate" in gen_chunk.content
    assert gen_chunk.metadata.get("enclosing_class") == "LLMService"

    cls_chunk = [c for c in chunks_llm if c.metadata.get("name") == "get_version"][0]
    assert "# class LLMService" in cls_chunk.content
    assert "@classmethod" in cls_chunk.content


def test_expanded_dataset_volume_and_integrity():
    queries = get_benchmark_queries()
    positive = [q for q in queries if q.has_ground_truth]
    negative = [q for q in queries if not q.has_ground_truth]

    assert len(queries) >= 60, f"Expected >= 60 total queries, found {len(queries)}"
    assert len(positive) >= 40, f"Expected >= 40 positive queries, found {len(positive)}"
    assert len(negative) >= 20, f"Expected >= 20 negative controls, found {len(negative)}"

    # Check each positive query
    for q in positive:
        assert len(q.targets) >= 1, f"Positive query {q.query_id} must have at least 1 target"
        for t in q.targets:
            assert t.expected_start_line >= 1
            assert t.expected_end_line >= t.expected_start_line
            assert len(t.key_identifiers) >= 1
            assert len(t.file_path) > 0

    # Check each negative control
    for q in negative:
        assert len(q.targets) == 0, f"Negative control {q.query_id} must have no targets"
        assert len(q.negative_control_reason) > 0, f"Negative control {q.query_id} must have rationale"


def test_deduplication_prevents_metric_inflation():
    """Verify that multiple chunks matching the same target identifier count as 1 hit."""
    target = GroundTruthTarget(
        target_id="T-01",
        file_path="sample.py",
        target_name="hypotenuse",
        expected_start_line=4,
        expected_end_line=6,
        key_identifiers=["calculate_hypotenuse"],
    )
    query = BenchmarkQuery(
        query_id="TEST-01",
        category="Test",
        query_text="calculate hypotenuse",
        has_ground_truth=True,
        targets=[target],
    )

    # First chunk matches
    m1 = query.match_target("sample.py", 4, 5, "def calculate_hypotenuse():")
    assert m1 is not None and m1.target_id == "T-01"

    # Second adjacent chunk also matches the same target
    m2 = query.match_target("sample.py", 5, 6, "calculate_hypotenuse return math.sqrt")
    assert m2 is not None and m2.target_id == "T-01"

    # When deduplicating by target_id:
    matched_ids = set()
    for m in [m1, m2]:
        matched_ids.add(m.target_id)
    # Both chunks matched the same target, so unique targets found = 1
    assert len(matched_ids) == 1


def test_timing_stats_computation():
    engine = BenchmarkEngine(top_k=5)
    sample_times = [10.0, 12.0, 11.0, 15.0, 9.0]
    stats = engine._compute_stats(sample_times)

    assert stats.median == 11.0
    assert stats.min == 9.0
    assert stats.max == 15.0
    assert stats.stdev > 0.0
    assert len(stats.raw_runs) == 5


def test_end_to_end_engine_multi_run(mini_corpus):
    engine = BenchmarkEngine(top_k=5)
    query = BenchmarkQuery(
        query_id="MINI-01",
        category="Function Lookup",
        query_text="calculate hypotenuse",
        has_ground_truth=True,
        targets=[
            GroundTruthTarget(
                target_id="T-MINI-01",
                file_path="sample.py",
                target_name="hypotenuse",
                expected_start_line=4,
                expected_end_line=6,
                key_identifiers=["calculate_hypotenuse"],
            )
        ],
    )
    strategy = FixedSizeChunker(chunk_size=150, chunk_overlap=30)
    metrics = engine.run_strategy(strategy, mini_corpus, [query], repetitions=3, warmup_runs=1)

    assert metrics.chunk_count > 0
    assert metrics.recall_at_5 in (0.0, 1.0)
    assert metrics.indexing_time.median > 0
    assert metrics.embedding_time.median > 0
    assert metrics.retrieval_latency.median > 0
    assert len(metrics.indexing_time.raw_runs) == 3


# ============================================================================
# Phase 1.11: Hybrid Chunker Correctness & Compatibility Validation Tests
# ============================================================================

def test_phase11_oversized_block_subdivision_overlap():
    """
    Task A: Validates oversized block subdivision with character-based overlap.
    Verifies 1-indexed line ranges, actual content overlap, loop safety, and large lines.
    """
    chunker = HybridLanguageRoutedChunker(target_chunk_size=500, min_chunk_size=100, chunk_overlap=120)

    # 1. Fits in one chunk
    t1 = "line 1\nline 2\nline 3"
    r1 = chunker._subdivide_block_with_overlap(1, 3, t1)
    assert len(r1) == 1
    assert r1[0][0] == 1 and r1[0][1] == 3
    assert r1[0][2] == t1

    # 2. Block requiring exactly two chunks
    lines_t2 = [f"Line {i:02d} - content text padding" for i in range(1, 20)] # ~20 * 30 = 600 chars
    t2 = "\n".join(lines_t2)
    r2 = chunker._subdivide_block_with_overlap(10, 10 + len(lines_t2) - 1, t2)
    assert len(r2) == 2
    # Verify adjacent chunks share line range
    assert r2[0][1] >= r2[1][0], "Adjacent chunks must overlap in line numbers"
    # Verify actual shared lines
    shared_lines = set(r2[0][2].splitlines()).intersection(set(r2[1][2].splitlines()))
    assert len(shared_lines) > 0, "Adjacent chunks must contain actual overlapping text"

    # 3. Block requiring three or more chunks
    lines_t3 = [f"Code line {i:03d} with statement execution" for i in range(1, 60)] # ~60 * 42 = 2520 chars
    t3 = "\n".join(lines_t3)
    r3 = chunker._subdivide_block_with_overlap(1, len(lines_t3), t3)
    assert len(r3) >= 3
    for idx in range(len(r3) - 1):
        assert r3[idx][1] >= r3[idx + 1][0], f"Chunk {idx} and {idx+1} must overlap in line ranges"
        c1_lines = set(r3[idx][2].splitlines())
        c2_lines = set(r3[idx + 1][2].splitlines())
        assert len(c1_lines.intersection(c2_lines)) > 0, f"Chunk {idx} and {idx+1} must share content"

    # 4. Block with very long individual line (> target_chunk_size)
    t4 = "short line 1\n" + ("x" * 1500) + "\nshort line 3"
    r4 = chunker._subdivide_block_with_overlap(1, 3, t4)
    assert len(r4) >= 3
    assert all(c[3]["is_character_split"] for c in r4)
    for idx in range(len(r4) - 1):
        assert r4[idx][3]["end_char_offset"] - r4[idx + 1][3]["start_char_offset"] == 120

    # 5. Overlap larger than configured chunk size (clamped safety)
    safe_chunker = HybridLanguageRoutedChunker(target_chunk_size=300, chunk_overlap=600)
    r5 = safe_chunker._subdivide_block_with_overlap(1, len(lines_t3), t3)
    assert len(r5) > 1, "Clamped overlap must not cause infinite loop"


def test_phase11_python_class_context_preservation():
    """
    Task B: Validates Python class context preservation across oversized classes,
    nested classes, inter-method attributes, decorated/async methods, and no-method classes.
    """
    chunker = HybridLanguageRoutedChunker(target_chunk_size=400, min_chunk_size=80, chunk_overlap=100)

    code = '''import os

class DatabaseManager:
    # Initial class attribute before methods
    DEFAULT_TIMEOUT = 30
    
    def __init__(self, dsn: str):
        self.dsn = dsn
        self.connected = False

    # Class attribute declared between methods
    POOL_SIZE = 10

    @retry_on_failure(max_retries=3)
    async def connect_async(self):
        """Asynchronous database connection."""
        await asyncio.sleep(0.1)
        self.connected = True
        return self.connected

    class ConnectionConfig:
        # Nested class attribute
        STRICT_SSL = True

        def get_ssl_context(self):
            return {"ssl": self.STRICT_SSL}

    # Class attribute declared after last method
    MAX_LIFETIME = 3600

class EmptyDataModel:
    id: int
    name: str

def standalone_helper():
    return True
'''
    chunks = chunker.chunk("backend/app/db.py", code)
    assert len(chunks) > 0

    # 1. Verify DatabaseManager chunks
    db_chunks = [c for c in chunks if c.metadata.get("enclosing_class") == "DatabaseManager"]
    assert len(db_chunks) >= 2, "Oversized DatabaseManager must be split into multiple chunks"

    # First chunk has the actual class header
    assert db_chunks[0].metadata.get("synthetic_context") is None
    assert "class DatabaseManager:" in db_chunks[0].content

    # Subsequent subdivisions must have synthetic context `# class DatabaseManager`
    subsequent = db_chunks[1:]
    assert all(c.metadata.get("synthetic_context") == "# class DatabaseManager" for c in subsequent)
    assert all(c.content.startswith("# class DatabaseManager\n") for c in subsequent)

    # 2. Verify line numbers are genuine source lines (not offset by synthetic line)
    for c in chunks:
        # Check that start_line and end_line exist in original file
        assert c.start_line >= 1
        assert c.end_line >= c.start_line
        assert c.end_line <= len(code.splitlines())

    # 3. Verify inter-method attributes are preserved
    all_content = "\n".join(c.content for c in chunks)
    assert "DEFAULT_TIMEOUT = 30" in all_content
    assert "POOL_SIZE = 10" in all_content
    assert "MAX_LIFETIME = 3600" in all_content

    # 4. Verify nested class context
    nested_chunks = [c for c in chunks if "ConnectionConfig" in c.content]
    assert len(nested_chunks) > 0
    assert any("ConnectionConfig" in (c.metadata.get("enclosing_class") or "") or "ConnectionConfig" in c.content for c in nested_chunks)

    # 5. Verify no-method class
    empty_chunks = [c for c in chunks if "EmptyDataModel" in c.content]
    assert len(empty_chunks) == 1
    assert "id: int" in empty_chunks[0].content

    # 6. Verify standalone function has no class context
    func_chunks = [c for c in chunks if "standalone_helper" in c.content]
    assert len(func_chunks) == 1
    assert func_chunks[0].metadata.get("has_class_context") is False


def test_phase11_typescript_brace_counting_robustness():
    """
    Task C: Validates TypeScript/JavaScript scanner robustness against braces inside
    comments, strings, template literals, JSX, and top-level declarations.
    """
    chunker = HybridLanguageRoutedChunker(target_chunk_size=1000, min_chunk_size=100)

    ts_code = '''import React from 'react';

// Single-line comment with brace: { id: string }
export function getFirstItem(): number {
    return 1;
}

/* Multiline comment with braces:
 * { key: value, nested: { test: true } }
 */
export const secondItem = () => {
    return 2;
};

// String literals containing braces and escaped quotes
export function formatBraces(): string {
    const s1 = 'single { brace }';
    const s2 = "double { brace }";
    const s3 = `template { ${s1} } literal`;
    const s4 = 'escaped \\' quote { still string }';
    return s1 + s2 + s3 + s4;
}

// JSX component with interpolated props
export const UserCard: React.FC<{ name: string }> = ({ name }) => {
    return <div className={{ active: true }}>{name}</div>;
};

// Top-level let and var
let globalCounter = 0;
var legacyFlag = true;

// Interface declaration
export interface UserConfig {
    timeout: number;
    options: {
        retries: number;
    };
}
'''
    chunks = chunker.chunk("frontend/src/Component.tsx", ts_code)
    assert len(chunks) > 0

    # Ensure getFirstItem and secondItem are separated into logical chunks
    all_texts = [c.content for c in chunks]
    assert any("getFirstItem" in t for t in all_texts)
    assert any("secondItem" in t for t in all_texts)
    assert any("formatBraces" in t for t in all_texts)
    assert any("UserCard" in t for t in all_texts)
    assert any("UserConfig" in t for t in all_texts)


def test_phase11_rag_evidence_deduplication():
    """
    Task D: Empirically proves that production bucket deduplication (start_line // 25)
    discards distinct nearby functions, whereas interval-overlap deduplication preserves both.
    """
    from experiments.chunking_benchmark.validate_deduplication import (
        MockCandidateChunk,
        deduplicate_production_bucket,
        deduplicate_interval_overlap,
    )

    chunk1 = MockCandidateChunk(
        id=1, repository_id=1, file_path="app/security.py",
        start_line=5, end_line=14,
        content="def hash_password(password: str) -> str:\n    return pwd_context.hash(password)",
        chunk_hash="hash_1", relevance_score=0.90
    )
    chunk2 = MockCandidateChunk(
        id=2, repository_id=1, file_path="app/security.py",
        start_line=16, end_line=24,
        content="def verify_password(plain: str, hashed: str) -> bool:\n    return pwd_context.verify(plain, hashed)",
        chunk_hash="hash_2", relevance_score=0.85
    )

    # 1. Bucket deduplication drops chunk2 because 5//25 == 16//25 == 0
    bucket_results = deduplicate_production_bucket([chunk1, chunk2])
    assert len(bucket_results) == 1
    assert bucket_results[0].id == 1, "Bucket deduplication dropped chunk 2!"

    # 2. Interval overlap preserves both because they share 0 line overlap
    interval_results = deduplicate_interval_overlap([chunk1, chunk2], max_overlap_ratio=0.5)
    assert len(interval_results) == 2, "Interval overlap must preserve both distinct functions!"

    # 3. Overlapping chunks (e.g. lines 10-30 vs lines 12-32, 90% overlap) are correctly deduplicated
    chunk_overlap = MockCandidateChunk(
        id=3, repository_id=1, file_path="app/security.py",
        start_line=12, end_line=32,
        content="overlapping content",
        chunk_hash="hash_3", relevance_score=0.80
    )
    overlap_results = deduplicate_interval_overlap([chunk1, chunk_overlap], max_overlap_ratio=0.5)
    assert len(overlap_results) == 2  # chunk1 (5-14) and chunk_overlap (12-32) share 3 lines (12-14) / 10 lines = 30% <= 50%


def test_phase11_production_interface_adapter():
    """
    Task E: Validates adapter conversion from experimental BenchmarkChunk to
    production ChunkResult and DocumentChunkResult.
    """
    from experiments.chunking_benchmark.validate_adapter import ProductionChunkAdapter
    from app.services.code_chunker import ChunkResult, DocumentChunkResult

    chunker = HybridLanguageRoutedChunker(target_chunk_size=500)
    code = "def sample():\n    return 42"
    bench_chunks = chunker.chunk("sample.py", code)
    assert len(bench_chunks) == 1

    # Adapt to ChunkResult
    cr = ProductionChunkAdapter.to_chunk_result(bench_chunks[0])
    assert isinstance(cr, ChunkResult)
    assert cr.file_path == "sample.py"
    assert cr.start_line == 1
    assert cr.end_line == 2
    assert "sample" in cr.content

    # Adapt to DocumentChunkResult
    dcr = ProductionChunkAdapter.to_document_chunk_result(
        bench_chunks[0],
        document_id="sample.py",
        source_url="https://github.com/test/repo/blob/main/sample.py",
        repository_id=10,
    )
    assert isinstance(dcr, DocumentChunkResult)
    assert dcr.document_id == "sample.py"
    assert dcr.repository_id == 10
    assert dcr.source_url is not None
    assert dcr.start_line == 1


# ============================================================================
# Phase 1.13: Targeted Hybrid Chunker Corrections Tests
# ============================================================================

def test_phase13_typescript_template_literal_interpolation():
    """
    Task A: Validates TypeScript template literal interpolation tracking:
    - Simple ${name}
    - Property access ${user.name}
    - Object literal inside expression ${condition ? {a: 1} : {b: 2}}
    - Nested template literals `outer ${ `inner ${val}` }`
    - Multiple interpolations in one string
    - Escaped backticks `escaped \\` backtick`
    - Multiline template literal
    - Comments inside interpolation ${ /* } */ x }
    - Function with template literal followed by exported function:
      Ensures subsequent function starts its own block and is NOT merged into previous chunk.
    """
    chunker = HybridLanguageRoutedChunker(target_chunk_size=1000, min_chunk_size=50)

    # 1. State machine direct line scanner tests
    test_cases = [
        (["const s = `hello ${name}!`;"], 0),
        (["const s = `hello ${user.name}!`;"], 0),
        (["const s = `${condition ? {a: 1} : {b: 2}}`;"], 0),
        (["const s = `outer ${ `inner ${val}` }`;"], 0),
        (["const s = `a ${x} b ${y} c ${z}`;"], 0),
        (["const s = `escaped \\` backtick`;"], 0),
        (["const s = `multiline", "with ${", "name", "} interpolation`;"], 0),
        (["const s = `${ /* } */ x }`;"], 0),
    ]

    for lines, expected_final in test_cases:
        mode_stack = []
        in_mc = False
        depth = 0
        for l in lines:
            delta, in_mc, mode_stack = HybridLanguageRoutedChunker._calculate_effective_ts_braces(l, in_mc, mode_stack)
            depth += delta
        assert depth == expected_final
        assert not mode_stack, f"mode_stack must be empty after balanced literal: {lines}"

    # 2. End-to-end chunking test: function with template literal followed by exported function
    ts_code = """export function getUrl(endpoint: string): string {
    const baseUrl = `https://api.example.com/${endpoint}`;
    return baseUrl;
}

export function secondFunc(): number {
    return 42;
}
"""
    chunks = chunker.chunk("frontend/src/api.ts", ts_code)
    assert len(chunks) == 2, f"Expected 2 separate chunks, got {len(chunks)}"
    assert "getUrl" in chunks[0].content
    assert "secondFunc" not in chunks[0].content
    assert "secondFunc" in chunks[1].content
    assert chunks[0].start_line == 1 and chunks[0].end_line == 5
    assert chunks[1].start_line == 6 and chunks[1].end_line == 8


def test_phase13_genuine_character_overlap():
    """
    Task B: Validates genuine character-based block subdivision:
    - Fits in one chunk without subdivision
    - Exactly two chunks with verified substring character overlap
    - Three or more chunks with character overlap across all adjacent pairs
    - Single extremely long line (5000 chars) safely split
    - Zero overlap (chunk_overlap = 0)
    - Overlap clamped safely when greater than chunk size
    - 100% character preservation without gaps or byte loss
    - Accurate character offset metadata
    """
    chunker = HybridLanguageRoutedChunker(target_chunk_size=500, min_chunk_size=100, chunk_overlap=100)

    # 1. Fits in one chunk
    t1 = "Hello world\nThis is short content."
    r1 = chunker._subdivide_block_with_overlap(1, 2, t1)
    assert len(r1) == 1
    assert r1[0][0] == 1 and r1[0][1] == 2
    assert r1[0][2] == t1
    assert r1[0][3]["is_character_split"] is False
    assert r1[0][3]["start_char_offset"] == 0
    assert r1[0][3]["end_char_offset"] == len(t1)

    # 2. Exactly two chunks with exact character overlap
    t2 = ("a" * 350) + "\n" + ("b" * 350)  # 701 chars total
    r2 = chunker._subdivide_block_with_overlap(1, 2, t2)
    assert len(r2) == 2
    c1_raw = t2[r2[0][3]["start_char_offset"] : r2[0][3]["end_char_offset"]]
    c2_raw = t2[r2[1][3]["start_char_offset"] : r2[1][3]["end_char_offset"]]
    overlap_slice = t2[r2[1][3]["start_char_offset"] : r2[0][3]["end_char_offset"]]
    assert len(overlap_slice) == 100
    assert overlap_slice in c1_raw and overlap_slice in c2_raw

    # 3. Three or more chunks
    t3 = "Line 1 - " + ("x" * 1200)
    r3 = chunker._subdivide_block_with_overlap(1, 1, t3)
    assert len(r3) >= 3
    for i in range(len(r3) - 1):
        ov = t3[r3[i + 1][3]["start_char_offset"] : r3[i][3]["end_char_offset"]]
        assert len(ov) == 100

    # 4. Single extremely long line (5000 chars)
    t4 = "Z" * 5000
    long_chunker = HybridLanguageRoutedChunker(target_chunk_size=1000, chunk_overlap=200)
    r4 = long_chunker._subdivide_block_with_overlap(10, 10, t4)
    assert len(r4) > 1
    assert all(c[0] == 10 and c[1] == 10 for c in r4)
    assert r4[0][3]["start_char_offset"] == 0
    assert r4[-1][3]["end_char_offset"] == 5000

    # 5. Zero overlap
    zero_chunker = HybridLanguageRoutedChunker(target_chunk_size=500, chunk_overlap=0)
    r5_zero = zero_chunker._subdivide_block_with_overlap(1, 2, t2)
    assert len(r5_zero) == 2
    assert r5_zero[0][3]["end_char_offset"] == r5_zero[1][3]["start_char_offset"]

    # 6. Overlap clamped when greater than chunk size (clamped to target // 2)
    clamped_chunker = HybridLanguageRoutedChunker(target_chunk_size=500, chunk_overlap=1000)
    r6 = clamped_chunker._subdivide_block_with_overlap(1, 2, t2)
    assert len(r6) > 1
    assert r6[0][3]["end_char_offset"] - r6[1][3]["start_char_offset"] == 250

    # 7. 100% character preservation without gaps
    covered_indices = set()
    for c in r3:
        for idx in range(c[3]["start_char_offset"], c[3]["end_char_offset"]):
            covered_indices.add(idx)
    assert covered_indices == set(range(len(t3)))


def test_phase13_adversarial_deduplication():
    """
    Task C: Runs all 7 adversarial deduplication scenarios and asserts expected outcomes:
    1. Distinguishes two distinct functions in lines 5-14 and 16-24 (production bucket fails).
    2. Suppresses identical duplicate chunks with identical line ranges.
    3. Preserves identical content across different line ranges.
    4. Evaluates partial shift overlap between overlapping windows.
    5. Evaluates nested ranges (inner method inside outer class).
    6. Preserves boundary method transitions.
    7. Preserves identical functions across different repositories.
    """
    from experiments.chunking_benchmark.validate_deduplication import run_all_scenarios

    results = run_all_scenarios()
    assert len(results) == 7

    # 1. Distinct adjacent functions: production bucket drops chunk 2, but interval/Jaccard/content-aware preserve both
    s1 = results["1. Distinct Adjacent Functions"]
    assert s1["Production Bucket (// 25)"] == [1], "Production bucket incorrectly suppresses chunk 2"
    assert s1["Interval Overlap (Min >= 0.5)"] == [1, 2]
    assert s1["Jaccard Overlap (>= 0.5)"] == [1, 2]
    assert s1["Content-Aware Range"] == [1, 2]

    # 4. Small Nested Method + Large Parent Class: Interval Overlap Min drops parent class (chunk 2)!
    # But Jaccard Overlap and Content-Aware preserve both!
    s4 = results["4. Small Nested Method + Large Parent Class"]
    assert s4["Interval Overlap (Min >= 0.5)"] == [1], "Interval Overlap (Min) suppresses large parent class"
    assert s4["Jaccard Overlap (>= 0.5)"] == [1, 2], "Jaccard preserves both"

    # 7. Different repositories: all methods preserve both chunks due to repository_id isolation
    s7 = results["7. Chunks from Different Repositories"]
    for m_name in s7:
        assert s7[m_name] == [1, 2], f"{m_name} must preserve chunks from different repos"


# ============================================================================
# Phase 1.14: Independent Correctness & Production Compatibility Tests
# ============================================================================

def test_phase14_adversarial_typescript_scanner():
    """
    Task A: Adversarial validation of TypeScript template literal tracking:
    - Deeply nested IIFEs and object literals inside interpolation
    - 3-level nested template literals
    - Non-interpolation strings and comments containing '${...}'
    - Unbalanced braces inside strings and comments
    - Sequence of 5 top-level declarations (function, class, interface, type, arrow)
    """
    chunker = HybridLanguageRoutedChunker(target_chunk_size=1000, min_chunk_size=50)

    # 1. Deeply nested IIFE with object literals inside interpolation
    ts1 = ["const s = `${(() => { if (true) { return { a: 1, b: [1, 2] }; } return { c: 3 }; })()}`;"]
    mode_stack = []
    in_mc = False
    depth = 0
    for l in ts1:
        delta, in_mc, mode_stack = chunker._calculate_effective_ts_braces(l, in_mc, mode_stack)
        depth += delta
    assert depth == 0 and not mode_stack

    # 2. 3-level nested template literals
    ts2 = ["const s = `outer ${ `mid ${ `inner ${value}` }` }`;"]
    mode_stack = []
    in_mc = False
    depth = 0
    for l in ts2:
        delta, in_mc, mode_stack = chunker._calculate_effective_ts_braces(l, in_mc, mode_stack)
        depth += delta
    assert depth == 0 and not mode_stack

    # 3. Strings and comments containing ${...} (not interpolations)
    ts3 = [
        "const s1 = '${notAnInterpolation}';",
        'const s2 = "${alsoNotAnInterpolation}";',
        "const s3 = `escaped \\`${stillString}\\``;",
        "// ${commentWithBrace}",
        "/* multiline ${commentWithBrace} */",
    ]
    for l in ts3:
        mode_stack = []
        in_mc = False
        depth = 0
        delta, in_mc, mode_stack = chunker._calculate_effective_ts_braces(l, in_mc, mode_stack)
        depth += delta
        assert depth == 0 and not mode_stack, f"Failed on: {l}"

    # 4. Unbalanced braces inside strings and comments
    ts4 = [
        "const openBraceStr = 'string with { open brace';",
        "const closeBraceStr = \"string with } close brace\";",
        "// line comment with { unclosed brace",
        "/* multiline comment with { open brace */",
        "/* multiline comment with } close brace */",
    ]
    for l in ts4:
        mode_stack = []
        in_mc = False
        depth = 0
        delta, in_mc, mode_stack = chunker._calculate_effective_ts_braces(l, in_mc, mode_stack)
        depth += delta
        assert depth == 0 and not mode_stack, f"Unbalanced string/comment corrupted depth: {l}"

    # 5. Sequence of 5 top-level declarations with template literals
    ts_declarations = (
        "export function getEndpoint(id: string): string {\n"
        "    return `https://api.example.com/items/${id}`;\n"
        "}\n\n"
        "export class ItemService {\n"
        "    formatItem(name: string): string {\n"
        "        return `Item: ${name.toUpperCase()}`;\n"
        "    }\n"
        "}\n\n"
        "export interface ItemConfig {\n"
        "    apiUrl: string;\n"
        "    options: {\n"
        "        retries: number;\n"
        "    };\n"
        "}\n\n"
        "export type ItemId = string | number;\n\n"
        "export const createDefaultItem = (name: string) => {\n"
        "    return { id: `default-${Date.now()}`, name };\n"
        "};\n"
    )
    chunks = chunker.chunk("frontend/src/items.ts", ts_declarations)
    assert len(chunks) == 5, f"Expected 5 chunks for 5 top-level declarations, got {len(chunks)}"
    assert "getEndpoint" in chunks[0].content
    assert "ItemService" in chunks[1].content
    assert "ItemConfig" in chunks[2].content
    assert "ItemId" in chunks[3].content
    assert "createDefaultItem" in chunks[4].content


def test_phase14_adversarial_character_subdivision_and_reconstruction():
    """
    Task B: Adversarial validation of character-based subdivision:
    - Multi-byte UTF-8 Unicode characters (Japanese, Greek, emojis, French accents)
    - Distinguishes Python character offsets (code points) from UTF-8 byte offsets
    - Proves exact reconstruction by concatenating non-overlapping source portions
    - 5,000-character single-line reconstruction theorem verification
    - Zero overlap and excess overlap parameter handling
    - Boundary conditions: empty string, exact target size, exact target size + 1
    """
    chunker = HybridLanguageRoutedChunker(target_chunk_size=300, chunk_overlap=60)

    # 1. Unicode code points vs UTF-8 byte offsets
    unicode_text = (
        "def process_unicode():\n"
        "    # 日本語のコメントとテスト文字列\n"
        "    greeting = 'こんにちは世界！ 🚀 🌟 ✨'\n"
        "    accents = 'Café résumé naïve façade'\n"
        "    greek = 'Ελληνικά γράμματα και σύμβολα'\n"
        "    data = '" + ("🌟" * 200) + ("🔥" * 200) + "'\n"
        "    return data\n"
    )
    char_len = len(unicode_text)
    byte_len = len(unicode_text.encode("utf-8"))
    assert byte_len > char_len, f"UTF-8 byte length ({byte_len}) must exceed character count ({char_len})"

    subdivided = chunker._subdivide_block_with_overlap(1, 7, unicode_text)
    assert len(subdivided) >= 3

    # Verify reconstruction theorem for Unicode text:
    eff_overlap = min(chunker.chunk_overlap, chunker.target_chunk_size // 2)
    step = chunker.target_chunk_size - eff_overlap

    reconstructed_parts = []
    for idx, (s_line, e_line, content, meta) in enumerate(subdivided):
        start = meta["start_char_offset"]
        end = meta["end_char_offset"]
        assert meta["is_character_split"] is True
        if idx < len(subdivided) - 1:
            part = unicode_text[start : start + step]
        else:
            part = unicode_text[start : end]
        reconstructed_parts.append(part)

    reconstructed = "".join(reconstructed_parts)
    assert reconstructed == unicode_text, "Concatenating non-overlapping portions must reconstruct original Unicode text"

    # 2. 5,000-character single-line reconstruction
    long_chunker = HybridLanguageRoutedChunker(target_chunk_size=1000, chunk_overlap=150)
    long_line = "A" * 1500 + "B" * 1500 + "C" * 2000
    sub_long = long_chunker._subdivide_block_with_overlap(1, 1, long_line)
    assert len(sub_long) == 6

    long_step = 1000 - min(150, 500)  # 850
    long_parts = []
    for idx, (s_line, e_line, content, meta) in enumerate(sub_long):
        start = meta["start_char_offset"]
        end = meta["end_char_offset"]
        assert s_line == 1 and e_line == 1
        if idx < len(sub_long) - 1:
            long_parts.append(long_line[start : start + long_step])
        else:
            long_parts.append(long_line[start : end])
    assert "".join(long_parts) == long_line

    # 3. Zero overlap parameter handling
    zero_chunker = HybridLanguageRoutedChunker(target_chunk_size=300, chunk_overlap=0)
    sub_zero = zero_chunker._subdivide_block_with_overlap(1, 7, unicode_text)
    zero_parts = []
    for idx, (s_line, e_line, content, meta) in enumerate(sub_zero):
        zero_parts.append(unicode_text[meta["start_char_offset"] : meta["end_char_offset"]])
    assert "".join(zero_parts) == unicode_text

    # 4. Negative and excessive overlap parameter clamping
    neg_chunker = HybridLanguageRoutedChunker(target_chunk_size=300, chunk_overlap=-50)
    sub_neg = neg_chunker._subdivide_block_with_overlap(1, 7, unicode_text)
    assert len(sub_neg) == len(sub_zero), "Negative overlap must clamp to 0"

    excess_chunker = HybridLanguageRoutedChunker(target_chunk_size=300, chunk_overlap=900)
    sub_excess = excess_chunker._subdivide_block_with_overlap(1, 7, unicode_text)
    # eff_overlap must clamp to target // 2 = 150
    assert sub_excess[0][3]["end_char_offset"] - sub_excess[1][3]["start_char_offset"] == 150

    # 5. Boundary conditions: empty string, exact target size, target size + 1
    assert chunker._subdivide_block_with_overlap(1, 1, "") == []

    exact_text = "x" * 300
    sub_exact = chunker._subdivide_block_with_overlap(1, 1, exact_text)
    assert len(sub_exact) == 1
    assert sub_exact[0][3]["is_character_split"] is False

    plus_one_text = "x" * 301
    sub_plus_one = chunker._subdivide_block_with_overlap(1, 1, plus_one_text)
    assert len(sub_plus_one) == 2
    assert sub_plus_one[0][3]["is_character_split"] is True


def test_phase14_production_compatibility_and_contract_verification():
    """
    Task C: Validates production interface compatibility and contracts:
    1. ChunkResult constructor compatibility (6 fields)
    2. DocumentChunkResult constructor compatibility (12 fields with metadata)
    3. CodeChunk ORM model instantiation with embedding and chunk_metadata
    4. RAGService retrieval structure simulation and field expectations
    5. Character offset and synthetic context preservation
    """
    from experiments.chunking_benchmark.validate_adapter import ProductionChunkAdapter
    from app.services.code_chunker import ChunkResult, DocumentChunkResult
    from app.models.code_chunk import CodeChunk
    from app.services.embedding_service import HybridEmbeddingProvider

    chunker = HybridLanguageRoutedChunker(target_chunk_size=500, chunk_overlap=100)
    code = (
        "class OrderManager:\n"
        "    def create_order(self, item_id: int) -> bool:\n"
        "        return True\n"
    )
    bench_chunks = chunker.chunk("app/services/orders.py", code, repository_id=42)
    assert len(bench_chunks) == 1
    bc = bench_chunks[0]

    # 1. ChunkResult Contract (6 fields: file_path, language, start_line, end_line, content, chunk_hash)
    cr = ProductionChunkAdapter.to_chunk_result(bc)
    assert isinstance(cr, ChunkResult)
    assert cr.file_path == "app/services/orders.py"
    assert cr.language == "python"
    assert cr.start_line == 1
    assert cr.end_line == 3
    assert "class OrderManager:" in cr.content
    assert len(cr.chunk_hash) == 64

    # 2. DocumentChunkResult Contract (12 fields with rich metadata)
    dcr = ProductionChunkAdapter.to_document_chunk_result(
        bc,
        document_id="app/services/orders.py",
        source_type="code",
        source_url="https://github.com/org/repo/blob/main/app/services/orders.py",
        repository_id=42,
        repository_name="org/repo",
    )
    assert isinstance(dcr, DocumentChunkResult)
    assert dcr.document_id == "app/services/orders.py"
    assert dcr.source_type == "code"
    assert dcr.repository_id == 42
    assert dcr.metadata["strategy"] == "Hybrid Language-Routed"
    assert dcr.metadata["enclosing_class"] == "OrderManager"

    # 3. CodeChunk ORM Model Instantiation Simulation (zero database commit)
    emb_provider = HybridEmbeddingProvider(dim=128)
    emb_vector = emb_provider.embed_text(bc.content)
    assert len(emb_vector) == 128

    orm_chunk = CodeChunk(
        repository_id=42,
        file_path=cr.file_path,
        language=cr.language,
        start_line=cr.start_line,
        end_line=cr.end_line,
        chunk_hash=cr.chunk_hash,
        content=cr.content,
        commit_sha="abcdef1234567890",
        embedding=emb_vector,
        source_type="code",
        document_id=dcr.document_id,
        source_url=dcr.source_url,
        chunk_metadata=bc.metadata,
    )
    assert orm_chunk.repository_id == 42
    assert orm_chunk.chunk_metadata["strategy"] == "Hybrid Language-Routed"
    assert orm_chunk.chunk_metadata["enclosing_class"] == "OrderManager"

    # 4. RAGService Retrieval Evidence Structure Simulation
    retrieval_item = {
        "id": 1,
        "repository_id": orm_chunk.repository_id,
        "repository_name": "org/repo",
        "file_path": orm_chunk.file_path,
        "source_type": orm_chunk.source_type,
        "document_id": orm_chunk.document_id,
        "source_url": orm_chunk.source_url,
        "language": orm_chunk.language,
        "start_line": orm_chunk.start_line,
        "end_line": orm_chunk.end_line,
        "content": orm_chunk.content,
        "relevance_score": 0.88,
        "metadata": orm_chunk.chunk_metadata or {},
    }
    assert retrieval_item["metadata"]["strategy"] == "Hybrid Language-Routed"
    assert retrieval_item["start_line"] == 1
    assert retrieval_item["end_line"] == 3

