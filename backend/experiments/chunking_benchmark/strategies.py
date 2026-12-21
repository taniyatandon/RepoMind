"""
Isolated Chunking Strategies for RepoMind Benchmark Experiment.

Evaluates 6 strategies:
1. Baseline (Current Production `CodeChunker` with LangChain `from_language`)
2. Fixed-Size Chunking (Character-window sliding splitter)
3. Recursive Character Chunking (Separator hierarchy without language rules)
4. Code-Aware Chunking (Regex & indentation block boundary preservation, no AST)
5. Markdown-Aware Chunking (Heading, section, table, and code fence preservation)
6. Semantic Chunking (Similarity-based chunking using existing deterministic local hashed embeddings)

CRITICAL CLARIFICATION:
- Semantic chunking here is similarity-based chunking using the existing deterministic
  local hashed embeddings. It does NOT claim deep semantic or transformer-level understanding.
- Code-aware chunking relies on regex and indentation heuristics without an AST parser,
  which has recorded limitations on nested closures, multiline decorators, and varied languages.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import Any

from app.config import settings
from app.services.code_chunker import CodeChunker, normalize_content
from app.services.embedding_service import HybridEmbeddingProvider


@dataclass
class BenchmarkChunk:
    chunk_id: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    content: str
    chunk_hash: str
    strategy_name: str
    metadata: dict[str, Any] = field(default_factory=dict)
    char_size: int = 0
    token_count: int = 0
    embedding: list[float] | None = None

    def __post_init__(self):
        if self.char_size == 0:
            self.char_size = len(self.content)
        if self.token_count == 0:
            # Token proxy estimation (~4 characters per token or word count)
            self.token_count = max(1, len(re.findall(r"\w+", self.content)))


class BaseChunker(ABC):
    """Abstract base class for all benchmark chunking strategies."""

    def __init__(self, name: str):
        self.name = name
        self.limitations: list[str] = []

    @abstractmethod
    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        """Splits file content into benchmark chunks."""
        pass

    @staticmethod
    def detect_language(file_path: str) -> str:
        ext = Path(file_path).suffix.lower()
        mapping = {
            ".py": "python",
            ".ts": "typescript",
            ".tsx": "typescript",
            ".js": "javascript",
            ".jsx": "javascript",
            ".md": "markdown",
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".sql": "sql",
            ".html": "html",
            ".css": "css",
        }
        return mapping.get(ext, "text")


# ============================================================================
# Strategy 1: Existing Implementation (Baseline)
# ============================================================================
class BaselineChunker(BaseChunker):
    """
    Production baseline: wraps existing CodeChunker using LangChain's
    RecursiveCharacterTextSplitter.from_language() with default settings (1000 chars, 150 overlap).
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ):
        super().__init__(name="Baseline (Production)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.internal_chunker = CodeChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        raw_chunks = self.internal_chunker.chunk_file_content(file_path, content)
        results: list[BenchmarkChunk] = []

        for idx, rc in enumerate(raw_chunks):
            cid = f"{self.name}:{file_path}:{idx}:{rc.start_line}-{rc.end_line}"
            results.append(
                BenchmarkChunk(
                    chunk_id=cid,
                    file_path=file_path,
                    language=rc.language,
                    start_line=rc.start_line,
                    end_line=rc.end_line,
                    content=rc.content,
                    chunk_hash=rc.chunk_hash,
                    strategy_name=self.name,
                    metadata={
                        "strategy": self.name,
                        "chunk_index": idx,
                        "configured_chunk_size": self.chunk_size,
                        "configured_overlap": self.chunk_overlap,
                        "repository_id": repository_id,
                    },
                )
            )
        return results


# ============================================================================
# Strategy 2: Fixed-Size Chunking
# ============================================================================
class FixedSizeChunker(BaseChunker):
    """
    Fixed-size character chunking with sliding window and strict overlap.
    Ignores syntax, sentences, and line breaks completely.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        super().__init__(name="Fixed-Size")
        self.chunk_size = max(100, chunk_size)
        self.chunk_overlap = min(chunk_overlap, self.chunk_size // 2)
        self.step = self.chunk_size - self.chunk_overlap
        self.limitations.append(
            "Splits mid-token, mid-statement, and mid-line without semantic or syntactic context."
        )

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        lang = self.detect_language(file_path)
        total_len = len(cleaned)
        results: list[BenchmarkChunk] = []

        # Build newline index to accurately map character offsets to line numbers
        line_breaks = [0]
        for m in re.finditer(r"\n", cleaned):
            line_breaks.append(m.end())

        def offset_to_line(char_pos: int) -> int:
            # Binary search or bisect for line index (1-based)
            lo, hi = 0, len(line_breaks) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if line_breaks[mid] <= char_pos:
                    ans = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            return ans + 1

        start_offset = 0
        chunk_idx = 0

        while start_offset < total_len:
            end_offset = min(start_offset + self.chunk_size, total_len)
            chunk_text = cleaned[start_offset:end_offset]

            if chunk_text.strip():
                start_line = offset_to_line(start_offset)
                end_line = offset_to_line(max(start_offset, end_offset - 1))
                h = hashlib.sha256(
                    f"fixed:{file_path}:{start_offset}:{end_offset}:{chunk_text}".encode("utf-8")
                ).hexdigest()

                results.append(
                    BenchmarkChunk(
                        chunk_id=f"fixed:{file_path}:{chunk_idx}",
                        file_path=file_path,
                        language=lang,
                        start_line=start_line,
                        end_line=max(start_line, end_line),
                        content=chunk_text,
                        chunk_hash=h,
                        strategy_name=self.name,
                        metadata={
                            "strategy": self.name,
                            "chunk_index": chunk_idx,
                            "start_offset": start_offset,
                            "end_offset": end_offset,
                            "configured_chunk_size": self.chunk_size,
                            "configured_overlap": self.chunk_overlap,
                            "repository_id": repository_id,
                        },
                    )
                )
                chunk_idx += 1

            if end_offset >= total_len:
                break
            start_offset += self.step

        return results


# ============================================================================
# Strategy 3: Recursive Character Chunking
# ============================================================================
class RecursiveCharacterChunker(BaseChunker):
    """
    Pure recursive character splitting using a fixed descending hierarchy of separators:
    ["\n\n", "\n", ". ", " ", ""]. Does not use language-specific grammar.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: list[str] | None = None,
    ):
        super().__init__(name="Recursive Character")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
        self.limitations.append(
            "Generic separator hierarchy lacks understanding of code syntax or markdown structures."
        )

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        final_chunks: list[str] = []
        # Find highest priority separator present in text
        separator = ""
        new_separators: list[str] = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1 :]
                break

        splits = text.split(separator) if separator else list(text)

        good_splits: list[str] = []
        for s in splits:
            if s:
                good_splits.append(s)

        # Merge splits within chunk_size
        current_doc: list[str] = []
        current_len = 0

        for s in good_splits:
            s_len = len(s) + (len(separator) if current_doc else 0)
            if current_len + s_len > self.chunk_size and current_doc:
                merged = separator.join(current_doc)
                if len(merged) > self.chunk_size and new_separators:
                    sub_chunks = self._split_text(merged, new_separators)
                    final_chunks.extend(sub_chunks)
                else:
                    final_chunks.append(merged)
                current_doc = []
                current_len = 0

            current_doc.append(s)
            current_len += len(s) + (len(separator) if len(current_doc) > 1 else 0)

        if current_doc:
            merged = separator.join(current_doc)
            if len(merged) > self.chunk_size and new_separators:
                sub_chunks = self._split_text(merged, new_separators)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(merged)

        return final_chunks

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        lang = self.detect_language(file_path)
        pieces = self._split_text(cleaned, self.separators)

        results: list[BenchmarkChunk] = []
        search_start = 0

        for idx, piece in enumerate(pieces):
            piece_str = piece.strip()
            if not piece_str:
                continue

            pos = cleaned.find(piece_str[: min(40, len(piece_str))], search_start)
            if pos == -1:
                pos = search_start
            start_line = cleaned[:pos].count("\n") + 1
            end_line = start_line + piece_str.count("\n")
            search_start = max(search_start, pos + len(piece_str) // 2)

            h = hashlib.sha256(
                f"recur:{file_path}:{start_line}:{end_line}:{piece_str}".encode("utf-8")
            ).hexdigest()

            results.append(
                BenchmarkChunk(
                    chunk_id=f"recur:{file_path}:{idx}",
                    file_path=file_path,
                    language=lang,
                    start_line=start_line,
                    end_line=max(start_line, end_line),
                    content=piece_str,
                    chunk_hash=h,
                    strategy_name=self.name,
                    metadata={
                        "strategy": self.name,
                        "chunk_index": idx,
                        "configured_chunk_size": self.chunk_size,
                        "configured_overlap": self.chunk_overlap,
                        "repository_id": repository_id,
                    },
                )
            )

        return results


# ============================================================================
# Strategy 4: Code-Aware Chunking (No AST)
# ============================================================================
class CodeAwareChunker(BaseChunker):
    """
    Code-aware chunking without AST parsing.
    Uses regex patterns, indentation shifts, imports grouping, and block detection
    to preserve functions, classes, methods, and declarations.

    RECORDED LIMITATIONS (Per Clarification 3):
    1. Multiline string literals containing unindented def/class patterns confuse boundary detection.
    2. Deeply nested closures or inner functions lose enclosing scope/class context.
    3. Multiline function signatures or complex decorators (@decorator(...)) may detach from definition.
    4. C-family curly-brace languages (JS/TS) with inline arrow functions or complex JSX tags
       can have bracket-matching edge cases when no full grammar parser is used.
    """

    def __init__(self, max_chunk_size: int = 1200, min_chunk_size: int = 150):
        super().__init__(name="Code-Aware (No AST)")
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.limitations.extend([
            "Regex heuristic cannot parse multiline decorators or complex nested closures.",
            "JSX inline function expressions in TypeScript can lead to misaligned boundaries.",
            "Indentation-based splitting assumes PEP-8 consistent formatting.",
        ])

    def _split_python(self, lines: list[str]) -> list[tuple[int, int, str]]:
        """Splits Python code into logical function/class/import blocks."""
        blocks: list[tuple[int, int, str]] = []
        current_block: list[str] = []
        block_start_line = 1

        import_block: list[str] = []
        import_start = 1

        # Patterns
        def_class_pattern = re.compile(r"^(?:async\s+)?(?:def|class)\s+\w+")
        import_pattern = re.compile(r"^(?:import\s+|from\s+\w+)")

        for i, line in enumerate(lines, start=1):
            is_def_or_class = bool(def_class_pattern.match(line.strip()) and (not line.startswith(" ") and not line.startswith("\t")))
            is_import = bool(import_pattern.match(line.strip()))

            if is_import:
                if not import_block:
                    import_start = i
                import_block.append(line)
                continue
            elif import_block:
                # Flush imports
                blocks.append((import_start, i - 1, "\n".join(import_block)))
                import_block = []

            # Check for top-level function or class declaration
            if is_def_or_class and current_block:
                blocks.append((block_start_line, i - 1, "\n".join(current_block)))
                current_block = [line]
                block_start_line = i
            else:
                if not current_block:
                    block_start_line = i
                current_block.append(line)

        if import_block:
            blocks.append((import_start, len(lines), "\n".join(import_block)))
        if current_block:
            blocks.append((block_start_line, len(lines), "\n".join(current_block)))

        return blocks

    def _split_typescript(self, lines: list[str]) -> list[tuple[int, int, str]]:
        """Splits TS/JS code into logical function, interface, export, and class blocks."""
        blocks: list[tuple[int, int, str]] = []
        current_block: list[str] = []
        block_start = 1

        ts_decl_pattern = re.compile(
            r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|const\s+\w+\s*=)\s*"
        )

        brace_depth = 0
        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            # Check if top-level statement (depth == 0) starts a declaration
            if brace_depth == 0 and ts_decl_pattern.match(stripped) and current_block:
                blocks.append((block_start, i - 1, "\n".join(current_block)))
                current_block = [line]
                block_start = i
            else:
                if not current_block:
                    block_start = i
                current_block.append(line)

            # Update brace depth (approximate)
            brace_depth += line.count("{") - line.count("}")
            brace_depth = max(0, brace_depth)

        if current_block:
            blocks.append((block_start, len(lines), "\n".join(current_block)))

        return blocks

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        lang = self.detect_language(file_path)
        lines = cleaned.splitlines()

        if lang == "python":
            raw_blocks = self._split_python(lines)
        elif lang in ("typescript", "javascript"):
            raw_blocks = self._split_typescript(lines)
        else:
            # Fallback for generic text/configs: split on double newlines
            raw_blocks = []
            cur: list[str] = []
            start = 1
            for i, line in enumerate(lines, start=1):
                if not line.strip() and cur:
                    raw_blocks.append((start, i - 1, "\n".join(cur)))
                    cur = []
                    start = i + 1
                else:
                    cur.append(line)
            if cur:
                raw_blocks.append((start, len(lines), "\n".join(cur)))

        # Sub-split oversized blocks and merge microscopic blocks
        results: list[BenchmarkChunk] = []
        merged_blocks: list[tuple[int, int, str]] = []
        acc_text = ""
        acc_start = 1
        acc_end = 1

        for start_l, end_l, text in raw_blocks:
            t = text.strip()
            if not t:
                continue

            if len(t) > self.max_chunk_size:
                # Flush accumulator first
                if acc_text:
                    merged_blocks.append((acc_start, acc_end, acc_text))
                    acc_text = ""

                # Subdivide oversized block along lines
                sub_lines = text.splitlines()
                sub_acc: list[str] = []
                sub_start = start_l
                for j, sl in enumerate(sub_lines):
                    sub_acc.append(sl)
                    if len("\n".join(sub_acc)) >= self.max_chunk_size:
                        sub_end = start_l + j
                        merged_blocks.append((sub_start, sub_end, "\n".join(sub_acc)))
                        sub_acc = []
                        sub_start = sub_end + 1
                if sub_acc:
                    merged_blocks.append((sub_start, end_l, "\n".join(sub_acc)))
            elif len(acc_text) + len(t) < self.min_chunk_size:
                # Merge small adjacent snippets
                if not acc_text:
                    acc_start = start_l
                acc_text = (acc_text + "\n\n" + t).strip()
                acc_end = end_l
            else:
                if acc_text:
                    merged_blocks.append((acc_start, acc_end, acc_text))
                acc_text = t
                acc_start = start_l
                acc_end = end_l

        if acc_text:
            merged_blocks.append((acc_start, acc_end, acc_text))

        for idx, (s_line, e_line, b_text) in enumerate(merged_blocks):
            h = hashlib.sha256(
                f"codeaware:{file_path}:{s_line}:{e_line}:{b_text}".encode("utf-8")
            ).hexdigest()
            results.append(
                BenchmarkChunk(
                    chunk_id=f"codeaware:{file_path}:{idx}",
                    file_path=file_path,
                    language=lang,
                    start_line=s_line,
                    end_line=max(s_line, e_line),
                    content=b_text,
                    chunk_hash=h,
                    strategy_name=self.name,
                    metadata={
                        "strategy": self.name,
                        "chunk_index": idx,
                        "language": lang,
                        "max_chunk_size": self.max_chunk_size,
                        "repository_id": repository_id,
                    },
                )
            )

        return results


# ============================================================================
# Strategy 5: Markdown-Aware Chunking
# ============================================================================
class MarkdownAwareChunker(BaseChunker):
    """
    Markdown-aware chunking preserving headers (#, ##, ###), tables,
    fenced code blocks (```...```), and structured lists.
    Avoids truncating code fences or splitting tables mid-row.
    """

    def __init__(self, target_chunk_size: int = 1000):
        super().__init__(name="Markdown-Aware")
        self.target_chunk_size = target_chunk_size
        self.limitations.append(
            "Designed specifically for Markdown and documentation. On source code, falls back to structural sections."
        )

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        lang = self.detect_language(file_path)
        lines = cleaned.splitlines()

        # If not markdown, use section header detection
        header_pattern = re.compile(r"^(#{1,6})\s+(.+)$")

        sections: list[tuple[int, int, str, str]] = []  # (start, end, heading, text)
        current_lines: list[str] = []
        current_heading = "Preamble"
        sec_start = 1
        in_code_fence = False

        for i, line in enumerate(lines, start=1):
            if line.strip().startswith("```"):
                in_code_fence = not in_code_fence

            hm = header_pattern.match(line) if not in_code_fence else None
            if hm and current_lines:
                sections.append((sec_start, i - 1, current_heading, "\n".join(current_lines)))
                current_lines = [line]
                current_heading = hm.group(2).strip()
                sec_start = i
            else:
                if not current_lines:
                    sec_start = i
                    if hm:
                        current_heading = hm.group(2).strip()
                current_lines.append(line)

        if current_lines:
            sections.append((sec_start, len(lines), current_heading, "\n".join(current_lines)))

        # Group or sub-split sections
        results: list[BenchmarkChunk] = []
        chunk_idx = 0

        for s_line, e_line, heading, sec_text in sections:
            t = sec_text.strip()
            if not t:
                continue

            if len(t) <= self.target_chunk_size:
                h = hashlib.sha256(f"md:{file_path}:{s_line}:{e_line}:{t}".encode("utf-8")).hexdigest()
                results.append(
                    BenchmarkChunk(
                        chunk_id=f"md:{file_path}:{chunk_idx}",
                        file_path=file_path,
                        language=lang,
                        start_line=s_line,
                        end_line=max(s_line, e_line),
                        content=t,
                        chunk_hash=h,
                        strategy_name=self.name,
                        metadata={
                            "strategy": self.name,
                            "heading": heading,
                            "chunk_index": chunk_idx,
                            "repository_id": repository_id,
                        },
                    )
                )
                chunk_idx += 1
            else:
                # Sub-split oversized section preserving code fences and paragraphs
                paragraphs = t.split("\n\n")
                sub_buf: list[str] = []
                sub_start = s_line

                for p in paragraphs:
                    if len("\n\n".join(sub_buf + [p])) > self.target_chunk_size and sub_buf:
                        sub_text = "\n\n".join(sub_buf).strip()
                        sub_end = sub_start + sub_text.count("\n")
                        h = hashlib.sha256(
                            f"md:{file_path}:{sub_start}:{sub_end}:{sub_text}".encode("utf-8")
                        ).hexdigest()
                        results.append(
                            BenchmarkChunk(
                                chunk_id=f"md:{file_path}:{chunk_idx}",
                                file_path=file_path,
                                language=lang,
                                start_line=sub_start,
                                end_line=max(sub_start, sub_end),
                                content=sub_text,
                                chunk_hash=h,
                                strategy_name=self.name,
                                metadata={
                                    "strategy": self.name,
                                    "heading": heading,
                                    "chunk_index": chunk_idx,
                                    "repository_id": repository_id,
                                },
                            )
                        )
                        chunk_idx += 1
                        sub_start = sub_end + 1
                        sub_buf = [p]
                    else:
                        sub_buf.append(p)

                if sub_buf:
                    sub_text = "\n\n".join(sub_buf).strip()
                    sub_end = e_line
                    h = hashlib.sha256(
                        f"md:{file_path}:{sub_start}:{sub_end}:{sub_text}".encode("utf-8")
                    ).hexdigest()
                    results.append(
                        BenchmarkChunk(
                            chunk_id=f"md:{file_path}:{chunk_idx}",
                            file_path=file_path,
                            language=lang,
                            start_line=sub_start,
                            end_line=max(sub_start, sub_end),
                            content=sub_text,
                            chunk_hash=h,
                            strategy_name=self.name,
                            metadata={
                                "strategy": self.name,
                                "heading": heading,
                                "chunk_index": chunk_idx,
                                "repository_id": repository_id,
                            },
                        )
                    )
                    chunk_idx += 1

        return results


# ============================================================================
# Strategy 6: Semantic Chunking (Similarity-Based with Local Hashed Embeddings)
# ============================================================================
class SemanticSimilarityChunker(BaseChunker):
    """
    Similarity-based chunking using the existing deterministic local hashed embeddings.

    CLARIFICATION & LIMITATIONS (Per Clarification 2):
    - Uses HybridEmbeddingProvider (128-d subword & concept hashing) with cosine similarity.
    - Does NOT provide deep transformer or LLM semantic reasoning.
    - Measures topic/identifier shift between contiguous text units (paragraphs / sentences).
    - Merges consecutive units until the cosine distance (1 - cos_sim) between adjacent
      units exceeds a shift threshold, or until target chunk size is reached.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.45,
        target_chunk_size: int = 900,
        min_chunk_size: int = 150,
    ):
        super().__init__(name="Semantic (Similarity-Based)")
        self.similarity_threshold = similarity_threshold
        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size
        self.embedding_provider = HybridEmbeddingProvider(dim=128)
        self.limitations.extend([
            "Uses deterministic subword hashing, not a deep contextual transformer language model.",
            "Sensitive to threshold tuning and vocabulary density of code subwords.",
        ])

    def _split_into_units(self, content: str) -> list[tuple[int, int, str]]:
        """Splits content into atomic units (paragraphs or multiline statements)."""
        lines = content.splitlines()
        units: list[tuple[int, int, str]] = []
        cur: list[str] = []
        u_start = 1

        for i, line in enumerate(lines, start=1):
            if not line.strip():
                if cur:
                    units.append((u_start, i - 1, "\n".join(cur)))
                    cur = []
                u_start = i + 1
            else:
                if not cur:
                    u_start = i
                cur.append(line)

        if cur:
            units.append((u_start, len(lines), "\n".join(cur)))

        return units

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        lang = self.detect_language(file_path)
        raw_units = self._split_into_units(cleaned)
        if not raw_units:
            return []

        # Compute embeddings for all units
        unit_embeddings = [self.embedding_provider.embed_text(u[2]) for u in raw_units]

        results: list[BenchmarkChunk] = []
        current_chunk_units: list[tuple[int, int, str]] = [raw_units[0]]
        current_chunk_emb = unit_embeddings[0]
        chunk_idx = 0

        for i in range(1, len(raw_units)):
            next_unit = raw_units[i]
            next_emb = unit_embeddings[i]

            # Calculate cosine distance
            dot = sum(current_chunk_emb[k] * next_emb[k] for k in range(len(next_emb)))
            n1 = math.sqrt(sum(x * x for x in current_chunk_emb))
            n2 = math.sqrt(sum(x * x for x in next_emb))
            sim = (dot / (n1 * n2)) if (n1 > 0 and n2 > 0) else 0.0
            distance = 1.0 - sim

            curr_text_len = sum(len(u[2]) for u in current_chunk_units)
            exceeds_max = curr_text_len + len(next_unit[2]) > self.target_chunk_size
            is_semantic_shift = (distance > self.similarity_threshold) and (curr_text_len >= self.min_chunk_size)

            if exceeds_max or is_semantic_shift:
                # Emit current chunk
                s_line = current_chunk_units[0][0]
                e_line = current_chunk_units[-1][1]
                chunk_text = "\n\n".join(u[2] for u in current_chunk_units).strip()

                h = hashlib.sha256(
                    f"semantic:{file_path}:{s_line}:{e_line}:{chunk_text}".encode("utf-8")
                ).hexdigest()

                results.append(
                    BenchmarkChunk(
                        chunk_id=f"semantic:{file_path}:{chunk_idx}",
                        file_path=file_path,
                        language=lang,
                        start_line=s_line,
                        end_line=max(s_line, e_line),
                        content=chunk_text,
                        chunk_hash=h,
                        strategy_name=self.name,
                        metadata={
                            "strategy": self.name,
                            "chunk_index": chunk_idx,
                            "semantic_units_merged": len(current_chunk_units),
                            "similarity_threshold": self.similarity_threshold,
                            "repository_id": repository_id,
                        },
                    )
                )
                chunk_idx += 1
                current_chunk_units = [next_unit]
                current_chunk_emb = next_emb
            else:
                current_chunk_units.append(next_unit)
                # Moving average embedding update
                current_chunk_emb = [
                    (current_chunk_emb[k] + next_emb[k]) / 2.0 for k in range(len(next_emb))
                ]

        if current_chunk_units:
            s_line = current_chunk_units[0][0]
            e_line = current_chunk_units[-1][1]
            chunk_text = "\n\n".join(u[2] for u in current_chunk_units).strip()
            h = hashlib.sha256(
                f"semantic:{file_path}:{s_line}:{e_line}:{chunk_text}".encode("utf-8")
            ).hexdigest()
            results.append(
                BenchmarkChunk(
                    chunk_id=f"semantic:{file_path}:{chunk_idx}",
                    file_path=file_path,
                    language=lang,
                    start_line=s_line,
                    end_line=max(s_line, e_line),
                    content=chunk_text,
                    chunk_hash=h,
                    strategy_name=self.name,
                    metadata={
                        "strategy": self.name,
                        "chunk_index": chunk_idx,
                        "semantic_units_merged": len(current_chunk_units),
                        "similarity_threshold": self.similarity_threshold,
                        "repository_id": repository_id,
                    },
                )
            )

        return results
