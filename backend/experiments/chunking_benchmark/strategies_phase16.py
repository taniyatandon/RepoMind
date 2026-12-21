"""
Phase 1.6 Isolated Chunking Strategies for RepoMind Benchmark Experiment.

Evaluates 3 additional experimental strategies:
1. Legacy Production Chunker (Line-Based): Faithfully reproduces RepoMind's
   production `CodeIndexingService` sliding-window (60 lines per chunk, 10 lines overlap).
2. Hybrid Language-Routed Chunker: Extension-aware routing targeting Markdown (.md),
   Python (.py with decorator preservation and zero false-header comment parsing),
   TypeScript/JavaScript (.ts/.tsx with brace matching), JSON structural blocks (.json),
   and recursive character fallback.
3. Python AST Feasibility Chunker: Uses Python's standard-library `ast` module (zero
   external dependencies) to preserve top-level functions, classes, methods, decorators,
   and exact line boundaries, with graceful fallback on syntax error and documented non-Python limitations.

CRITICAL CLARIFICATIONS:
- All three strategies are strictly isolated to this file.
- The six existing strategies in `strategies.py` remain untouched.
- Historical benchmark results remain untouched.
"""

import ast
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from app.config import settings
from app.services.code_chunker import CodeChunker, normalize_content
from experiments.chunking_benchmark.strategies import (
    BaseChunker,
    BenchmarkChunk,
    MarkdownAwareChunker,
    RecursiveCharacterChunker,
)


# ============================================================================
# Strategy 1 (Phase 1.6): Legacy Production Chunker (Line-Based)
# ============================================================================
class LegacyProductionChunker(BaseChunker):
    """
    Exact reproduction of RepoMind's production CodeIndexingService chunker.
    Uses CodeChunker with chunk_size_lines=60 and overlap_lines=10 (sliding window: step=50).
    """

    def __init__(
        self,
        chunk_size_lines: int = 60,
        overlap_lines: int = 10,
    ):
        super().__init__(name="Legacy Production (Line-Based)")
        self.chunk_size_lines = chunk_size_lines
        self.overlap_lines = overlap_lines
        self.internal_chunker = CodeChunker(
            chunk_size_lines=self.chunk_size_lines,
            overlap_lines=self.overlap_lines,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        self.limitations.extend([
            "Strict line-based sliding window ignores syntax, function, class, and statement boundaries.",
            "Functions exceeding 60 lines or spanning across the 50-line step are split arbitrarily.",
            "Blank lines, imports, and docstrings consume line budget identically to executable code.",
        ])

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        raw_chunks = self.internal_chunker.chunk_file_content(file_path, content)
        results: list[BenchmarkChunk] = []

        for idx, rc in enumerate(raw_chunks):
            cid = f"legacy:{file_path}:{idx}:{rc.start_line}-{rc.end_line}"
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
                        "chunk_size_lines": self.chunk_size_lines,
                        "overlap_lines": self.overlap_lines,
                        "repository_id": repository_id,
                    },
                )
            )
        return results


# ============================================================================
# Strategy 2 (Phase 1.6): Hybrid Language-Routed Chunker
# ============================================================================
class HybridLanguageRoutedChunker(BaseChunker):
    """
    Hybrid language-routed chunker.
    Dynamically routes source files according to extension:
    - .md -> MarkdownAwareChunker (headings, tables, code blocks)
    - .py -> Specialized Python block splitter (functions, classes, decorators, imports;
             # comments strictly treated as comments, NEVER as markdown headings)
    - .ts/.tsx/.js/.jsx -> TypeScript/JavaScript block splitter with brace depth tracking
    - .json -> Structural JSON splitter (top-level objects / sections)
    - Unsupported formats -> Recursive character fallback
    """

    def __init__(
        self,
        target_chunk_size: int = 1000,
        min_chunk_size: int = 150,
        chunk_overlap: int = 150,
    ):
        super().__init__(name="Hybrid Language-Routed")
        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = chunk_overlap

        # Internal delegated splitters
        self.markdown_chunker = MarkdownAwareChunker(target_chunk_size=target_chunk_size)
        self.fallback_chunker = RecursiveCharacterChunker(
            chunk_size=target_chunk_size, chunk_overlap=chunk_overlap
        )

        self.limitations.extend([
            "Dynamic routing relies on file extensions rather than deep MIME/content inspection.",
            "Regex-based JS/TS block splitting uses brace-counting heuristics rather than a full TypeScript AST.",
            "Structural JSON chunker splits top-level keys but cannot parse malformed JSON.",
        ])

    @staticmethod
    def _calculate_effective_ts_braces(
        line: str,
        in_multiline_comment: bool,
        mode_stack: list[Any] | bool | None = None,
    ) -> tuple[int, bool, list[Any]]:
        """
        Scans a line of TypeScript/JavaScript code and counts structural braces,
        ignoring braces inside single-line comments, multiline comments, string literals,
        and template literal text. Correctly tracks template literal interpolations ${...}
        and nested expressions without corrupting outer declaration brace depth.
        Returns (delta_braces, in_multiline_comment, mode_stack).
        """
        if isinstance(mode_stack, bool):
            stack: list[Any] = ["template"] if mode_stack else []
        elif mode_stack is None:
            stack = []
        else:
            stack = list(mode_stack)

        delta = 0
        n = len(line)
        i = 0

        while i < n:
            # Multiline comment handling
            if in_multiline_comment:
                if i + 1 < n and line[i : i + 2] == "*/":
                    in_multiline_comment = False
                    i += 2
                else:
                    i += 1
                continue

            current_mode = stack[-1] if stack else "code"

            # 1. Inside template literal text
            if current_mode == "template":
                if line[i] == "\\":
                    i += 2
                    continue
                if i + 1 < n and line[i : i + 2] == "${":
                    stack.append(["expr", 0])
                    i += 2
                    continue
                if line[i] == "`":
                    stack.pop()
                    i += 1
                    continue
                i += 1
                continue

            # 2. Inside normal code OR interpolation expression
            # Check single-line comment
            if i + 1 < n and line[i : i + 2] == "//":
                break

            # Check multiline comment start
            if i + 1 < n and line[i : i + 2] == "/*":
                in_multiline_comment = True
                i += 2
                continue

            # Check single-quoted string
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

            # Check double-quoted string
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

            # Check template literal start
            if line[i] == "`":
                stack.append("template")
                i += 1
                continue

            # Structural braces
            if line[i] == "{":
                if current_mode == "code":
                    delta += 1
                else:
                    # In interpolation expression
                    stack[-1][1] += 1
                i += 1
                continue

            if line[i] == "}":
                if current_mode == "code":
                    delta -= 1
                else:
                    # In interpolation expression
                    if stack[-1][1] > 0:
                        stack[-1][1] -= 1
                    else:
                        # Closes the ${...} interpolation
                        stack.pop()
                i += 1
                continue

            i += 1

        return delta, in_multiline_comment, stack

    def _subdivide_block_with_overlap(
        self,
        start_l: int,
        end_l: int,
        text: str,
        class_context: str | None = None,
    ) -> list[tuple[int, int, str, dict[str, Any]]]:
        """
        Subdivides an oversized block into smaller chunks with genuine character-based overlap.
        - Clamps overlap to target_chunk_size // 2 to prevent infinite loops.
        - Preserves exact 1-indexed source line numbers based on character offsets.
        - Emits character-offset metadata (start_char_offset, end_char_offset, is_character_split).
        - Preserves and propagates enclosing class context (including nested classes)
          without modifying original source line boundaries.
        - Marks synthetic context distinctly in metadata.
        - Guarantees complete source character coverage (no lost bytes).
        """
        if not text:
            return []

        L = len(text)
        if L <= self.target_chunk_size:
            meta: dict[str, Any] = {
                "start_char_offset": 0,
                "end_char_offset": L,
                "char_length": L,
                "is_character_split": False,
                "enclosing_class": class_context,
                "has_class_context": bool(class_context),
                "synthetic_context": None,
            }
            return [(start_l, end_l, text, meta)]

        # Genuine character-based overlap policy
        if self.chunk_overlap < 0:
            eff_overlap = 0
        else:
            eff_overlap = min(self.chunk_overlap, self.target_chunk_size // 2)

        step = max(1, self.target_chunk_size - eff_overlap)
        subdivided: list[tuple[int, int, str, dict[str, Any]]] = []

        # Track line-level class hierarchy for nested class support if class_context is present
        lines = text.splitlines()
        line_class_contexts: list[str] = []
        if class_context and lines:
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

        cur_pos = 0
        while cur_pos < L:
            chunk_start = cur_pos
            chunk_end = min(cur_pos + self.target_chunk_size, L)
            raw_text = text[chunk_start:chunk_end]

            # Calculate exact 1-indexed source line numbers based on character offsets
            newline_count_before_start = text[:chunk_start].count("\n")
            s_line = start_l + newline_count_before_start
            e_line = start_l + text[:max(chunk_start, chunk_end - 1)].count("\n")
            e_line = max(s_line, e_line)

            # Determine enclosing class context at chunk start
            active_cls = class_context
            if line_class_contexts:
                l_idx = min(newline_count_before_start, len(line_class_contexts) - 1)
                active_cls = line_class_contexts[l_idx]

            meta = {
                "start_char_offset": chunk_start,
                "end_char_offset": chunk_end,
                "char_length": len(raw_text),
                "is_character_split": True,
                "enclosing_class": active_cls,
                "has_class_context": bool(active_cls),
                "synthetic_context": None,
            }

            final_content = raw_text
            if active_cls:
                first_non_empty = next((l.strip() for l in raw_text.splitlines() if l.strip()), "")
                short_name = active_cls.split(".")[-1]
                if not first_non_empty.startswith(f"class {short_name}") and not first_non_empty.startswith(f"class {active_cls}"):
                    final_content = f"# class {active_cls}\n{raw_text}"
                    meta["synthetic_context"] = f"# class {active_cls}"

            subdivided.append((s_line, e_line, final_content, meta))

            if chunk_end >= L:
                break

            cur_pos += step

        return subdivided

    def _split_python(self, lines: list[str]) -> list[tuple[int, int, str, dict[str, Any]]]:
        """
        Splits Python code into logical function/class/import blocks.
        - Preserves relevant pre-definition comments with the following def/class.
        - Preserves decorators with the following def/class.
        - Never treats '# ' comments as markdown headers.
        - Avoids attaching unrelated distant comments (> 1 blank line separation).
        - Tracks top-level class context for subsequent class-context preservation.
        """
        blocks: list[tuple[int, int, str, dict[str, Any]]] = []
        current_block: list[str] = []
        block_start = 1

        import_block: list[str] = []
        import_start = 1

        pending_comments: list[tuple[int, str]] = []
        pending_blank_lines: list[tuple[int, str]] = []
        pending_decorators: list[tuple[int, str]] = []

        def_class_pattern = re.compile(r"^(?:async\s+)?(?:def|class)\s+(\w+)")
        import_pattern = re.compile(r"^(?:import\s+|from\s+\w+)")

        current_class: str | None = None

        def flush_pending_to_current():
            nonlocal pending_comments, pending_blank_lines, pending_decorators, current_block, block_start
            for idx, l in pending_comments:
                if not current_block:
                    block_start = idx
                current_block.append(l)
            for idx, l in pending_blank_lines:
                if not current_block:
                    block_start = idx
                current_block.append(l)
            for idx, l in pending_decorators:
                if not current_block:
                    block_start = idx
                current_block.append(l)
            pending_comments = []
            pending_blank_lines = []
            pending_decorators = []

        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            is_indent_zero = not line.startswith(" ") and not line.startswith("\t")

            # 1. Handle imports grouping
            if is_indent_zero and import_pattern.match(stripped) and not pending_decorators and not pending_comments:
                if not import_block:
                    import_start = i
                import_block.append(line)
                continue
            elif import_block:
                blocks.append((import_start, i - 1, "\n".join(import_block), {"router_path": "python", "class_context": None}))
                import_block = []

            # 2. Blank line handling
            if not stripped:
                if pending_decorators:
                    pending_decorators.append((i, line))
                    continue
                elif pending_comments:
                    # Allow at most 1 blank line between comment and def/class/decorator
                    if len(pending_blank_lines) < 1:
                        pending_blank_lines.append((i, line))
                        continue
                    else:
                        # More than 1 blank line: comment is distant, flush to current_block
                        flush_pending_to_current()
                        current_block.append(line)
                        continue
                else:
                    if current_block:
                        current_block.append(line)
                    continue

            # 3. Top-level comments
            is_comment = is_indent_zero and stripped.startswith("#")
            if is_comment:
                if pending_decorators:
                    # Comment between or after decorators
                    pending_decorators.append((i, line))
                    continue
                else:
                    pending_comments.append((i, line))
                    continue

            # 4. Top-level decorators
            is_decorator = is_indent_zero and stripped.startswith("@")
            if is_decorator:
                pending_decorators.append((i, line))
                continue

            # 5. Top-level def or class
            m = def_class_pattern.match(stripped) if is_indent_zero else None
            if m:
                is_class = stripped.startswith("class ")
                entity_name = m.group(1)

                # Determine start of the upcoming block
                if pending_comments:
                    new_start = pending_comments[0][0]
                elif pending_decorators:
                    new_start = pending_decorators[0][0]
                else:
                    new_start = i

                # Flush previous current_block if present
                if current_block:
                    blocks.append((block_start, new_start - 1, "\n".join(current_block), {"router_path": "python", "class_context": current_class}))
                    current_block = []

                # Populate new block
                block_start = new_start
                for _, l in pending_comments:
                    current_block.append(l)
                for _, l in pending_blank_lines:
                    current_block.append(l)
                for _, l in pending_decorators:
                    current_block.append(l)
                pending_comments = []
                pending_blank_lines = []
                pending_decorators = []

                current_block.append(line)
                current_class = entity_name if is_class else None
                continue

            # 6. Any other line at top-level or inside block
            if pending_comments or pending_decorators:
                flush_pending_to_current()

            if not current_block:
                block_start = i
            current_block.append(line)

        # Flush remaining
        if import_block:
            blocks.append((import_start, len(lines), "\n".join(import_block), {"router_path": "python", "class_context": None}))
        if pending_comments or pending_decorators:
            flush_pending_to_current()
        if current_block:
            blocks.append((block_start, len(lines), "\n".join(current_block), {"router_path": "python", "class_context": current_class}))

        return blocks

    def _split_typescript(self, lines: list[str]) -> list[tuple[int, int, str, dict[str, Any]]]:
        """Splits TS/JS code into logical function, interface, export, and class blocks with robust brace tracking."""
        blocks: list[tuple[int, int, str, dict[str, Any]]] = []
        current_block: list[str] = []
        block_start = 1

        ts_decl_pattern = re.compile(
            r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|class|interface|type|enum|(?:const|let|var)\s+\w+\s*=)\s*"
        )

        brace_depth = 0
        in_multiline_comment = False
        mode_stack: list[Any] = []

        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            # Top-level statement starts declaration if brace_depth == 0 and not inside comment or template literal
            if (
                brace_depth == 0
                and not in_multiline_comment
                and not mode_stack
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

            # Accurate brace depth calculation ignoring comments, strings, template literals
            delta, in_multiline_comment, mode_stack = self._calculate_effective_ts_braces(
                line, in_multiline_comment, mode_stack
            )
            brace_depth += delta
            brace_depth = max(0, brace_depth)

        if current_block:
            blocks.append((block_start, len(lines), "\n".join(current_block), {"router_path": "typescript"}))

        return blocks

    def _split_json(self, lines: list[str]) -> list[tuple[int, int, str, dict[str, Any]]]:
        """Splits JSON files into structured top-level section blocks."""
        text = "\n".join(lines).strip()
        if len(text) <= self.target_chunk_size:
            return [(1, len(lines), text, {"router_path": "json"})]

        blocks: list[tuple[int, int, str, dict[str, Any]]] = []
        current: list[str] = []
        block_start = 1
        depth = 0

        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            is_top_level_key = depth == 1 and bool(re.match(r'^"[^"]+"\s*:\s*[{[]?', stripped))
            if is_top_level_key and current and len("\n".join(current)) > 200:
                blocks.append((block_start, i - 1, "\n".join(current), {"router_path": "json"}))
                current = [line]
                block_start = i
            else:
                if not current:
                    block_start = i
                current.append(line)

            depth += line.count("{") + line.count("[") - line.count("}") - line.count("]")
            depth = max(0, depth)

        if current:
            blocks.append((block_start, len(lines), "\n".join(current), {"router_path": "json"}))

        return blocks

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        ext = Path(file_path).suffix.lower()

        # Route 1: Markdown (.md)
        if ext == ".md":
            md_chunks = self.markdown_chunker.chunk(file_path, content, repository_id)
            for c in md_chunks:
                c.strategy_name = self.name
                c.metadata["strategy"] = self.name
                c.metadata["router_path"] = "markdown"
            return md_chunks

        # Route 2: Python (.py)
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
            # Fallback for unrecognized formats
            fb_chunks = self.fallback_chunker.chunk(file_path, content, repository_id)
            for c in fb_chunks:
                c.strategy_name = self.name
                c.metadata["strategy"] = self.name
                c.metadata["router_path"] = "fallback"
            return fb_chunks

        # Subdivide oversized blocks and merge tiny blocks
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

                # Subdivide oversized block along lines with overlap and class context
                subdivided = self._subdivide_block_with_overlap(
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
                f"hybrid:{file_path}:{s_line}:{e_line}:{b_text}".encode("utf-8")
            ).hexdigest()
            meta = {
                "strategy": self.name,
                "chunk_index": idx,
                "language": lang,
                "router_path": router_path,
                "target_chunk_size": self.target_chunk_size,
                "repository_id": repository_id,
                "enclosing_class": b_meta.get("enclosing_class") or b_meta.get("class_context"),
                "has_class_context": b_meta.get("has_class_context", bool(b_meta.get("enclosing_class") or b_meta.get("class_context"))),
                "synthetic_context": b_meta.get("synthetic_context"),
                "start_char_offset": b_meta.get("start_char_offset"),
                "end_char_offset": b_meta.get("end_char_offset"),
                "is_character_split": b_meta.get("is_character_split", False),
            }
            results.append(
                BenchmarkChunk(
                    chunk_id=f"hybrid:{file_path}:{idx}",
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


# ============================================================================
# Strategy 3 (Phase 1.6): Python AST Feasibility Chunker
# ============================================================================
class PythonASTChunker(BaseChunker):
    """
    Python AST-based chunking feasibility strategy.
    Uses Python's standard-library `ast` module (zero external dependencies) to preserve
    top-level functions, classes, methods, decorators, and exact line boundaries.
    Catches SyntaxError with safe fallback and documents non-Python file handling.
    """

    def __init__(self, max_chunk_size: int = 1200, min_chunk_size: int = 150):
        super().__init__(name="Python AST Feasibility")
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.fallback_chunker = RecursiveCharacterChunker(
            chunk_size=max_chunk_size, chunk_overlap=150
        )
        self.limitations.extend([
            "Language-specific to Python; non-Python files (.ts, .tsx, .json, .md) safely fall back to recursive character splitting.",
            "Requires syntactically valid Python code; files with syntax errors gracefully fall back.",
            "Static AST cannot resolve dynamically injected attributes, metaprogrammed methods, or eval/exec definitions.",
        ])

    def _subdivide_lines(
        self, start_line: int, end_line: int, lines: list[str]
    ) -> list[tuple[int, int, str]]:
        """Subdivides oversized code ranges along line breaks within max_chunk_size."""
        sub_blocks: list[tuple[int, int, str]] = []
        cur_lines: list[str] = []
        cur_start = start_line

        for offset, l_idx in enumerate(range(start_line - 1, min(end_line, len(lines)))):
            line = lines[l_idx]
            cur_lines.append(line)
            cur_text = "\n".join(cur_lines)
            if len(cur_text) >= self.max_chunk_size:
                cur_end = start_line + offset
                sub_blocks.append((cur_start, cur_end, cur_text))
                cur_lines = []
                cur_start = cur_end + 1

        if cur_lines:
            sub_blocks.append((cur_start, end_line, "\n".join(cur_lines)))

        return sub_blocks

    def _process_ast_class(
        self,
        cls_node: ast.ClassDef,
        class_stack: list[str],
        lines: list[str],
        raw_items: list[tuple[int, int, str, dict[str, Any]]],
    ):
        """Recursively processes a class and its methods/nested classes with class context propagation."""
        current_stack = class_stack + [cls_node.name]
        cls_context = ".".join(current_stack)
        cls_start = (
            min(d.lineno for d in cls_node.decorator_list)
            if cls_node.decorator_list
            else cls_node.lineno
        )
        cls_end = getattr(cls_node, "end_lineno", cls_start)
        cls_text = "\n".join(lines[cls_start - 1 : cls_end]).strip()

        # If small top-level class without nested definitions, keep as a single chunk
        if len(cls_text) <= self.max_chunk_size and len(current_stack) == 1:
            raw_items.append((
                cls_start,
                cls_end,
                cls_text,
                {"ast_type": "class", "name": cls_node.name, "enclosing_class": cls_context},
            ))
            return

        # Oversized class or nested class: extract class header and methods with class context
        children = [
            n for n in cls_node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]

        if children:
            first_child = children[0]
            first_child_start = (
                min(d.lineno for d in first_child.decorator_list)
                if getattr(first_child, "decorator_list", None)
                else first_child.lineno
            )
            if first_child_start > cls_start:
                header_end = first_child_start - 1
                header_text = "\n".join(lines[cls_start - 1 : header_end]).strip()
                if header_text:
                    raw_items.append((
                        cls_start,
                        header_end,
                        header_text,
                        {
                            "ast_type": "class_header",
                            "class_name": cls_node.name,
                            "enclosing_class": cls_context,
                            "has_class_context": True,
                        },
                    ))

        for member in cls_node.body:
            if isinstance(member, ast.ClassDef):
                self._process_ast_class(member, current_stack, lines, raw_items)
            elif isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                m_start = (
                    min(d.lineno for d in member.decorator_list)
                    if member.decorator_list
                    else member.lineno
                )
                m_end = getattr(member, "end_lineno", m_start)
                m_text = "\n".join(lines[m_start - 1 : m_end]).strip()
                # Propagate class context into method chunk content while preserving original code and source lines
                m_content = f"# class {cls_context}\n{m_text}"
                meta = {
                    "ast_type": "method",
                    "class_name": cls_node.name,
                    "enclosing_class": cls_context,
                    "name": member.name,
                    "source_start_line": m_start,
                    "source_end_line": m_end,
                    "has_class_context": True,
                    "class_context": f"# class {cls_context}",
                }
                if len(m_content) > self.max_chunk_size:
                    for s, e, sub_txt in self._subdivide_lines(m_start, m_end, lines):
                        sub_meta = dict(meta)
                        sub_meta["source_start_line"] = s
                        sub_meta["source_end_line"] = e
                        raw_items.append((
                            s,
                            e,
                            f"# class {cls_context}\n{sub_txt.strip()}",
                            sub_meta,
                        ))
                else:
                    raw_items.append((m_start, m_end, m_content, meta))

        # If no child methods/classes (e.g. huge data/constants class), subdivide lines
        if not children:
            for s, e, sub_txt in self._subdivide_lines(cls_start, cls_end, lines):
                raw_items.append((
                    s,
                    e,
                    f"# class {cls_context}\n{sub_txt.strip()}",
                    {
                        "ast_type": "class",
                        "name": cls_node.name,
                        "enclosing_class": cls_context,
                        "source_start_line": s,
                        "source_end_line": e,
                        "has_class_context": True,
                    },
                ))

    def _chunk_python_ast(
        self, file_path: str, content: str, repository_id: int
    ) -> list[BenchmarkChunk]:
        """Parses Python code into AST-guided function, class, and method chunks."""
        lines = content.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return []

        try:
            tree = ast.parse(content, filename=file_path)
        except (SyntaxError, Exception) as err:
            # Fall back gracefully on syntax errors
            fallback_chunks = self.fallback_chunker.chunk(file_path, content, repository_id)
            for c in fallback_chunks:
                c.strategy_name = self.name
                c.chunk_id = f"ast_fallback:{c.chunk_id}"
                c.metadata["strategy"] = self.name
                c.metadata["ast_fallback"] = True
                c.metadata["ast_fallback_reason"] = f"SyntaxError: {str(err)}"
            return fallback_chunks

        raw_items: list[tuple[int, int, str, dict[str, Any]]] = []

        # Gather consecutive imports
        import_nodes: list[ast.AST] = []
        import_start = 1

        def flush_imports(end_line_limit: int):
            nonlocal import_nodes, import_start
            if not import_nodes:
                return
            first_l = import_start
            last_l = min(end_line_limit, max(getattr(n, "end_lineno", n.lineno) for n in import_nodes))
            import_text = "\n".join(lines[first_l - 1 : last_l]).strip()
            if import_text:
                raw_items.append((first_l, last_l, import_text, {"ast_type": "imports"}))
            import_nodes = []

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not import_nodes:
                    import_start = node.lineno
                import_nodes.append(node)
                continue
            else:
                if import_nodes:
                    flush_imports(node.lineno - 1)

            # Node start line accounting for decorators
            if hasattr(node, "decorator_list") and node.decorator_list:
                node_start = min(d.lineno for d in node.decorator_list)
            else:
                node_start = node.lineno

            node_end = getattr(node, "end_lineno", node_start)

            # 1. Functions (sync or async)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_text = "\n".join(lines[node_start - 1 : node_end]).strip()
                if len(fn_text) > self.max_chunk_size:
                    for s, e, txt in self._subdivide_lines(node_start, node_end, lines):
                        raw_items.append((s, e, txt, {"ast_type": "function", "name": node.name}))
                else:
                    raw_items.append((node_start, node_end, fn_text, {"ast_type": "function", "name": node.name}))

            # 2. Classes (with recursive context propagation for methods and nested classes)
            elif isinstance(node, ast.ClassDef):
                self._process_ast_class(node, [], lines, raw_items)

            # 3. Top-level statements, docstrings, assignments
            else:
                stmt_text = "\n".join(lines[node_start - 1 : node_end]).strip()
                if stmt_text:
                    raw_items.append(
                        (node_start, node_end, stmt_text, {"ast_type": type(node).__name__.lower()})
                    )

        if import_nodes:
            flush_imports(total_lines)

        # Merge microscopic adjacent chunks to avoid 1-line noise
        merged: list[tuple[int, int, str, dict[str, Any]]] = []
        acc_text = ""
        acc_start = 1
        acc_end = 1
        acc_meta: dict[str, Any] = {}

        for s_l, e_l, txt, meta in sorted(raw_items, key=lambda x: x[0]):
            t = txt.strip()
            if not t:
                continue

            if len(acc_text) + len(t) < self.min_chunk_size and meta.get("ast_type") not in (
                "function",
                "method",
                "class",
            ):
                if not acc_text:
                    acc_start = s_l
                    acc_meta = meta
                acc_text = (acc_text + "\n\n" + t).strip()
                acc_end = e_l
            else:
                if acc_text:
                    merged.append((acc_start, acc_end, acc_text, acc_meta))
                acc_text = t
                acc_start = s_l
                acc_end = e_l
                acc_meta = meta

        if acc_text:
            merged.append((acc_start, acc_end, acc_text, acc_meta))

        results: list[BenchmarkChunk] = []
        for idx, (s_line, e_line, b_text, meta) in enumerate(merged):
            h = hashlib.sha256(
                f"ast:{file_path}:{s_line}:{e_line}:{b_text}".encode("utf-8")
            ).hexdigest()
            chunk_meta = {
                "strategy": self.name,
                "chunk_index": idx,
                "language": "python",
                "max_chunk_size": self.max_chunk_size,
                "repository_id": repository_id,
            }
            chunk_meta.update(meta)

            results.append(
                BenchmarkChunk(
                    chunk_id=f"ast:{file_path}:{idx}",
                    file_path=file_path,
                    language="python",
                    start_line=s_line,
                    end_line=max(s_line, e_line),
                    content=b_text,
                    chunk_hash=h,
                    strategy_name=self.name,
                    metadata=chunk_meta,
                )
            )

        return results

    def chunk(self, file_path: str, content: str, repository_id: int = 1) -> list[BenchmarkChunk]:
        cleaned = normalize_content(content)
        if not cleaned:
            return []

        ext = Path(file_path).suffix.lower()

        # If Python, use AST parsing
        if ext == ".py":
            return self._chunk_python_ast(file_path, cleaned, repository_id)

        # For non-Python files, record fallback and use recursive character chunker
        fb_chunks = self.fallback_chunker.chunk(file_path, content, repository_id)
        for c in fb_chunks:
            c.strategy_name = self.name
            c.chunk_id = f"ast_fallback:{c.chunk_id}"
            c.metadata["strategy"] = self.name
            c.metadata["ast_fallback"] = True
            c.metadata["ast_fallback_reason"] = f"Non-Python file format ({ext})"
        return fb_chunks
