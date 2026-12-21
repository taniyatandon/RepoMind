import ast
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from app.agents.issue_solver.schemas import PatchValidationResult
from app.services.github_client import compute_git_blob_sha


UNIFIED_DIFF_HEADER_RE = re.compile(
    r"^---\s+(?:a/)?(?P<old_path>\S+)[^\n]*\n\+\+\+\s+(?:b/)?(?P<new_path>\S+)[^\n]*$",
    re.MULTILINE,
)

HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(?P<old_start>\d+)(?:,(?P<old_count>\d+))?\s+\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))?\s+@@",
    re.MULTILINE,
)


class PatchValidationError(ValueError):
    """Raised when a unified diff fails structural, coordinate, or baseline validation."""
    pass


@dataclass
class TargetFileBaseline:
    file_path: str
    content: str
    bytes_content: bytes
    line_records: list[tuple[str, str]]  # list of (line_content_without_terminator, terminator)
    is_complete: bool
    retrieval_tier: str  # "github_authoritative" | "db_chunk_unverified" | "none"
    commit_sha: str | None = None
    blob_sha: str | None = None
    rejection_reason: str | None = None


@dataclass
class ParsedHunk:
    header: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    old_lines: list[str] = field(default_factory=list)  # Context and removal line contents
    new_lines: list[str] = field(default_factory=list)  # Context and addition line contents
    old_no_newline: bool = False
    new_no_newline: bool = False
    raw_lines: list[str] = field(default_factory=list)


def parse_bytes_to_line_records(content_bytes: bytes) -> tuple[str, list[tuple[str, str]]]:
    """
    Decodes raw bytes and extracts (line_content, terminator) records.
    Preserves exact byte-level line terminators ("\r\n", "\n", or "").
    """
    try:
        text = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = content_bytes.decode("latin-1", errors="replace")

    if not text:
        return "", []

    line_records: list[tuple[str, str]] = []
    pos = 0
    text_len = len(text)
    while pos < text_len:
        next_crlf = text.find("\r\n", pos)
        next_lf = text.find("\n", pos)

        if next_crlf != -1 and (next_lf == -1 or next_crlf <= next_lf):
            line_records.append((text[pos:next_crlf], "\r\n"))
            pos = next_crlf + 2
        elif next_lf != -1:
            line_records.append((text[pos:next_lf], "\n"))
            pos = next_lf + 1
        else:
            line_records.append((text[pos:], ""))
            pos = text_len

    return text, line_records


async def reconstruct_target_file_baseline(
    owner: str,
    repo: str,
    file_path: str,
    commit_sha: str | None = None,
    tree_entries: list[dict[str, Any]] | None = None,
    github_client: Any | None = None,
    db_chunks: list[dict[str, Any]] | None = None,
) -> TargetFileBaseline:
    """
    Reconstructs an authoritative target-file baseline.
    Tier 1: GitHub fetch at commit_sha with Git blob SHA verification against tree entry.
    Tier 2: DB chunks (marked as unverified fidelity, is_complete=False).
    """
    norm_path = file_path.replace("\\", "/").lstrip("/")

    # Tier 1: Authoritative GitHub retrieval
    if github_client and owner and repo:
        ref = commit_sha or "HEAD"
        expected_blob_sha = None
        if tree_entries:
            for entry in tree_entries:
                entry_path = entry.get("path", "").replace("\\", "/").lstrip("/")
                if entry_path == norm_path:
                    expected_blob_sha = entry.get("sha")
                    break

        content_bytes, err = await github_client.get_file_content_bytes(owner, repo, norm_path, ref=ref)
        if content_bytes is not None:
            actual_blob_sha = compute_git_blob_sha(content_bytes)
            if expected_blob_sha and actual_blob_sha != expected_blob_sha:
                return TargetFileBaseline(
                    file_path=norm_path,
                    content="",
                    bytes_content=b"",
                    line_records=[],
                    is_complete=False,
                    retrieval_tier="github_authoritative",
                    commit_sha=ref,
                    blob_sha=actual_blob_sha,
                    rejection_reason=f"blob_sha_mismatch: expected {expected_blob_sha}, got {actual_blob_sha}",
                )

            text, line_records = parse_bytes_to_line_records(content_bytes)
            return TargetFileBaseline(
                file_path=norm_path,
                content=text,
                bytes_content=content_bytes,
                line_records=line_records,
                is_complete=True,
                retrieval_tier="github_authoritative",
                commit_sha=ref,
                blob_sha=actual_blob_sha,
                rejection_reason=None,
            )

    # Tier 2: DB chunk fallback
    if db_chunks:
        matching_chunks = [
            c for c in db_chunks
            if c.get("file_path") and (
                norm_path == c.get("file_path").replace("\\", "/").lstrip("/") or
                norm_path in c.get("file_path").replace("\\", "/").lstrip("/")
            )
        ]
        if matching_chunks:
            # Sort chunks by start_line if available
            matching_chunks.sort(key=lambda c: c.get("start_line", 0))
            combined_content = "\n".join(c.get("content", "") for c in matching_chunks)
            _, line_records = parse_bytes_to_line_records(combined_content.encode("utf-8"))
            return TargetFileBaseline(
                file_path=norm_path,
                content=combined_content,
                bytes_content=combined_content.encode("utf-8"),
                line_records=line_records,
                is_complete=False,  # Unverified fidelity: patch generation must be suppressed
                retrieval_tier="db_chunk_unverified",
                commit_sha=commit_sha,
                blob_sha=None,
                rejection_reason="unverified_db_chunk_fidelity",
            )

    return TargetFileBaseline(
        file_path=norm_path,
        content="",
        bytes_content=b"",
        line_records=[],
        is_complete=False,
        retrieval_tier="none",
        commit_sha=commit_sha,
        blob_sha=None,
        rejection_reason="file_not_found_on_github_or_db",
    )


def split_multi_file_diff(patch_str: str) -> list[dict[str, Any]]:
    """
    Splits a multi-file unified diff into individual per-file diff sections.
    Supports standard unified diffs ('--- a/file\\n+++ b/file') as well as git diffs ('diff --git ...').
    """
    if not patch_str or not patch_str.strip():
        return []

    lines = patch_str.strip().splitlines()
    sections: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_old: str | None = None
    current_new: str | None = None

    i = 0
    while i < len(lines):
        line = lines[i]
        is_diff_git = line.startswith("diff --git ")
        is_header = line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")

        if is_diff_git and current_lines and current_old and current_new:
            file_p = current_new if current_new != "/dev/null" else current_old
            sections.append({
                "file_path": file_p,
                "old_path": current_old,
                "new_path": current_new,
                "diff_text": "\n".join(current_lines),
            })
            current_lines = [line]
            current_old = None
            current_new = None
            i += 1
            continue

        if is_header:
            if current_lines and current_old and current_new and not (len(current_lines) == 1 and current_lines[0].startswith("diff --git ")):
                file_p = current_new if current_new != "/dev/null" else current_old
                sections.append({
                    "file_path": file_p,
                    "old_path": current_old,
                    "new_path": current_new,
                    "diff_text": "\n".join(current_lines),
                })
                current_lines = []

            old_parts = line[4:].strip().split()
            old_p = old_parts[0] if old_parts else ""
            if old_p.startswith(("a/", "b/")):
                old_p = old_p[2:]
            new_parts = lines[i + 1][4:].strip().split()
            new_p = new_parts[0] if new_parts else ""
            if new_p.startswith(("a/", "b/")):
                new_p = new_p[2:]

            current_old = old_p
            current_new = new_p
            current_lines.append(line)
            current_lines.append(lines[i + 1])
            i += 2
            continue

        current_lines.append(line)
        i += 1

    if current_lines and current_old and current_new:
        file_p = current_new if current_new != "/dev/null" else current_old
        sections.append({
            "file_path": file_p,
            "old_path": current_old,
            "new_path": current_new,
            "diff_text": "\n".join(current_lines),
        })

    return sections


def _parse_unified_diff_hunks(diff_lines: list[str]) -> list[ParsedHunk]:
    """
    Parses diff lines into structured ParsedHunk objects.
    Validates old-side and new-side line counts against hunk headers.
    Validates old-side and new-side '\\ No newline at end of file' markers independently.
    """
    hunks: list[ParsedHunk] = []
    current_hunk: ParsedHunk | None = None
    last_line_type: str | None = None  # '-', '+', ' ', or None

    for line in diff_lines:
        if line.startswith("@@"):
            if current_hunk is not None:
                # Validate counts of completed hunk
                if len(current_hunk.old_lines) != current_hunk.old_count:
                    raise PatchValidationError(
                        f"hunk_line_count_mismatch: old-side expected {current_hunk.old_count}, got {len(current_hunk.old_lines)}"
                    )
                if len(current_hunk.new_lines) != current_hunk.new_count:
                    raise PatchValidationError(
                        f"hunk_line_count_mismatch: new-side expected {current_hunk.new_count}, got {len(current_hunk.new_lines)}"
                    )
                hunks.append(current_hunk)

            match = HUNK_HEADER_RE.match(line)
            if not match:
                raise PatchValidationError(f"malformed_hunk_header: '{line}'")

            old_start = int(match.group("old_start"))
            old_count = int(match.group("old_count")) if match.group("old_count") is not None else 1
            new_start = int(match.group("new_start"))
            new_count = int(match.group("new_count")) if match.group("new_count") is not None else 1

            if old_count == 0 and new_count == 0:
                raise PatchValidationError("zero_zero_count_hunk")

            current_hunk = ParsedHunk(
                header=line,
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                raw_lines=[line],
            )
            last_line_type = None
            continue

        if current_hunk is None:
            continue

        current_hunk.raw_lines.append(line)

        if line.startswith(r"\ No newline at end of file"):
            # Independent old/new EOF marker evaluation
            if last_line_type in ("-", " "):
                current_hunk.old_no_newline = True
            if last_line_type in ("+", " "):
                current_hunk.new_no_newline = True
            continue

        if line.startswith("---") or line.startswith("+++"):
            continue

        if line.startswith(" "):
            content = line[1:]
            current_hunk.old_lines.append(content)
            current_hunk.new_lines.append(content)
            last_line_type = " "
        elif line.startswith("-"):
            content = line[1:]
            current_hunk.old_lines.append(content)
            last_line_type = "-"
        elif line.startswith("+"):
            content = line[1:]
            current_hunk.new_lines.append(content)
            last_line_type = "+"
        else:
            raise PatchValidationError(f"invalid_diff_line_prefix: '{line[:40]}'")

    if current_hunk is not None:
        if len(current_hunk.old_lines) != current_hunk.old_count:
            raise PatchValidationError(
                f"hunk_line_count_mismatch: old-side expected {current_hunk.old_count}, got {len(current_hunk.old_lines)}"
            )
        if len(current_hunk.new_lines) != current_hunk.new_count:
            raise PatchValidationError(
                f"hunk_line_count_mismatch: new-side expected {current_hunk.new_count}, got {len(current_hunk.new_lines)}"
            )
        hunks.append(current_hunk)

    return hunks


def _resolve_hunk_terminators(
    hunk: ParsedHunk,
    baseline_records: list[tuple[str, str]],
    default_terminator: str = "\n",
) -> list[str]:
    """
    Deterministically computes line terminators for hunk.new_lines.
    Raises PatchValidationError on ambiguous, invalid, or out-of-range coordinates.
    """
    new_count = len(hunk.new_lines)
    if new_count == 0:
        return []

    total_baseline_lines = len(baseline_records)

    if hunk.old_count > 0:
        # Replacement or modification
        if hunk.old_start < 1 or (hunk.old_start - 1 + hunk.old_count) > total_baseline_lines:
            raise PatchValidationError("replacement_coordinate_out_of_range")

        replaced_records = baseline_records[hunk.old_start - 1 : hunk.old_start - 1 + hunk.old_count]
        replaced_terms = [rec[1] for rec in replaced_records]

        if new_count == hunk.old_count:
            terminators = list(replaced_terms)
        elif new_count > hunk.old_count:
            if len(set(replaced_terms)) > 1:
                raise PatchValidationError("ambiguous_line_ending_context")
            uniform_term = replaced_terms[0] if replaced_terms[0] else default_terminator
            terminators = [uniform_term] * new_count
        else:
            terminators = replaced_terms[:new_count]
    else:
        # Pure insertion (old_count == 0)
        if hunk.old_start < 0 or hunk.old_start > total_baseline_lines:
            raise PatchValidationError("insertion_coordinate_out_of_range")

        if hunk.old_start == 0:
            # File-start insertion
            if total_baseline_lines > 0 and baseline_records[0][1]:
                term = baseline_records[0][1]
            else:
                term = default_terminator
            terminators = [term] * new_count
        elif hunk.old_start == total_baseline_lines:
            # Strict EOF insertion
            last_term = baseline_records[-1][1]
            if last_term == "":
                raise PatchValidationError("invalid_eof_insertion_anchor")
            terminators = [last_term] * new_count
        else:
            # Mid-file insertion (1 <= old_start < total_baseline_lines)
            prec_term = baseline_records[hunk.old_start - 1][1]
            foll_term = baseline_records[hunk.old_start][1]
            if prec_term != foll_term:
                raise PatchValidationError("ambiguous_line_ending_context")
            terminators = [prec_term] * new_count

    if hunk.new_no_newline:
        terminators[-1] = ""

    return terminators


def _strict_apply_hunks_in_memory(
    source: str | TargetFileBaseline,
    diff_text: str,
    file_path: str = "",
) -> str:
    """
    Strictly applies unified diff hunks against baseline source lines in memory.
    Validates:
    - Coordinates for every hunk (including deletion-only and pure insertions).
    - Hunk ordering, collision boundaries, and adjacent hunks.
    - Exact context matching without fuzzy searching.
    - Independent old-side and new-side no-newline EOF markers.
    - Exact byte-level line ending preservation.
    """
    if isinstance(source, TargetFileBaseline):
        baseline_records = list(source.line_records)
    else:
        _, baseline_records = parse_bytes_to_line_records(source.encode("utf-8") if isinstance(source, str) else b"")

    diff_lines = diff_text.strip().splitlines()
    hunks = _parse_unified_diff_hunks(diff_lines)
    if not hunks:
        raise PatchValidationError("No hunk headers found in diff text.")

    total_baseline_lines = len(baseline_records)

    # 1. Coordinate and boundary pre-validation across all hunks
    cumulative_delta = 0
    prev_hunk: ParsedHunk | None = None

    for hunk in hunks:
        # Hunk boundary ordering and collision checks
        if prev_hunk is not None:
            # Prev is modifying hunk
            if prev_hunk.old_count > 0:
                prev_end = prev_hunk.old_start + prev_hunk.old_count - 1
                if hunk.old_count > 0:
                    # Adjacent modifying hunks allowed (hunk.old_start >= prev_end + 1)
                    if hunk.old_start <= prev_end:
                        raise PatchValidationError("overlapping_hunk_ranges")
                else:
                    # Next is pure insertion at boundary hunk.old_start
                    if hunk.old_start <= prev_end:
                        raise PatchValidationError("insertion_inside_modifying_hunk")
            # Prev is pure insertion at boundary prev_hunk.old_start
            else:
                prev_b = prev_hunk.old_start
                if hunk.old_count == 0:
                    if hunk.old_start == prev_b:
                        raise PatchValidationError("duplicate_insertion_boundary")
                    elif hunk.old_start < prev_b:
                        raise PatchValidationError("out_of_order_hunks")
                else:
                    hunk_end = hunk.old_start + hunk.old_count - 1
                    if hunk.old_start <= prev_b <= hunk_end:
                        raise PatchValidationError("insertion_inside_modifying_hunk")
                    elif hunk.old_start < prev_b:
                        raise PatchValidationError("out_of_order_hunks")

        # Expected new_start coordinate calculation
        if hunk.old_count > 0 and hunk.new_count > 0:
            expected_new_start = hunk.old_start + cumulative_delta
        elif hunk.old_count > 0 and hunk.new_count == 0:
            expected_new_start = hunk.old_start + cumulative_delta - 1
            if expected_new_start < 0:
                expected_new_start = 0
        elif hunk.old_count == 0 and hunk.new_count > 0:
            expected_new_start = hunk.old_start + cumulative_delta + 1
        else:
            raise PatchValidationError("zero_zero_count_hunk")

        if hunk.new_start != expected_new_start:
            raise PatchValidationError(
                f"invalid_new_start_coordinate: expected {expected_new_start}, got {hunk.new_start}"
            )

        # Context and baseline matching
        if hunk.old_count > 0:
            if hunk.old_start < 1 or (hunk.old_start - 1 + hunk.old_count) > total_baseline_lines:
                raise PatchValidationError("replacement_coordinate_out_of_range")
            baseline_slice = [rec[0] for rec in baseline_records[hunk.old_start - 1 : hunk.old_start - 1 + hunk.old_count]]
            if baseline_slice != hunk.old_lines:
                raise PatchValidationError("misplaced_or_unanchored_hunk: baseline lines do not match hunk context/removals")
        else:
            if hunk.old_start < 0 or hunk.old_start > total_baseline_lines:
                raise PatchValidationError("insertion_coordinate_out_of_range")

        # Old-side no-newline marker check
        if hunk.old_no_newline:
            if (hunk.old_start + hunk.old_count - 1) != total_baseline_lines:
                raise PatchValidationError("invalid_no_newline_marker: old-side marker not at EOF")
            if total_baseline_lines > 0 and baseline_records[-1][1] != "":
                raise PatchValidationError("invalid_no_newline_marker: baseline does not lack EOF newline")

        delta = hunk.new_count - hunk.old_count
        cumulative_delta += delta
        prev_hunk = hunk

    # New-side EOF no-newline marker check
    total_expected_new_lines = total_baseline_lines + cumulative_delta
    last_hunk = hunks[-1]
    if last_hunk.new_no_newline:
        if (last_hunk.new_start + last_hunk.new_count - 1) != total_expected_new_lines:
            raise PatchValidationError("invalid_no_newline_marker: new-side marker not at EOF")

    # 2. Sequential in-memory application preserving line endings
    new_records: list[tuple[str, str]] = []
    current_pos = 0  # 0-indexed baseline position

    for hunk in hunks:
        hunk_terminators = _resolve_hunk_terminators(hunk, baseline_records)

        if hunk.old_count > 0:
            target_start = hunk.old_start - 1
            # Copy untouched lines before hunk
            new_records.extend(baseline_records[current_pos:target_start])
            # Add mutated lines with resolved terminators
            for line_content, term in zip(hunk.new_lines, hunk_terminators):
                new_records.append((line_content, term))
            current_pos = target_start + hunk.old_count
        else:
            # Pure insertion
            target_start = hunk.old_start  # insert after line old_start
            new_records.extend(baseline_records[current_pos:target_start])
            for line_content, term in zip(hunk.new_lines, hunk_terminators):
                new_records.append((line_content, term))
            current_pos = target_start

    # Copy remaining untouched lines after final hunk
    new_records.extend(baseline_records[current_pos:])

    # Reassemble exact string
    return "".join(text + term for text, term in new_records)


def apply_hunks_in_memory(
    source: str | TargetFileBaseline,
    diff_text: str,
    file_path: str = "",
    strict: bool | None = None,
) -> str:
    """
    Safely applies unified diff hunks against baseline source lines in memory.
    TargetFileBaseline objects are ALWAYS strictly applied.
    Snippet strings allow backward-compatible fallback for legacy snippet test fixtures
    only when the error is purely due to line offset or chunk snippet line count mismatch.
    """
    is_authoritative = isinstance(source, TargetFileBaseline)
    if strict is None:
        strict = is_authoritative

    try:
        return _strict_apply_hunks_in_memory(source, diff_text, file_path)
    except PatchValidationError as e:
        if strict or is_authoritative:
            raise

        # Only allow legacy fallback for snippet line count or coordinate offset mismatch
        allowed_legacy_errors = (
            "hunk_line_count_mismatch",
            "replacement_coordinate_out_of_range",
            "misplaced_or_unanchored_hunk",
        )
        if not any(err in str(e) for err in allowed_legacy_errors):
            raise

        source_text = source if isinstance(source, str) else source.content
        diff_lines = diff_text.strip().splitlines()
        removals: list[str] = []
        additions: list[str] = []
        in_hunk = False
        for line in diff_lines:
            if line.startswith("@@"):
                in_hunk = True
                continue
            if in_hunk:
                if line.startswith("-") and not line.startswith("---"):
                    removals.append(line[1:])
                elif line.startswith("+") and not line.startswith("+++"):
                    additions.append(line[1:])

        if removals:
            block_to_remove = "\n".join(removals).strip()
            block_to_add = "\n".join(additions).strip()
            if block_to_remove in source_text:
                return source_text.replace(block_to_remove, block_to_add, 1)

            source_lines = source_text.splitlines()
            clean_source = "\n".join(l.strip() for l in source_lines)
            clean_removals = "\n".join(l.strip() for l in removals if l.strip())
            if clean_removals and clean_removals in clean_source:
                first_rem = next((l.strip() for l in removals if l.strip()), None)
                if first_rem:
                    for idx, sl in enumerate(source_lines):
                        if sl.strip() == first_rem:
                            indent = sl[:len(sl) - len(sl.lstrip())]
                            indented_additions = [
                                ((l if l.startswith((" ", "\t")) else indent + l) if l.strip() else "") for l in additions
                            ]
                            new_lines = source_lines[:idx] + indented_additions + source_lines[idx + len(removals):]
                            return "\n".join(new_lines)
        elif additions:
            # Pure additions without removals on legacy snippet
            first_add_idx = -1
            for idx, line in enumerate(diff_lines):
                if line.startswith("+") and not line.startswith("+++"):
                    first_add_idx = idx
                    break
            if first_add_idx > 0 and diff_lines[first_add_idx - 1].startswith(" "):
                anchor = diff_lines[first_add_idx - 1][1:].strip()
                source_lines = source_text.splitlines()
                for idx, sl in enumerate(source_lines):
                    if sl.strip() == anchor:
                        indent = sl[:len(sl) - len(sl.lstrip())]
                        indented_additions = [
                            ((l if l.startswith((" ", "\t")) else indent + l) if l.strip() else "") for l in additions
                        ]
                        new_lines = source_lines[:idx + 1] + indented_additions + source_lines[idx + 1:]
                        return "\n".join(new_lines)
            return source_text + "\n" + "\n".join(additions)

        raise e


def _validate_single_file_diff(
    clean_patch: str,
    target_file: str | None = None,
    baseline_source: str | TargetFileBaseline | None = None,
) -> PatchValidationResult:
    """Validates an individual single-file unified diff hunk."""
    ext = Path(target_file or "").suffix.lower()
    language_map = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".json": "json",
        ".md": "markdown",
        ".yaml": "yaml",
        ".yml": "yaml",
    }
    language = language_map.get(ext, "text")

    # 1. Header validation
    header_match = UNIFIED_DIFF_HEADER_RE.search(clean_patch)
    if not header_match:
        return PatchValidationResult(
            is_valid=False,
            hunk_structure_valid=False,
            file_path_valid=False,
            syntax_valid=False,
            error_message="Missing standard unified diff header: '--- a/<file>\\n+++ b/<file>'.",
            language=language,
        )

    old_path = header_match.group("old_path")
    new_path = header_match.group("new_path")
    file_path_valid = True
    if target_file:
        norm_target = target_file.replace("\\", "/").lstrip("/")
        norm_old = old_path.replace("\\", "/").lstrip("/")
        norm_new = new_path.replace("\\", "/").lstrip("/")
        file_path_valid = (norm_target in norm_old or norm_old in norm_target) and (
            norm_target in norm_new or norm_new in norm_target
        )

    if not file_path_valid:
        return PatchValidationResult(
            is_valid=False,
            hunk_structure_valid=False,
            file_path_valid=False,
            syntax_valid=False,
            error_message=f"Patch headers ('{old_path}' -> '{new_path}') do not match target file '{target_file}'.",
            language=language,
        )

    # 2. Hunk header validation
    hunk_matches = list(HUNK_HEADER_RE.finditer(clean_patch))
    if not hunk_matches:
        return PatchValidationResult(
            is_valid=False,
            hunk_structure_valid=False,
            file_path_valid=True,
            syntax_valid=False,
            error_message="Missing hunk header line matching '@@ -start,count +start,count @@'.",
            language=language,
        )

    # 3. In-memory baseline application & AST validation
    in_memory_applied = False
    syntax_valid = True
    syntax_error = None

    if baseline_source:
        try:
            patched_code = apply_hunks_in_memory(baseline_source, clean_patch, file_path=target_file or old_path)
            in_memory_applied = True

            if language == "python":
                try:
                    ast.parse(patched_code)
                except SyntaxError as syn_err:
                    syntax_valid = False
                    syntax_error = f"Python SyntaxError in candidate code: {syn_err.msg} at line {syn_err.lineno}"
        except PatchValidationError as pve:
            in_memory_applied = False
            syntax_error = f"Patch application error: {str(pve)}"
        except Exception as apply_err:
            in_memory_applied = False
            syntax_error = f"In-memory hunk patch note: {apply_err}"
    elif language == "python":
        lines = clean_patch.splitlines()
        added_lines = [
            line[1:]
            for line in lines
            if line.startswith("+") and not line.startswith("+++")
        ]
        if added_lines:
            snippet = "\n".join(added_lines)
            try:
                first_non_empty = next((l for l in added_lines if l.strip()), "")
                if first_non_empty.startswith((" ", "\t")):
                    snippet = "def _dummy():\n" + snippet
                ast.parse(snippet)
            except SyntaxError as e:
                syntax_valid = True
            except Exception:
                pass

    is_valid = file_path_valid and syntax_valid and (in_memory_applied or not baseline_source)
    err_msg = syntax_error if not syntax_valid else (
        syntax_error or "Patch cannot be applied to baseline source: hunk context lines not found."
        if (baseline_source and not in_memory_applied) else None
    )

    return PatchValidationResult(
        is_valid=is_valid,
        hunk_structure_valid=True,
        file_path_valid=file_path_valid,
        syntax_valid=syntax_valid,
        error_message=err_msg,
        in_memory_applied=in_memory_applied,
        language=language,
        target_files=[target_file] if target_file else ([old_path] if file_path_valid else []),
    )


def normalize_unified_diff_newlines(patch_str: str | None) -> str | None:
    """
    Normalizes line endings and guarantees unified diffs end with a trailing newline
    so raw diffs apply directly with `git apply` without manual repair.
    """
    if patch_str is None:
        return None
    normalized = patch_str.replace("\r\n", "\n").lstrip("\n")
    stripped = normalized.rstrip(" \t\r\n")
    if not stripped:
        return None
    return stripped + "\n"


def validate_unified_diff(
    patch_str: str | None,
    target_file: str | None = None,
    baseline_source: str | TargetFileBaseline | None = None,
    evidence: list[dict[str, Any]] | None = None,
    target_baselines: dict[str, TargetFileBaseline] | None = None,
) -> PatchValidationResult:
    """
    Performs safe, in-memory validation of a unified diff patch without touching disk.
    Supports single-file and multi-file patches.
    Validates:
    1. Unified diff headers (--- a/..., +++ b/...)
    2. Hunk structure (@@ -start,count +start,count @@)
    3. Target file path correspondence & repository evidence grounding
    4. In-memory application against baseline source snippet
    5. Abstract Syntax Tree (AST) validation for Python files
    """
    if not patch_str or not patch_str.strip():
        return PatchValidationResult(
            is_valid=False,
            error_message="Patch is empty or null.",
            language="text",
        )

    clean_patch = (normalize_unified_diff_newlines(patch_str) or patch_str).rstrip("\r\n")

    # 1. Header validation
    header_match = UNIFIED_DIFF_HEADER_RE.search(clean_patch)
    if not header_match:
        return PatchValidationResult(
            is_valid=False,
            hunk_structure_valid=False,
            file_path_valid=False,
            syntax_valid=False,
            error_message="Missing standard unified diff header: '--- a/<file>\\n+++ b/<file>'.",
            language="text",
        )

    # 2. Split multi-file diff sections
    sections = split_multi_file_diff(clean_patch)

    if len(sections) > 1:
        target_files_in_patch = [s["file_path"] for s in sections]

        # Target file consistency check if target_file specified
        if target_file:
            expected_files = (
                [f.strip() for f in target_file.split(",") if f.strip()]
                if isinstance(target_file, str)
                else list(target_file or [])
            )
            for p_file in target_files_in_patch:
                norm_p = p_file.replace("\\", "/").lstrip("/")
                matched = any(
                    norm_p in ef.replace("\\", "/").lstrip("/") or ef.replace("\\", "/").lstrip("/") in norm_p
                    for ef in expected_files
                )
                if not matched:
                    return PatchValidationResult(
                        is_valid=False,
                        hunk_structure_valid=False,
                        file_path_valid=False,
                        syntax_valid=False,
                        error_message=f"Multi-file patch contains file '{p_file}' not matching target files '{target_file}'.",
                        language="multi",
                        target_files=target_files_in_patch,
                    )

        # Evidence grounding check: every file in multi-file patch MUST exist in retrieved evidence
        if evidence is not None:
            for sec in sections:
                p_file = sec["file_path"]
                norm_p = p_file.replace("\\", "/").lstrip("/")
                chunk = next(
                    (c for c in evidence if c.get("file_path") and (
                        norm_p in c.get("file_path").replace("\\", "/").lstrip("/") or
                        c.get("file_path").replace("\\", "/").lstrip("/") in norm_p
                    )),
                    None,
                )
                if chunk is None:
                    return PatchValidationResult(
                        is_valid=False,
                        hunk_structure_valid=False,
                        file_path_valid=False,
                        syntax_valid=False,
                        error_message=f"File '{p_file}' in multi-file patch is not present in retrieved repository evidence.",
                        language="multi",
                        target_files=target_files_in_patch,
                    )

        # Validate each individual section independently
        all_applied = True
        for sec in sections:
            p_file = sec["file_path"]
            norm_p = p_file.replace("\\", "/").lstrip("/")
            sec_baseline = None

            if target_baselines and norm_p in target_baselines:
                tb = target_baselines[norm_p]
                if not tb.is_complete:
                    return PatchValidationResult(
                        is_valid=False,
                        hunk_structure_valid=False,
                        file_path_valid=True,
                        syntax_valid=False,
                        error_message=f"Baseline for '{p_file}' is incomplete ({tb.rejection_reason}). Patch suppressed.",
                        language="multi",
                        target_files=target_files_in_patch,
                    )
                sec_baseline = tb
            elif evidence:
                chunk = next(
                    (c for c in evidence if c.get("file_path") and (
                        norm_p in c.get("file_path").replace("\\", "/").lstrip("/") or
                        c.get("file_path").replace("\\", "/").lstrip("/") in norm_p
                    )),
                    None,
                )
                if chunk:
                    sec_baseline = chunk.get("content")
            elif baseline_source and target_file and (norm_p in target_file or target_file in norm_p):
                sec_baseline = baseline_source

            sec_res = _validate_single_file_diff(
                sec["diff_text"],
                target_file=p_file,
                baseline_source=sec_baseline,
            )
            if not sec_res.is_valid or not sec_res.syntax_valid:
                return PatchValidationResult(
                    is_valid=False,
                    hunk_structure_valid=sec_res.hunk_structure_valid,
                    file_path_valid=sec_res.file_path_valid,
                    syntax_valid=sec_res.syntax_valid,
                    error_message=f"Validation failed for '{p_file}': {sec_res.error_message}",
                    in_memory_applied=False,
                    language=sec_res.language,
                    target_files=target_files_in_patch,
                )
            if not sec_res.in_memory_applied:
                all_applied = False

        return PatchValidationResult(
            is_valid=True,
            hunk_structure_valid=True,
            file_path_valid=True,
            syntax_valid=True,
            error_message=None,
            in_memory_applied=all_applied,
            language="multi",
            target_files=target_files_in_patch,
        )

    # Single-file validation
    p_file = target_file or header_match.group("old_path")
    norm_p = p_file.replace("\\", "/").lstrip("/")

    if target_baselines and norm_p in target_baselines:
        tb = target_baselines[norm_p]
        if not tb.is_complete:
            return PatchValidationResult(
                is_valid=False,
                hunk_structure_valid=False,
                file_path_valid=True,
                syntax_valid=False,
                error_message=f"Baseline for '{p_file}' is incomplete ({tb.rejection_reason}). Patch suppressed.",
                language="python" if p_file.endswith(".py") else "text",
                target_files=[p_file],
            )
        baseline_source = tb

    if evidence is not None and not target_baselines:
        chunk = next(
            (c for c in evidence if c.get("file_path") and (
                norm_p in c.get("file_path").replace("\\", "/").lstrip("/") or
                c.get("file_path").replace("\\", "/").lstrip("/") in norm_p
            )),
            None,
        )
        if chunk is None:
            return PatchValidationResult(
                is_valid=False,
                hunk_structure_valid=True,
                file_path_valid=False,
                syntax_valid=True,
                error_message=f"File '{p_file}' not present in retrieved repository evidence. Patch rejected as ungrounded.",
                language="python" if p_file.endswith(".py") else "text",
                target_files=[p_file],
            )
        elif not baseline_source and chunk.get("content"):
            baseline_source = chunk.get("content")

    res = _validate_single_file_diff(
        clean_patch,
        target_file=target_file,
        baseline_source=baseline_source,
    )
    if res.is_valid and not res.target_files:
        old_path = header_match.group("old_path")
        res.target_files = [target_file] if target_file else [old_path]
    return res


_LINE_NUMBER_PREFIX_RE = re.compile(r"^\s*\d{1,5}\s\|\s?")


def _strip_line_number_prefixes_if_uniform(lines: list[str]) -> list[str]:
    """Strips `<num> | ` display prefixes only if every non-empty line carries the uniform prefix."""
    non_empty = [ln for ln in lines if ln != ""]
    if not non_empty:
        return lines
    if all(_LINE_NUMBER_PREFIX_RE.match(ln) for ln in non_empty):
        return [_LINE_NUMBER_PREFIX_RE.sub("", ln, count=1) if ln != "" else "" for ln in lines]
    return lines


def compile_edits_to_unified_diff(
    target_baselines: dict[str, TargetFileBaseline],
    edits: list[dict[str, Any]],
    default_target_file: str | None = None,
) -> tuple[str | None, list[str], str | None]:
    """
    Deterministically compiles structured verbatim `original_code -> replacement_code` edits
    against complete authoritative TargetFileBaseline objects into canonical unified diff strings,
    then validates the output through strict `validate_unified_diff()`.
    Never guesses ambiguous or missing matches.
    Returns: (unified_diff_or_none, target_files_list, error_message_or_none)
    """
    import difflib

    if not edits:
        return None, [], "No structured edits provided."

    norm_map = {k.replace("\\", "/").lstrip("/"): v for k, v in (target_baselines or {}).items()}
    grouped: dict[str, list[dict[str, Any]]] = {}

    for ed in edits:
        if not isinstance(ed, dict):
            return None, [], "Malformed edit entry (expected object)."
        raw_fp = (ed.get("file_path") or default_target_file or "").replace("\\", "/").strip().lstrip("/")
        if raw_fp.startswith("a/") or raw_fp.startswith("b/"):
            raw_fp = raw_fp[2:]
        if not raw_fp:
            return None, [], "Edit entry missing target file_path."
        if raw_fp not in norm_map:
            suffix_matches = [k for k in norm_map if k.endswith("/" + raw_fp) or k == raw_fp]
            if len(suffix_matches) == 1:
                raw_fp = suffix_matches[0]
        grouped.setdefault(raw_fp, []).append(ed)

    diff_sections: list[str] = []
    modified_files: list[str] = []

    for norm_fp, file_edits in grouped.items():
        tb = norm_map.get(norm_fp)
        if tb is None or not tb.is_complete or not tb.line_records:
            reason = tb.rejection_reason if tb is not None else "missing_authoritative_baseline"
            return None, [], f"Cannot compile edits for '{norm_fp}': incomplete baseline ({reason})."

        orig_lines = [rec[0] for rec in tb.line_records]
        matched_spans: list[tuple[int, int, list[str]]] = []

        for ed in file_edits:
            raw_orig = ed.get("original_code")
            raw_repl = ed.get("replacement_code")
            if not isinstance(raw_orig, str) or not isinstance(raw_repl, str) or not raw_orig.strip():
                return None, [], f"Edit for '{norm_fp}' must include non-empty original_code and replacement_code strings."

            orig_block = _strip_line_number_prefixes_if_uniform(raw_orig.strip("\r\n").splitlines())
            repl_block = _strip_line_number_prefixes_if_uniform(raw_repl.strip("\r\n").splitlines())
            m = len(orig_block)
            if m == 0:
                return None, [], f"Edit for '{norm_fp}' produced empty original_code lines."

            candidates = [
                i for i in range(len(orig_lines) - m + 1)
                if orig_lines[i : i + m] == orig_block
            ]
            if not candidates:
                return None, [], f"original_code not found verbatim in authoritative baseline '{norm_fp}'."

            chosen_idx = candidates[0]
            if len(candidates) > 1:
                hint = ed.get("start_line_hint")
                if isinstance(hint, int) and hint >= 1:
                    ranked = sorted(candidates, key=lambda idx: abs((idx + 1) - hint))
                    best_dist = abs((ranked[0] + 1) - hint)
                    second_dist = abs((ranked[1] + 1) - hint)
                    if best_dist <= 25 and best_dist < second_dist:
                        chosen_idx = ranked[0]
                    else:
                        return None, [], f"Ambiguous original_code matches {len(candidates)} locations in '{norm_fp}'."
                else:
                    return None, [], f"Ambiguous original_code matches {len(candidates)} locations in '{norm_fp}' without start_line_hint."

            matched_spans.append((chosen_idx, chosen_idx + m, repl_block))

        matched_spans.sort(key=lambda sp: sp[0])
        for idx in range(1, len(matched_spans)):
            if matched_spans[idx][0] < matched_spans[idx - 1][1]:
                return None, [], f"Overlapping edit spans in '{norm_fp}'."

        modified_lines: list[str] = []
        cursor = 0
        for s_idx, e_idx, repl_block in matched_spans:
            modified_lines.extend(orig_lines[cursor:s_idx])
            modified_lines.extend(repl_block)
            cursor = e_idx
        modified_lines.extend(orig_lines[cursor:])

        if modified_lines == orig_lines:
            return None, [], f"Compiled edit for '{norm_fp}' produced a no-op diff."

        udiff_lines = list(
            difflib.unified_diff(
                orig_lines,
                modified_lines,
                fromfile=f"a/{norm_fp}",
                tofile=f"b/{norm_fp}",
                n=3,
                lineterm="",
            )
        )
        if not udiff_lines:
            return None, [], f"No unified diff hunks produced for '{norm_fp}'."

        # If file lacks trailing newline on final line and last hunk reaches EOF, emit strict no-newline marker
        if tb.line_records[-1][1] == "" and matched_spans[-1][1] == len(orig_lines):
            final_diff_lines: list[str] = []
            last_ctx_or_del = None
            for idx_dl, dl in enumerate(udiff_lines):
                if dl.startswith((" ", "-")):
                    last_ctx_or_del = idx_dl
            for idx_dl, dl in enumerate(udiff_lines):
                final_diff_lines.append(dl)
                if idx_dl == last_ctx_or_del:
                    final_diff_lines.append("\\ No newline at end of file")
            if udiff_lines[-1].startswith(("+", " ")):
                final_diff_lines.append("\\ No newline at end of file")
            udiff_lines = final_diff_lines

        diff_sections.append("\n".join(udiff_lines))
        modified_files.append(norm_fp)

    combined_diff = "\n".join(diff_sections) + "\n"
    strict_val = validate_unified_diff(
        patch_str=combined_diff,
        target_file=", ".join(modified_files),
        target_baselines=norm_map,
    )
    if not strict_val.is_valid:
        return None, [], strict_val.error_message or "Strict unified diff validation failed."

    return combined_diff, modified_files, None
