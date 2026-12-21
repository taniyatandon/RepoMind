from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.code_diff import CodeDiff
from app.models.code_index_status import CodeIndexStatus
from app.models.commit import Commit
from app.models.pull_request import PullRequest
from app.models.pull_request_analysis import PullRequestAnalysis
from app.services.llm_service import LLMService, LLMServiceError, sanitize_error_message
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

MAX_LLM_REQUEST_CHARS = 20000
SAFE_PROMPT_CHAR_LIMIT = 19200
MAX_PR_BATCHES = 3
STALE_PR_ANALYSIS_MINUTES = 15

LOCKFILE_BASENAMES = frozenset({
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "pipfile.lock",
    "cargo.lock",
    "composer.lock",
    "gemfile.lock",
    "go.sum",
    "bun.lockb",
})
NOISE_SUFFIXES = (".min.js", ".min.css", ".map", ".lock", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".pdf")

SYSTEM_PROMPT = (
    "You are RepoMind's Senior Pull Request Code Reviewer. "
    "Review ONLY the provided PR diff hunks, commit context, and verified repository snippets. "
    "NEVER invent file paths, line numbers, symbols, or behaviors not present in the diff. "
    "Strictly separate confirmed_findings (actual bugs, security issues, regressions, or breaking changes directly evidenced in the diff) "
    "from improvement_suggestions (optional enhancements, refactoring, or tests). "
    "Cite exact filenames and exact L<line> numbers with side='after' for added/context lines or side='before' for deleted lines. "
    "Return ONLY valid JSON matching the requested schema."
)


class PRAnalysisConflictError(Exception):
    """Raised when PR diff analysis is already running for the target PR."""


class PRAnalysisEmptyError(Exception):
    """Raised when a PR has no synced diffs/changes to analyze."""


@dataclass
class ParsedFileDiff:
    filename: str
    status: str
    additions: int
    deletions: int
    previous_filename: str | None = None
    after_lines: dict[int, str] = field(default_factory=dict)
    before_lines: dict[int, str] = field(default_factory=dict)
    added_lines: set[int] = field(default_factory=set)
    deleted_lines: set[int] = field(default_factory=set)
    annotated_lines: list[str] = field(default_factory=list)


def parse_diff_hunks(
    filename: str,
    diff_content: str,
    status: str = "modified",
    additions: int = 0,
    deletions: int = 0,
    previous_filename: str | None = None,
) -> ParsedFileDiff:
    """
    Deterministically parses unified diff hunks into line-indexed before/after maps
    and explicit L<line> annotated lines for grounded AI inspection.
    """
    parsed = ParsedFileDiff(
        filename=filename,
        status=status,
        additions=additions,
        deletions=deletions,
        previous_filename=previous_filename,
    )
    if not diff_content:
        return parsed

    old_line = 1
    new_line = 1
    in_hunk = False
    hunk_re = re.compile(r"^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@(.*)$")

    for raw_line in diff_content.splitlines():
        m = hunk_re.match(raw_line)
        if m:
            old_line = int(m.group(1))
            new_line = int(m.group(2))
            in_hunk = True
            parsed.annotated_lines.append(raw_line)
            continue

        if raw_line.startswith(("---", "+++")) and not in_hunk:
            continue
        if raw_line.startswith("\\ No newline at end of file"):
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            text = raw_line[1:]
            parsed.after_lines[new_line] = text
            parsed.added_lines.add(new_line)
            parsed.annotated_lines.append(f"L{new_line} [after:+] {text}")
            new_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            text = raw_line[1:]
            parsed.before_lines[old_line] = text
            parsed.deleted_lines.add(old_line)
            parsed.annotated_lines.append(f"L{old_line} [before:-] {text}")
            old_line += 1
        elif raw_line.startswith(" ") or in_hunk:
            text = raw_line[1:] if raw_line.startswith(" ") else raw_line
            parsed.before_lines[old_line] = text
            parsed.after_lines[new_line] = text
            parsed.annotated_lines.append(f"L{new_line} [ctx:before=L{old_line},after=L{new_line}] {text}")
            old_line += 1
            new_line += 1

    return parsed


def _is_noisy_file(filename: str) -> bool:
    clean = (filename or "").replace("\\", "/").strip().lower()
    base = Path(clean).name
    if base in LOCKFILE_BASENAMES:
        return True
    return any(clean.endswith(sfx) for sfx in NOISE_SUFFIXES)


def _file_priority_key(diff: CodeDiff) -> tuple[int, int, str]:
    clean = (diff.filename or "").lower()
    st = (diff.status or "modified").lower()
    status_rank = {"modified": 0, "added": 1, "renamed": 2, "removed": 3}.get(st, 2)
    is_test_or_doc = 1 if (
        "test" in clean or clean.endswith((".md", ".rst", ".txt")) or "/docs/" in clean
    ) else 0
    return (status_rank, is_test_or_doc, clean)


def _normalize_severity(val: Any) -> str:
    clean = str(val or "medium").strip().lower()
    if clean in {"critical", "high", "medium", "low", "info"}:
        return clean
    if clean in {"p0", "p0_critical", "blocker"}:
        return "critical"
    if clean in {"p1", "p1_high", "major"}:
        return "high"
    if clean in {"p3", "p3_low", "minor"}:
        return "low"
    return "medium"


def _normalize_risk_level(val: Any, findings: list[dict[str, Any]]) -> str:
    clean = str(val or "").strip().lower()
    if clean in {"critical", "high", "medium", "low"}:
        return clean
    severities = {f.get("severity") for f in findings}
    if "critical" in severities:
        return "critical"
    if "high" in severities:
        return "high"
    if "medium" in severities or findings:
        return "medium"
    return "low"


def _resolve_diff_filename(raw_path: Any, valid_paths: set[str]) -> str | None:
    if not isinstance(raw_path, str):
        return None
    norm = raw_path.replace("\\", "/").strip().lstrip("./")
    if not norm:
        return None
    if norm in valid_paths:
        return norm
    matches = [p for p in valid_paths if p.endswith("/" + norm) or norm.endswith("/" + p)]
    if len(matches) == 1:
        return matches[0]
    return None


def _coerce_positive_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = int(val)
        return num if num > 0 else None
    except (TypeError, ValueError):
        return None


def _find_quote_line(
    file_diff: ParsedFileDiff,
    code_quote: str | None,
    preferred_side: str | None = None,
) -> tuple[str | None, int | None]:
    if not code_quote or not isinstance(code_quote, str):
        return None, None
    needle = code_quote.strip()
    if len(needle) < 4:
        return None, None

    # Use first non-empty line of quote when multiline
    first_line = next((ln.strip() for ln in needle.splitlines() if ln.strip()), "")
    if len(first_line) < 4:
        return None, None

    side_order = ["before", "after"] if preferred_side == "before" else ["after", "before"]
    for side in side_order:
        line_map = file_diff.after_lines if side == "after" else file_diff.before_lines
        hits = [ln_no for ln_no, text in line_map.items() if first_line in text.strip() or text.strip() in first_line]
        if len(hits) == 1:
            return side, hits[0]
    return None, None


def _quote_exists_in_hunks(file_diff: ParsedFileDiff, code_quote: str | None) -> bool:
    if not code_quote or not isinstance(code_quote, str):
        return False
    first_line = next((ln.strip() for ln in code_quote.splitlines() if ln.strip()), "")
    if len(first_line) < 3:
        return False
    return any(first_line in txt for txt in file_diff.after_lines.values()) or any(
        first_line in txt for txt in file_diff.before_lines.values()
    )


def validate_and_ground_finding(
    raw_item: dict[str, Any],
    parsed_by_path: dict[str, ParsedFileDiff],
    require_pr_file: bool = True,
) -> dict[str, Any] | None:
    """
    Validates an LLM-generated finding or suggestion against parsed PR diff hunks.
    Prevents fabricated filenames, misattributed sides, or out-of-range line numbers.
    """
    if not isinstance(raw_item, dict):
        return None

    title = str(raw_item.get("title") or "").strip()
    explanation = str(raw_item.get("explanation") or "").strip()
    if not title or not explanation:
        return None

    valid_paths = set(parsed_by_path.keys())
    resolved_path = _resolve_diff_filename(raw_item.get("file_path"), valid_paths)

    if require_pr_file and not resolved_path:
        return None

    line_start: int | None = None
    line_end: int | None = None
    side: str | None = None
    code_quote: str | None = None
    verified_anchor = False

    if resolved_path:
        fdiff = parsed_by_path[resolved_path]
        raw_quote = str(raw_item.get("code_quote") or "").strip() or None
        raw_side = str(raw_item.get("side") or "").strip().lower()
        preferred_side = raw_side if raw_side in ("after", "before") else (
            "before" if (fdiff.status or "").lower() == "removed" else "after"
        )

        cand_start = _coerce_positive_int(raw_item.get("line_start"))
        cand_end = _coerce_positive_int(raw_item.get("line_end")) or cand_start

        if cand_start is not None:
            side_map = fdiff.after_lines if preferred_side == "after" else fdiff.before_lines
            if cand_start in side_map:
                side = preferred_side
                line_start = cand_start
                line_end = cand_end if (cand_end and cand_end >= cand_start and cand_end in side_map) else cand_start
                verified_anchor = True

        # Only snap if an exact quote uniquely locates a single hunk line
        if not verified_anchor and raw_quote:
            matched_side, matched_line = _find_quote_line(fdiff, raw_quote, preferred_side)
            if matched_side and matched_line is not None:
                side = matched_side
                line_start = matched_line
                line_end = matched_line
                verified_anchor = True

        if raw_quote and _quote_exists_in_hunks(fdiff, raw_quote):
            code_quote = raw_quote[:400]
        elif verified_anchor and side and line_start is not None:
            line_map = fdiff.after_lines if side == "after" else fdiff.before_lines
            if line_start in line_map:
                code_quote = line_map[line_start].strip()[:400] or None

    return {
        "severity": _normalize_severity(raw_item.get("severity")),
        "category": str(raw_item.get("category") or "correctness").strip().lower(),
        "title": title[:240],
        "explanation": explanation,
        "recommendation": (str(raw_item.get("recommendation")).strip() if raw_item.get("recommendation") else None),
        "file_path": resolved_path,
        "line_start": line_start,
        "line_end": line_end,
        "side": side,
        "code_quote": code_quote,
        "evidence_basis": (str(raw_item.get("evidence_basis")).strip() if raw_item.get("evidence_basis") else None),
        "verified_anchor": verified_anchor,
    }


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _norm_utc(val: datetime | None) -> datetime | None:
    if val is None:
        return None
    if val.tzinfo is None:
        return val.replace(tzinfo=timezone.utc)
    return val.astimezone(timezone.utc)


class PRAnalysisService:
    MODEL_VERSION = "repomind-pr-diff-v1.0"

    def __init__(
        self,
        llm_service: LLMService | None = None,
        rag_service: RAGService | None = None,
    ):
        self.llm_service = llm_service or LLMService()
        self.rag_service = rag_service or RAGService(llm_service=self.llm_service)

    @classmethod
    def compute_pr_digest(
        cls,
        pr: PullRequest,
        commits: list[Commit],
        diffs: list[CodeDiff],
        repo_index_status: str,
        repo_indexed_at: datetime | None,
    ) -> str:
        commit_shas = sorted(c.sha for c in commits if c.sha)
        diff_entries = sorted(
            (
                d.filename or "",
                d.status or "",
                d.commit_sha or "",
                d.additions or 0,
                d.deletions or 0,
                d.diff_content or "",
            )
            for d in diffs
        )
        payload = {
            "version": cls.MODEL_VERSION,
            "pr_number": pr.pr_number,
            "title": pr.title or "",
            "body": pr.body or "",
            "commit_shas": commit_shas,
            "diffs": diff_entries,
            "repo_index_status": repo_index_status,
            "repo_indexed_at": _norm_utc(repo_indexed_at).isoformat() if repo_indexed_at else None,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8", errors="ignore")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def claim_analysis_lock(db: Session, pull_request_id: int) -> PullRequestAnalysis:
        """
        Atomically claims the per-PR execution lock in the database across workers/processes.
        Raises PRAnalysisConflictError if an active non-stale analysis is already running.
        """
        now = _now_utc()
        stale_cutoff = now - timedelta(minutes=STALE_PR_ANALYSIS_MINUTES)
        existing = (
            db.query(PullRequestAnalysis)
            .filter(PullRequestAnalysis.pull_request_id == pull_request_id)
            .first()
        )
        if existing is None:
            record = PullRequestAnalysis(
                pull_request_id=pull_request_id,
                status="running",
                error_message=None,
                started_at=now,
                completed_at=None,
                model_version=PRAnalysisService.MODEL_VERSION,
            )
            db.add(record)
            try:
                db.commit()
                db.refresh(record)
                return record
            except IntegrityError as exc:
                db.rollback()
                raise PRAnalysisConflictError(
                    "PR diff analysis is already running for this pull request."
                ) from exc

        if existing.status in ("pending", "running"):
            started = _norm_utc(existing.started_at)
            if started is not None and started >= stale_cutoff:
                raise PRAnalysisConflictError(
                    "PR diff analysis is already running for this pull request."
                )
            # Stale orphaned lock past timeout: reclaim deterministically
            stmt = (
                update(PullRequestAnalysis)
                .where(
                    PullRequestAnalysis.pull_request_id == pull_request_id,
                    PullRequestAnalysis.status.in_(["pending", "running"]),
                    PullRequestAnalysis.started_at < stale_cutoff,
                )
                .values(status="running", started_at=now, error_message=None)
            )
            res = db.execute(stmt)
            if (res.rowcount or 0) != 1:
                db.rollback()
                raise PRAnalysisConflictError(
                    "PR diff analysis is already running for this pull request."
                )
            db.commit()
            db.refresh(existing)
            return existing

        stmt = (
            update(PullRequestAnalysis)
            .where(
                PullRequestAnalysis.pull_request_id == pull_request_id,
                PullRequestAnalysis.status.notin_(["pending", "running"]),
            )
            .values(status="running", started_at=now, error_message=None)
        )
        res = db.execute(stmt)
        if (res.rowcount or 0) != 1:
            db.rollback()
            raise PRAnalysisConflictError(
                "PR diff analysis is already running for this pull request."
            )
        db.commit()
        db.refresh(existing)
        return existing

    @staticmethod
    def get_cached_if_fresh(
        db: Session,
        pr: PullRequest,
        commits: list[Commit],
        diffs: list[CodeDiff],
    ) -> tuple[PullRequestAnalysis | None, str]:
        index_status = (
            db.query(CodeIndexStatus)
            .filter(CodeIndexStatus.repository_id == pr.repository_id)
            .first()
        )
        repo_index_state = index_status.status if index_status else "not_indexed"
        repo_indexed_at = index_status.last_indexed_at if index_status else None
        digest = PRAnalysisService.compute_pr_digest(pr, commits, diffs, repo_index_state, repo_indexed_at)

        existing = (
            db.query(PullRequestAnalysis)
            .filter(PullRequestAnalysis.pull_request_id == pr.id)
            .first()
        )
        if (
            existing is not None
            and existing.status == "completed"
            and existing.analyzed_at is not None
            and existing.summary is not None
            and existing.diff_content_digest == digest
            and existing.model_version == PRAnalysisService.MODEL_VERSION
        ):
            return existing, digest
        return None, digest

    def _build_prompt_batches(
        self,
        pr: PullRequest,
        commits: list[Commit],
        diffs: list[CodeDiff],
        repo_context: list[dict[str, Any]],
    ) -> tuple[list[tuple[str, list[str], list[str]]], dict[str, ParsedFileDiff], dict[str, Any]]:
        """
        Parses diffs, classifies binary/deleted/lockfiles, and packs hunks into bounded
        prompt batches guaranteed to keep len(SYSTEM_PROMPT) + len(prompt) <= SAFE_PROMPT_CHAR_LIMIT.
        """
        binary_files: list[str] = []
        skipped_noise_files: list[str] = []
        deleted_files: list[str] = []
        parsed_by_path: dict[str, ParsedFileDiff] = {}
        candidate_blocks: list[tuple[CodeDiff, ParsedFileDiff]] = []

        for diff in sorted(diffs, key=_file_priority_key):
            fname = diff.filename
            st = (diff.status or "modified").lower()
            if st == "removed":
                deleted_files.append(fname)

            has_patch = bool(diff.diff_content and diff.diff_content.strip())
            if not has_patch:
                binary_files.append(fname)
                continue

            if _is_noisy_file(fname):
                skipped_noise_files.append(fname)
                continue

            pdiff = parse_diff_hunks(
                filename=fname,
                diff_content=diff.diff_content or "",
                status=st,
                additions=diff.additions or 0,
                deletions=diff.deletions or 0,
                previous_filename=diff.previous_filename,
            )
            parsed_by_path[fname] = pdiff
            candidate_blocks.append((diff, pdiff))

        commit_lines = [
            f"- {c.sha[:7]}: {(c.message or '').splitlines()[0][:140]}"
            for c in commits[:15]
        ]
        commits_text = "\n".join(commit_lines) if commit_lines else "No commits cached."

        repo_blocks = []
        for idx, rc in enumerate(repo_context[:4], 1):
            snippet = (rc.get("content") or "")[:450]
            repo_blocks.append(
                f"[{idx}] {rc.get('file_path')} (L{rc.get('start_line')}-{rc.get('end_line')}):\n```\n{snippet}\n```"
            )
        repo_ctx_text = "\n".join(repo_blocks) if repo_blocks else "No indexed repository code context available."

        non_patch_summary_parts = []
        if binary_files:
            non_patch_summary_parts.append(f"Binary / unavailable patch files: {', '.join(binary_files[:20])}")
        if deleted_files:
            non_patch_summary_parts.append(f"Deleted files: {', '.join(deleted_files[:20])}")
        if skipped_noise_files:
            non_patch_summary_parts.append(f"Lock/generated files skipped: {', '.join(skipped_noise_files[:20])}")
        non_patch_summary = "\n".join(non_patch_summary_parts) if non_patch_summary_parts else "None"

        header = (
            f"## Pull Request #{pr.pr_number}: {pr.title}\n"
            f"- Author: {pr.author or 'unknown'} | State: {pr.state}\n"
            f"- Description:\n{(pr.body or 'No description provided.')[:900]}\n\n"
            f"## Commits ({len(commits)} total):\n{commits_text[:1000]}\n\n"
            f"## Non-Patch / Excluded Summary:\n{non_patch_summary[:1200]}\n\n"
            f"## Verified Repository Context:\n{repo_ctx_text[:2200]}\n\n"
        )

        schema_footer = (
            '\n## Required JSON Schema:\n'
            '{\n'
            '  "summary": "Concise factual summary of what the reviewed diff changes",\n'
            '  "risk_level": "low | medium | high | critical",\n'
            '  "risk_rationale": "Factual reason based on reviewed hunks",\n'
            '  "changed_components": ["file_or_module"],\n'
            '  "confirmed_findings": [\n'
            '    {\n'
            '      "severity": "critical | high | medium | low | info",\n'
            '      "category": "bug | security | performance | correctness | breaking_change | testing | documentation",\n'
            '      "file_path": "exact filename from diff",\n'
            '      "line_start": 10,\n'
            '      "line_end": 12,\n'
            '      "side": "after | before",\n'
            '      "code_quote": "exact line from diff",\n'
            '      "title": "Short finding title",\n'
            '      "explanation": "Evidence-backed defect explanation",\n'
            '      "recommendation": "Specific fix suggestion"\n'
            '    }\n'
            '  ],\n'
            '  "improvement_suggestions": [\n'
            '    {\n'
            '      "severity": "medium | low | info",\n'
            '      "category": "maintainability | testing | performance | style | documentation",\n'
            '      "file_path": "exact filename or null",\n'
            '      "line_start": null,\n'
            '      "line_end": null,\n'
            '      "side": "after",\n'
            '      "code_quote": null,\n'
            '      "title": "Short suggestion title",\n'
            '      "explanation": "Optional improvement rationale",\n'
            '      "recommendation": "Suggested enhancement"\n'
            '    }\n'
            '  ],\n'
            '  "unknowns": ["Unverified or missing aspects"]\n'
            '}\n'
        )

        overhead = len(SYSTEM_PROMPT) + len(header) + len(schema_footer) + 160
        max_diff_chars_per_batch = max(2500, SAFE_PROMPT_CHAR_LIMIT - overhead)

        batches: list[tuple[str, list[str], list[str]]] = []
        current_blocks: list[str] = []
        current_chars = 0
        current_analyzed: list[str] = []
        current_partial: list[str] = []
        overflow_skipped: list[str] = []

        def _format_file_block(diff_obj: CodeDiff, pdiff_obj: ParsedFileDiff, budget: int) -> tuple[str, bool]:
            meta = f"### File: {pdiff_obj.filename} (status={pdiff_obj.status}, +{pdiff_obj.additions}/-{pdiff_obj.deletions})\n```diff\n"
            tail = "\n```\n"
            if len(meta) + len(tail) + 40 > budget:
                return "", False
            body = "\n".join(pdiff_obj.annotated_lines)
            avail = budget - len(meta) - len(tail)
            if len(body) <= avail:
                return f"{meta}{body}{tail}", False

            # Truncate cleanly at line boundaries inside available budget
            trunc_notice = "\n... [diff truncated to stay within LLM size limit]"
            keep_avail = max(40, avail - len(trunc_notice))
            lines_kept = []
            acc = 0
            for ln in pdiff_obj.annotated_lines:
                add_len = len(ln) + (1 if lines_kept else 0)
                if acc + add_len > keep_avail:
                    break
                lines_kept.append(ln)
                acc += add_len
            if not lines_kept:
                return "", False
            return f"{meta}{chr(10).join(lines_kept)}{trunc_notice}{tail}", True

        idx = 0
        while idx < len(candidate_blocks):
            diff_obj, pdiff_obj = candidate_blocks[idx]
            block_full, was_trunc = _format_file_block(diff_obj, pdiff_obj, max_diff_chars_per_batch)
            block_len = len(block_full)

            if not block_full:
                overflow_skipped.append(pdiff_obj.filename)
                idx += 1
                continue

            if current_chars + block_len <= max_diff_chars_per_batch:
                current_blocks.append(block_full)
                current_chars += block_len
                if was_trunc:
                    current_partial.append(pdiff_obj.filename)
                else:
                    current_analyzed.append(pdiff_obj.filename)
                idx += 1
                continue

            # Fits if placed in a fresh batch or partially truncated in remaining space
            if current_blocks and len(batches) + 1 < MAX_PR_BATCHES:
                batch_prompt = f"{header}## Changed File Hunks (Batch {len(batches) + 1}):\n" + "\n".join(current_blocks) + schema_footer
                batches.append((batch_prompt, current_analyzed, current_partial))
                current_blocks, current_chars, current_analyzed, current_partial = [], 0, [], []
                continue

            # Final batch reached: fit truncated portion if possible, else mark skipped
            remaining_space = max_diff_chars_per_batch - current_chars
            part_block, _ = _format_file_block(diff_obj, pdiff_obj, remaining_space)
            if part_block:
                current_blocks.append(part_block)
                current_chars += len(part_block)
                current_partial.append(pdiff_obj.filename)
            else:
                overflow_skipped.extend(b[1].filename for b in candidate_blocks[idx:])
                break
            idx += 1

        if current_blocks or not batches:
            batch_num = len(batches) + 1
            diff_section = "\n".join(current_blocks) if current_blocks else "No inspectable source diff hunks (only binary or skipped files)."
            batch_prompt = f"{header}## Changed File Hunks (Batch {batch_num}):\n{diff_section}{schema_footer}"
            batches.append((batch_prompt, current_analyzed, current_partial))

        # Final hard ceiling safety check on every assembled batch prompt
        safe_batches: list[tuple[str, list[str], list[str]]] = []
        for b_prompt, b_analyzed, b_partial in batches:
            if len(SYSTEM_PROMPT) + len(b_prompt) > MAX_LLM_REQUEST_CHARS - 200:
                excess = (len(SYSTEM_PROMPT) + len(b_prompt)) - (MAX_LLM_REQUEST_CHARS - 250)
                trim_marker = "\n... [prompt clipped to enforce provider limit]\n"
                marker_pos = b_prompt.rfind("## Required JSON Schema:")
                if marker_pos > excess + 200:
                    b_prompt = (
                        b_prompt[: marker_pos - excess - len(trim_marker)]
                        + trim_marker
                        + b_prompt[marker_pos:]
                    )
                else:
                    b_prompt = b_prompt[: MAX_LLM_REQUEST_CHARS - len(SYSTEM_PROMPT) - 250]
            safe_batches.append((b_prompt, b_analyzed, b_partial))

        all_analyzed = []
        all_partial = []
        for _, a_list, p_list in safe_batches:
            all_analyzed.extend(a_list)
            all_partial.extend(p_list)

        all_skipped = list(dict.fromkeys([*skipped_noise_files, *overflow_skipped]))
        is_partial = bool(all_partial or all_skipped or binary_files)
        note_parts = []
        if all_partial:
            note_parts.append(f"Truncated oversized diffs: {', '.join(all_partial[:8])}")
        if all_skipped:
            note_parts.append(f"Skipped files (lock/generated/budget): {', '.join(all_skipped[:8])}")
        if binary_files:
            note_parts.append(f"Binary/unavailable patches: {', '.join(binary_files[:8])}")

        coverage = {
            "total_files": len(diffs),
            "total_commits": len(commits),
            "analyzed_files": all_analyzed,
            "partial_files": all_partial,
            "skipped_files": all_skipped,
            "binary_or_unavailable_files": binary_files,
            "deleted_files": deleted_files,
            "is_partial_coverage": is_partial,
            "batches_executed": len(safe_batches),
            "coverage_note": "; ".join(note_parts) if note_parts else "All changed files were inspected within the prompt budget.",
        }
        return safe_batches, parsed_by_path, coverage

    async def execute_locked_analysis(
        self,
        db: Session,
        record: PullRequestAnalysis,
        pr: PullRequest,
        commits: list[Commit],
        diffs: list[CodeDiff],
        digest: str,
        trace_id: str,
    ) -> PullRequestAnalysis:
        """
        Executes grounded Gemini PR diff analysis for an already-locked PullRequestAnalysis row.
        Updates the row on success or marks status='failed' cleanly on error.
        """
        try:
            if not diffs:
                raise PRAnalysisEmptyError(
                    "No changed files or diff patches are stored for this pull request. Sync diffs first."
                )

            repo_context: list[dict[str, Any]] = []
            try:
                idx_status = (
                    db.query(CodeIndexStatus)
                    .filter(CodeIndexStatus.repository_id == pr.repository_id)
                    .first()
                )
                if idx_status and idx_status.status == "indexed":
                    search_terms = " ".join(
                        [pr.title or ""] + [d.filename for d in diffs[:8] if d.filename]
                    )
                    repo_context = await self.rag_service.retrieve_evidence(
                        db=db,
                        query=search_terms,
                        repository_id=pr.repository_id,
                        top_k=4,
                        source_types=["code"],
                    )
            except Exception as rag_err:
                logger.warning("PR RAG context retrieval failed for PR #%s: %s", pr.pr_number, rag_err)
                repo_context = []

            batches, parsed_by_path, coverage = self._build_prompt_batches(
                pr=pr,
                commits=commits,
                diffs=diffs,
                repo_context=repo_context,
            )

            confirmed_findings: list[dict[str, Any]] = []
            suggestions: list[dict[str, Any]] = []
            batch_summaries: list[str] = []
            batch_rationales: list[str] = []
            changed_components: list[str] = []
            unknowns: list[str] = []
            risk_levels: list[str] = []

            last_provider: str | None = None
            last_model: str | None = None
            any_failover = False
            any_fallback = False

            for batch_prompt, _, _ in batches:
                resp = await self.llm_service.generate(
                    prompt=batch_prompt,
                    system_prompt=SYSTEM_PROMPT,
                    temperature=0.1,
                    response_format="json",
                    trace_id=trace_id,
                )
                last_provider = resp.provider
                last_model = resp.model
                any_failover = any_failover or bool(resp.provider_failover)
                any_fallback = any_fallback or bool(resp.fallback_used)

                parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
                if not parsed and resp.content:
                    try:
                        maybe = json.loads(resp.content)
                        if isinstance(maybe, dict):
                            parsed = maybe
                    except Exception:
                        parsed = {}

                if parsed.get("summary"):
                    batch_summaries.append(str(parsed["summary"]).strip())
                if parsed.get("risk_rationale"):
                    batch_rationales.append(str(parsed["risk_rationale"]).strip())
                if parsed.get("risk_level"):
                    risk_levels.append(str(parsed["risk_level"]).strip().lower())

                for comp in (parsed.get("changed_components") or []):
                    if isinstance(comp, str) and comp.strip() and comp.strip() not in changed_components:
                        changed_components.append(comp.strip())

                for unk in (parsed.get("unknowns") or []):
                    if isinstance(unk, str) and unk.strip() and unk.strip() not in unknowns:
                        unknowns.append(unk.strip())

                for raw_f in (parsed.get("confirmed_findings") or []):
                    grounded = validate_and_ground_finding(raw_f, parsed_by_path, require_pr_file=True)
                    if grounded is not None:
                        confirmed_findings.append(grounded)

                for raw_s in (parsed.get("improvement_suggestions") or []):
                    grounded_s = validate_and_ground_finding(raw_s, parsed_by_path, require_pr_file=False)
                    if grounded_s is not None:
                        suggestions.append(grounded_s)

            # Disclose partial coverage clearly
            if coverage.get("is_partial_coverage") and coverage.get("coverage_note"):
                cov_notice = f"Partial diff coverage: {coverage['coverage_note']}"
                if cov_notice not in unknowns:
                    unknowns.insert(0, cov_notice)

            # Combine batch risk levels safely (worst severity wins)
            risk_priority = {"critical": 4, "high": 3, "medium": 2, "low": 1}
            chosen_risk = max(risk_levels, key=lambda r: risk_priority.get(r, 0), default="")
            final_risk = _normalize_risk_level(chosen_risk, confirmed_findings)

            if not changed_components:
                changed_components = list(dict.fromkeys(d.filename for d in diffs[:15] if d.filename))

            summary_text = " ".join(batch_summaries).strip()
            if not summary_text:
                summary_text = (
                    f"Reviewed {len(coverage['analyzed_files'])} of {len(diffs)} changed file(s) "
                    f"in PR #{pr.pr_number} ({pr.title})."
                )
            if coverage.get("is_partial_coverage") and "partial" not in summary_text.lower():
                summary_text = (
                    f"{summary_text} Note: Partial coverage ({len(coverage['analyzed_files'])} full, "
                    f"{len(coverage['partial_files'])} truncated, "
                    f"{len(coverage['skipped_files']) + len(coverage['binary_or_unavailable_files'])} skipped/binary)."
                )

            rationale_text = " ".join(batch_rationales).strip() or (
                f"Assessed risk as {final_risk.upper()} based on {len(confirmed_findings)} confirmed finding(s) "
                f"and {len(suggestions)} suggestion(s)."
            )

            now = _now_utc()
            record.status = "completed"
            record.error_message = None
            record.completed_at = now
            record.analyzed_at = now
            record.model_version = self.MODEL_VERSION
            record.diff_content_digest = digest
            record.trace_id = trace_id
            record.llm_provider = last_provider
            record.llm_model = last_model
            record.provider_failover = any_failover
            record.fallback_used = any_fallback
            record.execution_status = "partial_fallback" if any_fallback else "ai_generated"
            record.summary = summary_text
            record.risk_level = final_risk
            record.risk_rationale = rationale_text
            record.changed_components = changed_components
            record.findings = confirmed_findings
            record.suggestions = suggestions
            record.coverage = coverage
            record.repository_context = [
                {
                    "file_path": rc.get("file_path"),
                    "start_line": rc.get("start_line"),
                    "end_line": rc.get("end_line"),
                    "source_url": rc.get("source_url"),
                }
                for rc in repo_context[:4]
                if rc.get("file_path")
            ]
            record.unknowns = unknowns

            db.commit()
            db.refresh(record)
            return record
        except Exception as exc:
            db.rollback()
            now = _now_utc()
            safe_err = sanitize_error_message(str(exc)) or type(exc).__name__
            persisted = (
                db.query(PullRequestAnalysis)
                .filter(PullRequestAnalysis.pull_request_id == pr.id)
                .first()
            )
            if persisted is not None:
                persisted.status = "failed"
                persisted.error_message = safe_err
                persisted.completed_at = now
                db.commit()
            raise
